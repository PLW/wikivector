from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import PreparedFakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from tests.unit.test_pipeline import source_record
from wikivector.contracts import QueryPhrase, SourceSnapshot
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, InputTooLongError
from wikivector.identity import canonical_json
from wikivector.selection.export import SelectionExportReader
from wikivector.source.chunk import ChunkingPolicy
from wikivector.source.fixtures import write_jsonl_snapshot
from wikivector.storage import importer, limits
from wikivector.storage.base import IntegrityError, ref_for_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.workflow import (
    load_workflow_manifest,
    replay_workflow,
    run_workflow,
)
from wikivector.workflow_records import (
    WorkflowManifest,
    WorkflowOptions,
    WorkflowQueryPlan,
)

TEXTS = (
    "A vector has coordinates.",
    "A boat floats on water.",
    "An orchard contains fruit trees.",
)
VALUES = {
    TEXTS[0]: (1.0, 0.0, 0.0),
    TEXTS[1]: (0.0, 1.0, 0.0),
    TEXTS[2]: (0.0, 0.0, 1.0),
    "vector definition": (1.0, 0.0, 0.0),
    "boats": (0.0, 1.0, 0.0),
}


@dataclass
class Fixture:
    root: Path
    snapshot: SourceSnapshot
    builder: EmbeddingInputBuilder
    query: WorkflowQueryPlan
    passage_encoder: PreparedFakeEncoder
    query_encoder: PreparedFakeEncoder

    def run(self, output: Path, **kwargs):
        options = kwargs.pop(
            "options",
            WorkflowOptions(
                passage_device="test",
                query_device="test",
                shard_rows=1,
                passage_block_size=2,
                phrase_batch_size=1,
                part_rows=1,
            ),
        )
        return run_workflow(
            source_root=self.root,
            snapshot=self.snapshot,
            query_plan=self.query,
            output=output,
            builder=self.builder,
            passage_encoder=self.passage_encoder,
            query_encoder=self.query_encoder,
            options=options,
            chunking_policy=ChunkingPolicy(target_tokens=96, overlap_tokens=8),
            **kwargs,
        )


@pytest.fixture
def source(tmp_path: Path) -> Fixture:
    root = tmp_path / "source-input"
    snapshot = write_jsonl_snapshot(
        root / "articles.jsonl",
        [source_record(text, index + 1) for index, text in enumerate(TEXTS)],
        wiki="fixturewiki",
        name="controlled vectors",
    )
    builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))
    plan = WorkflowQueryPlan(
        phrases=(
            QueryPhrase(phrase_id="vector", text="vector definition", threshold=0.9),
            QueryPhrase(phrase_id="boat", text="boats", threshold=0.9),
        )
    )
    return Fixture(
        root,
        snapshot,
        builder,
        plan,
        PreparedFakeEncoder(builder, dict(VALUES)),
        PreparedFakeEncoder(builder, dict(VALUES)),
    )


def test_full_workflow_publishes_body_revision_links_and_phrase_evidence(source, tmp_path):
    outcome = source.run(tmp_path / "run")
    manifest = outcome.manifest
    assert not outcome.reused
    assert load_workflow_manifest(outcome.root / "workflow.json") == manifest
    assert manifest.configuration.embedding == source.passage_encoder.specification
    assert manifest.publication.verification.source_revisions == 3
    assert manifest.publication.verification.vector_rows == 3
    assert manifest.selection.manifest.member_count == 2
    assert source.query_encoder.calls == source.passage_encoder.calls == 1
    store = FilesystemArtifactStore(outcome.root / "selection")
    rows = tuple(SelectionExportReader(store).iter_rows(manifest.selection.artifact))
    assert {row.passage.text for row in rows} == set(TEXTS[:2])
    for row in rows:
        assert len(row.occurrences) == 1
        assert "oldid=" in row.occurrences[0].revision.source_url
        assert row.passage.revision_id == row.occurrences[0].revision.revision_id
        expected_phrase = "vector" if row.passage.text == TEXTS[0] else "boat"
        assert row.best_phrase_id == expected_phrase
        assert row.best_score == 1.0
        assert tuple(match.phrase_id for match in row.matches) == (expected_phrase,)
    for reference in manifest.artifacts:
        FilesystemArtifactStore(outcome.root).verify(reference)
    assert (outcome.root / "source/articles.jsonl").read_bytes() == (
        source.root / "articles.jsonl"
    ).read_bytes()
    commands = json.loads((outcome.root / "commands.json").read_text())
    assert commands["replay"][:3] == ["wikivector", "workflow", "replay"]
    assert "PINNED_MODEL_CACHE" in commands["regenerate"]


@pytest.mark.parametrize("block,batch,part", [(1, 1, 1), (2, 2, 2), (97, 7, 10)])
def test_replay_uses_saved_vectors_and_different_partitions(
    source, tmp_path, monkeypatch, block, batch, part
):
    outcome = source.run(tmp_path / "run")

    def forbidden(*args, **kwargs):
        raise AssertionError("replay must not execute an encoder")

    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", forbidden)
    replay = replay_workflow(
        outcome.root / "workflow.json",
        passage_block_size=block,
        phrase_batch_size=batch,
        part_rows=part,
        output=tmp_path / "replay-export",
    )
    assert replay.replay.selection_id == outcome.manifest.selection.manifest.selection_id
    assert replay.replay.members_sha256 == outcome.manifest.selection.manifest.members_sha256
    assert replay.replay.selected_passages == 2
    assert replay.publication is not None
    again = replay_workflow(
        outcome.root / "workflow.json",
        passage_block_size=block,
        phrase_batch_size=batch,
        part_rows=part,
        output=tmp_path / "replay-export",
    )
    assert again.publication == replay.publication


def test_repeated_completed_run_is_verified_without_encoding(source, tmp_path):
    first = source.run(tmp_path / "run")
    second = source.run(tmp_path / "run")
    assert second.reused
    assert second.manifest == first.manifest
    assert source.query_encoder.calls == source.passage_encoder.calls == 1


def test_runtime_jsonl_budget_propagates_through_workflow_and_saved_vector_replay(
    source, tmp_path, monkeypatch
):
    policy = tmp_path / "resource-limits.json"
    policy.write_text(json.dumps({"canonical_jsonl_bytes": 1}))
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    monkeypatch.delenv(limits.CANONICAL_JSONL_LIMIT_ENV, raising=False)
    with pytest.raises(ValueError, match="JSONL"):
        source.run(tmp_path / "too-small")
    assert source.query_encoder.calls == source.passage_encoder.calls == 0
    assert not (tmp_path / "too-small" / "workflow.json").exists()

    policy.write_text(json.dumps({"canonical_jsonl_bytes": 1024**2}))
    first = source.run(tmp_path / "run")
    environment = json.loads((first.root / "environment.json").read_text())
    assert environment["canonical_jsonl_max_bytes"] == 1024**2
    policy.write_text(json.dumps({"canonical_jsonl_bytes": 2 * 1024**2}))
    repeated = source.run(first.root)
    assert repeated.reused and repeated.manifest == first.manifest
    replay = replay_workflow(first.root / "workflow.json")
    assert replay.replay.members_sha256 == first.manifest.selection.manifest.members_sha256
    assert replay.replay.selected_passages == 2
    assert source.query_encoder.calls == source.passage_encoder.calls == 1

    policy.write_text(json.dumps({"canonical_jsonl_bytes": 1}))
    with pytest.raises(ValueError):
        replay_workflow(first.root / "workflow.json")


def test_vector_mapping_limit_is_checked_before_either_encoder_runs(source, tmp_path, monkeypatch):
    policy = tmp_path / "mapping-resource-limits.json"
    policy.write_text(json.dumps({"artifact_json_bytes": 1}))

    def constrained_mapping_read(path):
        # Apply the tiny policy only at the row-mapping boundary: otherwise the
        # earlier build receipt would fail first and this test would not prove
        # that mapping preflight precedes both encoders.
        with monkeypatch.context() as scoped:
            scoped.setenv("WV_RESOURCE_LIMITS", str(policy))
            return importer.load_vector_row_ids(path)

    monkeypatch.setattr("wikivector.workflow.load_vector_row_ids", constrained_mapping_read)
    output = tmp_path / "too-large-mapping"
    with pytest.raises(ValueError, match="passage-vector-ids.json"):
        source.run(output)
    assert source.query_encoder.calls == source.passage_encoder.calls == 0
    assert not (output / "workflow.json").exists()
    assert not FilesystemArtifactStore(output / "store").list_keys()


def test_loaded_encoders_can_be_reused_across_completed_workflows(source, tmp_path):
    source.run(tmp_path / "first")
    second = source.run(tmp_path / "second")
    passage = json.loads((second.root / "passage-execution.json").read_text())
    query = json.loads((second.root / "query-execution.json").read_text())
    assert passage["encoded_rows"] == 6
    assert passage["encoded_rows_before"] == 3
    assert passage["workflow_encoded_rows"] == 3
    assert query["encoded_rows"] == 4
    assert query["encoded_rows_before"] == 2
    assert query["workflow_encoded_rows"] == 2
    assert source.query_encoder.calls == source.passage_encoder.calls == 2
    replay_workflow(second.root / "workflow.json")


def test_one_loaded_cpu_like_fake_can_encode_both_roles_without_counter_confusion(source, tmp_path):
    source.query_encoder = source.passage_encoder
    run = source.run(tmp_path / "run")
    passage = json.loads((run.root / "passage-execution.json").read_text())
    query = json.loads((run.root / "query-execution.json").read_text())
    assert (query["encoded_rows_before"], query["encoded_rows"]) == (0, 2)
    assert (passage["encoded_rows_before"], passage["encoded_rows"]) == (2, 5)
    assert source.passage_encoder.calls == 2
    replay_workflow(run.root / "workflow.json")


def test_completed_run_rejects_a_different_configuration(source, tmp_path):
    source.run(tmp_path / "run")
    source.query = WorkflowQueryPlan(
        phrases=(QueryPhrase(phrase_id="other", text="boats", threshold=0.2),)
    )
    with pytest.raises(ValueError, match="different workflow configuration"):
        source.run(tmp_path / "run")


def test_incomplete_existing_output_is_not_overwritten(source, tmp_path):
    root = tmp_path / "incomplete"
    root.mkdir()
    (root / "keep").write_text("uncommitted inspection material")
    with pytest.raises(ValueError, match="incomplete"):
        source.run(root)
    assert (root / "keep").read_text() == "uncommitted inspection material"
    assert source.passage_encoder.calls == 0


def test_query_overflow_is_rejected_before_output_or_inference(source, tmp_path):
    source.query = WorkflowQueryPlan(
        phrases=(QueryPhrase(phrase_id="too-long", text="x" * 600, threshold=0.8),)
    )
    with pytest.raises(InputTooLongError, match="Split query phrases explicitly"):
        source.run(tmp_path / "run")
    assert not (tmp_path / "run").exists()
    assert source.query_encoder.calls == source.passage_encoder.calls == 0


def test_encoder_space_mismatch_fails_before_output(source, tmp_path):
    source.query_encoder.dimension = 4
    with pytest.raises(ValueError, match="Incompatible"):
        source.run(tmp_path / "run")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("rows", [2, 4])
def test_article_count_bounds_fail_before_output(source, tmp_path, rows):
    options = WorkflowOptions(
        passage_device="test", query_device="test", minimum_documents=rows, maximum_documents=rows
    )
    with pytest.raises(ValueError, match="article count"):
        source.run(tmp_path / "run", options=options)
    assert not (tmp_path / "run").exists()


def test_explicit_passage_limit_fails_instead_of_truncating(source, tmp_path):
    with pytest.raises(ValueError, match="row limit"):
        source.run(
            tmp_path / "run",
            options=WorkflowOptions(
                passage_device="test",
                query_device="test",
                maximum_passages=2,
            ),
        )
    assert not (tmp_path / "run/workflow.json").exists()
    assert source.query_encoder.calls == source.passage_encoder.calls == 0


@pytest.mark.parametrize("mutation", ["nan", "zero", "wrong_rows", "wrong_dtype"])
def test_invalid_encoder_output_cannot_complete(source, tmp_path, monkeypatch, mutation):
    encode = source.passage_encoder.encode_prepared

    def broken(inputs):
        values = encode(inputs)
        if mutation == "nan":
            values[0, 0] = np.nan
        elif mutation == "zero":
            values[0] = 0
        elif mutation == "wrong_rows":
            values = values[:-1]
        else:
            values = values.astype(np.float64)
        return values

    monkeypatch.setattr(source.passage_encoder, "encode_prepared", broken)
    with pytest.raises(ValueError, match="encoder output"):
        source.run(tmp_path / "run")
    assert not (tmp_path / "run/workflow.json").exists()
    assert not list((tmp_path / "run/selection").rglob("*.json"))


@pytest.mark.parametrize(
    "field,value", [("device", "cuda"), ("encoded_rows", 2), ("embedding_space_id", "wrong")]
)
def test_execution_report_is_bound_to_device_space_and_complete_rows(
    source, tmp_path, monkeypatch, field, value
):
    report = source.passage_encoder.execution_report
    monkeypatch.setattr(
        source.passage_encoder, "execution_report", lambda: {**report(), field: value}
    )
    with pytest.raises(ValueError, match="execution|row accounting"):
        source.run(tmp_path / "run")
    assert not (tmp_path / "run/workflow.json").exists()


@pytest.mark.parametrize(
    "filename", ["query-vectors.npy", "source/articles.jsonl", "configuration.json"]
)
def test_corrupt_root_artifact_prevents_replay(source, tmp_path, filename):
    run = source.run(tmp_path / "run")
    path = run.root / filename
    path.chmod(0o644)
    payload = path.read_bytes()
    path.write_bytes(payload[:-1] + bytes((payload[-1] ^ 1,)))
    with pytest.raises(IntegrityError, match="SHA-256"):
        replay_workflow(run.root / "workflow.json")


def _reseal_root_artifact(root: Path, manifest: WorkflowManifest, name: str) -> WorkflowManifest:
    old = next(item for item in manifest.artifacts if item.path == name)
    changed = ref_for_file(root / name, name, old.media_type)
    values = manifest.model_dump(exclude={"workflow_id"})
    values["artifacts"] = tuple(
        changed if item.path == name else item for item in manifest.artifacts
    )
    updated = WorkflowManifest.create(**values)
    completion = root / "workflow.json"
    completion.chmod(0o644)
    completion.write_text(canonical_json(updated.model_dump(mode="json")) + "\n")
    return updated


def test_recomputed_checksums_cannot_change_saved_query_vector_membership(source, tmp_path):
    run = source.run(tmp_path / "run")
    path = run.root / "query-vectors.npy"
    path.chmod(0o644)
    with path.open("wb") as stream:
        np.lib.format.write_array(
            stream,
            np.asarray([[0, 0, 1], [0, 1, 0]], dtype="<f4"),
            version=(1, 0),
            allow_pickle=False,
        )
    _reseal_root_artifact(run.root, run.manifest, "query-vectors.npy")
    with pytest.raises(IntegrityError, match="fingerprint"):
        replay_workflow(run.root / "workflow.json")


def test_recomputed_checksums_cannot_change_query_intent(source, tmp_path):
    run = source.run(tmp_path / "run")
    path = run.root / "query.json"
    payload = json.loads(path.read_text())
    payload["phrases"][0]["threshold"] = 0.1
    path.chmod(0o644)
    path.write_text(canonical_json(payload) + "\n")
    _reseal_root_artifact(run.root, run.manifest, "query.json")
    with pytest.raises(IntegrityError, match="metadata differs"):
        replay_workflow(run.root / "workflow.json")


@pytest.mark.fault
def test_final_publication_failure_has_no_complete_workflow(source, tmp_path, monkeypatch):
    import wikivector.workflow as workflow

    save = workflow._save

    def fail_last(store, name, record):
        if name == "workflow.json":
            raise OSError("injected final manifest failure")
        return save(store, name, record)

    monkeypatch.setattr(workflow, "_save", fail_last)
    with pytest.raises(OSError, match="final manifest failure"):
        source.run(tmp_path / "run")
    assert not (tmp_path / "run/workflow.json").exists()
    assert list((tmp_path / "run/selection/manifests").glob("*.json"))
    with pytest.raises(ValueError, match="incomplete"):
        replay_workflow(tmp_path / "run/workflow.json")


@pytest.mark.parametrize("location", ["same", "child", "parent"])
def test_replay_export_cannot_write_within_or_over_workflow(source, tmp_path, location):
    run = source.run(tmp_path / "run")
    output = {"same": run.root, "child": run.root / "extra", "parent": tmp_path}[location]
    with pytest.raises(ValueError, match="separate"):
        replay_workflow(run.root / "workflow.json", output=output)


def test_input_and_output_roots_must_be_separate(source):
    with pytest.raises(ValueError, match="separate"):
        source.run(source.root / "run")


def test_workflow_json_identity_and_artifact_set_are_validated(source, tmp_path):
    run = source.run(tmp_path / "run")
    payload = run.manifest.model_dump(mode="json")
    payload["artifacts"].pop()
    with pytest.raises(ValueError):
        WorkflowManifest.model_validate_json(json.dumps(payload))
    payload = run.manifest.model_dump(mode="json")
    payload["replay"]["selected_passages"] = 3
    with pytest.raises(ValueError):
        WorkflowManifest.model_validate_json(json.dumps(payload))


def test_query_plan_requires_unique_explicit_phrase_thresholds():
    phrase = QueryPhrase(phrase_id="same", text="a query", threshold=0.8)
    with pytest.raises(ValueError, match="unique"):
        WorkflowQueryPlan(phrases=(phrase, phrase))
    with pytest.raises(ValueError, match="explicit"):
        WorkflowQueryPlan.model_validate_json(
            json.dumps(
                {
                    "phrases": [
                        {
                            "phrase_id": "q",
                            "text": "query",
                            "policy": {"policy_id": "unresolved", "version": 1},
                        }
                    ]
                }
            )
        )


@pytest.mark.parametrize(
    "name,value",
    [
        ("minimum_documents", 0),
        ("maximum_passages", 0),
        ("shard_rows", True),
        ("phrase_batch_size", 0),
    ],
)
def test_workflow_options_are_strict(name, value):
    with pytest.raises(ValueError):
        WorkflowOptions.model_validate({name: value})


def test_source_corruption_cannot_be_hidden_by_a_completed_run(source, tmp_path):
    source.run(tmp_path / "run")
    path = source.root / "articles.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="size"):
        source.run(tmp_path / "run")
