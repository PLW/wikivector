"""Independent six-row storage oracle, importer preflight, and retry checks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wikivector.config import ConfigError, load_record
from wikivector.contracts import ArtifactRef, EmbeddingSpec, StageReceipt
from wikivector.pipeline import PassageBuildReceipt
from wikivector.source.chunk import TraceablePassage
from wikivector.source.records import ParsedDocument
from wikivector.storage import importer, limits
from wikivector.storage.demo import StorageOracle, prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import PublicationResult, load_passage_run, publish_passage_run
from wikivector.storage.manifests import (
    ReleaseReader,
    StorageRelease,
    reconcile_inventory,
    record_bytes,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@dataclass(frozen=True)
class Inputs:
    run: Path
    vectors: Path
    ids: Path
    embedding: EmbeddingSpec


@pytest.fixture
def inputs(tmp_path: Path) -> Inputs:
    return Inputs(*prepare_oracle_inputs(EXAMPLES, tmp_path / "oracle"))


@pytest.fixture
def store(tmp_path: Path) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(tmp_path / "durable")


def _publish(store: FilesystemArtifactStore, inputs: Inputs, **overrides: Any) -> PublicationResult:
    kwargs = {
        "run_root": inputs.run,
        "vectors_path": inputs.vectors,
        "vector_ids_path": inputs.ids,
        "embedding": inputs.embedding,
        "partition_rows": 2,
        **overrides,
    }
    return publish_passage_run(store, **kwargs)


def _replace_artifact_checksum(run: Path, name: str) -> None:
    receipt_path = run / "run.json"
    payload = json.loads(receipt_path.read_text())
    raw = (run / name).read_bytes()
    for artifact in payload["artifacts"]:
        if artifact["path"] == name:
            artifact["sha256"] = hashlib.sha256(raw).hexdigest()
            artifact["size_bytes"] = len(raw)
            break
    else:
        raise AssertionError(name)
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")


def _resource_policy(root: Path, monkeypatch, **values: int) -> Path:
    path = root / "resource-limits.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(path))
    monkeypatch.delenv(limits.CANONICAL_JSONL_LIMIT_ENV, raising=False)
    return path


def test_six_row_oracle_resolves_all_vectors_to_passages_and_exact_revisions(
    store: FilesystemArtifactStore, inputs: Inputs
) -> None:
    oracle = load_record(EXAMPLES / "phase3/storage_oracle.json", StorageOracle)
    declared = tuple(
        TraceablePassage.model_validate_json(line)
        for line in (inputs.run / "passages.jsonl").read_text().splitlines()
    )
    result = _publish(store, inputs)
    assert result.verification.passages == result.verification.vector_rows == 6
    assert result.verification.source_revisions == 2
    assert result.verification.documents == 2
    assert result.verification.document_shards == 1
    assert result.verification.passage_shards == result.verification.embedding_shards == 3
    rows = tuple(ReleaseReader(store).iter_rows(result.release))
    assert [row.global_row_index for row in rows] == list(range(6))
    assert [row.passage.passage_id for row in rows] == [row.passage_id for row in oracle.rows]
    assert len({row.passage.passage_id for row in rows}) == 6
    for index, row in enumerate(rows):
        assert row.passage == declared[index].passage
        assert row.source_revision.revision_id == row.passage.revision_id
        assert row.source_revision.document_id == row.passage.document_id
        assert row.source_revision.source_url == declared[index].source_url
        np.testing.assert_array_equal(row.vector, oracle.rows[index].vector)
        assert not row.vector.flags.writeable
    assert {row.passage.title for row in rows} == {"Attention fixture", "Harbor fixture"}
    inventory = reconcile_inventory(store)
    assert inventory.ok
    assert inventory.accepted_stages == inventory.releases == 1
    assert not inventory.missing and not inventory.corrupt
    assert not inventory.unreferenced and not inventory.temporary
    assert set(inventory.reachable) == set(store.list_keys())


def test_repeat_import_has_one_accepted_stage_and_no_duplicate_files(
    store: FilesystemArtifactStore, inputs: Inputs
) -> None:
    first = _publish(store, inputs)
    before = store.list_keys()
    second = _publish(store, inputs)
    assert second == first
    assert store.list_keys() == before
    inventory = reconcile_inventory(store)
    assert inventory.ok
    assert inventory.releases == inventory.accepted_stages == 1


@pytest.mark.parametrize("count", [28_679, 400_000])
def test_pilot_and_scale_row_mappings_use_configured_artifact_budget(
    tmp_path: Path, monkeypatch, count: int
) -> None:
    # Exercise the observed pilot and intended scale without creating passages or a model.
    # These are explicitly synthetic IDs testing the mapping envelope, not source identity.
    identifiers = importer.VectorRowIds(
        passage_ids=tuple(f"passage:v1:{index:064x}" for index in range(count))
    )
    raw = record_bytes(identifiers)
    assert len(raw) == 78 * count + 68
    assert 2 * 1024**2 < len(raw) < 64 * 1024**2
    _resource_policy(tmp_path, monkeypatch, artifact_json_bytes=64 * 1024**2)
    path = tmp_path / "passage-vector-ids.json"
    path.write_bytes(raw)
    with pytest.raises(ConfigError, match="limit"):
        load_record(path, importer.VectorRowIds)
    assert importer.load_vector_row_ids(path) == identifiers


def test_vector_mapping_budget_is_inclusive_and_separate_from_jsonl(
    inputs: Inputs, monkeypatch
) -> None:
    size = inputs.ids.stat().st_size
    policy = _resource_policy(
        inputs.run.parent, monkeypatch, canonical_jsonl_bytes=1, artifact_json_bytes=size
    )
    accepted = importer.load_vector_row_ids(inputs.ids)
    assert len(accepted.passage_ids) == 6
    policy.write_text(json.dumps({"canonical_jsonl_bytes": 1, "artifact_json_bytes": size - 1}))
    with pytest.raises(ConfigError, match="exceed|limit"):
        importer.load_vector_row_ids(inputs.ids)


def test_original_and_restored_mapping_reads_use_artifact_budget(
    store: FilesystemArtifactStore, inputs: Inputs, monkeypatch
) -> None:
    budget = 64 * 1024**2
    _resource_policy(inputs.run.parent, monkeypatch, artifact_json_bytes=budget)
    original = importer.load_record
    observed: list[tuple[Path, int]] = []

    def tracked(path, schema, **kwargs):
        if schema is importer.VectorRowIds:
            observed.append((Path(path), kwargs.get("max_bytes")))
        return original(path, schema, **kwargs)

    monkeypatch.setattr(importer, "load_record", tracked)
    publication = _publish(store, inputs)
    assert publication.verification.vector_rows == 6
    assert len(observed) == 2
    assert observed[0][0] == inputs.ids
    assert observed[1][0].name == "input-vector-ids.json"
    assert {value for _, value in observed} == {budget}


def test_namespaces_have_separate_acceptance_but_share_immutable_payloads(
    store: FilesystemArtifactStore, inputs: Inputs
) -> None:
    dev = _publish(store, inputs, namespace="dev")
    original_objects = set(store.list_keys("objects"))
    prod = _publish(store, inputs, namespace="prod")
    assert dev.stage_receipt.path.startswith("namespaces/dev/stages/")
    assert prod.stage_receipt.path.startswith("namespaces/prod/stages/")
    assert dev.stage_receipt.sha256 == prod.stage_receipt.sha256
    assert dev.release.path != prod.release.path
    assert set(store.list_keys("objects")) == original_objects
    dev_release = StorageRelease.model_validate_json(store.read_bytes(dev.release))
    prod_release = StorageRelease.model_validate_json(store.read_bytes(prod.release))
    assert dev_release.shards == prod_release.shards
    assert dev_release.documents == prod_release.documents
    assert dev_release.traceable_passages == prod_release.traceable_passages
    assert dev_release.sources == prod_release.sources
    inventory = reconcile_inventory(store)
    assert inventory.ok
    assert inventory.accepted_stages == inventory.releases == 2
    assert not inventory.unreferenced


@pytest.mark.parametrize("case", ["order", "unknown", "duplicate", "count", "empty"])
def test_invalid_vector_row_ids_are_rejected_before_publication(
    store: FilesystemArtifactStore, inputs: Inputs, case: str
) -> None:
    payload = json.loads(inputs.ids.read_text())
    ids = payload["passage_ids"]
    if case == "order":
        ids.reverse()
    elif case == "unknown":
        ids[0] = "passage:v1:" + "0" * 64
    elif case == "duplicate":
        ids[1] = ids[0]
    elif case == "count":
        ids.pop()
    else:
        ids.clear()
    inputs.ids.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        _publish(store, inputs)
    assert not store.list_keys()


@pytest.mark.parametrize("case", ["input", "tokenizer", "dimension", "storage-dtype"])
def test_incompatible_encoder_specification_is_rejected_before_publication(
    store: FilesystemArtifactStore, inputs: Inputs, case: str
) -> None:
    value = inputs.embedding.model_dump()
    if case == "input":
        value["input"]["include_title"] = False
    elif case == "tokenizer":
        value["tokenizer_revision"] = "0" * 40
    elif case == "dimension":
        value["dimension"] = 4
    else:
        value["vector_dtype"] = "float16"
    embedding = EmbeddingSpec.model_validate(value)
    with pytest.raises(ValueError):
        _publish(store, inputs, embedding=embedding)
    assert not store.list_keys()


@pytest.mark.parametrize(
    "name", ["documents.jsonl", "passages.jsonl", "source/source.jsonl", "source-snapshot.json"]
)
def test_tampered_phase2_artifacts_are_rejected_before_publication(
    store: FilesystemArtifactStore, inputs: Inputs, name: str
) -> None:
    with (inputs.run / name).open("ab") as output:
        output.write(b" ")
    with pytest.raises(ValueError):
        _publish(store, inputs)
    assert not store.list_keys()


def test_duplicate_passages_fail_even_with_recomputed_artifact_checksum(
    store: FilesystemArtifactStore, inputs: Inputs
) -> None:
    path = inputs.run / "passages.jsonl"
    lines = path.read_text().splitlines()
    lines[1] = lines[0]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _replace_artifact_checksum(inputs.run, "passages.jsonl")
    with pytest.raises(ValueError, match="duplicate passage"):
        _publish(store, inputs)
    assert not store.list_keys()


@pytest.mark.parametrize("case", ["zero", "nan", "rows", "dimension", "truncated"])
def test_invalid_vector_data_is_rejected_before_publication(
    store: FilesystemArtifactStore, inputs: Inputs, case: str
) -> None:
    values = np.load(inputs.vectors, allow_pickle=False)
    if case == "truncated":
        inputs.vectors.write_bytes(inputs.vectors.read_bytes()[:-1])
    else:
        if case == "zero":
            values[0] = 0
        elif case == "nan":
            values[0] = np.nan
        elif case == "rows":
            values = values[:-1]
        else:
            values = values[:, :2]
        with inputs.vectors.open("wb") as output:
            np.lib.format.write_array(output, values, version=(1, 0), allow_pickle=False)
    with pytest.raises(ValueError):
        _publish(store, inputs)
    assert not store.list_keys()


@pytest.mark.parametrize("field", ["excluded_blocks", "raw_exclusions", "quality_flags"])
def test_invalid_phase2_audit_counts_are_rejected_before_stage_acceptance(
    store: FilesystemArtifactStore, inputs: Inputs, field: str
) -> None:
    path = inputs.run / "run.json"
    receipt = json.loads(path.read_text())
    if field == "quality_flags":
        receipt[field][0]["count"] += 1
    else:
        receipt[field] += 1
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError):
        _publish(store, inputs)
    assert not store.list_keys(), "invalid audit metadata must fail before any accepted output"


@pytest.mark.fault
def test_interrupted_stage_has_no_receipt_then_retry_reconciles_all_objects(
    tmp_path: Path, inputs: Inputs
) -> None:
    def interrupt(event: str, destination: Path) -> None:
        if event == "after_verify" and "namespaces" in destination.parts:
            raise OSError("simulated receipt interruption")

    interrupted = FilesystemArtifactStore(tmp_path / "durable", fault_hook=interrupt)
    with pytest.raises(OSError, match="simulated"):
        _publish(interrupted, inputs)
    report = reconcile_inventory(interrupted)
    assert report.ok and report.accepted_stages == report.releases == 0
    assert report.unreferenced
    assert not any(key.startswith(("namespaces/", "releases/")) for key in interrupted.list_keys())
    repaired = FilesystemArtifactStore(tmp_path / "durable")
    result = _publish(repaired, inputs)
    assert result.verification.vector_rows == 6
    report = reconcile_inventory(repaired)
    assert report.ok and report.accepted_stages == report.releases == 1
    assert not report.unreferenced and not report.temporary


@pytest.mark.fault
def test_vector_shards_derive_from_committed_input_not_mutable_caller_mmap(
    tmp_path: Path, inputs: Inputs
) -> None:
    original = np.load(inputs.vectors, allow_pickle=False).copy()

    class MutatingInputStore(FilesystemArtifactStore):
        changed = False

        def publish(self, source: Path, artifact: ArtifactRef) -> None:
            super().publish(source, artifact)
            if source == inputs.vectors and not self.changed:
                self.changed = True
                with inputs.vectors.open("wb") as output:
                    np.lib.format.write_array(output, -original, version=(1, 0), allow_pickle=False)

    store = MutatingInputStore(tmp_path / "durable")
    result = _publish(store, inputs)
    rows = tuple(ReleaseReader(store).iter_rows(result.release))
    stage = StageReceipt.model_validate_json(store.read_bytes(result.stage_receipt))
    committed_vector_input = next(
        ref for ref in stage.inputs if ref.media_type == "application/x-npy"
    )
    restored = tmp_path / "committed-input.npy"
    store.restore(committed_vector_input, restored)
    committed = np.load(restored, allow_pickle=False)
    np.testing.assert_array_equal([row.vector for row in rows], committed)
    np.testing.assert_array_equal(committed, original)


@pytest.mark.fault
def test_changed_row_id_input_cannot_be_accepted_with_old_validation(
    tmp_path: Path, inputs: Inputs
) -> None:
    class MutatingIdStore(FilesystemArtifactStore):
        changed = False

        def publish(self, source: Path, artifact: ArtifactRef) -> None:
            super().publish(source, artifact)
            if source == inputs.vectors and not self.changed:
                self.changed = True
                value = json.loads(inputs.ids.read_text())
                value["passage_ids"].reverse()
                inputs.ids.write_text(json.dumps(value), encoding="utf-8")

    store = MutatingIdStore(tmp_path / "durable")
    with pytest.raises(ValueError):
        _publish(store, inputs)
    report = reconcile_inventory(store)
    assert report.accepted_stages == report.releases == 0


def test_invalid_partition_count_is_rejected_before_writes(
    store: FilesystemArtifactStore, inputs: Inputs
) -> None:
    for partition_rows in (0, -1, True, 1_000_001):
        with pytest.raises(ValueError):
            _publish(store, inputs, partition_rows=partition_rows)
    assert not store.list_keys()


def test_oracle_preparation_does_not_overwrite_existing_directory(inputs: Inputs) -> None:
    before = (inputs.run / "run.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare_oracle_inputs(EXAMPLES, inputs.run.parent)
    assert (inputs.run / "run.json").read_bytes() == before
    assert isinstance(load_passage_run(inputs.run).receipt, PassageBuildReceipt)


def _canonical_bytes(inputs: Inputs) -> int:
    return max((inputs.run / name).stat().st_size for name in ("documents.jsonl", "passages.jsonl"))


def test_passage_import_byte_limit_is_inclusive(inputs: Inputs) -> None:
    size = _canonical_bytes(inputs)
    assert load_passage_run(inputs.run, max_jsonl_bytes=size).receipt.passages == 6
    with pytest.raises(ValueError, match="JSONL"):
        load_passage_run(inputs.run, max_jsonl_bytes=size - 1)


def test_oversize_document_is_rejected_before_materializing_models(
    inputs: Inputs, monkeypatch
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("oversize canonical data must not be materialized")

    monkeypatch.setattr(ParsedDocument, "model_validate_json", forbidden)
    with pytest.raises(ValueError, match="JSONL"):
        load_passage_run(inputs.run, max_jsonl_bytes=1)


def test_runtime_budget_reaches_import_and_all_publication_readers(
    store: FilesystemArtifactStore, inputs: Inputs, monkeypatch
) -> None:
    size = _canonical_bytes(inputs)
    policy = _resource_policy(inputs.run.parent, monkeypatch, canonical_jsonl_bytes=1)
    with pytest.raises(ValueError, match="JSONL"):
        _publish(store, inputs)
    assert not store.list_keys()

    policy.write_text(json.dumps({"canonical_jsonl_bytes": size}))
    loaded = load_passage_run(inputs.run)
    first = _publish(store, inputs)
    assert loaded.receipt.passages == first.verification.vector_rows == 6
    assert ReleaseReader(store).verify(first.release) == first.verification
    assert len(tuple(ReleaseReader(store).iter_rows(first.release))) == 6

    policy.write_text(json.dumps({"canonical_jsonl_bytes": size * 2}))
    second = _publish(store, inputs)
    assert second == first, "a sufficient runtime budget must not change accepted identities"
    inventory = reconcile_inventory(store)
    assert inventory.ok and inventory.accepted_stages == inventory.releases == 1


def test_explicit_import_budget_reaches_publication_despite_smaller_environment(
    store: FilesystemArtifactStore, inputs: Inputs, monkeypatch
) -> None:
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, "1")
    size = _canonical_bytes(inputs)
    result = _publish(store, inputs, max_jsonl_bytes=size)
    assert result.verification.vector_rows == 6
    assert ReleaseReader(store, max_jsonl_bytes=size).verify(result.release) == result.verification


def test_larger_artifact_budget_does_not_relax_canonical_line_limit(
    inputs: Inputs, monkeypatch
) -> None:
    _resource_policy(
        inputs.run.parent,
        monkeypatch,
        canonical_line_bytes=1,
        canonical_jsonl_bytes=_canonical_bytes(inputs) * 2,
    )
    with pytest.raises(ValueError, match="line"):
        load_passage_run(inputs.run)


def test_higher_runtime_budget_preserves_checksum_and_duplicate_checks(
    inputs: Inputs, monkeypatch
) -> None:
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, str(_canonical_bytes(inputs) * 2))
    path = inputs.run / "passages.jsonl"
    lines = path.read_text().splitlines()
    lines[1] = lines[0]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        load_passage_run(inputs.run)
    _replace_artifact_checksum(inputs.run, "passages.jsonl")
    with pytest.raises(ValueError, match="duplicate passage"):
        load_passage_run(inputs.run)
