"""Experimental validation choices preserve exhaustive experimental results."""

from __future__ import annotations

import io
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.fakes import PreparedFakeEncoder
from tests.unit.test_workflow import TEXTS
from tests.unit.test_workflow import source as source
from wikivector import workflow
from wikivector.cli import main
from wikivector.config import load_config
from wikivector.embedding.e5 import E5Encoder
from wikivector.progress import ProgressReporter
from wikivector.selection.export import SelectionExportReader
from wikivector.source.fixtures import snapshot_for_jsonl
from wikivector.storage.base import IntegrityError
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import ReleaseReader, StorageRelease
from wikivector.storage.shards import ShardDescriptor
from wikivector.validation import VALIDATION_CHECKS, WorkflowValidationPolicy
from wikivector.workflow_records import WorkflowManifest, WorkflowOptions


@pytest.mark.parametrize(
    "flags", tuple(itertools.product((False, True), repeat=len(VALIDATION_CHECKS)))
)
def test_every_validation_combination_has_honest_evidence_and_identical_members(
    source, tmp_path, flags
):
    policy = WorkflowValidationPolicy.model_validate(
        dict(zip(VALIDATION_CHECKS, flags, strict=True))
    )
    run = source.run(tmp_path / "run", validation=policy)
    manifest = run.manifest
    assert manifest.schema_version == 2
    assert manifest.completion == "complete"
    assert manifest.validation is not None
    assert manifest.validation.policy == policy
    assert manifest.validation.policy_sha256 == policy.policy_sha256
    for name, enabled in zip(VALIDATION_CHECKS, flags, strict=True):
        assert getattr(manifest.validation, name) == ("passed" if enabled else "skipped")
    assert (manifest.replay is not None) == policy.replay_selection
    assert (manifest.export_verification is not None) == policy.verify_export
    assert manifest.publication.verification.vector_rows == 3
    assert manifest.publication.verification.source_revisions == 3
    assert manifest.selection.manifest.member_count == 2
    assert manifest.selection.manifest.occurrence_count == 2
    assert workflow.load_workflow_manifest(run.root / "workflow.json") == manifest
    store = FilesystemArtifactStore(run.root / "selection")
    rows = tuple(SelectionExportReader(store).iter_rows(manifest.selection.artifact))
    assert {row.passage.text for row in rows} == set(TEXTS[:2])
    for row in rows:
        assert row.best_score == 1.0
        assert row.best_phrase_id == ("vector" if row.passage.text == TEXTS[0] else "boat")
        assert len(row.occurrences) == 1
        assert row.occurrences[0].revision.revision_id == row.passage.revision_id
        assert "oldid=" in row.occurrences[0].revision.source_url


@pytest.mark.parametrize("enabled_check", [None, *VALIDATION_CHECKS])
def test_switches_control_actual_work_instead_of_only_reporting_a_status(
    source, tmp_path, monkeypatch, enabled_check
):
    values = {name: name == enabled_check for name in VALIDATION_CHECKS}
    policy = WorkflowValidationPolicy.model_validate(values)
    calls = {"publication": [], "inputs": [], "export": 0, "score": 0, "audit": 0, "load": 0}
    publish = workflow.publish_passage_run
    inputs = workflow.from_storage_releases
    verify_export = SelectionExportReader.verify
    score = workflow.blocked_select
    audit = workflow._verified_inputs
    load = ReleaseReader._load

    def counted_publication(*args, **kwargs):
        calls["publication"].append(kwargs.get("repeat_verification", True))
        return publish(*args, **kwargs)

    def counted_inputs(*args, **kwargs):
        calls["inputs"].append(kwargs.get("repeat_verification", True))
        return inputs(*args, **kwargs)

    def counted_export(*args, **kwargs):
        calls["export"] += 1
        return verify_export(*args, **kwargs)

    def counted_score(*args, **kwargs):
        calls["score"] += 1
        return score(*args, **kwargs)

    def counted_audit(*args, **kwargs):
        calls["audit"] += 1
        return audit(*args, **kwargs)

    def counted_load(*args, **kwargs):
        calls["load"] += 1
        return load(*args, **kwargs)

    monkeypatch.setattr(workflow, "publish_passage_run", counted_publication)
    monkeypatch.setattr(workflow, "from_storage_releases", counted_inputs)
    monkeypatch.setattr(SelectionExportReader, "verify", counted_export)
    monkeypatch.setattr(workflow, "blocked_select", counted_score)
    monkeypatch.setattr(workflow, "_verified_inputs", counted_audit)
    monkeypatch.setattr(ReleaseReader, "_load", counted_load)
    source.run(tmp_path / "run", validation=policy)
    assert calls["publication"] == [policy.repeat_release_verification]
    assert calls["inputs"][0] == policy.repeat_selection_input_verification
    assert calls["score"] == 1 + int(policy.replay_selection)
    assert calls["export"] == int(policy.verify_export) + int(policy.final_workflow_audit)
    assert calls["audit"] == int(policy.final_workflow_audit)
    assert calls["load"] == (
        2
        + int(policy.repeat_release_verification)
        + int(policy.repeat_selection_input_verification)
        + 3 * int(policy.final_workflow_audit)
    )


def test_profile_does_not_change_corpus_queries_or_selection_and_strict_replay_still_works(
    source, tmp_path, monkeypatch
):
    strict = source.run(tmp_path / "strict")
    experiment = source.run(
        tmp_path / "experiment", validation=WorkflowValidationPolicy.experiment()
    )
    assert strict.manifest.publication == experiment.manifest.publication
    assert strict.manifest.validation.policy == WorkflowValidationPolicy()
    assert strict.manifest.configuration_sha256 == experiment.manifest.configuration_sha256
    assert strict.manifest.selection == experiment.manifest.selection
    assert strict.manifest.workflow_id != experiment.manifest.workflow_id
    assert (strict.root / "query-vectors.npy").read_bytes() == (
        experiment.root / "query-vectors.npy"
    ).read_bytes()
    assert (strict.root / "query-vector-ids.json").read_bytes() == (
        experiment.root / "query-vector-ids.json"
    ).read_bytes()
    original_manifest = (experiment.root / "workflow.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("strict replay must use saved vectors without an encoder")

    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", forbidden)
    replay = workflow.replay_workflow(experiment.root / "workflow.json")
    assert replay.replay.members_sha256 == strict.manifest.selection.manifest.members_sha256
    assert replay.replay.selected_passages == 2
    assert (experiment.root / "workflow.json").read_bytes() == original_manifest
    assert experiment.manifest.replay is None


@pytest.mark.parametrize("mutation", ["nan", "infinity", "zero", "wrong_rows", "wrong_dimension"])
def test_experiment_profile_rejects_invalid_encoder_outputs(
    source, tmp_path, monkeypatch, mutation
):
    encode = source.passage_encoder.encode_prepared

    def broken(inputs):
        values = encode(inputs)
        if mutation == "nan":
            values[0, 0] = np.nan
        elif mutation == "infinity":
            values[0, 0] = np.inf
        elif mutation == "zero":
            values[0] = 0.0
        elif mutation == "wrong_rows":
            values = values[:-1]
        else:
            values = values[:, :-1]
        return values

    monkeypatch.setattr(source.passage_encoder, "encode_prepared", broken)
    with pytest.raises(ValueError, match="encoder output"):
        source.run(tmp_path / "run", validation=WorkflowValidationPolicy.experiment())
    assert not (tmp_path / "run/workflow.json").exists()


def test_experiment_profile_keeps_source_count_and_passage_admission_checks(source, tmp_path):
    for label, bound in (
        ("documents", {"maximum_documents": 2}),
        ("passages", {"maximum_passages": 2}),
    ):
        with pytest.raises(ValueError, match="article count|row limit"):
            source.run(
                tmp_path / label,
                validation=WorkflowValidationPolicy.experiment(),
                options=WorkflowOptions(passage_device="test", query_device="test", **bound),
            )
        assert not (tmp_path / label / "workflow.json").exists()
    assert source.query_encoder.calls == source.passage_encoder.calls == 0


def test_experiment_profile_keeps_encoder_compatibility_checks(source, tmp_path):
    source.query_encoder.dimension = 4
    with pytest.raises(ValueError, match="Incompatible"):
        source.run(tmp_path / "run", validation=WorkflowValidationPolicy.experiment())
    assert not (tmp_path / "run").exists()


def test_experiment_profile_rejects_duplicate_sources_with_valid_file_checksum(source, tmp_path):
    path = source.root / source.snapshot.dump.path
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join([*lines, lines[0]]))
    source.snapshot = snapshot_for_jsonl(path, wiki="fixturewiki", name="duplicate source")
    with pytest.raises(ValueError, match="duplicate document"):
        source.run(tmp_path / "run", validation=WorkflowValidationPolicy.experiment())
    assert not (tmp_path / "run").exists()
    assert source.query_encoder.calls == source.passage_encoder.calls == 0


def test_existing_version_one_receipt_keeps_its_identity_and_complete_evidence():
    path = Path(__file__).resolve().parents[2] / "docs/phase5_cpu_workflow_manifest.json"
    raw = json.loads(path.read_text())
    manifest = WorkflowManifest.model_validate_json(path.read_bytes())
    assert manifest.schema_version == 1
    assert manifest.validation is None
    assert manifest.replay is not None
    assert manifest.export_verification is not None
    assert manifest.model_dump(mode="json") == raw
    assert manifest.workflow_id == raw["workflow_id"]


@pytest.mark.fault
@pytest.mark.parametrize("artifact", ["query-vectors.npy", "source/articles.jsonl", "vector-shard"])
def test_strict_replay_detects_corruption_after_experimental_completion(source, tmp_path, artifact):
    run = source.run(tmp_path / "run", validation=WorkflowValidationPolicy.experiment())
    completion = run.root / "workflow.json"
    original_manifest = completion.read_bytes()
    if artifact == "vector-shard":
        store = FilesystemArtifactStore(run.root / "store")
        release = StorageRelease.model_validate_json(
            store.read_bytes(run.manifest.publication.release)
        )
        descriptors = (
            ShardDescriptor.model_validate_json(store.read_bytes(reference))
            for reference in release.shards
        )
        vectors = next(item for item in descriptors if item.manifest.kind == "embeddings")
        path = store.root / vectors.manifest.artifact.path
    else:
        path = run.root / artifact
    raw = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(raw[:-1] + bytes((raw[-1] ^ 1,)))
    with pytest.raises(IntegrityError, match="mismatch|SHA-256"):
        workflow.replay_workflow(completion)
    assert completion.read_bytes() == original_manifest


def test_stage_progress_uses_stderr_and_replay_json_remains_parseable(source, tmp_path, capsys):
    reporter = ProgressReporter()
    run = source.run(
        tmp_path / "run", validation=WorkflowValidationPolicy.experiment(), progress=reporter
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[wikivector +" in captured.err
    assert "completed" in captured.err
    assert "skipped" in captured.err
    assert reporter.as_dict()["events"]
    assert (
        main(["workflow", "replay", "--manifest", str(run.root / "workflow.json"), "--json"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["replay"]["completion"] == "verified"
    assert payload["selected_passages"] == 2


def test_disabled_progress_keeps_timings_without_text(source, tmp_path):
    stream = io.StringIO()
    reporter = ProgressReporter(enabled=False, stream=stream)
    source.run(
        tmp_path / "run", validation=WorkflowValidationPolicy.experiment(), progress=reporter
    )
    assert stream.getvalue() == ""
    events = reporter.as_dict()["events"]
    assert events
    assert any(event["status"] == "completed" for event in events)


def _run_cli_arguments(source, tmp_path, output, *extra):
    snapshot = tmp_path / "cli-source-snapshot.json"
    query = tmp_path / "cli-query.json"
    snapshot.write_text(source.snapshot.model_dump_json())
    query.write_text(source.query.model_dump_json())
    return [
        "workflow",
        "run",
        "--source-root",
        str(source.root),
        "--snapshot",
        str(snapshot),
        "--query",
        str(query),
        "--output",
        str(output),
        "--cache-dir",
        str(tmp_path / "model-cache"),
        *extra,
    ]


@pytest.mark.parametrize("override", [False, True])
def test_run_cli_forwards_yaml_policy_and_explicit_json_override(
    source, tmp_path, monkeypatch, capsys, override
):
    config_path = Path(__file__).resolve().parents[2] / "configs/a10-experiment.yaml"
    expected = load_config(config_path, environ={}).validation
    extra = ["--config", str(config_path), "--json"]
    if override:
        expected = WorkflowValidationPolicy(
            **{
                **expected.model_dump(),
                "verify_export": True,
                "progress": False,
            }
        )
        override_path = tmp_path / "validation-policy.json"
        override_path.write_text(expected.model_dump_json())
        extra.extend(("--validation-policy", str(override_path)))
    outcome = source.run(tmp_path / "controlled-outcome", validation=expected)
    capsys.readouterr()
    encoder_calls = []
    workflow_calls = []

    def cache_adapter(cache, **kwargs):
        encoder_calls.append((cache, kwargs))
        return SimpleNamespace(builder=source.builder, model_manifest=None)

    def captured_workflow(**kwargs):
        workflow_calls.append(kwargs)
        return outcome

    monkeypatch.setattr(E5Encoder, "from_cache", cache_adapter)
    monkeypatch.setattr(workflow, "run_workflow", captured_workflow)
    assert main(_run_cli_arguments(source, tmp_path, outcome.root, *extra)) == 0
    assert len(workflow_calls) == 1
    assert workflow_calls[0]["validation"] == expected
    assert workflow_calls[0]["progress"].enabled == expected.progress
    assert [arguments["device"] for _, arguments in encoder_calls] == ["cpu", "cuda"]
    assert all(cache == tmp_path / "model-cache" for cache, _ in encoder_calls)
    assert source.query_encoder.calls == source.passage_encoder.calls == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["creation_validation"]["policy"] == expected.model_dump(mode="json")
    assert payload["saved_vector_replay"] == "skipped"
    assert ("load_query_encoder" in captured.err) == expected.progress


@pytest.mark.parametrize(
    "validation_yaml",
    [
        "validation: [\n",
        "validation:\n  unsupported_check: false\n",
        'validation:\n  verify_export: "false"\n',
        "validation:\n  replay_selection: 0\n",
    ],
)
def test_invalid_validation_yaml_fails_before_model_cache_access(
    source, tmp_path, monkeypatch, capsys, validation_yaml
):
    configs = Path(__file__).resolve().parents[2] / "configs"
    (tmp_path / "base.yaml").write_text((configs / "base.yaml").read_text())
    (tmp_path / "a10.yaml").write_text((configs / "a10.yaml").read_text())
    config = tmp_path / "bad-validation.yaml"
    config.write_text("extends: a10.yaml\n" + validation_yaml)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid policy must fail before accessing models or starting the workflow")

    monkeypatch.setattr(E5Encoder, "from_cache", forbidden)
    monkeypatch.setattr(workflow, "run_workflow", forbidden)
    assert (
        main(
            _run_cli_arguments(
                source, tmp_path, tmp_path / "never-created", "--config", str(config)
            )
        )
        == 2
    )
    assert "Workflow operation failed:" in capsys.readouterr().err
    assert not (tmp_path / "model-cache").exists()
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("symlink", [False, True])
def test_cli_report_cannot_replace_validation_policy(
    source, tmp_path, monkeypatch, capsys, symlink
):
    path = tmp_path / "validation-policy.json"
    raw = WorkflowValidationPolicy.experiment().model_dump_json()
    path.write_text(raw)
    report = path
    if symlink:
        report = tmp_path / "policy-alias.json"
        report.symlink_to(path)

    def forbidden(*args, **kwargs):
        pytest.fail("report conflicts must fail before model access")

    monkeypatch.setattr(E5Encoder, "from_cache", forbidden)
    assert (
        main(
            _run_cli_arguments(
                source,
                tmp_path,
                tmp_path / "never-created",
                "--validation-policy",
                str(path),
                "--report",
                str(report),
            )
        )
        == 2
    )
    assert "must not replace an input/configuration file" in capsys.readouterr().err
    assert path.read_text() == raw
    assert not (tmp_path / "never-created").exists()


def test_human_cli_distinguishes_skipped_creation_replay_from_verified_later_replay(
    source, tmp_path, monkeypatch, capsys
):
    run = source.run(tmp_path / "run", validation=WorkflowValidationPolicy.experiment())
    capsys.readouterr()
    config = Path(__file__).resolve().parents[2] / "configs/a10-experiment.yaml"
    monkeypatch.setattr(
        E5Encoder,
        "from_cache",
        lambda *args, **kwargs: SimpleNamespace(builder=source.builder, model_manifest=None),
    )
    monkeypatch.setattr(workflow, "run_workflow", lambda **kwargs: run)
    assert main(_run_cli_arguments(source, tmp_path, run.root, "--config", str(config))) == 0
    created = capsys.readouterr().out
    assert "Workflow run: PASS" in created
    assert "Saved-vector replay: skipped;" in created
    assert "Saved-vector replay: verified;" not in created
    assert main(["workflow", "replay", "--manifest", str(run.root / "workflow.json")]) == 0
    replayed = capsys.readouterr().out
    assert "Workflow replay: PASS" in replayed
    assert "Saved-vector replay: verified;" in replayed
