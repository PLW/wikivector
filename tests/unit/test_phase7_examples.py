"""Reviewed catalog/job records preserve exact membership and offline contracts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from wikivector.catalog.errors import SchemaMismatch
from wikivector.catalog.records import (
    ActiveRelease,
    CatalogRelease,
    CatalogSchemaStatus,
    RegisteredRelease,
)
from wikivector.config import load_record
from wikivector.jobs.records import (
    CandidateOutput,
    JobClaim,
    JobCompletion,
    JobOptions,
    JobSnapshot,
    PreparedJobQuery,
    ReleaseSelector,
    SelectionJobRequest,
)
from wikivector.jobs.worker import WorkerOptions, WorkerOutcome
from wikivector.selection.export import SelectionExportManifest
from wikivector.selection.records import SelectionResult
from wikivector.storage.manifests import record_bytes

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/phase7"
SCHEMAS = ROOT / "schemas/phase7"


def _script(name: str) -> ModuleType:
    specification = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert specification is not None and specification.loader is not None
    script = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(script)
    return script


def test_reviewed_records_and_strict_frozen_schemas_round_trip() -> None:
    records = (
        ("release", CatalogRelease),
        ("registered-release", RegisteredRelease),
        ("active-release", ActiveRelease),
        ("schema-status", CatalogSchemaStatus),
        ("prepared-query", PreparedJobQuery),
        ("active-selector", ReleaseSelector),
        ("immutable-selector", ReleaseSelector),
        ("job-options", JobOptions),
        ("request", SelectionJobRequest),
        ("queued-job", JobSnapshot),
        ("running-job", JobSnapshot),
        ("claim", JobClaim),
        ("completed-job", JobSnapshot),
        ("completion", JobCompletion),
        ("candidate", CandidateOutput),
        ("worker-options", WorkerOptions),
        ("worker-outcome", WorkerOutcome),
        ("idle-outcome", WorkerOutcome),
        ("reference-selection", SelectionResult),
        ("selection", SelectionResult),
        ("selection-manifest", SelectionExportManifest),
    )
    for name, model in records:
        record = load_record(EXAMPLES / f"{name}.json", model)
        assert model.model_validate_json(record.model_dump_json()) == record
        unexpected = {**record.model_dump(mode="json"), "unsupported_field": "reject"}
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            model.model_validate_json(json.dumps(unexpected))
    gate = _script("phase7_examples")
    assert len(gate.MODELS) == 14
    assert {path.name for path in SCHEMAS.glob("*.json")} == {
        f"{model.__name__}.schema.json" for model in gate.MODELS
    }
    for model in gate.MODELS:
        stored = json.loads((SCHEMAS / f"{model.__name__}.schema.json").read_bytes())
        assert stored == model.model_json_schema()
        assert stored["additionalProperties"] is False


def test_review_catalog_pins_all_records_schemas_and_fixture_inputs() -> None:
    gate = _script("phase7_examples")
    catalog = json.loads((EXAMPLES / "catalog.json").read_bytes())
    assert (catalog["schemas"], catalog["passages"], catalog["phrases"], catalog["selected"]) == (
        14,
        6,
        2,
        2,
    )
    assert catalog["accepted_completions"] == 1
    assert catalog["queue"] == "tests.job_fixtures.FakeQueue"
    for key in (
        "postgresql_execution",
        "postgresql_concurrency_qualified",
        "model_execution",
        "network_downloads",
    ):
        assert catalog[key] is False
    entries = catalog["files"]
    paths = [entry["path"] for entry in entries]
    expected = {
        path.relative_to(ROOT).as_posix()
        for directory in (EXAMPLES, SCHEMAS)
        for path in directory.glob("*")
        if path.is_file() and path.name != "catalog.json"
    } | {path.relative_to(ROOT).as_posix() for path in gate.input_paths()}
    assert len(paths) == len(set(paths))
    assert set(paths) == expected
    for entry in entries:
        path = (ROOT / entry["path"]).resolve()
        assert path.is_relative_to(ROOT)
        raw = path.read_bytes()
        assert len(raw) == entry["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]


def test_catalog_and_job_identities_bind_canonical_artifact_bytes() -> None:
    release = load_record(EXAMPLES / "registered-release.json", RegisteredRelease)
    prepared = load_record(EXAMPLES / "prepared-query.json", PreparedJobQuery)
    request = load_record(EXAMPLES / "request.json", SelectionJobRequest)
    queued = load_record(EXAMPLES / "queued-job.json", JobSnapshot)
    claim = load_record(EXAMPLES / "claim.json", JobClaim)
    completed = load_record(EXAMPLES / "completed-job.json", JobSnapshot)
    candidate = load_record(EXAMPLES / "candidate.json", CandidateOutput)
    selection = load_record(EXAMPLES / "selection.json", SelectionResult)
    assert queued.request == request and queued.request_sha256 == request.request_sha256
    assert queued.job_id == claim.job_id == completed.job_id == request.job_id
    assert queued.fencing_token == 0 and claim.fencing_token == completed.fencing_token == 1
    assert queued.state == "queued" and claim.job.state == "running"
    assert completed.state == "completed" and completed.output == candidate
    assert completed.accepted_fencing_token == claim.fencing_token
    assert completed.worker_id is None and completed.lease_expires_at is None
    assert queued.output is None and queued.accepted_at is None
    assert request.prepared_query == prepared
    assert queued.release == completed.release == release.release
    assert candidate.completion.prepared_query_id == prepared.prepared_query_id
    assert candidate.completion.release_id == release.release.release_id
    for artifact, record in (
        (release.artifact, release.release),
        (queued.release_artifact, queued.release),
        (candidate.artifact, candidate.completion),
        (candidate.completion.export.artifact, candidate.completion.export.manifest),
        (candidate.completion.export.manifest.result, selection),
    ):
        raw = record_bytes(record)
        assert len(raw) == artifact.size_bytes
        assert hashlib.sha256(raw).hexdigest() == artifact.sha256


def test_two_hand_labeled_members_preserve_all_qualifying_evidence_and_source_links() -> None:
    expected = json.loads((EXAMPLES / "expected.json").read_bytes())
    reference = load_record(EXAMPLES / "reference-selection.json", SelectionResult)
    actual = load_record(EXAMPLES / "selection.json", SelectionResult)
    export = load_record(EXAMPLES / "selection-manifest.json", SelectionExportManifest)
    assert actual.members == reference.members and actual.selection_id == reference.selection_id
    assert actual.coverage.total_rows == actual.coverage.eligible_rows == 6
    assert actual.coverage.phrase_count == 2
    assert [
        {
            "passage_id": member.passage_id,
            "best_phrase_id": member.best_phrase_id,
            "best_score": member.best_score,
        }
        for member in actual.members
    ] == expected["selected"]
    assert export.member_count == len(actual.members) == 2
    assert {part.format for part in export.parts} == {"jsonl", "parquet"}
    for member in actual.members:
        assert member.passage.text
        assert len(member.matches) == 1
        assert member.matches[0].phrase_id == member.best_phrase_id
        assert member.matches[0].threshold == member.matches[0].score == member.best_score == 1.0
        assert member.occurrences
        assert all("oldid=" in occurrence.revision.source_url for occurrence in member.occurrences)
    assert load_record(EXAMPLES / "idle-outcome.json", WorkerOutcome).job is None


def test_offline_gate_has_no_database_model_or_network_and_preserves_reviewed_files(
    tmp_path: Path,
) -> None:
    before = {
        path: path.read_bytes()
        for directory in (EXAMPLES, SCHEMAS)
        for path in directory.glob("*")
        if path.is_file()
    }
    program = """
import runpy
import sys
from pytest_socket import disable_socket
disable_socket()
sys.argv = ['scripts/phase7_examples.py']
runpy.run_path(sys.argv[0], run_name='__main__')
forbidden = {'torch', 'transformers', 'tokenizers', 'huggingface_hub', 'psycopg', 'qdrant_client'}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        env={
            **os.environ,
            "HF_HOME": str(tmp_path / "absent-model-cache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "14 schemas; 6 stored vectors; 2 exact selected passages" in completed.stdout
    assert "1 fake-queue acceptance; idle replay verified" in completed.stdout
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert not (tmp_path / "absent-model-cache").exists()


def test_demo_requires_explicit_migration_before_writing_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo = _script("phase7_demo")

    class UnmigratedCatalog:
        def check_schema(self) -> None:
            raise SchemaMismatch("explicit migration is required")

        def migrate(self) -> None:
            pytest.fail("demo must never migrate a database")

    monkeypatch.setattr(demo, "catalog_from_arguments", lambda _: UnmigratedCatalog())
    arguments = argparse.Namespace(
        output=tmp_path / "not-created",
        report=tmp_path / "report.json",
        config=None,
        schema="dedicated_demo",
    )
    with pytest.raises(SchemaMismatch, match="explicit migration"):
        demo.run_demo(arguments)
    assert not arguments.output.exists()
    assert not arguments.report.exists()


@pytest.mark.parametrize("store", ["corpus", "results"])
def test_demo_report_cannot_overwrite_canonical_artifacts(tmp_path: Path, store: str) -> None:
    demo = _script("phase7_demo")
    arguments = argparse.Namespace(
        output=tmp_path / "run",
        report=tmp_path / "run" / store / "record.json",
        config=None,
        schema="dedicated_demo",
    )
    with pytest.raises(ValueError, match="outside the canonical"):
        demo.run_demo(arguments)
    assert not arguments.output.exists()


def test_demo_cannot_enter_the_canonical_worker_schema(tmp_path: Path) -> None:
    demo = _script("phase7_demo")
    arguments = argparse.Namespace(output=tmp_path / "unused", schema="wikivector")
    with pytest.raises(ValueError, match="dedicated schema"):
        demo.run_demo(arguments)
    assert not arguments.output.exists()
