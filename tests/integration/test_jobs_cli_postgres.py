"""Actual CLI-to-PostgreSQL wiring over saved source/query artifacts."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from psycopg import sql

from tests.fakes import PreparedFakeEncoder
from tests.unit.test_workflow import TEXTS
from tests.unit.test_workflow import source as workflow_fixture
from wikivector.catalog.repository import Catalog
from wikivector.cli import main
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobSnapshot
from wikivector.selection.export import SelectionExportReader
from wikivector.storage.fs import FilesystemArtifactStore

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def empty_catalog(monkeypatch) -> Iterator[Catalog]:
    dsn = os.environ.get("WV_CATALOG_TEST_DSN") or os.environ.get("WV_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("explicit PostgreSQL catalog test DSN is required")
    catalog = Catalog(dsn, schema="wv_cli_" + uuid.uuid4().hex)
    monkeypatch.setenv("WV_POSTGRES_DSN", dsn)
    try:
        yield catalog
    finally:
        with catalog.connection(check=False) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(catalog.schema))
            )


def _arguments(catalog: Catalog, *command: str) -> list[str]:
    return [
        *command,
        "--config",
        str(ROOT / "configs/a10.yaml"),
        "--schema",
        catalog.schema,
        "--json",
    ]


def _schema_exists(catalog: Catalog) -> bool:
    with catalog.connection(check=False) as connection:
        row = connection.execute(
            "SELECT EXISTS(SELECT 1 FROM pg_namespace WHERE nspname = %s) AS present",
            (catalog.schema,),
        ).fetchone()
    assert row is not None
    return bool(row["present"])


def _assert_workflow_replay_progress(stderr: str) -> None:
    expected = (
        "audit_saved_workflow: started",
        "audit_saved_workflow: completed",
        "replay_selection: started",
        "replay_selection: completed",
    )
    lines = stderr.splitlines()
    assert len(lines) == len(expected)
    for line, event in zip(lines, expected, strict=True):
        assert line.startswith("[wikivector +")
        assert line.split("] ", 1)[1].startswith(event)


@pytest.mark.parametrize("startup", ["check", "worker"])
def test_cli_startup_requires_explicit_migration_without_implicit_ddl(
    empty_catalog: Catalog, tmp_path: Path, capsys, startup: str
) -> None:
    catalog = empty_catalog
    assert not _schema_exists(catalog)
    command = (
        ["catalog", "check"]
        if startup == "check"
        else [
            "jobs",
            "worker",
            "--source-store",
            str(tmp_path / "corpus"),
            "--result-store",
            str(tmp_path / "results"),
            "--once",
        ]
    )
    assert main(_arguments(catalog, *command)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "SchemaMismatch" in captured.err and "migrate" in captured.err
    assert not _schema_exists(catalog)

    assert main(_arguments(catalog, "catalog", "migrate")) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    migrated = json.loads(captured.out)
    assert migrated["status"] == "pass" and migrated["operation"] == "migrate"
    assert migrated["result"]["compatible"]
    assert migrated["result"]["schema_name"] == catalog.schema
    assert migrated["result"]["actual_version"] == migrated["result"]["expected_version"] == 2
    assert [item["version"] for item in migrated["result"]["migrations"]] == [1, 2]
    assert _schema_exists(catalog)
    assert main(_arguments(catalog, "catalog", "check")) == 0
    checked = capsys.readouterr()
    assert checked.err == ""
    assert json.loads(checked.out)["result"] == migrated["result"]


def test_cli_import_submit_worker_and_verify_preserve_baseline_and_accept_once(
    empty_catalog: Catalog, tmp_path: Path, monkeypatch, capsys
) -> None:
    catalog = empty_catalog
    workflow = workflow_fixture.__wrapped__(tmp_path).run(tmp_path / "workflow")
    baseline = tuple(
        SelectionExportReader(FilesystemArtifactStore(workflow.root / "selection")).iter_rows(
            workflow.manifest.selection.artifact
        )
    )

    def forbidden_encoder(*args, **kwargs):
        pytest.fail("CLI import, selection and verification must reuse saved vectors")

    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", forbidden_encoder)
    assert main(_arguments(catalog, "catalog", "migrate")) == 0
    capsys.readouterr()
    source_store = FilesystemArtifactStore(tmp_path / "corpus")
    result_store = FilesystemArtifactStore(tmp_path / "results")
    stores = ["--source-store", str(source_store.root), "--result-store", str(result_store.root)]
    submit = _arguments(
        catalog,
        "jobs",
        "submit-workflow",
        *stores,
        "--workflow-root",
        str(workflow.root),
        "--idempotency-key",
        "cli-fixture",
        "--passage-block-size",
        "1",
        "--phrase-batch-size",
        "1",
        "--part-rows",
        "1",
    )
    assert main(submit) == 0
    captured = capsys.readouterr()
    _assert_workflow_replay_progress(captured.err)
    submitted = json.loads(captured.out)
    assert submitted["status"] == "pass"
    original = JobSnapshot.model_validate_json(json.dumps(submitted["job"]))
    assert original.state == "queued" and original.release.vector_rows == 3
    before = (
        {key: (source_store.root / key).read_bytes() for key in source_store.list_keys()},
        {key: (result_store.root / key).read_bytes() for key in result_store.list_keys()},
    )
    assert main(submit) == 0
    repeated = capsys.readouterr()
    _assert_workflow_replay_progress(repeated.err)
    assert json.loads(repeated.out) == submitted
    assert before == (
        {key: (source_store.root / key).read_bytes() for key in source_store.list_keys()},
        {key: (result_store.root / key).read_bytes() for key in result_store.list_keys()},
    )
    verify = _arguments(catalog, "jobs", "verify", *stores, "--job-id", original.job_id)
    assert main(verify) == 1
    incomplete = capsys.readouterr()
    assert incomplete.err == ""
    assert json.loads(incomplete.out) == {
        "status": "incomplete",
        "complete": False,
        "job": submitted["job"],
    }

    worker = _arguments(
        catalog,
        "jobs",
        "worker",
        *stores,
        "--job-id",
        original.job_id,
        "--worker-id",
        "cli-worker",
        "--once",
    )
    assert main(worker) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    worked = json.loads(captured.out)
    assert worked["status"] == "completed" and not worked["reused_output"]
    completed = JobSnapshot.model_validate_json(json.dumps(worked["job"]))
    assert completed.state == "completed" and completed.output is not None
    assert completed.accepted_worker_id == "cli-worker"
    assert completed.release == original.release
    assert completed.request.prepared_query == original.request.prepared_query
    assert completed.resolved_query == original.resolved_query
    assert main(verify) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    verified = json.loads(captured.out)
    assert verified["status"] == "pass" and verified["complete"]
    assert verified["job"] == worked["job"]
    assert verified["verification"]["member_count"] == 2
    assert verified["verification"]["members_sha256"] == workflow.manifest.replay.members_sha256
    assert verified["verification"]["selection_id"] == workflow.manifest.replay.selection_id
    accepted = tuple(
        SelectionExportReader(result_store).iter_rows(completed.output.completion.export.artifact)
    )
    assert accepted == baseline
    assert {row.passage.text for row in accepted} == set(TEXTS[:2])
    assert all("oldid=" in item.revision.source_url for row in accepted for item in row.occurrences)
    assert {row.best_phrase_id for row in accepted} == {"vector", "boat"}
    queue = JobQueue(catalog)
    assert queue.acceptance_count(original.job_id) == 1
    accepted_keys = result_store.list_keys()
    assert main(worker) == 0
    idle = capsys.readouterr()
    assert idle.err == ""
    assert json.loads(idle.out) == {
        "schema_version": 1,
        "record_type": "selection_worker_outcome",
        "status": "idle",
        "job": None,
        "reused_output": False,
        "message": None,
    }
    assert result_store.list_keys() == accepted_keys
    assert queue.get(original.job_id) == completed
    assert queue.acceptance_count(original.job_id) == 1
