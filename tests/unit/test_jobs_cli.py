"""Offline CLI wiring and protection of immutable/input files."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wikivector.cli import main
from wikivector.contracts import ArtifactRef
from wikivector.jobs.artifacts import read_prepared_query
from wikivector.jobs.records import PreparedJobQuery
from wikivector.storage.fs import FilesystemArtifactStore

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/phase4"


def _prepare_arguments(result_store: Path) -> list[str]:
    return [
        "jobs",
        "prepare-query",
        "--config",
        str(ROOT / "configs/a10.yaml"),
        "--result-store",
        str(result_store),
        "--query",
        str(EXAMPLES / "storage-query.json"),
        "--query-vectors",
        str(EXAMPLES / "storage-query-vectors.npy"),
        "--query-vector-ids",
        str(EXAMPLES / "storage-query-vector-ids.json"),
        "--json",
    ]


def test_catalog_job_argument_registration_has_no_database_or_array_runtime_imports() -> None:
    program = """
import importlib.abc
import sys

blocked = {'torch', 'pyarrow', 'psycopg'}
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in blocked:
            raise AssertionError('argument registration imported ' + fullname)
sys.meta_path.insert(0, Forbidden())
from wikivector.cli import build_parser
parser = build_parser()
assert parser.parse_args(['catalog', 'migrate']).catalog_command == 'migrate'
query = parser.parse_args([
    'jobs', 'prepare-query', '--result-store', '/results', '--query', '/query.json',
    '--query-vectors', '/query.npy', '--query-vector-ids', '/ids.json',
])
assert query.jobs_command == 'prepare-query'
worker = parser.parse_args([
    'jobs', 'worker', '--source-store', '/sources', '--result-store', '/results', '--once',
])
assert worker.once
assert not blocked.intersection(name.partition('.')[0] for name in sys.modules)
print('registered')
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert result.stdout.strip() == "registered"
    assert result.stderr == ""


@pytest.mark.parametrize("explicit", [False, True])
def test_worker_cli_resolves_resource_file_before_catalog_access(
    tmp_path: Path, monkeypatch, capsys, explicit: bool
) -> None:
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text("reader_rows: 450000\nselection_result_bytes: 1073741824\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    captured = []

    def inspect(arguments):
        captured.append((arguments.maximum_rows, arguments.maximum_output_bytes))
        raise ValueError("controlled stop before database access")

    monkeypatch.setattr("wikivector.jobs.cli.catalog_from_arguments", inspect)
    arguments = [
        "jobs",
        "worker",
        "--source-store",
        str(tmp_path / "sources"),
        "--result-store",
        str(tmp_path / "results"),
        "--once",
    ]
    if explicit:
        arguments.extend(["--maximum-rows", "100000", "--maximum-output-bytes", "500000000"])
    assert main(arguments) == 2
    assert captured == [(100000, 500000000) if explicit else (450000, 1073741824)]
    assert "controlled stop before database access" in capsys.readouterr().err


def test_prepare_query_uses_saved_vectors_without_connections_or_models(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    def no_database(*args, **kwargs):
        pytest.fail("saved-query preparation must not contact or migrate PostgreSQL")

    monkeypatch.setattr("psycopg.connect", no_database)
    monkeypatch.setattr("wikivector.catalog.repository.Catalog.check_schema", no_database)
    monkeypatch.setattr("wikivector.catalog.repository.Catalog.migrate", no_database)
    monkeypatch.setenv("WV_POSTGRES_DSN", "postgresql://unused@127.0.0.1:1/unavailable")
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.partition(".")[0] in {"torch", "transformers", "sentence_transformers"}:
            pytest.fail("saved-query preparation must not import model runtimes")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    store = FilesystemArtifactStore(tmp_path / "results")
    report = tmp_path / "reports/prepared.json"
    arguments = [*_prepare_arguments(store.root), "--report", str(report)]
    assert main(arguments) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    first = json.loads(captured.out)
    assert first["status"] == "pass"
    assert json.loads(report.read_text()) == first
    prepared = PreparedJobQuery.model_validate_json(json.dumps(first["prepared_query"]))
    reference = ArtifactRef.model_validate_json(json.dumps(first["artifact"]))
    assert prepared.phrase_ids == ("x", "y")
    np.testing.assert_array_equal(
        read_prepared_query(store, prepared), np.array([[1, 0, 0], [0, 1, 0]], dtype="<f4")
    )
    store.verify(reference)
    before = {key: (store.root / key).read_bytes() for key in store.list_keys()}
    assert main(arguments) == 0
    repeated = capsys.readouterr()
    assert repeated.err == ""
    assert json.loads(repeated.out) == first
    assert {key: (store.root / key).read_bytes() for key in store.list_keys()} == before


@pytest.mark.parametrize(
    "protected",
    ["config", "request", "query", "query-vectors", "query-vector-ids", "policy"],
)
def test_report_cannot_overwrite_inputs_before_catalog_construction(
    tmp_path: Path, monkeypatch, capsys, protected: str
) -> None:
    original = tmp_path / "protected-input"
    original.write_bytes(b"original input bytes\n")
    if protected in {"query", "query-vectors", "query-vector-ids"}:
        arguments = _prepare_arguments(tmp_path / "results")
        arguments[arguments.index("--" + protected) + 1] = str(original)
    elif protected == "request":
        arguments = [
            "jobs",
            "submit",
            "--result-store",
            str(tmp_path / "results"),
            "--request",
            str(original),
        ]
    elif protected == "policy":
        arguments = ["catalog", "policy", "--policy", str(original)]
    else:
        arguments = ["catalog", "check", "--config", str(original)]
    monkeypatch.setattr(
        "wikivector.jobs.cli.catalog_from_arguments",
        lambda *_: pytest.fail("report protection must precede catalog construction"),
    )
    assert main([*arguments, "--report", str(original)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "report must not overwrite an input or configuration file" in captured.err
    assert original.read_bytes() == b"original input bytes\n"


@pytest.mark.parametrize("protected", ["source-store", "result-store", "workflow-root"])
def test_reports_cannot_write_into_stores_before_catalog_construction(
    tmp_path: Path, monkeypatch, capsys, protected: str
) -> None:
    roots = {name: tmp_path / name for name in ("source-store", "result-store", "workflow-root")}
    arguments = ["jobs", "submit-workflow", "--idempotency-key", "report-protection"]
    for name, root in roots.items():
        arguments.extend(["--" + name, str(root)])
    report = roots[protected] / "report.json"
    monkeypatch.setattr(
        "wikivector.jobs.cli.catalog_from_arguments",
        lambda *_: pytest.fail("report protection must precede catalog construction"),
    )
    assert main([*arguments, "--report", str(report)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "reports must be outside source, workflow and result stores" in captured.err
    assert not report.exists()


def test_report_symlink_alias_cannot_overwrite_configuration(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config = tmp_path / "configuration.yaml"
    config.write_text("must remain untouched\n")
    alias = tmp_path / "report.json"
    alias.symlink_to(config)
    monkeypatch.setattr(
        "wikivector.jobs.cli.catalog_from_arguments",
        lambda *_: pytest.fail("report protection must precede catalog construction"),
    )
    assert main(["catalog", "check", "--config", str(config), "--report", str(alias)]) == 2
    assert "report must not overwrite" in capsys.readouterr().err
    assert alias.is_symlink() and config.read_text() == "must remain untouched\n"
