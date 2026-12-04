from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.unit import test_workflow
from wikivector.cli import main

source = test_workflow.source


def test_workflow_replay_cli_reports_verified_membership_without_models(source, tmp_path, capsys):
    run = source.run(tmp_path / "run")
    report = tmp_path / "reports/replay.json"
    assert (
        main(
            [
                "workflow",
                "replay",
                "--manifest",
                str(run.root / "workflow.json"),
                "--output",
                str(tmp_path / "replay-output"),
                "--passage-block-size",
                "1",
                "--phrase-batch-size",
                "1",
                "--part-rows",
                "1",
                "--report",
                str(report),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_passages"] == 2
    assert payload["completion"] == "complete"
    assert payload["selection_id"] == run.manifest.selection.manifest.selection_id
    assert payload["replay"]["mode"] == "saved-vectors; no encoder execution"
    assert payload["replay_export"]["manifest"]["member_count"] == 2
    assert json.loads(report.read_text()) == payload


def test_workflow_replay_cli_human_output_has_this_environment_path(source, tmp_path, capsys):
    run = source.run(tmp_path / "run")
    assert main(["workflow", "replay", "--manifest", str(run.root / "workflow.json")]) == 0
    text = capsys.readouterr().out
    assert "Workflow replay: PASS" in text
    assert str(run.root / "workflow.json") in text
    assert "selected: 2" in text


@pytest.mark.parametrize("name", ["passage-block-size", "phrase-batch-size", "part-rows"])
def test_replay_cli_rejects_invalid_sizes_without_creating_output(tmp_path, capsys, name):
    output = tmp_path / "never-created"
    assert (
        main(
            [
                "workflow",
                "replay",
                "--manifest",
                str(tmp_path / "workflow.json"),
                "--output",
                str(output),
                "--" + name,
                "0",
            ]
        )
        == 2
    )
    assert "positive integer" in capsys.readouterr().err
    assert not output.exists()


def test_run_cli_missing_cache_is_an_error_and_never_downloads(source, tmp_path, capsys):
    snapshot = tmp_path / "snapshot.json"
    query = tmp_path / "query.json"
    snapshot.write_text(source.snapshot.model_dump_json())
    query.write_text(source.query.model_dump_json())
    assert (
        main(
            [
                "workflow",
                "run",
                "--source-root",
                str(source.root),
                "--snapshot",
                str(snapshot),
                "--query",
                str(query),
                "--output",
                str(tmp_path / "run"),
                "--cache-dir",
                str(tmp_path / "absent-cache"),
                "--passage-device",
                "cpu",
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "model-fetch" in error
    assert not (tmp_path / "run").exists()
    assert not (tmp_path / "absent-cache").exists()


def test_explicit_cache_runs_outside_a_checkout_without_implicit_target_configuration(
    source, tmp_path, monkeypatch, capsys
):
    snapshot = tmp_path / "snapshot.json"
    query = tmp_path / "query.json"
    snapshot.write_text(source.snapshot.model_dump_json())
    query.write_text(source.query.model_dump_json())
    monkeypatch.delenv("WV_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "workflow",
                "run",
                "--source-root",
                str(source.root),
                "--snapshot",
                str(snapshot),
                "--query",
                str(query),
                "--output",
                str(tmp_path / "run"),
                "--cache-dir",
                str(tmp_path / "absent-cache"),
                "--passage-device",
                "cpu",
            ]
        )
        == 2
    )
    assert "model-fetch" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_cli_report_cannot_replace_completed_artifacts(source, tmp_path, capsys):
    run = source.run(tmp_path / "run")
    manifest_path = run.root / "workflow.json"
    before = manifest_path.read_bytes()
    assert (
        main(
            [
                "workflow",
                "replay",
                "--manifest",
                str(manifest_path),
                "--report",
                str(manifest_path),
            ]
        )
        == 2
    )
    assert "reports must be outside" in capsys.readouterr().err
    assert manifest_path.read_bytes() == before


def test_cli_registration_keeps_doctor_and_help_free_of_heavy_imports():
    code = """
import sys
from wikivector.cli import build_parser
parser = build_parser()
args = parser.parse_args(['workflow', 'replay', '--manifest', '/tmp/workflow.json'])
assert args.workflow_command == 'replay'
for name in ('torch', 'transformers', 'numpy', 'pyarrow', 'wikivector.workflow'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ))


def test_replay_subprocess_needs_neither_torch_nor_a_tokenizer_cache(source, tmp_path):
    run = source.run(tmp_path / "run")
    code = """
import sys
from pathlib import Path
from wikivector.workflow import replay_workflow
result = replay_workflow(Path(sys.argv[1]))
assert result.replay.selected_passages == 2
for name in ('torch', 'transformers', 'tokenizers', 'wikivector.embedding.e5'):
    assert name not in sys.modules, name
"""
    environment = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WV_TOKENIZER_CACHE": str(tmp_path / "absent"),
    }
    subprocess.run(
        [sys.executable, "-c", code, str(run.root / "workflow.json")], check=True, env=environment
    )
