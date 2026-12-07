"""Campaign argument and query preparation boundaries without real model loading."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit import test_workflow
from tests.unit.test_campaign_diagnostics import make_plan, query_encoder
from wikivector.campaign import query_directory
from wikivector.campaign_queries import load_prepared_bank
from wikivector.cli import main

source = test_workflow.source


def test_campaign_help_and_registration_do_not_import_models_or_arrays():
    code = """
import sys
from wikivector.cli import build_parser
parser = build_parser()
for command in ('inventory', 'prepare-query', 'screen', 'score', 'run', 'run-stream', 'select',
                'select-committed', 'failures', 'status', 'verify'):
    try:
        parser.parse_args(['campaign', command, '--help'])
    except SystemExit as result:
        assert result.code == 0
args = parser.parse_args(['campaign', 'prepare-query', '--plan', '/tmp/plan.json'])
assert args.campaign_command == 'prepare-query'
for name in ('numpy', 'pyarrow', 'torch', 'transformers', 'wikivector.campaign',
             'wikivector.campaign_queries'):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )


@pytest.fixture
def cli_plan(source, tmp_path: Path):
    plan = make_plan(tmp_path, source.builder)
    path = tmp_path / "plan.json"
    path.write_text(plan.model_dump_json(indent=2))
    return plan, path, query_encoder(source.builder)


def test_prepare_cli_encodes_forty_queries_without_thresholds_and_reuses(
    cli_plan, monkeypatch, capsys
):
    from wikivector.embedding.e5 import E5Encoder

    plan, plan_path, encoder = cli_plan
    calls = []

    def load_fake(cls, cache_dir, **options):
        calls.append((cache_dir, options))
        assert options["device"] == "cpu"
        assert options["input_policy"] == plan.input_policy
        return encoder

    monkeypatch.setattr(E5Encoder, "from_cache", classmethod(load_fake))
    command = ["campaign", "prepare-query", "--plan", str(plan_path), "--json"]
    assert main(command) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["queries"] == 40
    prepared, vectors = load_prepared_bank(query_directory(plan))
    assert prepared.prepared_id == first["prepared_id"]
    assert vectors.shape == (40, 3)
    assert "threshold" not in json.dumps(prepared.model_dump(mode="json"))
    assert encoder.encoded_rows == 40 and len(calls) == 1

    def forbidden(*args, **kwargs):
        raise AssertionError("cached preparation must not load a model")

    monkeypatch.setattr(E5Encoder, "from_cache", classmethod(forbidden))
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert encoder.encoded_rows == 40


def test_select_requires_exactly_one_explicit_threshold_source(cli_plan, capsys):
    _, path, _ = cli_plan
    with pytest.raises(SystemExit) as absent:
        main(["campaign", "select", "--plan", str(path)])
    assert absent.value.code == 2
    assert "required" in capsys.readouterr().err
    with pytest.raises(SystemExit) as both:
        main(
            [
                "campaign",
                "select",
                "--plan",
                str(path),
                "--threshold",
                "0.7",
                "--thresholds",
                str(path.parent / "thresholds.json"),
            ]
        )
    assert both.value.code == 2
    assert "not allowed" in capsys.readouterr().err


def test_run_without_cutoffs_does_not_bind_or_select_queries(cli_plan, monkeypatch, capsys):
    _, path, _ = cli_plan
    captured = {}

    def run_without_model(plan, **options):
        captured.update(options)
        return {"state": "paused", "reason": "test"}

    def forbidden(*args, **kwargs):
        raise AssertionError("ingestion without a threshold must not bind a selection")

    monkeypatch.setattr("wikivector.campaign.run_campaign", run_without_model)
    monkeypatch.setattr("wikivector.campaign_queries.bind_query", forbidden)
    monkeypatch.setattr("wikivector.campaign_queries.load_prepared_bank", forbidden)
    assert main(["campaign", "run", "--plan", str(path), "--max-batches", "1"]) == 0
    assert captured["selection"] is None
    assert captured["max_batches"] == 1
    assert json.loads(capsys.readouterr().out)["state"] == "paused"


def test_select_cli_binds_supplied_cutoff_and_saved_vectors(cli_plan, monkeypatch, capsys):
    from wikivector.campaign_queries import prepare_query_bank

    plan, path, encoder = cli_plan
    prepared = prepare_query_bank(plan.query_bank, query_directory(plan), encoder=encoder)
    captured = {}

    def select_saved(plan, loaded, vectors, query, **options):
        captured.update(prepared=loaded, shape=vectors.shape, query=query, options=options)
        return {"complete": False, "missing_shards": ["shard01"]}

    monkeypatch.setattr("wikivector.campaign.select_campaign", select_saved)
    assert (
        main(["campaign", "select", "--plan", str(path), "--threshold", "0.73", "--shard", "first"])
        == 0
    )
    assert captured["prepared"] == prepared
    assert captured["shape"] == (40, 3)
    assert [phrase.threshold for phrase in captured["query"].phrases] == [0.73] * 40
    assert captured["options"] == {"shard_id": "first"}
    assert encoder.encoded_rows == 40
    assert json.loads(capsys.readouterr().out)["complete"] is False


def test_prepare_cli_rejects_tampered_cached_vectors(cli_plan, monkeypatch, capsys):
    from wikivector.campaign_queries import prepare_query_bank
    from wikivector.embedding.e5 import E5Encoder

    plan, path, encoder = cli_plan
    prepare_query_bank(plan.query_bank, query_directory(plan), encoder=encoder)
    vectors = query_directory(plan) / "query-vectors.npy"
    vectors.chmod(0o644)
    vectors.write_bytes(vectors.read_bytes()[:-1])

    def forbidden(*args, **kwargs):
        raise AssertionError("tampered preparation must not be regenerated over existing output")

    monkeypatch.setattr(E5Encoder, "from_cache", classmethod(forbidden))
    assert main(["campaign", "prepare-query", "--plan", str(path)]) == 1
    assert "mismatch" in capsys.readouterr().err
    assert encoder.encoded_rows == 40


@pytest.mark.parametrize("command", ["select-committed", "run-stream"])
def test_new_selection_commands_require_explicit_cutoffs(cli_plan, command):
    _, path, _ = cli_plan
    with pytest.raises(SystemExit) as missing:
        main(["campaign", command, "--plan", str(path), "--shard", "first"])
    assert missing.value.code == 2


def test_failures_cli_is_read_only_and_does_not_require_disk_reserve(cli_plan, monkeypatch, capsys):
    plan, path, _ = cli_plan
    captured = {}

    def inspect(actual, **options):
        assert actual == plan
        captured.update(options)
        return {"failed_outcomes": 3, "full_dump_audit_performed": False}

    def forbidden(*args, **kwargs):
        raise AssertionError("failure inspection must not need spare publication space or vectors")

    monkeypatch.setattr("wikivector.campaign_prefix.inspect_failures", inspect)
    monkeypatch.setattr("wikivector.campaign.check_disk", forbidden)
    monkeypatch.setattr("wikivector.campaign_queries.load_prepared_bank", forbidden)
    assert main(["campaign", "failures", "--plan", str(path), "--limit", "7"]) == 0
    assert captured == {"shard_id": "first", "limit": 7}
    assert json.loads(capsys.readouterr().out)["failed_outcomes"] == 3


@pytest.mark.parametrize("command", ["select-committed", "run-stream"])
def test_new_commands_dispatch_saved_queries_and_operational_options(
    cli_plan, monkeypatch, capsys, command
):
    from wikivector.campaign_queries import prepare_query_bank

    plan, path, encoder = cli_plan
    prepared = prepare_query_bank(plan.query_bank, query_directory(plan), encoder=encoder)
    captured = {}

    def dispatch(actual, loaded, vectors, query, **options):
        assert actual == plan and loaded == prepared and vectors.shape == (40, 3)
        assert [phrase.threshold for phrase in query.phrases] == [0.82] * 40
        captured.update(options)
        return {"mode": command}

    if command == "select-committed":
        monkeypatch.setattr("wikivector.campaign_prefix.select_committed_campaign", dispatch)
        extra = ["--max-releases", "16"]
    else:
        monkeypatch.setattr("wikivector.campaign_stream.run_stream_campaign", dispatch)
        extra = [
            "--cpu-workers",
            "auto",
            "--cpu-prefetch",
            "8",
            "--max-batches",
            "16",
            "--after-committed",
        ]
    assert (
        main(
            [
                "campaign",
                command,
                "--plan",
                str(path),
                "--shard",
                "first",
                "--threshold",
                "0.82",
                *extra,
            ]
        )
        == 0
    )
    assert captured["shard_id"] == "first"
    if command == "select-committed":
        assert captured["max_releases"] == 16
    else:
        assert captured["cpu_workers"] == "auto" and captured["cpu_prefetch"] == 8
        assert captured["after_committed"] is True and captured["max_batches"] == 16
        assert callable(captured["encoder_factory"])
    assert encoder.encoded_rows == 40
    assert json.loads(capsys.readouterr().out)["mode"] == command


def test_campaign_interrupt_reports_checkpoint_preservation(cli_plan, monkeypatch, capsys):
    _, path, _ = cli_plan

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("wikivector.campaign.run_campaign", interrupted)
    assert main(["campaign", "run", "--plan", str(path)]) == 130
    assert "committed checkpoints are retained" in capsys.readouterr().err


def test_screen_cli_uses_policy_and_needs_no_prepared_query_bank(cli_plan, monkeypatch, capsys):
    from wikivector.source.article_screen import ScreeningPolicy, ScreeningRule

    plan, plan_path, _ = cli_plan
    policy = ScreeningPolicy(rules=(ScreeningRule(rule_id="ai", pattern="neural network"),))
    policy_path = plan_path.parent / "screening-policy.json"
    policy_path.write_text(policy.model_dump_json())
    captured = {}

    def screen(actual_plan, actual_policy, **options):
        assert actual_plan == plan and actual_policy == policy
        captured.update(options)
        return {"mode": "title-and-lead-screen", "output": "/data/artifacts/screened/test"}

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU article screening must not need query vectors")

    monkeypatch.setattr("wikivector.campaign_screen.screen_campaign", screen)
    monkeypatch.setattr("wikivector.campaign_queries.load_prepared_bank", forbidden)
    assert (
        main(
            [
                "campaign",
                "screen",
                "--plan",
                str(plan_path),
                "--screening-policy",
                str(policy_path),
                "--shard",
                "first",
                "--max-batches",
                "2",
            ]
        )
        == 0
    )
    assert captured == {
        "shard_id": "first",
        "cpu_workers": "auto",
        "max_shards": None,
        "max_batches": 2,
    }
    assert json.loads(capsys.readouterr().out)["mode"] == "title-and-lead-screen"
