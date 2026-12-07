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
for command in ('inventory', 'prepare-query', 'score', 'run', 'select', 'status', 'verify'):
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
