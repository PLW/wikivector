"""Reviewed arithmetic cases, committed schemas, and packaged example gate."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from wikivector.config import load_record
from wikivector.selection.demo import SelectionOracle, check_expected, oracle_dataset
from wikivector.selection.source import SelectionDataset

ROOT = Path(__file__).resolve().parents[2]


def test_reviewed_hand_expectations_and_schema_round_trips() -> None:
    oracle = load_record(ROOT / "examples/phase4/oracle.json", SelectionOracle)
    assert len(oracle.passages) == 6
    assert len(oracle.cases) == 7
    for case in oracle.cases:
        dataset = oracle_dataset(oracle, case)
        round_trip = SelectionDataset.model_validate_json(dataset.model_dump_json())
        assert round_trip == dataset
        check_expected(round_trip.prepare(), oracle, case)
    regression = next(case for case in oracle.cases if case.name == "best_qualifying_regression")
    assert regression.expected[0].best_phrase_id == "B"
    assert regression.expected[0].best_score == 0.8700000047683716


def test_committed_example_inventory_is_complete_and_unchanged() -> None:
    catalog = json.loads((ROOT / "examples/phase4/catalog.json").read_bytes())
    assert catalog["schemas"] == 26
    assert catalog["oracle_cases"] == 7
    assert len(catalog["batchings"]) == 4
    paths = [entry["path"] for entry in catalog["files"]]
    assert len(paths) == len(set(paths))
    assert "examples/phase4/oracle.json" in paths
    for item in catalog["files"]:
        raw = (ROOT / item["path"]).read_bytes()
        assert len(raw) == item["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]


def test_example_gate_runs_with_installed_runtime_without_models() -> None:
    outcome = subprocess.run(
        [sys.executable, "scripts/phase4_examples.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    assert "7 handwritten cases; 4 exact batching choices; JSONL/Parquet verified" in outcome.stdout
