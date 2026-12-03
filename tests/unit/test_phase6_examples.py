"""The reviewed XML-to-selection gate is strict, immutable and offline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from wikivector.config import load_record
from wikivector.pipeline_records import (
    DumpBatchReceipt,
    DumpCheckpoint,
    DumpOutcome,
    DumpPipelineConfiguration,
    DumpPipelineOptions,
    DumpRunManifest,
    DumpRunVerification,
    EncodedDumpBatch,
    PreparedDumpBatch,
)
from wikivector.selection.export import SelectionExportManifest
from wikivector.selection.records import SelectionResult
from wikivector.source.inventory import DumpInventory
from wikivector.source.xml_reader import XmlReadPolicy
from wikivector.storage.manifests import record_bytes

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/phase6"
SCHEMAS = ROOT / "schemas/phase6"


def test_reviewed_json_examples_and_frozen_schemas_round_trip() -> None:
    records = (
        ("inventory", DumpInventory),
        ("read-policy", XmlReadPolicy),
        ("options", DumpPipelineOptions),
        ("configuration", DumpPipelineConfiguration),
        ("manifest", DumpRunManifest),
        ("verification", DumpRunVerification),
        ("first-receipt", DumpBatchReceipt),
        ("first-prepared", PreparedDumpBatch),
        ("first-encoded", EncodedDumpBatch),
        ("first-checkpoint", DumpCheckpoint),
        ("selection", SelectionResult),
        ("selection-manifest", SelectionExportManifest),
    )
    for name, schema in records:
        record = load_record(EXAMPLES / f"{name}.json", schema)
        assert schema.model_validate_json(record.model_dump_json()) == record
    outcomes = [
        DumpOutcome.model_validate_json(line)
        for line in (EXAMPLES / "outcomes.jsonl").read_bytes().splitlines()
    ]
    assert len(outcomes) == 7
    assert [row.ordinal for row in outcomes] == list(range(1, 8))
    assert len({row.occurrence_id for row in outcomes}) == 7
    for row in outcomes:
        assert DumpOutcome.model_validate_json(row.model_dump_json()) == row
    specification = importlib.util.spec_from_file_location(
        "phase6_example_schema_registry", ROOT / "scripts/phase6_examples.py"
    )
    assert specification is not None and specification.loader is not None
    gate = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(gate)
    assert len(gate.MODELS) == 25
    assert {path.name for path in SCHEMAS.glob("*.json")} == {
        f"{model.__name__}.schema.json" for model in gate.MODELS
    }
    for model in gate.MODELS:
        stored = json.loads((SCHEMAS / f"{model.__name__}.schema.json").read_bytes())
        assert stored == model.model_json_schema()


def test_review_catalog_is_complete_and_sha256_pins_every_input_and_example() -> None:
    catalog = json.loads((EXAMPLES / "catalog.json").read_bytes())
    assert catalog["schemas"] == 25
    assert (catalog["source_pages"], catalog["passages"], catalog["selected"]) == (7, 2, 1)
    assert catalog["model_execution"] is False and catalog["network_downloads"] is False
    paths = [entry["path"] for entry in catalog["files"]]
    assert len(paths) == len(set(paths))
    expected = {
        path.relative_to(ROOT).as_posix()
        for directory in (EXAMPLES, SCHEMAS)
        for path in directory.glob("*")
        if path.is_file() and path.name != "catalog.json"
    } | {
        "tests/fixtures/hand_authored/current-revisions.xml",
        "configs/phase6-dump-sample.json",
    }
    assert set(paths) == expected
    for entry in catalog["files"]:
        path = (ROOT / entry["path"]).resolve()
        assert path.is_relative_to(ROOT)
        data = path.read_bytes()
        assert len(data) == entry["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]


def test_two_stored_vectors_have_one_hand_labeled_selection_and_exact_revision_link() -> None:
    expected = json.loads((EXAMPLES / "expected.json").read_bytes())
    result = load_record(EXAMPLES / "selection.json", SelectionResult)
    exported = load_record(EXAMPLES / "selection-manifest.json", SelectionExportManifest)
    encoded = load_record(EXAMPLES / "first-encoded.json", EncodedDumpBatch)
    prepared = load_record(EXAMPLES / "first-prepared.json", PreparedDumpBatch)
    receipt = load_record(EXAMPLES / "first-receipt.json", DumpBatchReceipt)
    checkpoint = load_record(EXAMPLES / "first-checkpoint.json", DumpCheckpoint)
    verification = load_record(EXAMPLES / "verification.json", DumpRunVerification)
    manifest = load_record(EXAMPLES / "manifest.json", DumpRunManifest)
    configuration = load_record(EXAMPLES / "configuration.json", DumpPipelineConfiguration)
    assert expected["passage_vectors"] == {
        "A vector has coordinates.": [1.0, 0.0, 0.0],
        "A harbor shelters vessels.": [0.0, 1.0, 0.0],
    }
    assert encoded.rows == result.coverage.total_rows == result.coverage.eligible_rows == 2
    assert encoded.vectors is not None and encoded.vector_ids is not None
    assert sum(binding.row_count for binding in result.bindings) == 2
    assert [row.passage.text for row in result.members] == expected["selected_texts"]
    assert len(result.members) == exported.member_count == 1
    member = result.members[0]
    assert member.best_score == expected["best_qualifying_score"] == 1.0
    assert member.best_phrase_id == "vector"
    assert [match.phrase_id for match in member.matches] == ["vector"]
    assert member.occurrences[0].revision.source_url == expected["exact_revision_url"]
    assert expected["exact_revision_url"] == "https://example.org/w/index.php?oldid=101"
    assert exported.selection_id == result.selection_id
    assert {part.format for part in exported.parts} == {"jsonl", "parquet"}
    assert verification.complete and verification.counts == manifest.counts
    assert verification.counts.successful == 3  # Includes the explicit empty source.
    assert verification.counts.excluded == 4 and verification.counts.failed == 0
    assert verification.counts.passages == 2
    # Examples use readable indentation; immutable artifact hashes refer to the
    # declared canonical storage serialization, not the review file's whitespace.
    assert verification.manifest is not None
    for artifact, record in (
        (receipt.prepared, prepared),
        (receipt.encoded, encoded),
        (checkpoint.receipt, receipt),
        (verification.manifest, manifest),
        (manifest.configuration, configuration),
        (exported.result, result),
    ):
        raw = record_bytes(record)
        assert artifact.size_bytes == len(raw)
        assert artifact.sha256 == hashlib.sha256(raw).hexdigest()


def test_offline_gate_replays_in_fresh_state_with_identical_manifest_and_no_reencoding(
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
sys.argv = ['scripts/phase6_examples.py']
runpy.run_path(sys.argv[0], run_name='__main__')
forbidden = {'torch', 'transformers', 'tokenizers', 'huggingface_hub', 'psycopg', 'qdrant_client'}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        env={
            **os.environ,
            "HF_HOME": str(tmp_path / "missing-cache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (
        "7 source outcomes; 2 vectors; 1 exact selected passage; recovery verified"
        in completed.stdout
    )
    assert all(path.read_bytes() == raw for path, raw in before.items())
