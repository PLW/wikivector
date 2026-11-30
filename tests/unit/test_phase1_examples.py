from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from wikivector.config import load_record
from wikivector.contracts import (
    CanonicalDocument,
    Passage,
    SnapshotMembership,
    validate_passage_document,
)
from wikivector.filters import EqFilter, FilterSpec, matches_filter, to_qdrant_filter

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "phase1"


def test_reviewed_examples_round_trip_and_link_without_services_or_models() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/contract_examples.py")],
        cwd=ROOT,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "status": "pass",
        "records": 25,
        "schemas": 21,
        "verified_artifacts": 9,
        "embedding_kind": "test-fake",
    }


def test_gate_catches_corrupted_artifact_bytes(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    shutil.copytree(ROOT / "schemas", tmp_path / "schemas")
    target = tmp_path / "examples/phase1/payloads/passage_ids.txt"
    target.write_text("an incorrect row mapping\n")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/contract_examples.py"), "--root", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr


def test_snapshot_membership_changes_without_changing_revision_or_passage() -> None:
    first = load_record(EXAMPLES / "snapshot_membership.json", SnapshotMembership)
    second = load_record(EXAMPLES / "second_snapshot_membership.json", SnapshotMembership)
    document = load_record(EXAMPLES / "canonical_document.json", CanonicalDocument)
    passage = load_record(EXAMPLES / "passage.json", Passage)
    assert first.snapshot_id != second.snapshot_id
    assert first.document_id == second.document_id == document.document_id == passage.document_id
    assert first.revision_id == second.revision_id == document.revision_id == passage.revision_id
    validate_passage_document(passage, document)
    assert "snapshot_id" not in passage.model_dump()


def test_canonical_payload_drives_cpu_and_qdrant_filters_without_mutation() -> None:
    passage = load_record(EXAMPLES / "passage.json", Passage)
    query_filter = FilterSpec(
        all=(
            EqFilter(op="eq", field="categories", value="Machine learning"),
            EqFilter(op="eq", field="is_redirect", value=False),
        )
    )
    payload = passage.filter_metadata()
    assert matches_filter(query_filter, payload)
    assert to_qdrant_filter(query_filter) == {
        "must": [
            {"key": "categories", "match": {"value": "Machine learning"}},
            {"key": "is_redirect", "match": {"value": False}},
        ]
    }
    assert not matches_filter(query_filter, {})
    payload["categories"].append("mutated")
    payload["title"] = "Changed caller copy"
    assert passage.categories == ("Machine learning",)
    assert passage.title == "Attention fixture"


def test_substituted_passage_source_link_fails_cross_record_validation() -> None:
    passage = load_record(EXAMPLES / "passage.json", Passage)
    document = load_record(EXAMPLES / "canonical_document.json", CanonicalDocument)
    moved = Passage.model_validate({**passage.model_dump(), "title": "Incorrect inherited title"})
    with pytest.raises(ValueError, match="title"):
        validate_passage_document(moved, document)


def test_importing_core_contracts_never_imports_models_or_database_clients() -> None:
    program = """
import sys
import wikivector.contracts, wikivector.config, wikivector.identity, wikivector.filters
assert not {'torch', 'transformers', 'huggingface_hub', 'psycopg', 'qdrant_client'} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", program], cwd=ROOT, check=True)
