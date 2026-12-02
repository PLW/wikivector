"""The reviewed Phase 2 gate is offline, strict, and read-only by default."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_gate():
    specification = importlib.util.spec_from_file_location(
        "phase2_examples_unit_gate", ROOT / "scripts/phase2_examples.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def copy_examples(root: Path) -> None:
    shutil.copytree(ROOT / "examples/phase2", root / "examples/phase2")
    shutil.copytree(ROOT / "schemas/phase2/v1", root / "schemas/phase2/v1")


def refresh_catalog(root: Path, path: str, *, schema: bool = False) -> None:
    catalog_path = root / "examples/phase2/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    parent = root / ("schemas/phase2/v1" if schema else "examples/phase2")
    raw = (parent / path).read_bytes()
    for item in catalog["schemas" if schema else "artifacts"]:
        if item["path"] == path:
            item["sha256"] = hashlib.sha256(raw).hexdigest()
            item["size_bytes"] = len(raw)
            break
    else:
        raise AssertionError("test artifact is absent from catalog")
    catalog_path.write_text(json.dumps(catalog))


def test_reviewed_examples_round_trip_and_cover_all_eligible_material_offline():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/phase2_examples.py")],
        cwd=ROOT,
        env={**os.environ, "WV_TOKENIZER_CACHE": "/missing/on-purpose", "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "status": "pass",
        "documents": 2,
        "passages": 6,
        "covered_blocks": 12,
        "json_records": 18,
        "verified_artifacts": 18,
        "schemas": 29,
        "actual_tokenizer_checked": False,
        "downloads_attempted": False,
    }


def test_default_gate_imports_no_tokenizer_backend_model_hub_or_database():
    program = """
import runpy
import sys
from pathlib import Path
gate = runpy.run_path(sys.argv[1], run_name="phase2_offline_gate")
gate["check_examples"](Path(sys.argv[2]))
assert not {"tokenizers", "torch", "transformers", "huggingface_hub", "psycopg", "qdrant_client"} & set(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(ROOT / "scripts/phase2_examples.py"), str(ROOT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_gate_does_not_write_any_example_or_schema(tmp_path):
    copy_examples(tmp_path)
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert load_gate().check_examples(tmp_path)["status"] == "pass"
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_missing_or_changed_artifact_is_a_gate_failure(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/attention.wiki"
    target.write_bytes(target.read_bytes() + b"Changed source")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_gate().check_examples(tmp_path)


def test_duplicate_json_keys_are_rejected_even_with_an_updated_checksum(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/parser_spec.json"
    target.write_text(
        target.read_text().replace(
            '"schema_version": 1,', '"schema_version": 1, "schema_version": 1,'
        )
    )
    refresh_catalog(tmp_path, target.name)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        load_gate().check_examples(tmp_path)


@pytest.mark.parametrize("change", ["omit", "model"])
def test_catalog_cannot_omit_artifacts_or_substitute_model_types(tmp_path, change):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/catalog.json"
    catalog = json.loads(target.read_text())
    if change == "omit":
        catalog["artifacts"] = []
    else:
        catalog["artifacts"][0]["model_type"] = "SourceSnapshot"
    target.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="artifact/model set"):
        load_gate().check_examples(tmp_path)


def test_schema_parity_is_checked_after_integrity_validation(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "schemas/phase2/v1/InputPolicy.schema.json"
    schema = json.loads(target.read_text())
    schema["properties"]["metadata_max_tokens"]["default"] = 95
    target.write_text(json.dumps(schema))
    refresh_catalog(tmp_path, target.name, schema=True)
    with pytest.raises(ValueError, match="schema differs"):
        load_gate().check_examples(tmp_path)


def test_source_reparse_rejects_a_changed_parser_record(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/parser_spec.json"
    policy = json.loads(target.read_text())
    policy["text_normalization"] = "verbatim"
    target.write_text(json.dumps(policy))
    refresh_catalog(tmp_path, target.name)
    with pytest.raises(ValueError, match="default parser/input/chunking policies"):
        load_gate().check_examples(tmp_path)


def test_review_oracle_catches_changed_recorded_token_counts(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/attention.chunked.json"
    chunked = json.loads(target.read_text())
    prepared = chunked["passages"][0]["embedding_input"]
    prepared["input_ids"].append(100)
    prepared["token_count"] += 1
    target.write_text(json.dumps(chunked))
    refresh_catalog(tmp_path, target.name)
    with pytest.raises(ValueError, match="reviewed passage span/text/token counts"):
        load_gate().check_examples(tmp_path)


def test_review_oracle_catches_changed_metadata_text(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/attention.chunked.json"
    chunked = json.loads(target.read_text())
    prepared = chunked["passages"][0]["embedding_input"]
    prepared["metadata"] = prepared["metadata"].replace("Attention", "Unrelated")
    prepared["text"] = "passage: " + prepared["metadata"] + prepared["content"]
    target.write_text(json.dumps(chunked))
    refresh_catalog(tmp_path, target.name)
    with pytest.raises(ValueError, match="reviewed passage span/text/token counts"):
        load_gate().check_examples(tmp_path)


def test_source_span_tampering_cannot_round_trip_as_valid_provenance(tmp_path):
    copy_examples(tmp_path)
    target = tmp_path / "examples/phase2/harbor.parsed.json"
    parsed = json.loads(target.read_text())
    parsed["blocks"][0]["source_spans"][0]["text"] = (
        "X" + parsed["blocks"][0]["source_spans"][0]["text"][1:]
    )
    target.write_text(json.dumps(parsed))
    refresh_catalog(tmp_path, target.name)
    with pytest.raises(ValueError, match="raw source span does not reconstruct"):
        load_gate().check_examples(tmp_path)


def test_explicit_regeneration_requires_an_explicit_cache_before_any_write(
    tmp_path, monkeypatch, capsys
):
    copy_examples(tmp_path)
    monkeypatch.delenv("WV_TOKENIZER_CACHE", raising=False)
    before = (tmp_path / "examples/phase2/catalog.json").read_bytes()
    assert load_gate().main(["--root", str(tmp_path), "--write"]) == 1
    assert "requires --cache-dir or WV_TOKENIZER_CACHE" in capsys.readouterr().err
    assert (tmp_path / "examples/phase2/catalog.json").read_bytes() == before
