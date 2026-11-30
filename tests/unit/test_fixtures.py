"""Validate bundled test data, not the future production retrieval algorithm."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.fakes import FakeEncoder

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"


def read_json(relative: str) -> Any:
    return json.loads((FIXTURES / relative).read_text(encoding="utf-8"))


def test_manifest_covers_all_payloads_with_valid_checksums() -> None:
    manifest = read_json("manifest.json")
    assert manifest["schema_version"] == 1
    groups: set[str] = set()
    paths: set[str] = set()
    for entry in manifest["fixtures"]:
        assert entry["path"] not in paths
        paths.add(entry["path"])
        path = (FIXTURES / entry["path"]).resolve()
        assert path.is_relative_to(FIXTURES.resolve())
        data = path.read_bytes()
        assert len(data) == entry["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        data.decode("utf-8")
        groups.add(entry["group"])
    assert groups == {"hand_authored", "wikipedia", "vector_oracle"}
    payloads = {
        p.relative_to(FIXTURES).as_posix()
        for folder in ("hand_authored", "wikipedia", "vectors")
        for p in (FIXTURES / folder).iterdir()
        if p.is_file()
    }
    assert paths == payloads


def test_real_snapshots_have_revision_provenance_and_a_control() -> None:
    entries = [e for e in read_json("manifest.json")["fixtures"] if e["group"] == "wikipedia"]
    assert len(entries) == 4
    assert {e["topic_role"] for e in entries} == {"related-example", "unrelated-control"}
    for entry in entries:
        source = entry["provenance"]
        assert entry["coverage"] == "complete-main-slot-wikitext"
        assert source["page_id"] > 0 and source["revision_id"] > 0
        assert source["permalink"].endswith(f"oldid={source['revision_id']}")
        assert source["revision_timestamp"].endswith("Z")
        assert source["license"] == "CC-BY-SA-4.0"
        assert source["attribution"].startswith("Wikipedia contributors")
        assert "action=history" in source["history_url"]
        assert source["retrieved_at"]


def test_hand_authored_exact_source_spans_are_consistent() -> None:
    expected = read_json("hand_authored/expected.json")
    assert expected["source_offset_unit"] == "unicode-codepoints"
    attention = expected["cases"][0]
    raw = (FIXTURES / attention["input"]).read_text(encoding="utf-8")
    for span in attention["source_spans"]:
        assert raw[span["start"] : span["end"]] == span["raw"]
    assert {s["kind"] for s in attention["source_spans"]} == {
        "inline-math",
        "display-math",
        "unsupported-template",
        "wikilink",
    }
    assert len(attention["table"]["rows"]) == 3


def test_oracle_has_unit_vectors_and_hand_stated_membership() -> None:
    oracle = read_json("vectors/oracle.json")
    assert oracle["comparison"] == ">=" and oracle["combination"] == "union"
    rows = oracle["rows"]
    queries = {q["query_id"]: q["vector"] for q in oracle["queries"]}
    for vector in [r["vector"] for r in rows] + list(queries.values()):
        assert len(vector) == oracle["dimension"]
        assert math.isclose(sum(x * x for x in vector), 1.0)
    for case in oracle["cases"]:
        selected: set[str] = set()
        for qid, threshold in case["thresholds"].items():
            actual = [
                row["passage_id"]
                for row in rows
                if sum(a * b for a, b in zip(row["vector"], queries[qid], strict=True)) >= threshold
            ]
            assert actual == case["expected_per_query"][qid]
            selected.update(actual)
        ordered = [row["passage_id"] for row in rows if row["passage_id"] in selected]
        assert ordered == case["expected_passages"]
        documents = list(
            dict.fromkeys(row["document_id"] for row in rows if row["passage_id"] in selected)
        )
        assert documents == case["expected_documents"]


def test_fake_encoder_is_finite_normalized_and_batch_stable() -> None:
    encoder = FakeEncoder(dimension=7)
    texts = ["attention", "Café", "", "attention"]
    vectors = encoder.encode(texts)
    assert vectors.dtype == np.float32
    assert vectors.shape == (4, 7)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(vectors[0], vectors[3])
    np.testing.assert_array_equal(vectors[:2], encoder.encode(texts[:2]))
    assert encoder.encode([]).shape == (0, 7)
    assert not np.array_equal(encoder.encode_queries(["x"]), encoder.encode_passages(["x"]))
    with pytest.raises(ValueError, match="at least 2"):
        FakeEncoder(dimension=1)


def test_fake_encoder_is_stable_across_python_hash_seeds() -> None:
    code = (
        "import hashlib; from tests.fakes import FakeEncoder; "
        "print(hashlib.sha256(FakeEncoder().encode(['attention', 'Café']).tobytes()).hexdigest())"
    )
    digests = [
        subprocess.check_output(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
            text=True,
        ).strip()
        for seed in ("1", "29")
    ]
    assert digests[0] == digests[1]


def test_offline_verifier_detects_corruption_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location(
        "fixture_fetch", ROOT / "scripts" / "fetch_wikipedia_fixtures.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("offline fixture verification attempted network access")

    monkeypatch.setattr(module, "urlopen", forbidden)
    local = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, local)
    monkeypatch.setattr(
        sys, "argv", ["verify", "--verify-only", "--manifest", str(local / "manifest.json")]
    )
    assert module.main() == 0
    (local / "wikipedia" / "harbor.wiki").write_text("corrupt", encoding="utf-8")
    assert module.main() == 1
    assert "mismatch" in capsys.readouterr().err
