"""Re-tokenize and reconstruct the reviewed example passages with cached E5."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from wikivector.embedding.input import EmbeddingInputBuilder
from wikivector.embedding.tokenization import PinnedTokenizer

pytestmark = [pytest.mark.integration, pytest.mark.model]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def gate():
    specification = importlib.util.spec_from_file_location(
        "phase2_examples_real_gate", ROOT / "scripts/phase2_examples.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cache():
    path = os.environ.get("WV_TOKENIZER_CACHE")
    if not path:
        pytest.fail(
            "Set WV_TOKENIZER_CACHE after the explicit tokenizer-fetch step; this gate never downloads."
        )
    return Path(path)


@pytest.fixture(scope="module")
def builder(cache):
    return EmbeddingInputBuilder(PinnedTokenizer.from_cache(cache))


def _copy(root):
    shutil.copytree(ROOT / "examples/phase2", root / "examples/phase2")
    shutil.copytree(ROOT / "schemas/phase2/v1", root / "schemas/phase2/v1")


def test_reviewed_passages_rebuild_exactly_with_the_actual_tokenizer(gate, builder):
    report = gate.check_examples(ROOT, builder=builder)
    assert report["actual_tokenizer_checked"] is True
    assert report["documents"] == 2 and report["passages"] == 6
    assert report["covered_blocks"] == 12 and report["downloads_attempted"] is False


def test_explicit_regeneration_preserves_review_inputs_and_is_reproducible(gate, cache, tmp_path):
    _copy(tmp_path)
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    gate.write_examples(tmp_path, cache)
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert before == after


def test_actual_tokenizer_detects_changed_ids_despite_a_new_integrity_receipt(
    gate, builder, tmp_path
):
    _copy(tmp_path)
    target = tmp_path / "examples/phase2/attention.chunked.json"
    document = json.loads(target.read_text())
    document["passages"][0]["embedding_input"]["input_ids"][3] = 100
    target.write_text(json.dumps(document))
    catalog_path = tmp_path / "examples/phase2/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    raw = target.read_bytes()
    for item in catalog["artifacts"]:
        if item["path"] == target.name:
            item["sha256"] = hashlib.sha256(raw).hexdigest()
            item["size_bytes"] = len(raw)
    catalog_path.write_text(json.dumps(catalog))
    # A regenerated checksum is not proof of correct tokenization. This check
    # uses the real cached tokenizer, beyond the offline structural/count gate.
    with pytest.raises(ValueError, match="prepared input does not match"):
        gate.check_examples(tmp_path, builder=builder)
