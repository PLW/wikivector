"""Offline model cache integrity with tiny synthetic files, never real weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer as NativeTokenizer
from tokenizers import models, pre_tokenizers, processors

from wikivector.embedding.cache import (
    REQUIRED_MODEL_FILES,
    ModelCacheError,
    ModelCacheManifest,
    model_manifest_path,
    record_model_cache,
    verify_model_cache,
)
from wikivector.embedding.tokenization import (
    E5_REPOSITORY,
    E5_REVISION,
    tokenizer_manifest_path,
    tokenizer_snapshot_path,
)


def prepare(root: Path):
    snapshot = tokenizer_snapshot_path(root, E5_REPOSITORY, E5_REVISION)
    snapshot.mkdir(parents=True)
    vocabulary = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "alpha": 3}
    backend = NativeTokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    backend.save(str(snapshot / "tokenizer.json"))
    (snapshot / "config.json").write_text(json.dumps({"max_position_embeddings": 512}))
    (snapshot / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 512}))
    (snapshot / "special_tokens_map.json").write_text(json.dumps({"unk_token": "[UNK]"}))
    (snapshot / "vocab.txt").write_text("\n".join(vocabulary))
    (snapshot / "model.safetensors").write_bytes(b"controlled-cache-bytes-not-a-model")
    return snapshot


def test_record_and_verify_both_receipts_and_exact_files(tmp_path):
    snapshot = prepare(tmp_path)
    receipt = record_model_cache(tmp_path)
    verified = verify_model_cache(tmp_path)
    assert receipt == verified.manifest
    assert verified.snapshot_path == snapshot
    assert verified.tokenizer.encode("alpha", add_special_tokens=True) == (1, 3, 2)
    assert tuple(item.path for item in receipt.files) == REQUIRED_MODEL_FILES
    for item in receipt.files:
        assert item.size_bytes == (snapshot / item.path).stat().st_size
    assert model_manifest_path(tmp_path, E5_REPOSITORY, E5_REVISION).is_file()
    assert tokenizer_manifest_path(tmp_path, E5_REPOSITORY, E5_REVISION).is_file()


@pytest.mark.parametrize("filename", REQUIRED_MODEL_FILES)
def test_every_file_checksum_is_required_even_with_unchanged_size(tmp_path, filename):
    snapshot = prepare(tmp_path)
    record_model_cache(tmp_path)
    path = snapshot / filename
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ModelCacheError, match="checksum"):
        verify_model_cache(tmp_path)


@pytest.mark.parametrize("filename", REQUIRED_MODEL_FILES)
def test_every_file_must_exist_and_be_nonempty(tmp_path, filename):
    snapshot = prepare(tmp_path)
    record_model_cache(tmp_path)
    (snapshot / filename).write_bytes(b"")
    with pytest.raises(ModelCacheError, match="missing or empty"):
        verify_model_cache(tmp_path)


@pytest.mark.parametrize("receipt_kind", ["model", "tokenizer"])
def test_missing_receipt_is_an_explicit_fetch_failure(tmp_path, receipt_kind):
    prepare(tmp_path)
    record_model_cache(tmp_path)
    path = (model_manifest_path if receipt_kind == "model" else tokenizer_manifest_path)(
        tmp_path, E5_REPOSITORY, E5_REVISION
    )
    path.unlink()
    with pytest.raises(ModelCacheError, match="model-fetch"):
        verify_model_cache(tmp_path)


def test_matching_bytes_do_not_hide_a_conflicting_tokenizer_receipt(tmp_path):
    prepare(tmp_path)
    record_model_cache(tmp_path)
    path = tokenizer_manifest_path(tmp_path, E5_REPOSITORY, E5_REVISION)
    value = json.loads(path.read_text())
    value["files"][0]["sha256"] = "b" * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ModelCacheError, match="receipts disagree"):
        verify_model_cache(tmp_path)


@pytest.mark.parametrize("field,value", [("repository", "elsewhere/model"), ("revision", "a" * 40)])
def test_model_identity_mismatch_fails(tmp_path, field, value):
    prepare(tmp_path)
    record_model_cache(tmp_path)
    path = model_manifest_path(tmp_path, E5_REPOSITORY, E5_REVISION)
    document = json.loads(path.read_text())
    document[field] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ModelCacheError, match="repository/revision"):
        verify_model_cache(tmp_path)


def test_duplicate_json_key_in_receipt_is_rejected(tmp_path):
    prepare(tmp_path)
    record_model_cache(tmp_path)
    path = model_manifest_path(tmp_path, E5_REPOSITORY, E5_REVISION)
    text = path.read_text()
    path.write_text(text.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'))
    with pytest.raises(ModelCacheError, match="[Dd]uplicate"):
        verify_model_cache(tmp_path)


@pytest.mark.parametrize("mutation", ["duplicate", "omit", "traversal", "additional"])
def test_manifest_accepts_exactly_six_supported_files(tmp_path, mutation):
    prepare(tmp_path)
    original = record_model_cache(tmp_path).model_dump(mode="json")
    if mutation == "duplicate":
        original["files"][1] = original["files"][0]
    elif mutation == "omit":
        original["files"].pop()
    elif mutation == "traversal":
        original["files"][0]["path"] = "../secret"
    else:
        original["files"].append({**original["files"][0], "path": "other"})
    with pytest.raises(ValueError, match="six required"):
        ModelCacheManifest.model_validate_json(json.dumps(original))


def test_receipt_verification_does_not_modify_cache(tmp_path):
    prepare(tmp_path)
    record_model_cache(tmp_path)
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    verify_model_cache(tmp_path)
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert before == after


def test_recording_invalid_tokenizer_never_publishes_model_success(tmp_path):
    snapshot = prepare(tmp_path)
    (snapshot / "tokenizer.json").write_bytes(b"not valid tokenizer JSON")
    with pytest.raises(ValueError, match="invalid tokenizer"):
        record_model_cache(tmp_path)
    assert not model_manifest_path(tmp_path, E5_REPOSITORY, E5_REVISION).exists()
