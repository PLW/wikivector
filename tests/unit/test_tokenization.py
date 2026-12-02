"""Local synthetic tokenizer files exercise the adapter without downloads."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer as NativeTokenizer
from tokenizers import models, normalizers, pre_tokenizers, processors

from wikivector.embedding.tokenization import (
    REQUIRED_TOKENIZER_FILES,
    PinnedTokenizer,
    TokenizationError,
    TokenizerCacheError,
    tokenizer_manifest_path,
    tokenizer_snapshot_path,
    validate_offsets,
    validate_token_ids,
)

REPOSITORY = "wikivector/synthetic-wordlevel"
REVISION = "a" * 40


def _cache(tmp_path: Path, *, tokenizer_limit=512, model_limit=512) -> tuple[Path, Path]:
    snapshot = tokenizer_snapshot_path(tmp_path, REPOSITORY, REVISION)
    snapshot.mkdir(parents=True)
    vocabulary = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3, "cafe": 4, "β": 5}
    backend = NativeTokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.normalizer = normalizers.BertNormalizer(lowercase=True)
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    # Deliberately dangerous saved settings must be overridden by the adapter.
    backend.enable_truncation(max_length=4)
    backend.enable_padding(length=8)
    backend.save(str(snapshot / "tokenizer.json"))
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": tokenizer_limit})
    )
    (snapshot / "config.json").write_text(json.dumps({"max_position_embeddings": model_limit}))
    (snapshot / "special_tokens_map.json").write_text(json.dumps({"unk_token": "[UNK]"}))
    (snapshot / "vocab.txt").write_text("\n".join(vocabulary))
    manifest = tokenizer_manifest_path(tmp_path, REPOSITORY, REVISION)
    _write_manifest(manifest, snapshot)
    return snapshot, manifest


def _write_manifest(manifest: Path, snapshot: Path) -> None:
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "repository": REPOSITORY,
                "revision": REVISION,
                "files": [
                    {
                        "path": name,
                        "size_bytes": (snapshot / name).stat().st_size,
                        "sha256": hashlib.sha256((snapshot / name).read_bytes()).hexdigest(),
                    }
                    for name in REQUIRED_TOKENIZER_FILES
                ],
            }
        )
    )


def _load(root: Path) -> PinnedTokenizer:
    return PinnedTokenizer.from_cache(root, repository=REPOSITORY, revision=REVISION)


def test_saved_truncation_and_padding_are_disabled(tmp_path):
    _cache(tmp_path)
    tokenizer = _load(tmp_path)
    assert tokenizer.repository == REPOSITORY and tokenizer.revision == REVISION
    assert tokenizer.model_max_length == 512
    assert tokenizer.encode("a", add_special_tokens=True) == (1, 3, 2)
    assert tokenizer.encode("a a a a a", add_special_tokens=True) == (1, 3, 3, 3, 3, 3, 2)
    assert len(tokenizer.encode("a " * 600, add_special_tokens=True)) == 602


@pytest.mark.parametrize("changed_setting", ["padding", "truncation"])
def test_later_backend_changes_cannot_silently_remove_or_pad_tokens(tmp_path, changed_setting):
    _cache(tmp_path)
    tokenizer = _load(tmp_path)
    if changed_setting == "truncation":
        tokenizer._backend.enable_truncation(max_length=4)
    else:
        tokenizer._backend.enable_padding(length=16)
    with pytest.raises(TokenizationError, match="must remain disabled"):
        tokenizer.encode("a " * 20, add_special_tokens=True)
    with pytest.raises(TokenizationError, match="must remain disabled"):
        tokenizer.offsets("a " * 20)


def test_unicode_offsets_point_into_original_text(tmp_path):
    _cache(tmp_path)
    tokenizer = _load(tmp_path)
    text = "Café β 😀"
    offsets = tokenizer.offsets(text)
    assert offsets == ((0, 4), (5, 6), (7, 8))
    assert tuple(text[start:end] for start, end in offsets) == ("Café", "β", "😀")
    assert tokenizer.encode(text) == (4, 5, 0)


@pytest.mark.parametrize(
    "tokenizer_limit,model_limit,expected", [(1024, 512, 512), (512, 384, 384)]
)
def test_actual_capacity_is_bounded_by_both_configs(
    tmp_path, tokenizer_limit, model_limit, expected
):
    _cache(tmp_path, tokenizer_limit=tokenizer_limit, model_limit=model_limit)
    tokenizer = _load(tmp_path)
    assert tokenizer.model_max_length == expected
    assert tokenizer.tokenizer_max_length == tokenizer_limit
    assert tokenizer.model_position_capacity == model_limit


def test_missing_cache_fails_without_downloading(tmp_path):
    with pytest.raises(TokenizerCacheError, match="no download was attempted"):
        _load(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["missing", "same_size_corruption", "changed_size"])
def test_manifest_detects_missing_or_changed_files(tmp_path, change):
    snapshot, _ = _cache(tmp_path)
    target = snapshot / "vocab.txt"
    if change == "missing":
        target.unlink()
    elif change == "same_size_corruption":
        data = target.read_bytes()
        target.write_bytes(b"X" + data[1:])
    else:
        target.write_bytes(b"extra" + target.read_bytes())
    with pytest.raises(TokenizerCacheError, match="tokenizer file"):
        _load(tmp_path)


@pytest.mark.parametrize("change", ["revision", "duplicate", "missing", "extra", "unsafe_path"])
def test_manifest_identity_and_file_set_are_strict(tmp_path, change):
    _, manifest = _cache(tmp_path)
    data = json.loads(manifest.read_text())
    if change == "revision":
        data["revision"] = "b" * 40
    elif change == "duplicate":
        data["files"].append(data["files"][0])
    elif change == "missing":
        data["files"].pop()
    elif change == "extra":
        data["files"].append({**data["files"][0], "path": "model.safetensors"})
    else:
        data["files"][0]["path"] = "../config.json"
    manifest.write_text(json.dumps(data))
    with pytest.raises(TokenizerCacheError):
        _load(tmp_path)


@pytest.mark.parametrize("value", [None, True, 0, -1, "512", 512.0, 10**30])
def test_capacity_requires_a_finite_positive_integer(tmp_path, value):
    _cache(tmp_path, tokenizer_limit=value)
    with pytest.raises(TokenizerCacheError, match="finite positive integer"):
        _load(tmp_path)


def test_ambiguous_metadata_json_is_rejected(tmp_path):
    snapshot, manifest = _cache(tmp_path)
    (snapshot / "tokenizer_config.json").write_text(
        '{"model_max_length":512,"model_max_length":16}'
    )
    _write_manifest(manifest, snapshot)
    with pytest.raises(TokenizerCacheError, match="duplicate JSON key"):
        _load(tmp_path)


def test_bad_native_tokenizer_has_a_clear_cache_error(tmp_path):
    snapshot, manifest = _cache(tmp_path)
    (snapshot / "tokenizer.json").write_text("{}")
    _write_manifest(manifest, snapshot)
    with pytest.raises(TokenizerCacheError, match="invalid tokenizer.json"):
        _load(tmp_path)


def test_cache_path_rejects_unpinned_or_filesystem_identifiers(tmp_path):
    for repository, revision in [("../escape", REVISION), (REPOSITORY, "main")]:
        with pytest.raises(ValueError):
            tokenizer_snapshot_path(tmp_path, repository, revision)


@pytest.mark.parametrize("offsets", [((0, 0),), ((0, 4),), ((-1, 1),), ((1, 2), (0, 1))])
def test_invalid_offsets_are_rejected(offsets):
    with pytest.raises(TokenizationError, match="Unicode spans"):
        validate_offsets("abc", offsets)


def test_duplicate_offsets_are_allowed_for_multi_token_unicode_characters():
    assert validate_offsets("😀", ((0, 1), (0, 1))) == ((0, 1), (0, 1))


@pytest.mark.parametrize("values", [(True,), (-1,), (1.2,), ("1",)])
def test_invalid_token_ids_are_rejected(values):
    with pytest.raises(TokenizationError):
        validate_token_ids(values)


def test_cached_adapter_does_not_import_torch_transformers_or_hub(tmp_path):
    _cache(tmp_path)
    script = (
        "import sys; from wikivector.embedding.tokenization import PinnedTokenizer; "
        "PinnedTokenizer.from_cache(sys.argv[1], repository=sys.argv[2], revision=sys.argv[3]); "
        "assert not {'torch', 'transformers', 'huggingface_hub'}.intersection(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), REPOSITORY, REVISION],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
