"""Controlled E5 plumbing without Torch, weights, network, or semantic claims."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.tokenization_fakes import CodepointTokenizer
from wikivector.embedding import e5
from wikivector.embedding.cache import ModelCacheManifest
from wikivector.embedding.e5 import E5Encoder, EncoderError, e5_specification
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, InputTooLongError
from wikivector.embedding.tokenization import (
    E5_REPOSITORY,
    E5_REVISION,
    TokenizerCacheFile,
)


@dataclass
class ControlledBackend:
    vocabulary_size: int = 1_200_001
    pad_token_id: int = 0
    calls: list = field(default_factory=list)
    broken: str | None = None

    def encode_batch(self, ids, masks):
        self.calls.append((ids.copy(), masks.copy()))
        result = np.zeros((len(ids), 768), dtype=np.float32)
        for index, (row, mask) in enumerate(zip(ids, masks, strict=True)):
            # A hand-controlled basis choice makes order visible. This is not an
            # approximation of real E5 and is never exposed as semantic evidence.
            result[index, int(row[mask == 1].sum()) % 768] = 1.0
        if self.broken == "shape":
            return result[:, :-1]
        if self.broken == "dtype":
            return result.astype(np.float64)
        if self.broken == "nan":
            result[0, 0] = np.nan
        if self.broken == "inf":
            result[0, 0] = np.inf
        if self.broken == "zero":
            result[0] = 0
        if self.broken == "norm":
            result[0] *= 2
        return result

    def execution_report(self):
        return {"backend": "unit-controlled", "device": "cpu", "forward_batches": len(self.calls)}


def model_manifest():
    return ModelCacheManifest(
        repository=E5_REPOSITORY,
        revision=E5_REVISION,
        files=tuple(
            TokenizerCacheFile(path=name, size_bytes=1, sha256="a" * 64)
            for name in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
                "model.safetensors",
            )
        ),
    )


def make_encoder(*, batch_size=2, backend=None, policy=None, tokenizer=None):
    tokenizer = tokenizer or CodepointTokenizer(repository=E5_REPOSITORY, revision=E5_REVISION)
    backend = backend or ControlledBackend()
    return E5Encoder(
        builder=EmbeddingInputBuilder(tokenizer, policy),
        backend=backend,
        model_manifest=model_manifest(),
        batch_size=batch_size,
    ), backend


def test_e5_module_import_and_specification_do_not_import_model_libraries():
    code = """
import sys
from wikivector.embedding.e5 import e5_specification
from wikivector.embedding.cache import ModelCacheManifest
spec = e5_specification()
assert spec.dimension == 768
assert not {'torch','transformers','huggingface_hub'} & set(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_exact_baseline_specification_and_custom_metadata_identity():
    default = e5_specification()
    assert default.dimension == 768
    assert default.model_repository == default.tokenizer_repository == E5_REPOSITORY
    assert default.model_revision == default.tokenizer_revision == E5_REVISION
    assert default.compute_dtype == default.vector_dtype == "float32"
    assert default.pooling == "mean" and default.normalize is True
    assert default.input.max_tokens == 512 and default.input.truncation == "reject"
    alternate = e5_specification(InputPolicy(include_title=False))
    assert alternate.embedding_space_id != default.embedding_space_id
    assert default == e5_specification()


@pytest.mark.parametrize(
    "policy",
    [InputPolicy(query_prefix=""), InputPolicy(passage_prefix="p: "), InputPolicy(max_tokens=513)],
)
def test_incompatible_policy_rejected(policy):
    with pytest.raises(EncoderError):
        e5_specification(policy)


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_batch_size(size):
    with pytest.raises(EncoderError, match="positive integer"):
        make_encoder(batch_size=size)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "cuda:0"},
        {"device": "mps"},
        {"batch_size": 0},
        {"cpu_threads": 0},
        {"cpu_threads": True},
        {"cpu_threads": 257},
    ],
)
def test_invalid_execution_settings_fail_before_cache_or_import(monkeypatch, kwargs):
    monkeypatch.setattr(
        e5, "verify_model_cache", lambda *_: pytest.fail("cache must not be opened")
    )
    with pytest.raises(EncoderError):
        E5Encoder.from_cache("missing", **kwargs)


def test_one_model_load_and_shared_space_across_devices(monkeypatch):
    tokenizer = CodepointTokenizer(repository=E5_REPOSITORY, revision=E5_REVISION)
    verified = SimpleNamespace(
        tokenizer=tokenizer, snapshot_path=Path("/fake"), manifest=model_manifest()
    )
    monkeypatch.setattr(e5, "verify_model_cache", lambda *_: verified)
    loaded = []

    def loader(path, **kwargs):
        backend = ControlledBackend()
        loaded.append((path, kwargs, backend))
        return backend

    monkeypatch.setattr(e5, "_load_backend", loader)
    cpu = E5Encoder.from_cache("/fake", batch_size=2, cpu_threads=3)
    gpu = E5Encoder.from_cache("/fake", device="cuda", batch_size=5)
    assert cpu.specification == gpu.specification
    assert len(loaded) == 2
    cpu.encode(["query: alpha", "query: beta", "query: gamma"])
    cpu.encode(["query: delta"])
    assert len(loaded) == 2
    assert len(loaded[0][2].calls) == 3
    assert loaded[0][1] == {"device": "cpu", "cpu_threads": 3}
    assert loaded[1][1] == {"device": "cuda", "cpu_threads": None}


def test_length_bucketing_restores_order_and_pads_only_after_content():
    encoder, backend = make_encoder(batch_size=2)
    texts = ["query: long token sequence", "query: a", "query: bb", "query: z"]
    actual = encoder.encode(texts)
    token_rows = [encoder.builder.tokenizer.encode(text, add_special_tokens=True) for text in texts]
    expected = np.zeros((len(texts), 768), dtype=np.float32)
    for row, ids in enumerate(token_rows):
        expected[row, sum(ids) % 768] = 1
    np.testing.assert_array_equal(actual, expected)
    assert actual.flags.c_contiguous
    assert [int(mask.sum()) for _, masks in backend.calls for mask in masks] == sorted(
        map(len, token_rows)
    )
    received = [
        tuple(ids[mask == 1])
        for matrix, masks in backend.calls
        for ids, mask in zip(matrix, masks, strict=True)
    ]
    assert received == [token_rows[i] for i in (1, 3, 2, 0)]
    for ids, mask in backend.calls:
        assert np.all(ids[mask == 0] == backend.pad_token_id)
        assert ids.dtype == mask.dtype == np.dtype("int64")


@pytest.mark.parametrize("batch_size", [1, 2, 5, 16])
def test_bucket_sizes_preserve_controlled_values(batch_size):
    encoder, _ = make_encoder(batch_size=batch_size)
    texts = ["query: x", "passage: alpha beta", "query: xyz", "passage: z"]
    solo, _ = make_encoder(batch_size=1)
    np.testing.assert_array_equal(encoder.encode(texts), solo.encode(texts))


def test_prepared_input_is_consumed_without_prefix_duplication():
    encoder, backend = make_encoder()
    prepared = encoder.builder.render_passage("Body.", title="Title", section_path=("Section",))
    vectors = encoder.encode_prepared([prepared])
    assert vectors.shape == (1, 768)
    ids, mask = backend.calls[0]
    assert tuple(ids[0]) == prepared.input_ids
    assert np.all(mask == 1)
    assert prepared.text.startswith("passage: Title: Title\n")
    assert prepared.text.count("passage: ") == 1
    np.testing.assert_array_equal(vectors, encoder.encode([prepared.text]))


def test_invalid_prepared_audit_rejected_before_inference():
    encoder, backend = make_encoder()
    item = encoder.builder.render_query("alpha")
    forged = item.model_copy(update={"input_ids": (1, 2), "token_count": 2})
    with pytest.raises(ValueError, match="does not match"):
        encoder.encode_prepared([forged])
    assert backend.calls == []


def test_all_inputs_validated_before_any_inference_and_no_truncation():
    encoder, backend = make_encoder(batch_size=1)
    exact = "query: " + "a" * 503  # 510 codepoints plus two fake special tokens.
    assert len(encoder.builder.tokenizer.encode(exact, add_special_tokens=True)) == 512
    assert encoder.encode([exact]).shape == (1, 768)
    backend.calls.clear()
    with pytest.raises(InputTooLongError, match="Split query phrases explicitly"):
        encoder.encode(["query: accepted", exact + "a"])
    assert backend.calls == []


@pytest.mark.parametrize("text", ["hello", "query:", "query: ", "passage: \n", 3, None])
def test_unrendered_or_empty_input_rejected(text):
    encoder, backend = make_encoder()
    with pytest.raises(EncoderError):
        encoder.encode([text])
    assert backend.calls == []


def test_vocabulary_mismatch_rejected_before_model():
    backend = ControlledBackend(vocabulary_size=10)
    encoder, _ = make_encoder(backend=backend)
    with pytest.raises(EncoderError, match="vocabulary"):
        encoder.encode(["query: alpha"])
    assert backend.calls == []


@pytest.mark.parametrize("broken", ["shape", "dtype", "nan", "inf", "zero", "norm"])
def test_invalid_backend_outputs_fail(broken):
    encoder, _ = make_encoder(backend=ControlledBackend(broken=broken))
    with pytest.raises(ValueError):
        encoder.encode(["query: alpha"])


def test_empty_input_does_not_infer_and_report_is_json_safe():
    encoder, backend = make_encoder()
    empty = encoder.encode([])
    assert empty.shape == (0, 768) and empty.dtype == np.float32
    assert backend.calls == []
    assert encoder.encode_prepared([]).shape == (0, 768)
    report = encoder.execution_report()
    assert report["downloads_attempted"] is False
    assert report["embedding_space_id"] == encoder.specification.embedding_space_id
    assert report["length_bucketing"] == "stable-ascending-token-count-v1"
    json.dumps(report, allow_nan=False)


def test_wrong_tokenizer_identity_or_capacity_rejected():
    with pytest.raises(ValueError, match="tokenizer"):
        make_encoder(tokenizer=CodepointTokenizer())
    with pytest.raises(ValueError):
        make_encoder(
            tokenizer=CodepointTokenizer(
                repository=E5_REPOSITORY, revision=E5_REVISION, model_max_length=513
            )
        )
