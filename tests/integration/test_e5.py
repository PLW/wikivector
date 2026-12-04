"""Real pinned model gates, selected explicitly after model-fetch.

These tests never download assets. Missing caches or CUDA in an explicitly
selected gate are failures, not skips. Coordinate tolerances compare independent
executions; replay membership still uses exactly the stored query/passage bytes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from wikivector.embedding.e5 import (
    E5_OUTPUT_ATOL,
    E5_OUTPUT_RTOL,
    E5Encoder,
    EncoderError,
    e5_specification,
    masked_average_pool,
)
from wikivector.embedding.input import InputTooLongError
from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION

pytestmark = [pytest.mark.integration, pytest.mark.model]


def _cache():
    value = os.environ.get("WV_MODEL_CACHE") or os.environ.get("WV_TOKENIZER_CACHE")
    if not value:
        pytest.fail(
            "This explicit model gate requires WV_MODEL_CACHE. Run model-fetch first; "
            "test execution never downloads weights or tokenizer files."
        )
    return Path(value)


@pytest.fixture(scope="module")
def cpu_encoder():
    return E5Encoder.from_cache(_cache(), device="cpu", batch_size=3, cpu_threads=2)


@pytest.fixture(scope="module")
def cuda_encoder():
    return E5Encoder.from_cache(_cache(), device="cuda", batch_size=3, cpu_threads=2)


def _prepared(encoder):
    builder = encoder.builder
    return (
        builder.render_query("What is a transformer neural network?"),
        builder.render_passage(
            "A transformer uses attention to represent relationships between tokens.",
            title="Transformer (deep learning architecture)",
            section_path=("Architecture", "Attention"),
        ),
        builder.render_query("Probability theory and linear algebra"),
        builder.render_passage("A harbor shelters vessels.", title="Harbor"),
        builder.render_query("attention " * 80),
    )


def test_cached_real_dimensions_finiteness_norm_and_declared_spec(cpu_encoder):
    vectors = cpu_encoder.encode_prepared(_prepared(cpu_encoder))
    assert vectors.shape == (5, 768)
    assert vectors.dtype == np.float32 and vectors.flags.c_contiguous
    assert np.isfinite(vectors).all()
    assert np.all(np.abs(np.linalg.norm(vectors.astype(np.float64), axis=1) - 1) <= 1e-5)
    assert cpu_encoder.specification == e5_specification()
    assert cpu_encoder.model_manifest.repository == E5_REPOSITORY
    assert cpu_encoder.model_manifest.revision == E5_REVISION
    report = cpu_encoder.execution_report()
    assert report["device"] == "cpu"
    assert report["model_loads"] == 1 and report["forward_batches"] >= 2
    assert report["inference_mode"] is True and report["autocast"] is False
    assert report["tf32"] is False and report["downloads_attempted"] is False


def test_masked_pooling_has_hand_calculated_values_and_excludes_padding():
    import torch

    hidden = torch.tensor(
        [[[1, 3], [3, 5], [float("nan"), float("inf")]], [[9, 12], [1e20, -1e20], [-5, -6]]],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.int64)
    pooled = masked_average_pool(hidden, mask)
    torch.testing.assert_close(
        pooled, torch.tensor([[2, 4], [9, 12]], dtype=torch.float32), rtol=0, atol=0
    )
    with pytest.raises(EncoderError, match="empty token"):
        masked_average_pool(hidden, torch.zeros_like(mask))
    with pytest.raises(EncoderError, match="zeros and ones"):
        masked_average_pool(hidden, torch.full_like(mask, 2))
    with pytest.raises(EncoderError, match="finite"):
        masked_average_pool(hidden, torch.ones_like(mask))


def test_actual_input_tokens_match_independent_hf_adapter_and_pooling(cpu_encoder):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(cpu_encoder.builder.tokenizer.snapshot_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    prepared = _prepared(cpu_encoder)[:3]
    rendered = [item.text for item in prepared]
    tokens = tokenizer(rendered, padding=True, truncation=False, return_tensors="pt")
    for row, item in enumerate(prepared):
        mask = tokens["attention_mask"][row].bool()
        assert tuple(tokens["input_ids"][row][mask].tolist()) == item.input_ids
        assert item.token_count <= 512
        assert item.text.startswith(item.role + ": ")
        assert item.text.count(item.role + ": ") == 1
    # Reuse the already loaded weights. Independent padding/tokenization and an
    # explicit valid-token slice provide a second path through the documented E5
    # formula, without calling the adapter's pooling helper or normalization.
    backend = cpu_encoder._backend
    with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
        states = backend._model(**tokens).last_hidden_state
        means = torch.stack(
            [states[i][tokens["attention_mask"][i].bool()].mean(0) for i in range(len(prepared))]
        )
        expected = means / torch.sqrt((means * means).sum(1, keepdim=True))
    actual = cpu_encoder.encode_prepared(prepared)
    np.testing.assert_allclose(actual, expected.numpy(), atol=E5_OUTPUT_ATOL, rtol=E5_OUTPUT_RTOL)


def test_real_length_bucketing_and_multiple_calls_restore_original_order(cpu_encoder):
    prepared = _prepared(cpu_encoder)
    batch = cpu_encoder.encode_prepared(prepared)
    separately = np.concatenate([cpu_encoder.encode_prepared([item]) for item in prepared], axis=0)
    np.testing.assert_allclose(batch, separately, atol=E5_OUTPUT_ATOL, rtol=E5_OUTPUT_RTOL)
    permutation = [4, 1, 3, 0, 2]
    permuted = cpu_encoder.encode_prepared([prepared[index] for index in permutation])
    np.testing.assert_allclose(
        permuted, batch[permutation], atol=E5_OUTPUT_ATOL, rtol=E5_OUTPUT_RTOL
    )
    report = cpu_encoder.execution_report()
    assert report["model_loads"] == 1


def test_complete_512_token_input_is_not_truncated_and_513_is_rejected(cpu_encoder, monkeypatch):
    builder = cpu_encoder.builder
    exact = builder.render_query("attention " * 508)
    assert exact.token_count == 512
    calls = []
    original = cpu_encoder._backend.encode_batch

    def recording(ids, mask):
        calls.append((ids.copy(), mask.copy()))
        return original(ids, mask)

    monkeypatch.setattr(cpu_encoder._backend, "encode_batch", recording)
    actual = cpu_encoder.encode_prepared([exact])
    assert actual.shape == (1, 768)
    assert tuple(calls[0][0][0]) == exact.input_ids
    assert calls[0][1].shape == (1, 512) and np.all(calls[0][1] == 1)
    calls.clear()
    with pytest.raises(InputTooLongError, match="Split query phrases explicitly"):
        cpu_encoder.encode(["query: accepted", exact.text + "attention"])
    assert calls == []


def test_real_inference_mode_eval_and_global_numeric_settings_restored(cpu_encoder, monkeypatch):
    import torch

    backend = cpu_encoder._backend
    original = backend._model.forward
    observations = []

    def forward(*args, **kwargs):
        observations.append(
            (
                torch.is_inference_mode_enabled(),
                backend._model.training,
                torch.is_autocast_enabled("cpu"),
                torch.backends.cuda.matmul.allow_tf32,
            )
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(backend._model, "forward", forward)
    before = (
        torch.get_num_threads(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        cpu_encoder.encode_prepared(_prepared(cpu_encoder)[:1])
    after = (
        torch.get_num_threads(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    assert before == after
    assert observations == [(True, False, False, False)]


@pytest.mark.gpu
def test_cuda_passages_share_declared_space_with_cpu_queries(cpu_encoder, cuda_encoder):
    prepared = _prepared(cpu_encoder)
    cpu = cpu_encoder.encode_prepared(prepared)
    gpu = cuda_encoder.encode_prepared(prepared)
    assert cuda_encoder.specification == cpu_encoder.specification
    assert cuda_encoder.model_manifest == cpu_encoder.model_manifest
    assert gpu.shape == (len(prepared), 768) and gpu.dtype == np.float32
    assert np.isfinite(gpu).all()
    assert np.all(np.abs(np.linalg.norm(gpu.astype(np.float64), axis=1) - 1) <= 1e-5)
    np.testing.assert_allclose(gpu, cpu, atol=E5_OUTPUT_ATOL, rtol=E5_OUTPUT_RTOL)
    report = cuda_encoder.execution_report()
    assert report["device"] == "cuda" and report["model_loads"] == 1
    assert report["cuda_runtime"] and report["device_name"]


@pytest.mark.gpu
def test_cuda_bucketing_preserves_order_and_full_input(cuda_encoder):
    prepared = _prepared(cuda_encoder)
    exact = cuda_encoder.builder.render_query("attention " * 508)
    inputs = (*prepared, exact)
    vectors = cuda_encoder.encode_prepared(inputs)
    assert exact.token_count == 512
    singles = np.concatenate([cuda_encoder.encode_prepared([item]) for item in inputs], axis=0)
    np.testing.assert_allclose(vectors, singles, atol=E5_OUTPUT_ATOL, rtol=E5_OUTPUT_RTOL)
    assert cuda_encoder.execution_report()["model_loads"] == 1


def test_numeric_settings_restored_when_forward_fails(cpu_encoder, monkeypatch):
    import torch

    backend = cpu_encoder._backend

    def interrupted(*args, **kwargs):
        assert torch.is_inference_mode_enabled()
        assert not torch.backends.cuda.matmul.allow_tf32
        raise RuntimeError("controlled inference interruption")

    monkeypatch.setattr(backend._model, "forward", interrupted)
    before = (
        torch.get_num_threads(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    with pytest.raises(RuntimeError, match="controlled inference interruption"):
        cpu_encoder.encode_prepared(_prepared(cpu_encoder)[:1])
    after = (
        torch.get_num_threads(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    assert before == after


@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_existing_precision_configuration_is_restored_exactly(cpu_encoder, precision):
    import torch

    from wikivector.embedding.e5 import _torch_policy

    backends = (
        torch.backends,
        torch.backends.cuda.matmul,
        torch.backends.cudnn,
        torch.backends.mkldnn.matmul,
    )
    initial = tuple(backend.fp32_precision for backend in backends)
    try:
        # This common caller API sets distinct CUDA and MKLDNN modes for
        # medium. The encoder must override and restore both, never combine
        # legacy allow_tf32 setters with these per-backend states.
        torch.set_float32_matmul_precision(precision)
        before = tuple(backend.fp32_precision for backend in backends)
        with _torch_policy(torch, "cpu", 2):
            assert all(backend.fp32_precision == "ieee" for backend in backends)
        assert tuple(backend.fp32_precision for backend in backends) == before
        assert torch.get_float32_matmul_precision() == precision
        with pytest.raises(RuntimeError, match="controlled failure"):
            with _torch_policy(torch, "cpu", 2):
                raise RuntimeError("controlled failure")
        assert tuple(backend.fp32_precision for backend in backends) == before
        assert torch.get_float32_matmul_precision() == precision
    finally:
        for backend, value in zip(backends, initial, strict=True):
            backend.fp32_precision = value


def test_fp32_override_preserves_effective_new_api_settings_and_autocast(cpu_encoder):
    import torch

    from wikivector.embedding.e5 import _torch_policy

    backends = (
        torch.backends,
        torch.backends.cuda.matmul,
        torch.backends.cudnn,
        torch.backends.mkldnn.matmul,
    )
    initial = tuple(backend.fp32_precision for backend in backends)
    requested = ("tf32", "none", "tf32", "bf16")
    try:
        for backend, value in zip(backends, requested, strict=True):
            backend.fp32_precision = value
        before = tuple(backend.fp32_precision for backend in backends)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with _torch_policy(torch, "cpu", 2):
                assert all(backend.fp32_precision == "ieee" for backend in backends)
                assert not torch.is_autocast_enabled("cpu")
                assert torch.is_inference_mode_enabled()
            assert torch.is_autocast_enabled("cpu")
        assert tuple(backend.fp32_precision for backend in backends) == before
    finally:
        for backend, value in zip(backends, initial, strict=True):
            backend.fp32_precision = value
