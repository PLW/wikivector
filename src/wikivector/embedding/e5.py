"""Pinned E5 inference, with complete input accounting and no download path.

The shared input builder owns prefixes and metadata. This adapter consumes its
exact token IDs, pads only within a batch, and restores original row order after
stable length bucketing. Importing the module does not import Torch/Transformers.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import import_module, metadata
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Protocol, Self, cast

import numpy as np
import numpy.typing as npt

from wikivector.contracts import EmbeddingSpec
from wikivector.embedding.cache import ModelCacheManifest, verify_model_cache
from wikivector.embedding.input import (
    EmbeddingInputBuilder,
    InputPolicy,
    InputTooLongError,
    RenderedInput,
)
from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION, validate_token_ids
from wikivector.protocols import validate_encoder_output

# Torch tensors stay behind this explicit dynamic-library boundary so core type
# checking and ordinary unit tests do not require installing the CUDA wheel.
type Tensor = Any

E5_DIMENSION = 768
E5_MAX_TOKENS = 512
E5_IMPLEMENTATION = "wikivector.e5.v1:float32-eager-masked-mean-l2-no-tf32"
# Independent runs/backends are compared numerically; persisted vectors are
# replayed exactly by the Phase 4 selector. Neither value is a membership epsilon.
E5_OUTPUT_ATOL = 2e-5
E5_OUTPUT_RTOL = 2e-4

_TORCH_EXECUTION_LOCK = RLock()


class EncoderError(ValueError):
    """The loaded E5 adapter cannot uphold its declared input/output boundary."""


def e5_specification(input_policy: InputPolicy | None = None) -> EmbeddingSpec:
    """Describe the same pinned space for CPU queries and CUDA passages."""
    policy = InputPolicy.model_validate(input_policy if input_policy is not None else InputPolicy())
    if policy.query_prefix != "query: " or policy.passage_prefix != "passage: ":
        raise EncoderError("E5 requires the exact 'query: ' and 'passage: ' role prefixes")
    if policy.max_tokens > E5_MAX_TOKENS:
        raise EncoderError("E5 complete inputs cannot exceed 512 tokens")
    return EmbeddingSpec(
        model_repository=E5_REPOSITORY,
        model_revision=E5_REVISION,
        tokenizer_repository=E5_REPOSITORY,
        tokenizer_revision=E5_REVISION,
        encoder_kind="huggingface",
        implementation_version=E5_IMPLEMENTATION,
        dimension=E5_DIMENSION,
        pooling="mean",
        compute_dtype="float32",
        vector_dtype="float32",
        input=policy.specification,
    )


class _BatchBackend(Protocol):
    """Small injectable inference boundary; controlled unit tests need no Torch."""

    @property
    def vocabulary_size(self) -> int: ...

    @property
    def pad_token_id(self) -> int: ...

    def encode_batch(
        self, input_ids: npt.NDArray[np.int64], attention_mask: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]: ...

    def execution_report(self) -> dict[str, object]: ...


def masked_average_pool(hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """E5's masked mean including real special tokens, excluding only padding.

    This helper is deliberately Torch-local. Real model integration checks its
    output against hand arithmetic and verifies padding does not affect it.
    """
    torch = import_module("torch")

    if hidden_states.ndim != 3 or attention_mask.ndim != 2:
        raise EncoderError("pooling expects [batch, tokens, dimensions] and [batch, tokens]")
    if hidden_states.shape[:2] != attention_mask.shape:
        raise EncoderError("pooling mask and hidden-state shapes disagree")
    if hidden_states.dtype != torch.float32:
        raise EncoderError("E5 hidden states must be float32")
    if attention_mask.device != hidden_states.device:
        raise EncoderError("pooling mask and hidden states must share a device")
    if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
        raise EncoderError("pooling mask must contain only zeros and ones")
    counts = attention_mask.sum(dim=1)
    if bool((counts <= 0).any()):
        raise EncoderError("pooling cannot average an empty token row")
    masked = hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    if not bool(torch.isfinite(masked).all()):
        raise EncoderError("unmasked hidden states must contain only finite values")
    pooled: Tensor = masked.sum(dim=1) / counts[..., None]
    if not bool(torch.isfinite(pooled).all()):
        raise EncoderError("masked average pooling produced nonfinite values")
    return pooled


@contextmanager
def _torch_policy(
    torch: Any, device: Literal["cpu", "cuda"], threads: int | None
) -> Iterator[None]:
    """Scope process-global numeric switches and restore them even on failure.

    E5 instances in this process serialize this scope. Unrelated code must not
    mutate Torch global precision/thread settings concurrently with an encode.
    """
    with _TORCH_EXECUTION_LOCK:
        old_threads = torch.get_num_threads()
        # Torch 2.11 has per-backend precision settings. Mixing its legacy
        # allow_tf32 toggles with the global matmul API can corrupt restoration
        # of a caller's `medium` setting (CUDA TF32 + MKLDNN BF16). Use only
        # the current API and restore its effective precision settings. Avoid
        # the MkldnnModule-wide setter: in pinned Torch 2.11 it targets the
        # generic backend rather than MKLDNN; the operation-specific setter
        # below correctly controls the BERT CPU matrix multiplies.
        precision_backends = (
            torch.backends,
            torch.backends.cuda.matmul,
            torch.backends.cudnn,
            torch.backends.mkldnn.matmul,
        )
        old_precisions = tuple(backend.fp32_precision for backend in precision_backends)
        try:
            if threads is not None and old_threads != threads:
                torch.set_num_threads(threads)
            for backend in precision_backends:
                backend.fp32_precision = "ieee"
            with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
                yield
        finally:
            for backend, previous in zip(precision_backends, old_precisions, strict=True):
                backend.fp32_precision = previous
            if threads is not None and torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)


class _TorchBackend:
    def __init__(
        self, snapshot: Path, *, device: Literal["cpu", "cuda"], cpu_threads: int | None
    ) -> None:
        try:
            torch = import_module("torch")
            auto_model = import_module("transformers").AutoModel
        except ImportError as error:
            raise EncoderError(
                "E5 inference requires the shared image's Torch/Transformers"
            ) from error

        if device == "cuda" and not torch.cuda.is_available():
            raise EncoderError(
                "CUDA was requested but is unavailable; run the separate GPU preflight"
            )
        self._torch = torch
        self._device = device
        self._device_index = torch.cuda.current_device() if device == "cuda" else None
        self._torch_device = (
            torch.device("cuda", self._device_index) if device == "cuda" else torch.device("cpu")
        )
        self._cpu_threads = torch.get_num_threads() if cpu_threads is None else cpu_threads
        # A local path plus both guards excludes network and executable model code.
        # `dtype` is the nondeprecated spelling in pinned Transformers 4.57.6.
        with _torch_policy(torch, device, cpu_threads):
            model = auto_model.from_pretrained(
                str(snapshot),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            configuration = model.config
            if (
                configuration.model_type != "bert"
                or configuration.hidden_size != E5_DIMENSION
                or configuration.max_position_embeddings != E5_MAX_TOKENS
                or configuration._attn_implementation != "eager"
            ):
                raise EncoderError(
                    "cached model architecture does not match the pinned E5 baseline"
                )
            vocabulary = configuration.vocab_size
            padding = configuration.pad_token_id
            if (
                type(vocabulary) is not int
                or vocabulary <= 0
                or type(padding) is not int
                or not 0 <= padding < vocabulary
            ):
                raise EncoderError("model vocabulary and pad-token configuration are invalid")
            self._vocabulary_size = vocabulary
            self._pad_token_id = padding
            self._model = model.to(device=self._torch_device, dtype=torch.float32)
            self._model.eval()
            if any(parameter.dtype != torch.float32 for parameter in self._model.parameters()):
                raise EncoderError("loaded E5 model parameters must all use float32")
        self._forward_batches = 0
        self._encoded_rows = 0

    @property
    def vocabulary_size(self) -> int:
        return self._vocabulary_size

    @property
    def pad_token_id(self) -> int:
        return self._pad_token_id

    def encode_batch(
        self, input_ids: npt.NDArray[np.int64], attention_mask: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]:
        torch = self._torch
        with _torch_policy(torch, self._device, self._cpu_threads):
            if self._model.training:
                raise EncoderError("E5 model unexpectedly left evaluation mode")
            ids = torch.from_numpy(input_ids).to(device=self._torch_device)
            mask = torch.from_numpy(attention_mask).to(device=self._torch_device)
            outputs = self._model(input_ids=ids, attention_mask=mask, return_dict=True)
            pooled = masked_average_pool(outputs.last_hidden_state, mask)
            norms = torch.linalg.vector_norm(pooled, ord=2, dim=1, keepdim=True)
            if bool((norms <= 0).any()) or not bool(torch.isfinite(norms).all()):
                raise EncoderError("pooled E5 outputs must have finite nonzero norms")
            normalized = pooled / norms
            result = normalized.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        self._forward_batches += 1
        self._encoded_rows += len(input_ids)
        return cast(npt.NDArray[np.float32], result)

    def execution_report(self) -> dict[str, object]:
        versions = {}
        for package in ("torch", "transformers", "tokenizers", "safetensors", "numpy"):
            versions[package] = metadata.version(package)
        torch = self._torch
        return {
            "backend": "torch-transformers",
            "device": self._device,
            "device_name": (
                torch.cuda.get_device_name(self._device_index) if self._device == "cuda" else "CPU"
            ),
            "device_index": self._device_index,
            "cuda_runtime": torch.version.cuda,
            "compute_capability": (
                list(torch.cuda.get_device_capability(self._device_index))
                if self._device == "cuda"
                else None
            ),
            "package_versions": versions,
            "compute_dtype": "float32",
            "vector_dtype": "float32",
            "attention_implementation": "eager",
            "inference_mode": True,
            "autocast": False,
            "tf32": False,
            "fp32_precision_policy": "torch-backends-ieee-v1",
            "cpu_threads": self._cpu_threads,
            "model_loads": 1,
            "forward_batches": self._forward_batches,
            "encoded_rows": self._encoded_rows,
        }


def _load_backend(
    snapshot: Path, *, device: Literal["cpu", "cuda"], cpu_threads: int | None
) -> _BatchBackend:
    return _TorchBackend(snapshot, device=device, cpu_threads=cpu_threads)


class E5Encoder:
    """One loaded model per instance, reused by every encode call and batch.

    Construct through :meth:`from_cache`. Ordinary unit tests substitute only the
    small backend boundary; their controlled outputs are not semantic evidence.
    """

    def __init__(
        self,
        *,
        builder: EmbeddingInputBuilder,
        backend: _BatchBackend,
        model_manifest: ModelCacheManifest,
        batch_size: int,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise EncoderError("embedding batch_size must be a positive integer")
        self._specification = e5_specification(builder.policy)
        builder.validate_encoder(self._specification)
        if builder.tokenizer_spec.model_max_length != E5_MAX_TOKENS:
            raise EncoderError("the pinned E5 tokenizer must declare a 512-token capacity")
        if (model_manifest.repository, model_manifest.revision) != (E5_REPOSITORY, E5_REVISION):
            raise EncoderError("model cache receipt does not describe the pinned E5 revision")
        self._builder = builder
        self._backend = backend
        self._model_manifest = model_manifest
        self._batch_size = batch_size

    @classmethod
    def from_cache(
        cls,
        cache_dir: str | Path,
        *,
        input_policy: InputPolicy | None = None,
        device: Literal["cpu", "cuda"] = "cpu",
        batch_size: int = 32,
        cpu_threads: int | None = None,
    ) -> Self:
        if device not in ("cpu", "cuda"):
            raise EncoderError("E5 device must be 'cpu' or 'cuda'")
        if type(batch_size) is not int or batch_size < 1:
            raise EncoderError("embedding batch_size must be a positive integer")
        if cpu_threads is not None and (
            type(cpu_threads) is not int or not 1 <= cpu_threads <= 256
        ):
            raise EncoderError("cpu_threads must be an integer between 1 and 256")
        # Reject an incompatible input policy before cache I/O or model loading.
        e5_specification(input_policy)
        verified = verify_model_cache(cache_dir)
        builder = EmbeddingInputBuilder(verified.tokenizer, input_policy)
        builder.validate_encoder(e5_specification(input_policy))
        if builder.tokenizer_spec.model_max_length != E5_MAX_TOKENS:
            raise EncoderError("the pinned E5 tokenizer must declare a 512-token capacity")
        backend = _load_backend(verified.snapshot_path, device=device, cpu_threads=cpu_threads)
        return cls(
            builder=builder,
            backend=backend,
            model_manifest=verified.manifest,
            batch_size=batch_size,
        )

    @property
    def specification(self) -> EmbeddingSpec:
        return self._specification

    @property
    def builder(self) -> EmbeddingInputBuilder:
        return self._builder

    @property
    def model_manifest(self) -> ModelCacheManifest:
        return self._model_manifest

    def execution_report(self) -> dict[str, object]:
        return {
            **self._backend.execution_report(),
            "implementation": E5_IMPLEMENTATION,
            "embedding_space_id": self.specification.embedding_space_id,
            "batch_size": self._batch_size,
            "length_bucketing": "stable-ascending-token-count-v1",
            "pooling": "attention-masked-mean-including-special-tokens",
            "normalization": "l2-float32",
            "truncation": "reject",
            "comparison_atol": E5_OUTPUT_ATOL,
            "comparison_rtol": E5_OUTPUT_RTOL,
            "downloads_attempted": False,
        }

    def encode_prepared(self, inputs: Sequence[RenderedInput], /) -> npt.NDArray[np.float32]:
        prepared = tuple(self.builder.validate_prepared(item) for item in inputs)
        return self._encode_ids(tuple(item.input_ids for item in prepared))

    def encode(self, rendered_inputs: Sequence[str], /) -> npt.NDArray[np.float32]:
        """Encode already rendered strings; never add a prefix or truncate them.

        Application functions use encode_prepared to retain complete builder
        audits. This protocol-compatible boundary checks role, token count, and
        model vocabulary for callers already owning rendered strings.
        """
        rows = []
        for text in rendered_inputs:
            if type(text) is not str:
                raise EncoderError("rendered E5 inputs must be strings")
            if text.startswith("query: "):
                role: Literal["query", "passage"] = "query"
                content = text[len("query: ") :]
            elif text.startswith("passage: "):
                role = "passage"
                content = text[len("passage: ") :]
            else:
                raise EncoderError("E5 inputs must already contain their query/passage prefix")
            if not content.strip():
                raise EncoderError("rendered E5 inputs must contain nonempty content")
            ids = validate_token_ids(self.builder.tokenizer.encode(text, add_special_tokens=True))
            if len(ids) > self.specification.input.max_tokens:
                raise InputTooLongError(
                    role=role, actual=len(ids), maximum=self.specification.input.max_tokens
                )
            rows.append(ids)
        return self._encode_ids(tuple(rows))

    def _encode_ids(self, rows: tuple[tuple[int, ...], ...]) -> npt.NDArray[np.float32]:
        for row in rows:
            if not 0 < len(row) <= self.specification.input.max_tokens:
                raise EncoderError(
                    "complete token inputs must be nonempty and fit the declared limit"
                )
            if any(token < 0 or token >= self._backend.vocabulary_size for token in row):
                raise EncoderError("token ID is outside the loaded E5 model vocabulary")
        output = np.empty((len(rows), E5_DIMENSION), dtype=np.float32)
        order = sorted(range(len(rows)), key=lambda index: (len(rows[index]), index))
        for start in range(0, len(order), self._batch_size):
            positions = order[start : start + self._batch_size]
            width = max(len(rows[index]) for index in positions)
            ids = np.full((len(positions), width), self._backend.pad_token_id, dtype=np.int64)
            mask = np.zeros_like(ids)
            for row_index, original_index in enumerate(positions):
                tokens = rows[original_index]
                ids[row_index, : len(tokens)] = tokens
                mask[row_index, : len(tokens)] = 1
            result = self._backend.encode_batch(ids, mask)
            checked = validate_encoder_output(
                result, specification=self.specification, expected_rows=len(positions)
            )
            for row_index, original_index in enumerate(positions):
                output[original_index] = checked[row_index]
        validate_encoder_output(output, specification=self.specification, expected_rows=len(rows))
        return np.ascontiguousarray(output)
