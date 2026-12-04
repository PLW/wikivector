"""A pinned CPU query profile and one reusable, bounded E5 encoder.

The profile is an additive serving contract. It does not change the frozen
Phase 1 embedding-space identity or Phase 7 corpus release. Model loading uses
only the explicit cache; no request or readiness path can download weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field, StringConstraints, model_validator

from wikivector.api.executor import BoundedExecutor
from wikivector.config import require_embedding_compatibility
from wikivector.contracts import ContentRecord, EmbeddingSpec, NonBlank, Record
from wikivector.embedding.e5 import E5_IMPLEMENTATION, E5Encoder, e5_specification
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, RenderedInput
from wikivector.protocols import validate_encoder_output

QueryProfileId = Annotated[
    str, StringConstraints(pattern=r"^query-execution-profile:v1:[0-9a-f]{64}$")
]
PROFILE_PACKAGES = ("numpy", "safetensors", "tokenizers", "torch", "transformers")


class RuntimePackage(Record):
    name: NonBlank
    version: NonBlank


class QueryExecutionProfile(ContentRecord):
    """The serving process must use this exact CPU query execution policy."""

    record_type: Literal["query_execution_profile"] = "query_execution_profile"
    profile_id: QueryProfileId
    embedding: EmbeddingSpec
    input_policy: InputPolicy
    device: Literal["cpu"] = "cpu"
    backend: Literal["torch-transformers", "test-controlled"]
    implementation: NonBlank
    cpu_threads: int = Field(default=4, ge=1, le=256)
    batch_size: int = Field(default=32, ge=1, le=256)
    package_versions: tuple[RuntimePackage, ...]
    numerical_policy: Literal["float32-eager-masked-mean-l2-no-tf32-v1", "test-controlled-v1"]
    truncation: Literal["reject"] = "reject"
    _id_field = "profile_id"
    _id_kind = "query-execution-profile"

    @model_validator(mode="after")
    def coherent_profile(self) -> Self:
        if self.embedding.vector_dtype != "float32":
            raise ValueError("query serving profiles require original float32 embeddings")
        names = tuple(item.name for item in self.package_versions)
        if names != tuple(sorted(set(names))):
            raise ValueError("query runtime package names must be unique and sorted")
        if self.embedding.input != self.input_policy.specification:
            raise ValueError("query profile input policy differs from the embedding specification")
        if self.implementation != self.embedding.implementation_version:
            raise ValueError(
                "query implementation must equal the declared embedding implementation"
            )
        if self.backend == "torch-transformers":
            require_embedding_compatibility(
                self.embedding, e5_specification(self.input_policy), label="query profile/E5"
            )
            if names != PROFILE_PACKAGES:
                raise ValueError("E5 query profile requires every pinned numerical runtime package")
            if self.numerical_policy != "float32-eager-masked-mean-l2-no-tf32-v1":
                raise ValueError("E5 query profile requires its authoritative CPU numeric policy")
        elif (
            self.embedding.encoder_kind != "test-fake"
            or self.numerical_policy != "test-controlled-v1"
            or self.package_versions
        ):
            raise ValueError("controlled query profiles require an explicit test-fake embedding")
        return self


def e5_query_profile(
    *, input_policy: InputPolicy | None = None, cpu_threads: int = 4, batch_size: int = 32
) -> QueryExecutionProfile:
    """Capture installed versions without importing Torch or opening the cache."""
    policy = InputPolicy() if input_policy is None else input_policy
    return QueryExecutionProfile.create(
        embedding=e5_specification(policy),
        input_policy=policy,
        backend="torch-transformers",
        implementation=E5_IMPLEMENTATION,
        cpu_threads=cpu_threads,
        batch_size=batch_size,
        package_versions=tuple(
            RuntimePackage(name=name, version=metadata.version(name)) for name in PROFILE_PACKAGES
        ),
        numerical_policy="float32-eager-masked-mean-l2-no-tf32-v1",
    )


def controlled_query_profile(
    embedding: EmbeddingSpec,
    input_policy: InputPolicy,
    *,
    cpu_threads: int = 1,
    batch_size: int = 32,
) -> QueryExecutionProfile:
    """An explicitly labelled plumbing profile, never real retrieval evidence."""
    return QueryExecutionProfile.create(
        embedding=embedding,
        input_policy=input_policy,
        backend="test-controlled",
        implementation=embedding.implementation_version,
        cpu_threads=cpu_threads,
        batch_size=batch_size,
        package_versions=(),
        numerical_policy="test-controlled-v1",
    )


class PreparedQueryEncoder(Protocol):
    @property
    def specification(self) -> EmbeddingSpec: ...

    @property
    def builder(self) -> EmbeddingInputBuilder: ...

    def encode_prepared(self, inputs: Sequence[RenderedInput], /) -> npt.NDArray[np.float32]: ...

    def execution_report(self) -> dict[str, object]: ...


class QueryEncoder(Protocol):
    @property
    def profile(self) -> QueryExecutionProfile: ...

    def encode(
        self, phrases: Sequence[str], *, expected_profile: QueryExecutionProfile
    ) -> npt.NDArray[np.float32]: ...

    def check(self, expected_profile: QueryExecutionProfile | None = None) -> dict[str, object]: ...

    def close(self) -> None: ...


class CachedQueryEncoder:
    """Single worker, one model instance, bounded waiting requests, CPU only."""

    def __init__(
        self,
        profile: QueryExecutionProfile,
        factory: Callable[[], PreparedQueryEncoder],
        *,
        pending: int = 8,
    ) -> None:
        self._profile = QueryExecutionProfile.model_validate(profile)
        self._factory = factory
        self._encoder: PreparedQueryEncoder | None = None
        self._executor = BoundedExecutor(workers=1, pending=pending, name="wikivector-query-cpu")

    @classmethod
    def from_cache(
        cls, cache_dir: Path, profile: QueryExecutionProfile, *, pending: int = 8
    ) -> Self:
        if profile.backend != "torch-transformers":
            raise ValueError("the real cache adapter requires a pinned E5 CPU query profile")

        def factory() -> E5Encoder:
            return E5Encoder.from_cache(
                cache_dir,
                input_policy=profile.input_policy,
                device="cpu",
                cpu_threads=profile.cpu_threads,
                batch_size=profile.batch_size,
            )

        return cls(profile, factory, pending=pending)

    @property
    def profile(self) -> QueryExecutionProfile:
        return self._profile

    def _require_profile(self, expected: QueryExecutionProfile) -> None:
        if self.profile != expected:
            raise ValueError("CPU query execution profile differs from the release specification")

    def _load(self) -> PreparedQueryEncoder:
        if self._encoder is None:
            encoder = self._factory()
            require_embedding_compatibility(
                encoder.specification, self.profile.embedding, label="loaded query encoder/release"
            )
            if encoder.builder.policy != self.profile.input_policy:
                raise ValueError("loaded query renderer differs from the release input policy")
            if self.profile.backend == "torch-transformers":
                self._validate_e5_report(encoder.execution_report())
            self._encoder = encoder
        return self._encoder

    def _validate_e5_report(self, report: dict[str, object]) -> None:
        required: dict[str, object] = {
            "backend": "torch-transformers",
            "device": "cpu",
            "implementation": self.profile.implementation,
            "embedding_space_id": self.profile.embedding.embedding_space_id,
            "cpu_threads": self.profile.cpu_threads,
            "batch_size": self.profile.batch_size,
            "package_versions": {item.name: item.version for item in self.profile.package_versions},
            "compute_dtype": "float32",
            "vector_dtype": "float32",
            "attention_implementation": "eager",
            "inference_mode": True,
            "autocast": False,
            "tf32": False,
            "fp32_precision_policy": "torch-backends-ieee-v1",
            "length_bucketing": "stable-ascending-token-count-v1",
            "pooling": "attention-masked-mean-including-special-tokens",
            "normalization": "l2-float32",
            "truncation": "reject",
            "downloads_attempted": False,
        }
        for key, expected in required.items():
            actual = report.get(key)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"loaded E5 query execution differs from release profile: {key}")

    def encode(
        self, phrases: Sequence[str], *, expected_profile: QueryExecutionProfile
    ) -> npt.NDArray[np.float32]:
        self._require_profile(expected_profile)
        if isinstance(phrases, (str, bytes)) or not 1 <= len(phrases) <= 256:
            raise ValueError("query encoding requires between 1 and 256 individual phrases")
        texts = tuple(phrases)
        if any(type(text) is not str or not text.strip() for text in texts):
            raise ValueError("query phrases must be nonempty strings")
        return self._executor.call(self._encode, texts)

    def _encode(self, texts: tuple[str, ...]) -> npt.NDArray[np.float32]:
        encoder = self._load()
        prepared = tuple(encoder.builder.render_query(text) for text in texts)
        # The shared builder accounts for prefixes and special tokens and rejects
        # overlong text. The encoder must never silently truncate query content.
        vectors = encoder.encode_prepared(prepared)
        validate_encoder_output(
            vectors, specification=self.profile.embedding, expected_rows=len(texts)
        )
        return cast(npt.NDArray[np.float32], np.ascontiguousarray(vectors))

    def check(self, expected_profile: QueryExecutionProfile | None = None) -> dict[str, object]:
        if expected_profile is not None:
            self._require_profile(expected_profile)
        return self._executor.call(lambda: self._load().execution_report())

    def close(self) -> None:
        self._executor.close()
