"""Deterministic plumbing doubles, never semantic-retrieval quality evidence."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from wikivector.contracts import EmbeddingInputSpec, EmbeddingSpec
from wikivector.embedding.input import EmbeddingInputBuilder, RenderedInput

if TYPE_CHECKING:
    from wikivector.api.encoding import QueryExecutionProfile


@dataclass(frozen=True)
class FakeEncoder:
    """Map UTF-8 bytes to stable unit vectors without models or network access.

    Nearby sentences need not have nearby vectors. This deliberately makes no
    claim about semantic similarity, relevance, or real encoder compatibility.
    The hash is explicit, so PYTHONHASHSEED and process boundaries do not matter.
    """

    dimension: int = 8

    def __post_init__(self) -> None:
        if type(self.dimension) is not int or self.dimension < 2:
            raise ValueError("dimension must be at least 2")

    @property
    def specification(self) -> EmbeddingSpec:
        """An explicitly fake space, never compatible with a real encoder.

        These revision strings are test algorithm fingerprints, not downloadable
        repository revisions. The fake treats text as exact UTF-8 bytes and has
        no semantic tokenizer, pooling or truncation behavior.
        """
        return EmbeddingSpec(
            model_repository="wikivector/test-shake256",
            model_revision=hashlib.sha1(b"wikivector.fake.shake256.v1").hexdigest(),
            tokenizer_repository="wikivector/test-utf8",
            tokenizer_revision=hashlib.sha1(b"wikivector.fake.utf8.v1").hexdigest(),
            encoder_kind="test-fake",
            implementation_version="wikivector.fake.shake256.v1",
            dimension=self.dimension,
            pooling="none",
            input=EmbeddingInputSpec(
                implementation_version="wikivector.fake.utf8.v1",
                max_tokens=2_147_483_647,
                truncation="reject",
            ),
        )

    def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        result = np.empty((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError("texts must contain strings")
            raw = hashlib.shake_256(text.encode("utf-8")).digest(self.dimension * 2)
            # Odd signed values are never all zero. Explicit byte order avoids
            # differences between host architectures.
            values = np.frombuffer(raw, dtype="<u2").astype(np.float64)
            values = 2.0 * values - 65535.0
            result[row] = values / np.linalg.norm(values)
        return result

    def encode_queries(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        return self.encode([f"query: {text}" for text in texts])

    def encode_passages(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        return self.encode([f"passage: {text}" for text in texts])


@dataclass
class PreparedFakeEncoder:
    """Return hand-assigned vectors for exact content; no semantic inference.

    The shared builder validates each prepared input. Tests assign every query
    and passage explicitly, so a changed chunk or row order cannot silently use
    an arbitrary hash as evidence of retrieval quality.
    """

    builder: EmbeddingInputBuilder
    vectors_by_content: dict[str, tuple[float, ...]]
    dimension: int = 3
    encoded_rows: int = 0
    calls: int = 0

    @property
    def specification(self) -> EmbeddingSpec:
        return EmbeddingSpec(
            model_repository="wikivector/test-manual-workflow",
            model_revision="4" * 40,
            tokenizer_repository=self.builder.tokenizer_spec.repository,
            tokenizer_revision=self.builder.tokenizer_spec.revision,
            encoder_kind="test-fake",
            implementation_version="wikivector.fake.prepared-manual.v1",
            dimension=self.dimension,
            pooling="none",
            input=self.builder.specification,
        )

    def encode_prepared(self, inputs: Sequence[RenderedInput], /) -> npt.NDArray[np.float32]:
        prepared = tuple(self.builder.validate_prepared(item) for item in inputs)
        self.calls += 1
        self.encoded_rows += len(prepared)
        return np.asarray(
            [self.vectors_by_content[item.content] for item in prepared], dtype=np.float32
        ).reshape(len(prepared), self.dimension)

    def execution_report(self) -> dict[str, object]:
        return {
            "device": "test",
            "embedding_space_id": self.specification.embedding_space_id,
            "encoded_rows": self.encoded_rows,
            "calls": self.calls,
            "purpose": "manually assigned vectors; no semantic retrieval claim",
        }


@dataclass
class SavedQueryEncoder:
    """Explicit fixture lookup for HTTP plumbing; no tokenizer or semantic claim.

    Only the reviewed texts supplied at construction can be encoded. The real
    service CLI never constructs this test adapter; the smoke script requires
    an explicit --controlled flag and a separate catalog schema.
    """

    profile: QueryExecutionProfile
    vectors_by_text: dict[str, tuple[float, ...]]
    calls: int = 0
    closed: bool = False

    def encode(
        self, phrases: Sequence[str], *, expected_profile: QueryExecutionProfile
    ) -> npt.NDArray[np.float32]:
        from wikivector.protocols import validate_encoder_output

        self.check(expected_profile)
        if isinstance(phrases, (str, bytes)) or not phrases:
            raise ValueError("controlled query requires individual phrase strings")
        if any(phrase not in self.vectors_by_text for phrase in phrases):
            raise ValueError("controlled encoder has no manually assigned vector for this text")
        self.calls += 1
        vectors = np.asarray([self.vectors_by_text[text] for text in phrases], dtype=np.float32)
        validate_encoder_output(
            vectors, specification=self.profile.embedding, expected_rows=len(phrases)
        )
        return vectors

    def check(self, expected_profile: QueryExecutionProfile | None = None) -> dict[str, object]:
        if self.closed:
            raise ValueError("controlled query encoder is closed")
        if expected_profile is not None and expected_profile != self.profile:
            raise ValueError("query execution profile differs from the controlled fixture")
        return {
            "device": "cpu",
            "backend": "test-controlled",
            "calls": self.calls,
            "downloads_attempted": False,
            "purpose": "manual vectors; no semantic retrieval claim",
        }

    def close(self) -> None:
        self.closed = True
