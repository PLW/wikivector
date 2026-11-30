"""Deterministic plumbing doubles, never semantic-retrieval quality evidence."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from wikivector.contracts import EmbeddingInputSpec, EmbeddingSpec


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
