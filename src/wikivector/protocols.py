"""Small synchronous boundaries for later source, encoder and artifact adapters.

Importing these protocols performs no I/O. Implementations remain separate from
the records and may use a filesystem, object store, model or service explicitly.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from wikivector.contracts import ArtifactRef, EmbeddingSpec, SourceRevision, SourceSnapshot
from wikivector.identity import sha256_text

VectorBatch = npt.NDArray[np.float32] | npt.NDArray[np.float16]


@dataclass(frozen=True)
class SourceItem:
    """One revision and its exact decoded source text, before parsing/chunking."""

    revision: SourceRevision
    text: str

    def __post_init__(self) -> None:
        if sha256_text(self.text) != self.revision.content_sha256:
            raise ValueError("source text does not match the revision content SHA-256")


class Source(Protocol):
    """Stream a pinned snapshot. Caller records snapshot membership separately."""

    def iter_revisions(self, snapshot: SourceSnapshot) -> Iterator[SourceItem]:
        """Yield validated revisions; no implied parsing, embedding or indexing."""
        ...


class Encoder(Protocol):
    """Encode already rendered inputs in order using a fully declared space."""

    @property
    def specification(self) -> EmbeddingSpec:
        """Describe the actual loaded implementation, tokenizer and numerics."""
        ...

    def encode(self, rendered_inputs: Sequence[str], /) -> VectorBatch:
        """Return (input count, dimension), finite normalized vectors in input order.

        Inputs already contain their declared query/passage prefixes and optional
        metadata. Implementations must not add them a second time. Tokenization,
        truncation and normalization follow ``specification``. Model download is
        a separate operation; this method must not silently fetch missing weights.
        """
        ...


class ArtifactStore(Protocol):
    """Immutable artifact operations rooted at separately configured storage.

    Paths in ArtifactRef remain relative when the archive changes location.
    Implementations must verify size and SHA-256. They must never expose partial
    destinations as completed files or overwrite a conflicting existing object.
    Repeating a successful operation with the same verified bytes is idempotent.
    Release-manifest publication happens only after all referenced artifacts exist.
    """

    def publish(self, source: Path, artifact: ArtifactRef) -> None:
        """Publish complete bytes; return only after the stored copy is verified."""
        ...

    def restore(self, artifact: ArtifactRef, destination: Path) -> None:
        """Stage, verify and atomically activate a local destination file."""
        ...


def validate_encoder_output(
    vectors: object, *, specification: EmbeddingSpec, expected_rows: int
) -> VectorBatch:
    """Check a backend's boundary result without loading any encoder model.

    L2 norm tolerance is fixed in v1: 1e-5 for float32, 2e-3 for float16. It is
    a representation check, not a semantic retrieval-quality measurement.
    """
    if type(expected_rows) is not int or expected_rows < 0:
        raise ValueError("expected_rows must be a nonnegative integer")
    if not isinstance(vectors, np.ndarray):
        raise ValueError("encoder output must be a NumPy array")
    if vectors.shape != (expected_rows, specification.dimension):
        raise ValueError("encoder output shape does not match row count and embedding dimension")
    if vectors.dtype != np.dtype(specification.vector_dtype):
        raise ValueError("encoder output dtype does not match the embedding specification")
    if not np.isfinite(vectors).all():
        raise ValueError("encoder output must contain only finite values")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    tolerance = 1e-5 if specification.vector_dtype == "float32" else 2e-3
    if not np.all(np.abs(norms - 1.0) <= tolerance):
        raise ValueError("encoder output must contain L2-normalized nonzero vectors")
    return cast(VectorBatch, vectors)
