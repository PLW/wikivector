"""Validate and freeze the explicitly bounded Phase 4 selection inputs.

The pilot keeps metadata and precomputed vectors in memory. It performs no model
inference, downloads, or service calls. Array bytes are copied before acceptance.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from wikivector.config import require_embedding_compatibility
from wikivector.contracts import EmbeddingSpec, Passage, ResolvedQuery
from wikivector.identity import canonical_json
from wikivector.protocols import validate_encoder_output
from wikivector.selection.policy import require_scalar_binary64
from wikivector.selection.records import CorpusBinding, SourceOccurrence, validate_occurrence


@dataclass(frozen=True, slots=True)
class SelectionRow:
    passage: Passage
    occurrence: SourceOccurrence
    vector: npt.NDArray[np.float32]


def _copy_vectors(vectors: object, embedding: EmbeddingSpec, count: int) -> npt.NDArray[np.float32]:
    validated = validate_encoder_output(vectors, specification=embedding, expected_rows=count)
    result = np.array(validated, dtype=np.float32, order="C", copy=True)
    # An immutable bytes owner prevents callers re-enabling writeability.
    return np.frombuffer(result.tobytes(), dtype=np.float32).reshape(result.shape)


@dataclass(frozen=True, slots=True)
class SelectionInput:
    embedding: EmbeddingSpec
    bindings: tuple[CorpusBinding, ...]
    rows: tuple[SelectionRow, ...]
    query: ResolvedQuery
    phrase_ids: tuple[str, ...]
    phrase_vectors: npt.NDArray[np.float32]
    input_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        require_scalar_binary64()
        embedding = EmbeddingSpec.model_validate(self.embedding)
        query = ResolvedQuery.model_validate(self.query)
        if embedding.vector_dtype != "float32":
            raise ValueError("Phase 4 selection requires stored float32 vectors")
        require_embedding_compatibility(query.query.embedding, embedding, label="selection/query")
        if not isinstance(self.bindings, tuple) or not self.bindings:
            raise ValueError("selection requires a nonempty tuple of complete source bindings")
        if not isinstance(self.rows, tuple) or not isinstance(self.phrase_ids, tuple):
            raise ValueError("selection rows and phrase IDs must be explicit immutable tuples")
        bindings = tuple(
            sorted(
                (CorpusBinding.model_validate(x) for x in self.bindings), key=lambda x: x.source_id
            )
        )
        registry = {item.source_id: item for item in bindings}
        if len(registry) != len(bindings):
            raise ValueError("duplicate selection source binding")
        if len(self.rows) != sum(item.row_count for item in bindings):
            raise ValueError("input rows omit or duplicate declared source slots")
        expected_phrases = tuple(item.phrase_id for item in query.query.phrases)
        if self.phrase_ids != expected_phrases:
            raise ValueError("query vector IDs must match query phrase IDs exactly and in order")
        phrase_vectors = _copy_vectors(self.phrase_vectors, embedding, len(expected_phrases))
        rows: list[SelectionRow] = []
        keys: set[tuple[str, str, int]] = set()
        seen_passages: dict[str, tuple[Passage, bytes]] = {}
        row_hashes: list[tuple[tuple[str, str, int], str]] = []
        for row in self.rows:
            if not isinstance(row, SelectionRow):
                raise ValueError("selection rows must be SelectionRow instances")
            passage = Passage.model_validate(row.passage)
            occurrence = SourceOccurrence.model_validate(row.occurrence)
            validate_occurrence(passage, occurrence)
            binding = registry.get(occurrence.source_id)
            if (
                binding is None
                or binding.snapshot_id != occurrence.snapshot_id
                or occurrence.row_index >= binding.row_count
                or occurrence.key in keys
            ):
                raise ValueError("duplicate, missing, or out-of-scope source row")
            keys.add(occurrence.key)
            if not isinstance(row.vector, np.ndarray) or row.vector.ndim != 1:
                raise ValueError("each passage vector must be a one-dimensional NumPy array")
            vector = _copy_vectors(row.vector[None, :], embedding, 1)[0]
            vector_bytes = vector.astype("<f4", copy=False).tobytes()
            prior = seen_passages.setdefault(passage.passage_id, (passage, vector_bytes))
            if prior != (passage, vector_bytes):
                raise ValueError("one passage ID has conflicting metadata or vector bytes")
            rows.append(SelectionRow(passage=passage, occurrence=occurrence, vector=vector))
            row_hash = hashlib.sha256()
            row_hash.update(
                canonical_json(
                    {
                        "passage": passage.model_dump(mode="json"),
                        "occurrence": occurrence.model_dump(mode="json"),
                    }
                ).encode()
            )
            row_hash.update(b"\n")
            row_hash.update(vector_bytes)
            row_hashes.append((occurrence.key, row_hash.hexdigest()))
        # Counts + unique in-range slots prove no input source positions are omitted.
        digest = hashlib.sha256()
        digest.update(
            canonical_json(
                {
                    "embedding": embedding.model_dump(mode="json"),
                    "query": query.model_dump(mode="json"),
                    "bindings": [x.model_dump(mode="json") for x in bindings],
                }
            ).encode()
        )
        digest.update(b"\n")
        digest.update(phrase_vectors.astype("<f4", copy=False).tobytes())
        for _, row_digest in sorted(row_hashes):
            digest.update(row_digest.encode("ascii"))
        object.__setattr__(self, "embedding", embedding)
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "bindings", bindings)
        object.__setattr__(self, "rows", tuple(rows))
        object.__setattr__(self, "phrase_vectors", phrase_vectors)
        object.__setattr__(self, "input_sha256", digest.hexdigest())


def prepare_selection(
    *,
    embedding: EmbeddingSpec,
    bindings: Sequence[CorpusBinding],
    rows: Sequence[SelectionRow],
    query: ResolvedQuery,
    phrase_ids: Sequence[str],
    phrase_vectors: npt.NDArray[np.float32],
) -> SelectionInput:
    return SelectionInput(
        embedding=embedding,
        bindings=tuple(bindings),
        rows=tuple(rows),
        query=query,
        phrase_ids=tuple(phrase_ids),
        phrase_vectors=phrase_vectors,
    )
