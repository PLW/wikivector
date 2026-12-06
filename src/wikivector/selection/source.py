"""Explicit precomputed-vector adapters for synthetic inputs and verified releases."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from wikivector.config import load_record, require_embedding_compatibility
from wikivector.contracts import (
    ArtifactRef,
    EmbeddingSpec,
    NonBlank,
    Passage,
    Record,
    ResolvedQuery,
)
from wikivector.identity import canonical_json
from wikivector.resources import runtime_limits
from wikivector.selection.inputs import SelectionInput, SelectionRow
from wikivector.selection.policy import require_scalar_binary64
from wikivector.selection.records import CorpusBinding, SourceOccurrence
from wikivector.storage.base import ReadableArtifactStore, open_regular
from wikivector.storage.manifests import ReleaseReader, StorageRelease
from wikivector.storage.shards import read_embedding_shard

MAX_INPUT_BYTES = 256 * 1024 * 1024


class SerializedSelectionRow(Record):
    passage: Passage
    occurrence: SourceOccurrence
    vector: tuple[float, ...] = Field(min_length=1)


class SelectionDataset(Record):
    """Reviewed synthetic input; decimal coordinates are explicitly cast to float32."""

    record_type: Literal["selection_dataset"] = "selection_dataset"
    purpose: Literal["synthetic arithmetic oracle; no semantic retrieval claim"]
    embedding: EmbeddingSpec
    bindings: tuple[CorpusBinding, ...] = Field(min_length=1)
    rows: tuple[SerializedSelectionRow, ...]
    query: ResolvedQuery
    phrase_ids: tuple[NonBlank, ...] = Field(min_length=1)
    phrase_vectors: tuple[tuple[float, ...], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def explicit_synthetic_scope(self) -> Self:
        if self.embedding.encoder_kind != "test-fake" or any(
            binding.kind != "synthetic" for binding in self.bindings
        ):
            raise ValueError(
                "synthetic datasets require a declared test space and synthetic bindings"
            )
        return self

    def prepare(self, *, max_rows: int | None = None) -> SelectionInput:
        require_scalar_binary64()
        max_rows = runtime_limits().reader_rows if max_rows is None else max_rows
        _row_limit(max_rows)
        if len(self.rows) > max_rows:
            raise ValueError("selection dataset exceeds the explicit input row limit")
        with np.errstate(over="raise", invalid="raise"):
            rows = tuple(
                SelectionRow(
                    passage=row.passage,
                    occurrence=row.occurrence,
                    vector=np.asarray(row.vector, dtype=np.float32),
                )
                for row in self.rows
            )
            queries = np.asarray(self.phrase_vectors, dtype=np.float32)
        return SelectionInput(
            embedding=self.embedding,
            bindings=self.bindings,
            rows=rows,
            query=self.query,
            phrase_ids=self.phrase_ids,
            phrase_vectors=queries,
        )


class QueryVectorIds(Record):
    """Bind the NPY row order to phrase identities and the declared embedding space."""

    embedding: EmbeddingSpec
    phrase_ids: tuple[NonBlank, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_phrases(self) -> Self:
        if len(self.phrase_ids) != len(set(self.phrase_ids)):
            raise ValueError("query vector phrase IDs must be unique")
        return self


def load_dataset(path: Path, *, max_rows: int | None = None) -> SelectionInput:
    limit = runtime_limits().selection_input_json_bytes
    with open_regular(path) as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("selection dataset exceeds the input JSON byte limit")
    value = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_constant
    )
    return SelectionDataset.model_validate_json(canonical_json(value)).prepare(max_rows=max_rows)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values: dict[str, object] = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"duplicate JSON object key: {key}")
        values[key] = value
    return values


def _constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON constant: {value}")


def _row_limit(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("max_rows must be a positive integer")


def load_query_vectors(
    path: Path, ids_path: Path, query: ResolvedQuery
) -> tuple[tuple[str, ...], npt.NDArray[np.float32]]:
    limits = runtime_limits()
    ids = load_record(ids_path, QueryVectorIds, max_bytes=limits.artifact_json_bytes)
    require_embedding_compatibility(
        ids.embedding, query.query.embedding, label="query vector/query"
    )
    if ids.phrase_ids != tuple(item.phrase_id for item in query.query.phrases):
        raise ValueError("query NPY phrase IDs differ from the resolved query order")
    with open_regular(path) as handle:
        if os.fstat(handle.fileno()).st_size > limits.query_vectors_bytes:
            raise ValueError("query NPY exceeds the configured query_vectors_bytes limit")
    vectors = read_embedding_shard(
        path, specification=ids.embedding, expected_rows=len(ids.phrase_ids)
    )
    return ids.phrase_ids, vectors


def from_storage_releases(
    store: ReadableArtifactStore,
    releases: Sequence[ArtifactRef],
    *,
    query: ResolvedQuery,
    phrase_ids: Sequence[str],
    phrase_vectors: npt.NDArray[np.float32],
    max_rows: int | None = None,
    repeat_verification: bool = True,
) -> SelectionInput:
    """Validate all source releases and preserve each snapshot occurrence.

    This bounded Phase 4 adapter retains the existing Phase 3 reader limits.
    The initial CPU oracle materializes the accepted input; full-dump streaming
    and external sorting remain later implementation work.
    With repeat_verification=False, each release still receives the complete
    independent validation once, shared with its operation-scoped row stream.
    """
    if type(repeat_verification) is not bool:
        raise ValueError("repeat_verification must be a boolean")
    max_rows = runtime_limits().reader_rows if max_rows is None else max_rows
    _row_limit(max_rows)
    if not releases:
        raise ValueError("selection requires at least one source release")
    reader = ReleaseReader(store, max_rows=max_rows)
    bindings: list[CorpusBinding] = []
    rows: list[SelectionRow] = []
    seen: set[str] = set()
    for reference in releases:
        if repeat_verification:
            verification = reader.verify(reference)
            release_rows = reader.iter_rows(reference)
        else:
            verification, release_rows = reader.verified_rows(reference)
        release = StorageRelease.model_validate_json(store.read_bytes(reference))
        if release.release_id in seen:
            raise ValueError("duplicate source release")
        seen.add(release.release_id)
        require_embedding_compatibility(
            release.embedding, query.query.embedding, label="release/query"
        )
        if len(rows) + verification.vector_rows > max_rows:
            raise ValueError("combined releases exceed the explicit selection row limit")
        binding = CorpusBinding(
            source_id=release.release_id,
            snapshot_id=release.sources[0].snapshot.snapshot_id,
            row_count=verification.vector_rows,
            kind="storage-release",
            release=reference,
            documents=release.documents,
            traceable_passages=release.traceable_passages,
        )
        bindings.append(binding)
        for row in release_rows:
            rows.append(
                SelectionRow(
                    passage=row.passage,
                    occurrence=SourceOccurrence(
                        source_id=binding.source_id,
                        snapshot_id=binding.snapshot_id,
                        row_index=row.global_row_index,
                        revision=row.source_revision,
                    ),
                    vector=row.vector,
                )
            )
    return SelectionInput(
        embedding=query.query.embedding,
        bindings=tuple(bindings),
        rows=tuple(rows),
        query=query,
        phrase_ids=tuple(phrase_ids),
        phrase_vectors=phrase_vectors,
    )
