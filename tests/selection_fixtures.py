"""Hand-built records for selection arithmetic; no semantic test encoder."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from wikivector.config import resolve_query
from wikivector.contracts import EmbeddingSpec, Passage, QueryPhrase, QuerySpec, SourceRevision
from wikivector.filters import FilterSpec
from wikivector.identity import (
    canonical_document_id,
    document_id,
    passage_id,
    revision_id,
    sha256_text,
    stable_id,
)
from wikivector.selection.inputs import SelectionInput, SelectionRow
from wikivector.selection.records import CorpusBinding, SourceOccurrence


def make_input(
    vectors: object,
    query_vectors: object,
    thresholds: Sequence[float],
    phrase_ids: Sequence[str] | None = None,
    *,
    repeated: bool = False,
    filters: FilterSpec | None = None,
    same_document: bool = False,
) -> SelectionInput:
    queries = np.asarray(query_vectors, dtype=np.float32)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.size == 0:
        matrix = np.empty((0, queries.shape[1]), dtype=np.float32)
    embedding = EmbeddingSpec(
        model_repository="wikivector/selection-hand-vectors",
        model_revision="4" * 40,
        tokenizer_repository="wikivector/selection-hand-vectors",
        tokenizer_revision="4" * 40,
        encoder_kind="test-fake",
        implementation_version="wikivector.handwritten.selection.v1",
        dimension=queries.shape[1],
        pooling="none",
    )
    ids = (
        tuple(phrase_ids) if phrase_ids is not None else tuple(f"q{i}" for i in range(len(queries)))
    )
    query = QuerySpec(
        query_id="handwritten-selection",
        embedding=embedding,
        phrases=tuple(
            QueryPhrase(phrase_id=pid, text=f"Arithmetic phrase {pid}", threshold=threshold)
            for pid, threshold in zip(ids, thresholds, strict=True)
        ),
        filters=filters or FilterSpec(),
    )
    resolved = resolve_query(query, corpus_embedding=embedding, encoder_embedding=embedding)
    source_ids = ("synthetic-a", "synthetic-b") if repeated else ("synthetic-a",)
    bindings = tuple(
        CorpusBinding(
            source_id=source_id,
            snapshot_id=stable_id("snapshot", {"synthetic": source_id}),
            row_count=len(matrix),
            kind="synthetic",
        )
        for source_id in source_ids
    )
    rows: list[SelectionRow] = []
    for binding in bindings:
        for index, vector in enumerate(matrix):
            page = 1 if same_document else index + 1
            text = f"Synthetic arithmetic passage {index}: α and attention; boats and harbors."
            document = document_id("selectionfixture", page)
            raw_hash = sha256_text("Synthetic source " + str(page))
            revision = revision_id(document, page + 100, raw_hash)
            source = SourceRevision(
                document_id=document,
                revision_id=revision,
                wiki="selectionfixture",
                page_id=page,
                source_revision_id=page + 100,
                content_sha256=raw_hash,
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                source_url=f"https://example.org/w/index.php?oldid={page + 100}",
                title=f"Synthetic document {page}",
                language="en",
                namespace=0,
            )
            canonical = canonical_document_id(revision, stable_id("parser-spec", {"fixture": 4}))
            chunking = stable_id("chunking-spec", {"fixture": 4})
            digest = sha256_text(text)
            passage = Passage(
                passage_id=passage_id(canonical, chunking, index, 0, len(text), digest),
                canonical_document_id=canonical,
                document_id=document,
                revision_id=revision,
                chunking_spec_id=chunking,
                ordinal=index,
                char_start=0,
                char_end=len(text),
                text=text,
                text_sha256=digest,
                title=source.title,
                language="en",
                namespace=0,
                section_path=("Examples",),
                categories=("Machine learning",) if index % 2 == 0 else ("Harbors",),
            )
            rows.append(
                SelectionRow(
                    passage=passage,
                    occurrence=SourceOccurrence(
                        source_id=binding.source_id,
                        snapshot_id=binding.snapshot_id,
                        row_index=index,
                        revision=source,
                    ),
                    vector=vector,
                )
            )
    return SelectionInput(
        embedding=embedding,
        bindings=bindings,
        rows=tuple(rows),
        query=resolved,
        phrase_ids=ids,
        phrase_vectors=queries,
    )
