"""Adversarial validation of selection identity, alignment, and immutable inputs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.selection_fixtures import make_input
from wikivector.config import resolve_query
from wikivector.contracts import EmbeddingSpec, QueryPhrase, QuerySpec
from wikivector.identity import stable_id
from wikivector.selection.inputs import SelectionInput, prepare_selection
from wikivector.selection.records import CorpusBinding, SourceOccurrence
from wikivector.selection.reference import reference_select


@pytest.fixture
def data() -> SelectionInput:
    return make_input([[1, 0], [0, 1]], [[1, 0], [0, 1]], [0.5, 0.5])


@pytest.mark.parametrize(
    "vectors",
    [
        np.array([[1, 0], [0, 1]], dtype=np.float64),
        np.array([[1, 0], [0, 1]], dtype=np.float16),
        np.array([[1, 0], [0, 1]], dtype=np.int32),
        np.array([[1, 0]], dtype=np.float32),
        np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([1, 0], dtype=np.float32),
        np.array([[np.nan, 0], [0, 1]], dtype=np.float32),
        np.array([[np.inf, 0], [0, 1]], dtype=np.float32),
        np.array([[-np.inf, 0], [0, 1]], dtype=np.float32),
        np.array([[0, 0], [0, 1]], dtype=np.float32),
        np.array([[2, 0], [0, 1]], dtype=np.float32),
        [[1, 0], [0, 1]],
    ],
)
def test_query_vectors_fail_closed_on_bad_representation(
    data: SelectionInput, vectors: object
) -> None:
    with pytest.raises(ValueError):
        replace(data, phrase_vectors=vectors)


@pytest.mark.parametrize(
    "vector",
    [
        np.array([1, 0], dtype=np.float64),
        np.array([1, 0], dtype=np.float16),
        np.array([1, 0], dtype=np.int64),
        np.array([1, 0, 0], dtype=np.float32),
        np.array([[1, 0]], dtype=np.float32),
        np.array([np.nan, 0], dtype=np.float32),
        np.array([np.inf, 0], dtype=np.float32),
        np.array([-np.inf, 0], dtype=np.float32),
        np.array([0, 0], dtype=np.float32),
        np.array([0.5, 0], dtype=np.float32),
        [1.0, 0.0],
    ],
)
def test_passage_vectors_fail_closed_on_bad_representation(
    data: SelectionInput, vector: object
) -> None:
    row = replace(data.rows[0], vector=vector)
    with pytest.raises(ValueError):
        replace(data, rows=(row, data.rows[1]))


@pytest.mark.parametrize("ids", [("q1", "q0"), ("q0", "q0"), ("q0",), ("q0", "unknown")])
def test_phrase_sidecar_ids_must_match_exact_order(
    data: SelectionInput, ids: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="query vector IDs"):
        replace(data, phrase_ids=ids)


def test_embedding_mismatch_is_detected_beyond_dimension(data: SelectionInput) -> None:
    incompatible = EmbeddingSpec.model_validate(
        {**data.embedding.model_dump(), "model_revision": "a" * 40}
    )
    with pytest.raises(ValueError, match="Incompatible.*embedding space"):
        replace(data, embedding=incompatible)


def test_float16_embedding_space_is_not_silently_promoted(data: SelectionInput) -> None:
    embedding = EmbeddingSpec.model_validate(
        {**data.embedding.model_dump(), "vector_dtype": "float16"}
    )
    query = QuerySpec.model_validate({**data.query.query.model_dump(), "embedding": embedding})
    resolved = resolve_query(query, corpus_embedding=embedding, encoder_embedding=embedding)
    with pytest.raises(ValueError, match="stored float32"):
        replace(
            data,
            embedding=embedding,
            query=resolved,
            phrase_vectors=data.phrase_vectors.astype(np.float16),
        )


def test_arrays_are_snapshotted_and_cannot_be_made_writeable(data: SelectionInput) -> None:
    queries = data.phrase_vectors.copy()
    vectors = [row.vector.copy() for row in data.rows]
    rows = tuple(
        replace(row, vector=vector) for row, vector in zip(data.rows, vectors, strict=True)
    )
    accepted = replace(data, rows=rows, phrase_vectors=queries)
    digest = accepted.input_sha256
    expected = reference_select(accepted)
    queries[0] = [0, -1]
    vectors[0][:] = [-1, 0]
    assert accepted.input_sha256 == digest
    assert reference_select(accepted) == expected
    assert accepted.rows[0].vector.tolist() == [1.0, 0.0]
    assert accepted.phrase_vectors[0].tolist() == [1.0, 0.0]
    for array in (accepted.phrase_vectors, *(row.vector for row in accepted.rows)):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flags.writeable = True
        with pytest.raises(ValueError):
            array.flat[0] = 0.0


def test_noncontiguous_queries_and_row_views_are_snapshotted(data: SelectionInput) -> None:
    query_backing = np.repeat(data.phrase_vectors, 2, axis=1)
    query_view = query_backing[:, ::2]
    assert not query_view.flags.c_contiguous
    rows = tuple(replace(row, vector=np.repeat(row.vector, 2)[::2]) for row in data.rows)
    copied = replace(data, rows=rows, phrase_vectors=query_view)
    assert copied.input_sha256 == data.input_sha256
    assert copied.phrase_vectors.flags.c_contiguous


def test_source_slots_cannot_be_omitted_or_duplicated(data: SelectionInput) -> None:
    for rows in (data.rows[:1], (*data.rows, data.rows[0]), (data.rows[0], data.rows[0])):
        with pytest.raises(ValueError, match="omit|duplicate|source row"):
            replace(data, rows=rows)


@pytest.mark.parametrize(
    "changes",
    [
        {"row_index": 2},
        {"source_id": "unknown-source"},
        {"snapshot_id": stable_id("snapshot", {"other": True})},
    ],
)
def test_out_of_scope_source_occurrence_is_rejected(
    data: SelectionInput, changes: dict[str, object]
) -> None:
    occurrence = SourceOccurrence.model_validate(
        {**data.rows[0].occurrence.model_dump(), **changes}
    )
    rows = (replace(data.rows[0], occurrence=occurrence), data.rows[1])
    with pytest.raises(ValueError, match="source row"):
        replace(data, rows=rows)


def test_source_counts_cannot_be_shifted_between_bindings() -> None:
    data = make_input([[1, 0]], [[1, 0]], [0.5], repeated=True)
    left, right = data.bindings
    bindings = (
        CorpusBinding.model_validate({**left.model_dump(), "row_count": 0}),
        CorpusBinding.model_validate({**right.model_dump(), "row_count": 2}),
    )
    with pytest.raises(ValueError, match="source row"):
        replace(data, bindings=bindings)


def test_duplicate_source_bindings_are_rejected(data: SelectionInput) -> None:
    with pytest.raises(ValueError, match="duplicate selection source binding"):
        replace(data, bindings=(data.bindings[0], data.bindings[0]))


def test_tuple_boundaries_are_explicit(data: SelectionInput) -> None:
    with pytest.raises(ValueError, match="source bindings"):
        replace(data, bindings=())
    with pytest.raises(ValueError, match="source bindings"):
        replace(data, bindings=list(data.bindings))
    with pytest.raises(ValueError, match="immutable tuples"):
        replace(data, rows=list(data.rows))
    with pytest.raises(ValueError, match="immutable tuples"):
        replace(data, phrase_ids=list(data.phrase_ids))
    with pytest.raises(ValueError, match="SelectionRow"):
        replace(data, rows=(None, data.rows[1]))


def test_sequence_preparation_helper_freezes_boundaries(data: SelectionInput) -> None:
    prepared = prepare_selection(
        embedding=data.embedding,
        bindings=list(data.bindings),
        rows=list(data.rows),
        query=data.query,
        phrase_ids=list(data.phrase_ids),
        phrase_vectors=data.phrase_vectors,
    )
    assert prepared.input_sha256 == data.input_sha256
    assert isinstance(prepared.rows, tuple)


def test_cross_snapshot_repeated_passages_preserve_every_occurrence() -> None:
    data = make_input([[1, 0]], [[1, 0]], [0.5], repeated=True)
    result = reference_select(data)
    assert len(result.members) == 1
    assert len(result.members[0].occurrences) == 2
    assert {item.source_id for item in result.members[0].occurrences} == {
        "synthetic-a",
        "synthetic-b",
    }
    assert len({item.snapshot_id for item in result.members[0].occurrences}) == 2
    assert len({item.revision.revision_id for item in result.members[0].occurrences}) == 1


def test_repeated_passage_id_rejects_conflicting_vector() -> None:
    data = make_input([[1, 0]], [[1, 0]], [0.5], repeated=True)
    conflicting = replace(data.rows[1], vector=np.array([0, 1], dtype=np.float32))
    with pytest.raises(ValueError, match="conflicting metadata or vector"):
        replace(data, rows=(data.rows[0], conflicting))


def test_repeated_passage_id_rejects_conflicting_metadata() -> None:
    data = make_input([[1, 0]], [[1, 0]], [0.5], repeated=True)
    passage = data.rows[1].passage.model_copy(update={"categories": ("Different",)})
    with pytest.raises(ValueError, match="conflicting metadata or vector"):
        replace(data, rows=(data.rows[0], replace(data.rows[1], passage=passage)))


@pytest.mark.parametrize(
    "name,value",
    [("title", "Wrong title"), ("language", "fr"), ("namespace", 1), ("is_redirect", True)],
)
def test_source_and_passage_metadata_must_agree(
    data: SelectionInput, name: str, value: object
) -> None:
    source = data.rows[0].occurrence.revision.model_copy(update={name: value})
    occurrence = data.rows[0].occurrence.model_copy(update={"revision": source})
    with pytest.raises(ValueError, match=f"passage/source occurrence mismatch: {name}"):
        replace(data, rows=(replace(data.rows[0], occurrence=occurrence), data.rows[1]))


def test_revision_and_document_ids_cannot_be_rebound(data: SelectionInput) -> None:
    occurrence = data.rows[0].occurrence.model_copy(
        update={"revision": data.rows[1].occurrence.revision}
    )
    with pytest.raises(ValueError, match="passage/source occurrence mismatch: document_id"):
        replace(data, rows=(replace(data.rows[0], occurrence=occurrence), data.rows[1]))


def test_model_copy_cannot_bypass_nested_record_validation(data: SelectionInput) -> None:
    source = data.rows[0].occurrence.revision.model_copy(update={"source_revision_id": 999})
    occurrence = data.rows[0].occurrence.model_copy(update={"revision": source})
    with pytest.raises(ValueError, match="revision_id does not match"):
        replace(data, rows=(replace(data.rows[0], occurrence=occurrence), data.rows[1]))


def test_input_hash_ignores_row_and_binding_order() -> None:
    data = make_input([[1, 0], [0, 1]], [[1, 0]], [0.5], repeated=True)
    reordered = replace(
        data, rows=tuple(reversed(data.rows)), bindings=tuple(reversed(data.bindings))
    )
    assert reordered.input_sha256 == data.input_sha256
    assert tuple(binding.source_id for binding in reordered.bindings) == (
        "synthetic-a",
        "synthetic-b",
    )
    assert reference_select(reordered).selection_id == reference_select(data).selection_id


def test_input_hash_binds_vector_bytes_query_and_source_url(data: SelectionInput) -> None:
    changed_rows = (replace(data.rows[0], vector=np.array([-1, 0], dtype=np.float32)), data.rows[1])
    changed_queries = data.phrase_vectors.copy()
    changed_queries[0] = [-1, 0]
    first = data.query.query.phrases[0]
    phrase = QueryPhrase.model_validate({**first.model_dump(), "threshold": 0.75})
    query = QuerySpec.model_validate(
        {**data.query.query.model_dump(), "phrases": (phrase, data.query.query.phrases[1])}
    )
    resolved = resolve_query(
        query, corpus_embedding=data.embedding, encoder_embedding=data.embedding
    )
    source = data.rows[0].occurrence.revision.model_copy(
        update={"source_url": "https://example.org/revision/101"}
    )
    occurrence = data.rows[0].occurrence.model_copy(update={"revision": source})
    changed_source = (replace(data.rows[0], occurrence=occurrence), data.rows[1])
    digests = {
        data.input_sha256,
        replace(data, rows=changed_rows).input_sha256,
        replace(data, phrase_vectors=changed_queries).input_sha256,
        replace(data, query=resolved).input_sha256,
        replace(data, rows=changed_source).input_sha256,
    }
    assert len(digests) == 5


def test_empty_corpus_still_requires_declared_zero_rows() -> None:
    data = make_input([], [[1, 0]], [0.5])
    result = reference_select(data)
    assert data.rows == ()
    assert result.members == ()
    assert result.coverage.total_rows == 0
    binding = CorpusBinding.model_validate({**data.bindings[0].model_dump(), "row_count": 1})
    with pytest.raises(ValueError, match="omit or duplicate"):
        replace(data, bindings=(binding,))
