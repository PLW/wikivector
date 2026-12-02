"""Completion ledgers and result schemas reject incomplete or misleading claims."""

from __future__ import annotations

from typing import Any

import pytest

from tests.selection_fixtures import make_input
from wikivector.contracts import ArtifactRef
from wikivector.filters import EqFilter, FilterSpec
from wikivector.identity import canonical_json, stable_id
from wikivector.selection.records import (
    BatchCoverage,
    BlockCoverage,
    CorpusBinding,
    QualifyingMatch,
    SelectedPassage,
    SelectionCoverage,
    SelectionResult,
    SourceOccurrence,
    members_sha256,
)
from wikivector.selection.reference import reference_select


@pytest.fixture
def result() -> SelectionResult:
    return reference_select(
        make_input([[1, 0], [0, 1]], [[1, 0], [0, 1]], [0.5, 0.5], repeated=True)
    )


def recreate(result: SelectionResult, **changes: Any) -> SelectionResult:
    return SelectionResult.create(**{**result.model_dump(exclude={"selection_id"}), **changes})


@pytest.mark.parametrize("start,stop", [(0, 0), (1, 1), (2, 1), (-1, 1)])
def test_phrase_batch_requires_nonempty_nonnegative_interval(start: int, stop: int) -> None:
    with pytest.raises(ValueError):
        BatchCoverage(phrase_start=start, phrase_stop=stop, compared_rows=1)


@pytest.mark.parametrize("value", [-1, True, 1.0, "1"])
def test_coverage_counts_are_strict_nonnegative_integers(value: object) -> None:
    with pytest.raises(ValueError):
        BatchCoverage.model_validate({"phrase_start": 0, "phrase_stop": 1, "compared_rows": value})


def test_block_requires_all_rows_and_nonempty_batch_ledger() -> None:
    batch = BatchCoverage(phrase_start=0, phrase_stop=2, compared_rows=2)
    with pytest.raises(ValueError, match="every block row"):
        BlockCoverage(row_start=0, row_stop=3, eligible_rows=2, filtered_rows=0, batches=(batch,))
    with pytest.raises(ValueError):
        BlockCoverage(row_start=0, row_stop=2, eligible_rows=2, filtered_rows=0, batches=())
    with pytest.raises(ValueError, match="nonempty"):
        BlockCoverage(row_start=2, row_stop=2, eligible_rows=0, filtered_rows=0, batches=(batch,))


@pytest.mark.parametrize(
    "intervals",
    [((1, 2),), ((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 1), (0, 1)), ((0, 3), (3, 4), (3, 4))],
)
def test_phrase_batches_cannot_be_missing_overlapping_or_duplicated(
    intervals: tuple[tuple[int, int], ...],
) -> None:
    batches = tuple(
        BatchCoverage(phrase_start=start, phrase_stop=stop, compared_rows=2)
        for start, stop in intervals
    )
    with pytest.raises(ValueError, match="contiguous"):
        BlockCoverage(row_start=0, row_stop=3, eligible_rows=2, filtered_rows=1, batches=batches)


@pytest.mark.parametrize("compared", [0, 1, 3])
def test_each_batch_must_compare_every_eligible_row(compared: int) -> None:
    with pytest.raises(ValueError, match="all eligible rows"):
        BlockCoverage(
            row_start=0,
            row_stop=3,
            eligible_rows=2,
            filtered_rows=1,
            batches=(BatchCoverage(phrase_start=0, phrase_stop=2, compared_rows=compared),),
        )


def test_coverage_cannot_omit_or_duplicate_row_blocks(result: SelectionResult) -> None:
    ledger = result.coverage.model_dump()
    for blocks in (
        result.coverage.blocks[:-1],
        result.coverage.blocks[1:],
        (*result.coverage.blocks, result.coverage.blocks[-1]),
        (result.coverage.blocks[0], *result.coverage.blocks),
    ):
        with pytest.raises(ValueError):
            SelectionCoverage.model_validate({**ledger, "blocks": blocks})


def test_coverage_requires_final_phrase_batch_even_when_filtered() -> None:
    block = BlockCoverage(
        row_start=0,
        row_stop=2,
        eligible_rows=0,
        filtered_rows=2,
        batches=(BatchCoverage(phrase_start=0, phrase_stop=1, compared_rows=0),),
    )
    with pytest.raises(ValueError, match="every phrase batch"):
        SelectionCoverage(
            total_rows=2, eligible_rows=0, filtered_rows=2, phrase_count=2, blocks=(block,)
        )


@pytest.mark.parametrize("field", ["total_rows", "eligible_rows", "filtered_rows", "phrase_count"])
def test_declared_totals_must_equal_completed_ledger(result: SelectionResult, field: str) -> None:
    data = result.coverage.model_dump()
    data[field] += 1
    with pytest.raises(ValueError):
        SelectionCoverage.model_validate(data)


def test_complete_filtered_and_empty_ledgers_are_explicit() -> None:
    empty = SelectionCoverage(
        total_rows=0, eligible_rows=0, filtered_rows=0, phrase_count=1, blocks=()
    )
    assert empty.compared_pairs == 0
    filtered = SelectionCoverage(
        total_rows=2,
        eligible_rows=0,
        filtered_rows=2,
        phrase_count=2,
        blocks=(
            BlockCoverage(
                row_start=0,
                row_stop=2,
                eligible_rows=0,
                filtered_rows=2,
                batches=(
                    BatchCoverage(phrase_start=0, phrase_stop=1, compared_rows=0),
                    BatchCoverage(phrase_start=1, phrase_stop=2, compared_rows=0),
                ),
            ),
        ),
    )
    assert filtered.compared_pairs == 0


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), -float("inf"), 1.0000000000001, -1.0000000000001, True, "0.9"],
)
def test_qualifying_scores_must_be_finite_declared_cosine_numbers(score: object) -> None:
    with pytest.raises(ValueError):
        QualifyingMatch.model_validate({"phrase_id": "q", "score": score, "threshold": 0.5})


def test_qualification_is_inclusive_but_never_tolerant() -> None:
    import math

    assert QualifyingMatch(phrase_id="q", score=0.5, threshold=0.5).score == 0.5
    with pytest.raises(ValueError, match="score >= threshold exactly"):
        QualifyingMatch(phrase_id="q", score=math.nextafter(0.5, -math.inf), threshold=0.5)


def test_best_match_must_be_qualifying_and_lexical_ties_are_exact(result: SelectionResult) -> None:
    member = result.members[0]
    matches = (
        QualifyingMatch(phrase_id="A", score=0.87, threshold=0.85),
        QualifyingMatch(phrase_id="B", score=0.87, threshold=0.80),
    )
    values = {**member.model_dump(), "matches": matches, "best_phrase_id": "A", "best_score": 0.87}
    accepted = SelectedPassage.model_validate(values)
    assert accepted.best_phrase_id == "A"
    for changes in (
        {"best_phrase_id": "B"},
        {"best_phrase_id": "unqualified-A", "best_score": 0.92},
        {"best_score": 0.9},
    ):
        with pytest.raises(ValueError, match="strongest qualifying"):
            SelectedPassage.model_validate({**values, **changes})


def test_match_order_and_uniqueness_are_part_of_result_contract(result: SelectionResult) -> None:
    member = result.members[0]
    a = QualifyingMatch(phrase_id="A", score=1.0, threshold=0.5)
    b = QualifyingMatch(phrase_id="B", score=0.5, threshold=0.5)
    for matches in ((b, a), (a, a), ()):
        with pytest.raises(ValueError):
            SelectedPassage.model_validate(
                {
                    **member.model_dump(),
                    "matches": matches,
                    "best_phrase_id": "A",
                    "best_score": 1.0,
                }
            )


def test_occurrence_order_uniqueness_and_source_metadata_are_checked(
    result: SelectionResult,
) -> None:
    member = result.members[0]
    a, b = member.occurrences
    for occurrences in ((b, a), (a, a), ()):
        with pytest.raises(ValueError):
            SelectedPassage.model_validate({**member.model_dump(), "occurrences": occurrences})
    wrong = a.model_copy(update={"revision": a.revision.model_copy(update={"title": "Wrong"})})
    with pytest.raises(ValueError, match="passage/source occurrence mismatch"):
        SelectedPassage.model_validate({**member.model_dump(), "occurrences": (wrong, b)})


def test_result_rejects_unsorted_and_duplicate_passages(result: SelectionResult) -> None:
    for members in (tuple(reversed(result.members)), (*result.members, result.members[0])):
        with pytest.raises(ValueError, match="unique, sorted passage"):
            recreate(result, members=members)


def test_result_rejects_unknown_phrases_and_incorrect_resolved_thresholds(
    result: SelectionResult,
) -> None:
    member = result.members[0]
    original = member.matches[0]
    for match in (
        QualifyingMatch(phrase_id="unknown", score=original.score, threshold=original.threshold),
        QualifyingMatch(phrase_id=original.phrase_id, score=original.score, threshold=0.4),
    ):
        changed = SelectedPassage.model_validate(
            {
                **member.model_dump(),
                "matches": (match,),
                "best_phrase_id": match.phrase_id,
                "best_score": match.score,
            }
        )
        with pytest.raises(ValueError, match="differs from the resolved query"):
            recreate(result, members=(changed, *result.members[1:]))


def test_result_cannot_change_filter_without_rejecting_old_members(result: SelectionResult) -> None:
    data = make_input(
        [[1, 0], [0, 1]],
        [[1, 0], [0, 1]],
        [0.5, 0.5],
        repeated=True,
        filters=FilterSpec(all=(EqFilter(op="eq", field="language", value="fr"),)),
    )
    with pytest.raises(ValueError, match="fails the query metadata filter"):
        recreate(result, query=data.query)


def test_result_declared_source_and_query_counts_are_reconciled(result: SelectionResult) -> None:
    binding = result.bindings[0]
    changed = CorpusBinding.model_validate(
        {**binding.model_dump(), "row_count": binding.row_count + 1}
    )
    with pytest.raises(ValueError, match="every declared source row"):
        recreate(result, bindings=(changed, result.bindings[1]))
    one_phrase = make_input([[1, 0]], [[1, 0]], [0.5]).query
    with pytest.raises(ValueError, match="coverage phrase count"):
        recreate(result, query=one_phrase)


def test_result_source_bindings_must_be_unique_and_sorted(result: SelectionResult) -> None:
    with pytest.raises(ValueError, match="sorted by source ID"):
        recreate(result, bindings=tuple(reversed(result.bindings)))
    with pytest.raises(ValueError, match="input source IDs must be unique"):
        recreate(result, bindings=(result.bindings[0], result.bindings[0]))


@pytest.mark.parametrize(
    "change",
    [
        {"source_id": "unknown"},
        {"row_index": 2},
        {"snapshot_id": stable_id("snapshot", {"missing": True})},
    ],
)
def test_selected_occurrence_cannot_escape_bound_source_scope(
    result: SelectionResult, change: dict[str, object]
) -> None:
    member = result.members[0]
    occurrence = SourceOccurrence.model_validate({**member.occurrences[0].model_dump(), **change})
    changed = SelectedPassage.model_validate(
        {
            **member.model_dump(),
            "occurrences": tuple(
                sorted((occurrence, member.occurrences[1]), key=lambda item: item.key)
            ),
        }
    )
    with pytest.raises(ValueError, match="outside input scope"):
        recreate(result, members=(changed, *result.members[1:]))


def test_logical_identity_is_independent_of_valid_blocking(result: SelectionResult) -> None:
    coverage = SelectionCoverage(
        total_rows=4,
        eligible_rows=4,
        filtered_rows=0,
        phrase_count=2,
        blocks=(
            BlockCoverage(
                row_start=0,
                row_stop=4,
                eligible_rows=4,
                filtered_rows=0,
                batches=(
                    BatchCoverage(phrase_start=0, phrase_stop=1, compared_rows=4),
                    BatchCoverage(phrase_start=1, phrase_stop=2, compared_rows=4),
                ),
            ),
        ),
    )
    reblocked = recreate(result, coverage=coverage)
    assert reblocked.coverage != result.coverage
    assert reblocked.selection_id == result.selection_id
    assert reblocked.members_sha256 == result.members_sha256


def test_two_passages_cannot_claim_the_same_source_slot() -> None:
    result = reference_select(make_input([[1, 0], [1, 0]], [[1, 0]], [0.5], same_document=True))
    first, second = result.members
    # The passages legitimately share one revision, so the member itself remains
    # well formed. The result must still reject reuse of the physical source slot.
    changed = SelectedPassage.model_validate(
        {**second.model_dump(), "occurrences": first.occurrences}
    )
    with pytest.raises(ValueError, match="duplicated or outside input scope"):
        recreate(result, members=(first, changed))


def test_selected_occurrences_cannot_exceed_eligible_coverage() -> None:
    result = reference_select(make_input([[1, 0], [1, 0]], [[1, 0]], [0.5]))
    coverage = SelectionCoverage(
        total_rows=2,
        eligible_rows=1,
        filtered_rows=1,
        phrase_count=1,
        blocks=(
            BlockCoverage(
                row_start=0,
                row_stop=2,
                eligible_rows=1,
                filtered_rows=1,
                batches=(BatchCoverage(phrase_start=0, phrase_stop=1, compared_rows=1),),
            ),
        ),
    )
    with pytest.raises(ValueError, match="selected occurrences exceed"):
        recreate(result, coverage=coverage)


def test_member_digest_binds_all_source_links(result: SelectionResult) -> None:
    member = result.members[0]
    occurrence = member.occurrences[0]
    changed_source = occurrence.revision.model_copy(
        update={"source_url": "https://example.org/other/source"}
    )
    changed_occurrence = occurrence.model_copy(update={"revision": changed_source})
    changed = SelectedPassage.model_validate(
        {**member.model_dump(), "occurrences": (changed_occurrence, member.occurrences[1])}
    )
    changed_members = (changed, *result.members[1:])
    assert members_sha256(changed_members) != result.members_sha256
    assert recreate(result, members=changed_members).selection_id != result.selection_id


def test_canonical_json_round_trip_revalidates_identity_and_full_provenance(
    result: SelectionResult,
) -> None:
    serialized = canonical_json(result.model_dump(mode="json"))
    loaded = SelectionResult.model_validate_json(serialized)
    assert loaded == result
    assert loaded.members_sha256 == result.members_sha256
    assert {
        occurrence.revision.source_url
        for member in loaded.members
        for occurrence in member.occurrences
    } == {"https://example.org/w/index.php?oldid=101", "https://example.org/w/index.php?oldid=102"}
    changed = result.model_dump()
    changed["input_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="selection_id does not match"):
        SelectionResult.model_validate(changed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("numerical_policy", "epsilon-gte"),
        ("selection_mode", "ann"),
        ("completeness", "candidate-only"),
        ("schema_version", 2),
        ("schema_version", True),
    ],
)
def test_selection_schema_rejects_unknown_policies_and_claims(
    result: SelectionResult, field: str, value: object
) -> None:
    with pytest.raises(ValueError):
        recreate(result, **{field: value})


def storage_binding_values() -> dict[str, object]:
    snapshot = stable_id("snapshot", {"source": "storage"})
    release = ArtifactRef(
        path="releases/" + "b" * 64 + ".json",
        sha256="d" * 64,
        size_bytes=0,
        media_type="application/json",
    )
    documents = ArtifactRef(
        path="objects/sha256/aa/" + "a" * 64,
        sha256="a" * 64,
        size_bytes=0,
        media_type="application/x-ndjson",
    )
    traceable = ArtifactRef(
        path="objects/sha256/cc/" + "c" * 64,
        sha256="c" * 64,
        size_bytes=0,
        media_type="application/x-ndjson",
    )
    return {
        "source_id": "storage-release:v1:" + "b" * 64,
        "snapshot_id": snapshot,
        "row_count": 0,
        "kind": "storage-release",
        "release": release,
        "documents": documents,
        "traceable_passages": traceable,
    }


def test_storage_binding_requires_complete_provenance_references() -> None:
    values = storage_binding_values()
    assert CorpusBinding.model_validate(values).kind == "storage-release"
    for name in ("release", "documents", "traceable_passages"):
        with pytest.raises(ValueError, match="provenance references"):
            CorpusBinding.model_validate({**values, name: None})
    with pytest.raises(ValueError, match="provenance references"):
        CorpusBinding.model_validate({**values, "source_id": "synthetic"})
    with pytest.raises(ValueError, match="synthetic binding"):
        CorpusBinding.model_validate({**values, "kind": "synthetic"})


@pytest.mark.parametrize(
    "source_id",
    [
        "storage-release:v1:",
        "storage-release:v1:" + "b" * 63,
        "storage-release:v1:" + "b" * 65,
        "storage-release:v1:" + "B" * 64,
        "storage-release:v2:" + "b" * 64,
        "storage-release:v1:" + "b" * 64 + ":extra",
    ],
)
def test_storage_binding_identity_requires_a_complete_versioned_digest(source_id: str) -> None:
    with pytest.raises(ValueError, match="release and provenance references"):
        CorpusBinding.model_validate({**storage_binding_values(), "source_id": source_id})


@pytest.mark.parametrize(
    "field,changes",
    [
        ("release", {"path": "releases/" + "c" * 64 + ".json"}),
        ("release", {"media_type": "application/x-ndjson"}),
        ("documents", {"media_type": "application/json"}),
        ("traceable_passages", {"media_type": "application/json"}),
        ("documents", {"path": "objects/sha256/aa/" + "b" * 64}),
        ("traceable_passages", {"path": "objects/sha256/dd/" + "c" * 64}),
    ],
)
def test_storage_binding_refs_must_match_identity_content_keys_and_media(
    field: str, changes: dict[str, object]
) -> None:
    values = storage_binding_values()
    original = values[field]
    assert isinstance(original, ArtifactRef)
    values[field] = ArtifactRef.model_validate({**original.model_dump(), **changes})
    with pytest.raises(ValueError, match="reference path/media|JSONL content objects"):
        CorpusBinding.model_validate(values)
