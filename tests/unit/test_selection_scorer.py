"""Exhaustive union, monotonicity, batching, filtering and source occurrence tests."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.selection_fixtures import make_input
from wikivector.contracts import QuerySpec, ResolvedQuery
from wikivector.filters import EqFilter, FilterSpec
from wikivector.selection import numerics, scorer
from wikivector.selection.reference import reference_select
from wikivector.selection.scorer import blocked_select


def random_unit_vectors(rng: np.random.Generator, count: int, dimension: int) -> Any:
    values = rng.normal(size=(count, dimension))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values.astype(np.float32)


@pytest.mark.parametrize("passage_block_size", [1, 2, 3, 16])
@pytest.mark.parametrize("phrase_batch_size", [1, 2, 3, 16])
def test_hand_oracle_matches_for_every_batching_combination(
    passage_block_size: int, phrase_batch_size: int
) -> None:
    data = make_input(
        [[1, 0], [0, 1], [-1, 0], [0, -1], [0.5, math.sqrt(0.75)]],
        [[1, 0], [0, 1], [-1, 0]],
        [0.5, 1.0, 1.0],
        ["east", "north", "west"],
        repeated=True,
    )
    expected = reference_select(data)
    actual = blocked_select(
        data, passage_block_size=passage_block_size, phrase_batch_size=phrase_batch_size
    )
    assert {item.passage.ordinal for item in actual.members} == {0, 1, 2, 4}
    assert actual.members == expected.members
    assert actual.selection_id == expected.selection_id
    assert actual.coverage.compared_pairs == 30
    assert actual.coverage.total_rows == 10


def test_union_accumulates_across_all_phrase_batches() -> None:
    data = make_input(np.eye(5, dtype=np.float32), np.eye(5, dtype=np.float32), [1.0] * 5)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=1)
    assert {item.passage.ordinal for item in result.members} == {0, 1, 2, 3, 4}
    for member in result.members:
        assert tuple(item.phrase_id for item in member.matches) == (f"q{member.passage.ordinal}",)
    assert [len(block.batches) for block in result.coverage.blocks] == [5, 5, 5]
    assert result.coverage.compared_pairs == 25


def test_regression_b_qualifies_after_a_fails_in_an_earlier_batch() -> None:
    data = make_input(
        [[1, 0]],
        [[0.92, math.sqrt(1 - 0.92**2)], [0.87, math.sqrt(1 - 0.87**2)]],
        [0.95, 0.85],
        ["A", "B"],
    )
    member = blocked_select(data, phrase_batch_size=1).members[0]
    assert tuple(item.phrase_id for item in member.matches) == ("B",)
    assert member.best_phrase_id == "B"
    assert member.best_score == 0.8700000047683716


def test_qualifying_reasons_and_ties_survive_batches_and_duplicate_occurrences() -> None:
    data = make_input([[1, 0]], [[1, 0]] * 5, [0.0] * 5, ["z", "b", "a", "c", "y"], repeated=True)
    result = blocked_select(data, passage_block_size=1, phrase_batch_size=2)
    assert len(result.members) == 1
    member = result.members[0]
    assert tuple(item.phrase_id for item in member.matches) == ("a", "b", "c", "y", "z")
    assert member.best_phrase_id == "a"
    assert len(member.occurrences) == 2
    assert member.occurrences[0].snapshot_id != member.occurrences[1].snapshot_id
    assert result.coverage.compared_pairs == 10


def test_no_top_k_or_per_document_cap() -> None:
    data = make_input([[1, 0]] * 101, [[1, 0]], [1.0], same_document=True)
    result = blocked_select(data, passage_block_size=7, phrase_batch_size=1)
    assert len(result.members) == 101
    assert len({item.passage.document_id for item in result.members}) == 1
    assert result.coverage.compared_pairs == 101


@pytest.mark.parametrize(
    "threshold,expected", [(0.0, True), (math.nextafter(0.0, math.inf), False)]
)
def test_cancellation_boundary_uses_declared_rule_exactly(threshold: float, expected: bool) -> None:
    value = math.sqrt(0.5)
    data = make_input([[value, 2**-30, value]], [[value, 2**-30, -value]], [threshold])
    result = blocked_select(data)
    assert bool(result.members) is expected
    assert result.members == reference_select(data).members


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    row_count=st.integers(0, 12),
    phrase_count=st.integers(1, 8),
    dimension=st.integers(1, 24),
    passage_block_size=st.integers(1, 16),
    phrase_batch_size=st.integers(1, 10),
)
def test_randomized_batching_preserves_exact_oracle_members(
    seed: int,
    row_count: int,
    phrase_count: int,
    dimension: int,
    passage_block_size: int,
    phrase_batch_size: int,
) -> None:
    rng = np.random.default_rng(seed)
    vectors = random_unit_vectors(rng, row_count, dimension)
    phrases = random_unit_vectors(rng, phrase_count, dimension)
    thresholds = rng.choice([-1.0, 0.0, 0.25, 0.5, 0.85, 1.0], size=phrase_count).tolist()
    data = make_input(vectors, phrases, thresholds)
    reference = reference_select(data)
    result = blocked_select(
        data, passage_block_size=passage_block_size, phrase_batch_size=phrase_batch_size
    )
    assert result.members == reference.members
    assert result.selection_id == reference.selection_id
    assert result.coverage.compared_pairs == row_count * phrase_count


@settings(max_examples=35, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), dimension=st.integers(2, 20))
def test_adding_phrase_and_lowering_thresholds_are_monotone(seed: int, dimension: int) -> None:
    rng = np.random.default_rng(seed)
    vectors = random_unit_vectors(rng, 9, dimension)
    phrases = random_unit_vectors(rng, 4, dimension)
    baseline = blocked_select(
        make_input(vectors, phrases[:3], [0.6, 0.3, -0.1]), phrase_batch_size=1
    )
    added = blocked_select(
        make_input(vectors, phrases, [0.6, 0.3, -0.1, -0.5]), phrase_batch_size=2
    )
    lowered = blocked_select(
        make_input(vectors, phrases[:3], [0.3, 0.0, -0.4]), phrase_batch_size=3
    )
    base_ids = {item.passage_id for item in baseline.members}
    assert base_ids <= {item.passage_id for item in added.members}
    assert base_ids <= {item.passage_id for item in lowered.members}


def test_passage_and_phrase_permutations_preserve_members_and_tie_breaks() -> None:
    data = make_input(
        [[1, 0], [0, 1], [-1, 0]],
        [[1, 0], [0, 1], [1, 0]],
        [0.0] * 3,
        ["z", "b", "a"],
        repeated=True,
    )
    expected = blocked_select(data, passage_block_size=2, phrase_batch_size=2)
    shuffled_rows = replace(data, rows=tuple(reversed(data.rows)))
    assert shuffled_rows.input_sha256 == data.input_sha256
    assert (
        blocked_select(shuffled_rows, passage_block_size=1, phrase_batch_size=1).members
        == expected.members
    )
    order = (2, 0, 1)
    query = QuerySpec.model_validate(
        {
            **data.query.query.model_dump(),
            "phrases": tuple(data.query.query.phrases[i] for i in order),
        }
    )
    resolved = ResolvedQuery(
        query=query,
        resolved_thresholds=tuple(data.query.resolved_thresholds[i] for i in order),
    )
    permuted = replace(
        shuffled_rows,
        query=resolved,
        phrase_ids=tuple(data.phrase_ids[i] for i in order),
        phrase_vectors=data.phrase_vectors[list(order)],
    )
    actual = blocked_select(permuted, passage_block_size=5, phrase_batch_size=1)
    assert actual.members == expected.members


def test_filter_exclusions_and_each_phrase_batch_are_accounted_for() -> None:
    filters = FilterSpec(all=(EqFilter(op="eq", field="categories", value="Machine learning"),))
    data = make_input([[1, 0]] * 6, [[1, 0]] * 5, [1.0] * 5, filters=filters)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=2)
    assert {item.passage.ordinal for item in result.members} == {0, 2, 4}
    assert result.members == reference_select(data).members
    assert result.coverage.eligible_rows == result.coverage.filtered_rows == 3
    assert result.coverage.compared_pairs == 15
    for block in result.coverage.blocks:
        assert block.eligible_rows == block.filtered_rows == 1
        assert [
            (item.phrase_start, item.phrase_stop, item.compared_rows) for item in block.batches
        ] == [(0, 2, 1), (2, 4, 1), (4, 5, 1)]


def test_all_filtered_blocks_record_every_zero_row_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    data = make_input(
        [[1, 0]] * 3,
        [[1, 0]] * 3,
        [1.0] * 3,
        filters=FilterSpec(all=(EqFilter(op="eq", field="language", value="fr"),)),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("filtered rows must not enter numerical kernel")

    monkeypatch.setattr(scorer, "score_matrix", forbidden)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=2)
    assert result.members == ()
    assert result.coverage.filtered_rows == 3
    assert [len(block.batches) for block in result.coverage.blocks] == [2, 2]
    assert all(
        batch.compared_rows == 0 for block in result.coverage.blocks for batch in block.batches
    )


def test_empty_input_retains_complete_empty_coverage() -> None:
    result = blocked_select(make_input([], [[1, 0]], [1.0]), passage_block_size=2)
    assert result.coverage.total_rows == 0
    assert result.coverage.blocks == ()
    assert result.members == ()


def test_unsupported_fast_kernel_and_explicit_fallback_preserve_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = make_input([[1, 0], [0, 1]], [[0.5, math.sqrt(0.75)]], [math.nextafter(0.5, math.inf)])
    expected = reference_select(data)
    assert blocked_select(data, force_reference=True).members == expected.members
    monkeypatch.setattr(numerics, "_numpy_binary64_available", lambda: False)
    assert blocked_select(data).members == expected.members


@pytest.mark.fault
def test_late_batch_failure_does_not_return_a_complete_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = make_input([[1, 0]], [[1, 0]] * 3, [1.0] * 3)
    real = scorer.score_matrix
    calls = 0

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated computation interruption")
        return real(*args, **kwargs)

    monkeypatch.setattr(scorer, "score_matrix", interrupted)
    with pytest.raises(OSError, match="interruption"):
        blocked_select(data, phrase_batch_size=1)
    assert calls == 2


@pytest.mark.parametrize("name", ["passage_block_size", "phrase_batch_size"])
@pytest.mark.parametrize("value", [0, -1, True, 2.5, "2"])
def test_invalid_batch_sizes_are_rejected(name: str, value: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        blocked_select(make_input([[1, 0]], [[1, 0]], [1.0]), **{name: value})  # type: ignore[arg-type]
