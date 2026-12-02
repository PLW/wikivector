"""Exact policy checks plus a genuinely independent rational diagnostic."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wikivector.selection import numerics
from wikivector.selection.numerics import score_matrix
from wikivector.selection.reference import reference_score


def normalized(rng: np.random.Generator, count: int, dimension: int) -> Any:
    values = rng.normal(size=(count, dimension))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values.astype(np.float32)


def rational_dot(left: Any, right: Any) -> tuple[Fraction, Fraction]:
    exact = Fraction(0)
    absolute_products = Fraction(0)
    for x, y in zip(left, right, strict=True):
        product = Fraction.from_float(float(x)) * Fraction.from_float(float(y))
        exact += product
        absolute_products += abs(product)
    return exact, absolute_products


@pytest.mark.parametrize("dimension", [1, 2, 3, 7, 31, 128, 768])
def test_random_scores_against_exact_rational_diagnostic(dimension: int) -> None:
    rng = np.random.default_rng(1200 + dimension)
    left, right = normalized(rng, 3, dimension), normalized(rng, 4, dimension)
    scores = score_matrix(left, right)
    unit_roundoff = Fraction(1, 2**53)
    roundings = dimension - 1
    gamma = roundings * unit_roundoff / (1 - roundings * unit_roundoff)
    for row in range(len(left)):
        for phrase in range(len(right)):
            exact, absolute_products = rational_dot(left[row], right[phrase])
            clipped_exact = max(Fraction(-1), min(Fraction(1), exact))
            observed = Fraction.from_float(float(scores[row, phrase]))
            assert abs(observed - clipped_exact) <= gamma * absolute_products
            assert (
                float(scores[row, phrase]).hex() == reference_score(left[row], right[phrase]).hex()
            )


def test_cancellation_demonstrates_declared_boundary_instead_of_tolerance() -> None:
    half_root = math.sqrt(0.5)
    left = np.array([[half_root, 2**-30, half_root]], dtype=np.float32)
    right = np.array([[half_root, 2**-30, -half_root]], dtype=np.float32)
    exact, _ = rational_dot(left[0], right[0])
    assert exact == Fraction(1, 2**60)
    score = float(score_matrix(left, right)[0, 0])
    assert score.hex() == "0x0.0p+0"
    assert reference_score(left[0], right[0]).hex() == score.hex()
    assert score >= 0.0
    assert not score >= math.nextafter(0.0, math.inf)


def test_clamp_and_signed_zero_are_exact() -> None:
    left = np.array([[1 + 2**-23, 0], [-1 - 2**-23, 0], [-0.0, 1]], dtype=np.float32)
    right = np.array([[1, 0]], dtype=np.float32)
    scores = score_matrix(left, right)
    assert scores[:, 0].tolist() == [1.0, -1.0, 0.0]
    assert float(scores[2, 0]).hex() == "0x0.0p+0"


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), dimension=st.integers(1, 48))
def test_ordered_kernel_matches_scalar_bits(seed: int, dimension: int) -> None:
    rng = np.random.default_rng(seed)
    left, right = normalized(rng, 3, dimension), normalized(rng, 5, dimension)
    fast = score_matrix(left, right)
    scalar = score_matrix(left, right, force_reference=True)
    assert fast.tobytes() == scalar.tobytes()
    # Reverse physical memory strides without changing coordinate values.
    noncontiguous_left = left[:, ::-1].copy()[:, ::-1]
    noncontiguous_right = right[:, ::-1].copy()[:, ::-1]
    assert score_matrix(noncontiguous_left, noncontiguous_right).tobytes() == fast.tobytes()


@pytest.mark.parametrize("shape", [((0, 2), (3, 2)), ((2, 2), (0, 2)), ((0, 2), (0, 2))])
def test_empty_matrix_axes_keep_the_output_shape(
    shape: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    left, right = (np.zeros(item, dtype=np.float32) for item in shape)
    assert score_matrix(left, right).shape == (shape[0][0], shape[1][0])


def test_big_endian_coordinates_do_not_change_arithmetic() -> None:
    left = np.array([[1, 0], [0.5, math.sqrt(0.75)]], dtype=np.float32)
    assert (
        score_matrix(left.astype(">f4"), left.astype(">f4")).tobytes()
        == score_matrix(left, left).tobytes()
    )


@pytest.mark.parametrize("failure", ["unsupported", "not-implemented", "floating-point"])
def test_unqualified_fast_path_falls_back_to_authoritative_scores(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    left = np.array([[1, 0], [0, 1]], dtype=np.float32)
    right = np.array([[0.5, math.sqrt(0.75)]], dtype=np.float32)
    expected = score_matrix(left, right, force_reference=True)
    calls: list[int] = []

    def tracked(left_row: Any, right_row: Any) -> float:
        calls.append(1)
        return reference_score(left_row, right_row)

    def unavailable(*args: object) -> None:
        if failure == "not-implemented":
            raise NotImplementedError("unsupported kernel")
        raise FloatingPointError("kernel cannot satisfy policy")

    monkeypatch.setattr(numerics, "reference_score", tracked)
    if failure == "unsupported":
        monkeypatch.setattr(numerics, "_numpy_binary64_available", lambda: False)
    else:
        monkeypatch.setattr(numerics, "_ordered_kernel", unavailable)
    assert score_matrix(left, right).tobytes() == expected.tobytes()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "left,right",
    [
        ([[1, 0]], np.ones((1, 2), dtype=np.float32)),
        (np.ones((1, 2), dtype=np.float64), np.ones((1, 2), dtype=np.float32)),
        (np.ones((1, 2), dtype=np.float16), np.ones((1, 2), dtype=np.float32)),
        (np.ones(2, dtype=np.float32), np.ones((1, 2), dtype=np.float32)),
        (np.ones((1, 3), dtype=np.float32), np.ones((1, 2), dtype=np.float32)),
        (np.ones((1, 0), dtype=np.float32), np.ones((1, 0), dtype=np.float32)),
        (np.array([[np.nan, 0]], dtype=np.float32), np.ones((1, 2), dtype=np.float32)),
        (np.ones((1, 2), dtype=np.float32), np.array([[np.inf, 0]], dtype=np.float32)),
    ],
)
def test_invalid_arithmetic_inputs_fail_before_fallback(left: Any, right: Any) -> None:
    with pytest.raises(ValueError):
        score_matrix(left, right, force_reference=True)
