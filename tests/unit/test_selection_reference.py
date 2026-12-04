"""Hand-labeled scalar membership, independent of the blocked implementation."""

from __future__ import annotations

import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.selection_fixtures import make_input
from wikivector.filters import EqFilter, FilterSpec, InFilter
from wikivector.selection import policy
from wikivector.selection.reference import reference_score, reference_select


def test_hand_labeled_union_and_all_qualifying_reasons() -> None:
    root_three_quarters = math.sqrt(0.75)
    data = make_input(
        [[1, 0], [0, 1], [-1, 0], [0.5, root_three_quarters], [-0.5, root_three_quarters]],
        [[1, 0], [0, 1]],
        [0.5, 0.75],
        ["x", "y"],
    )
    result = reference_select(data)
    members = {item.passage.ordinal: item for item in result.members}
    assert set(members) == {0, 1, 3, 4}
    assert [match.phrase_id for match in members[3].matches] == ["x", "y"]
    assert members[3].matches[0].score == 0.5
    assert members[3].best_phrase_id == "y"
    assert members[3].best_score == float(np.float32(root_three_quarters))
    assert [match.phrase_id for match in members[4].matches] == ["y"]
    assert result.coverage.total_rows == result.coverage.eligible_rows == 5
    assert result.coverage.compared_pairs == 10


def test_empty_input_is_complete_with_no_blocks() -> None:
    data = make_input([], [[1, 0]], [0.5])
    result = reference_select(data)
    assert result.members == ()
    assert result.coverage.blocks == ()
    assert result.coverage.total_rows == result.coverage.compared_pairs == 0
    assert result.completeness == "exhaustive-for-inputs"


@pytest.mark.parametrize("threshold,expected", [(1.0, {0}), (0.0, {0, 1}), (-1.0, {0, 1, 2})])
def test_extreme_thresholds_and_inclusive_comparison(threshold: float, expected: set[int]) -> None:
    result = reference_select(make_input([[1, 0], [0, 1], [-1, 0]], [[1, 0]], [threshold]))
    assert {item.passage.ordinal for item in result.members} == expected


@pytest.mark.parametrize("direction,expected", [(-math.inf, True), (0.5, True), (math.inf, False)])
def test_half_score_boundary_has_no_tolerance(direction: float, expected: bool) -> None:
    threshold = math.nextafter(0.5, direction)
    result = reference_select(make_input([[1, 0]], [[0.5, math.sqrt(0.75)]], [threshold]))
    assert bool(result.members) is expected
    if expected:
        assert result.members[0].best_score == 0.5


def test_no_match_has_an_exhaustive_receipt() -> None:
    result = reference_select(make_input([[-1, 0]], [[1, 0]], [0.0]))
    assert result.members == ()
    assert result.coverage.eligible_rows == 1
    assert result.coverage.compared_pairs == 1


def test_nonqualifying_highest_score_is_not_the_inclusion_reason() -> None:
    data = make_input(
        [[1, 0]],
        [[0.92, math.sqrt(1 - 0.92**2)], [0.87, math.sqrt(1 - 0.87**2)]],
        [0.95, 0.85],
        ["A", "B"],
    )
    assert reference_score(data.rows[0].vector, data.phrase_vectors[0]) == 0.9200000166893005
    member = reference_select(data).members[0]
    assert tuple(item.phrase_id for item in member.matches) == ("B",)
    assert member.best_phrase_id == "B"
    assert member.best_score == 0.8700000047683716


def test_tied_qualifying_scores_choose_smallest_phrase_id() -> None:
    result = reference_select(make_input([[1, 0]], [[1, 0], [1, 0]], [1.0, 1.0], ["z", "a"]))
    member = result.members[0]
    assert tuple(item.phrase_id for item in member.matches) == ("a", "z")
    assert member.best_phrase_id == "a"
    assert member.best_score == 1.0


@pytest.mark.parametrize(
    "filters,expected",
    [
        (FilterSpec(), {0, 1, 2, 3}),
        (
            FilterSpec(all=(EqFilter(op="eq", field="categories", value="Machine learning"),)),
            {0, 2},
        ),
        (FilterSpec(all=(InFilter(op="in", field="categories", values=("Harbors",)),)), {1, 3}),
        (FilterSpec(all=(EqFilter(op="eq", field="language", value="fr"),)), set()),
        (FilterSpec(all=(EqFilter(op="eq", field="section_path", value="Absent"),)), set()),
    ],
)
def test_metadata_filter_has_hand_labeled_truth_table(
    filters: FilterSpec, expected: set[int]
) -> None:
    data = make_input([[1, 0]] * 4, [[1, 0]], [1.0], filters=filters)
    result = reference_select(data)
    assert {item.passage.ordinal for item in result.members} == expected
    assert result.coverage.eligible_rows == len(expected)
    assert result.coverage.filtered_rows == 4 - len(expected)
    assert all(
        block.batches[0].compared_rows == block.eligible_rows for block in result.coverage.blocks
    )


def test_duplicate_matches_keep_each_snapshot_source_occurrence() -> None:
    data = make_input([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1.0, 1.0], repeated=True)
    result = reference_select(data)
    assert len(result.members) == 2
    assert result.coverage.total_rows == 4
    for member in result.members:
        assert len(member.occurrences) == 2
        assert tuple(item.source_id for item in member.occurrences) == (
            "synthetic-a",
            "synthetic-b",
        )
        assert len({item.snapshot_id for item in member.occurrences}) == 2
        assert all(
            item.revision.revision_id == member.passage.revision_id for item in member.occurrences
        )
        assert all(
            item.revision.source_url.startswith("https://example.org/")
            for item in member.occurrences
        )


def test_reference_does_not_depend_on_blocked_kernel_or_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wikivector.selection import numerics, scorer

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("optimized implementation was called by reference")

    monkeypatch.setattr(numerics, "score_matrix", forbidden)
    monkeypatch.setattr(scorer, "blocked_select", forbidden)
    result = reference_select(make_input([[1, 0]], [[1, 0]], [1.0]))
    assert len(result.members) == 1


@pytest.mark.parametrize(
    "left,right",
    [
        (np.array([1, 0], dtype=np.float64), np.array([1, 0], dtype=np.float32)),
        (np.array([[1, 0]], dtype=np.float32), np.array([1, 0], dtype=np.float32)),
        (np.array([1], dtype=np.float32), np.array([1, 0], dtype=np.float32)),
        (np.array([], dtype=np.float32), np.array([], dtype=np.float32)),
        (np.array([np.nan, 0], dtype=np.float32), np.array([1, 0], dtype=np.float32)),
        (np.array([1, 0], dtype=np.float32), np.array([np.inf, 0], dtype=np.float32)),
    ],
)
def test_reference_arithmetic_rejects_invalid_representation(left: object, right: object) -> None:
    with pytest.raises(ValueError):
        reference_score(left, right)  # type: ignore[arg-type]


def test_unsupported_scalar_runtime_cannot_claim_the_numerical_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsupported = SimpleNamespace(radix=2, mant_dig=24, max_exp=128, min_exp=-125, rounds=1)
    with monkeypatch.context() as patch:
        patch.setattr(policy.sys, "float_info", unsupported)
        with pytest.raises(RuntimeError, match="binary64"):
            reference_select(make_input([], [[1, 0]], [0.0]))


@pytest.mark.parametrize("rounding_mode", [0x400, 0x800, 0xC00])
def test_live_rounding_modes_are_rejected_in_an_isolated_linux_process(rounding_mode: int) -> None:
    # The supported deployment target is Linux x86_64; libc's FE_* constants
    # below are its ABI. The child restores the environment even on failure.
    script = """
import ctypes
import math
import sys
import numpy as np
from tests.selection_fixtures import make_input
from wikivector.selection.reference import reference_score, reference_select
from wikivector.selection.numerics import score_matrix
from wikivector.selection.scorer import blocked_select

p = np.array([.5,.5,.5,.5,2**-30,-2**-30], dtype=np.float32)
q = np.array([.5,-.5,.5,.5,2**-30,2**-30], dtype=np.float32)
data = make_input([p], [q], [math.nextafter(.5, math.inf)])
assert reference_score(p, q) == .5
assert not reference_select(data).members
libc = ctypes.CDLL(None)
libc.fegetround.restype = ctypes.c_int
libc.fesetround.argtypes = [ctypes.c_int]
libc.fesetround.restype = ctypes.c_int
previous = libc.fegetround()
try:
    assert libc.fesetround(int(sys.argv[1])) == 0
    for operation in (
        lambda: reference_score(p, q),
        lambda: score_matrix(p[None, :], q[None, :]),
        lambda: reference_select(data),
        lambda: blocked_select(data),
    ):
        try:
            operation()
        except RuntimeError as error:
            assert 'round-to-nearest' in str(error)
        else:
            raise AssertionError('altered live rounding mode was accepted')
finally:
    assert libc.fesetround(previous) == 0
assert reference_score(p, q) == .5
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(rounding_mode)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("mode_bits", [1 << 6, 1 << 15, (1 << 6) | (1 << 15)])
def test_denormal_modes_are_rejected_in_an_isolated_linux_process(mode_bits: int) -> None:
    # Linux x86_64 glibc fenv_t consists of the 28-byte x87 environment followed
    # by uint32 MXCSR (bits/fenv.h). No compiler or additional runtime is needed.
    script = """
import ctypes
import sys
import numpy as np
from wikivector.selection.reference import reference_score
from wikivector.selection.numerics import score_matrix

class Environment(ctypes.Structure):
    _fields_ = [('x87', ctypes.c_ubyte * 28), ('mxcsr', ctypes.c_uint32)]

assert ctypes.sizeof(Environment) == 32
libc = ctypes.CDLL(None)
libc.fegetenv.argtypes = [ctypes.POINTER(Environment)]
libc.fesetenv.argtypes = [ctypes.POINTER(Environment)]
previous = Environment()
assert libc.fegetenv(ctypes.byref(previous)) == 0
changed = Environment.from_buffer_copy(previous)
changed.mxcsr |= int(sys.argv[1])
p = np.array([0x3f800000, 1], dtype=np.uint32).view(np.float32)
q = np.array([0, 1], dtype=np.float32)
assert reference_score(p, q) == float.fromhex('0x1p-149')
try:
    assert libc.fesetenv(ctypes.byref(changed)) == 0
    for operation in (
        lambda: reference_score(p, q),
        lambda: score_matrix(p[None, :], q[None, :]),
    ):
        try:
            operation()
        except RuntimeError as error:
            assert 'subnormals' in str(error)
        else:
            raise AssertionError('DAZ/FTZ mode was accepted')
finally:
    assert libc.fesetenv(ctypes.byref(previous)) == 0
assert reference_score(p, q) == float.fromhex('0x1p-149')
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(mode_bits)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
