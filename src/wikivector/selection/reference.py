"""Independent scalar oracle for exhaustive topical selection.

``f32-dot-f64-ordered-clamp-gte-v1`` converts stored float32 coordinates to
binary64, multiplies and adds separately in increasing coordinate order, clamps
the final score to [-1, 1], and compares with ``>=``. No tolerance participates
in membership. This module deliberately does not import the blocked scorer or
its numerical kernel: both accumulation and the inclusion decision live here.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from wikivector.contracts import Passage
from wikivector.filters import matches_filter
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.policy import require_scalar_binary64 as require_scalar_binary64
from wikivector.selection.records import (
    BatchCoverage,
    BlockCoverage,
    QualifyingMatch,
    SelectedPassage,
    SelectionCoverage,
    SelectionResult,
    SourceOccurrence,
)


def reference_score(left: npt.NDArray[np.float32], right: npt.NDArray[np.float32]) -> float:
    """Score one pair independently; normalization is checked by SelectionInput.

    The public arithmetic boundary still rejects incompatible shape, dtype and
    nonfinite coordinates. Separate Python statements prevent fused multiply-add
    or a reduction library from changing the declared coordinate order.
    """
    require_scalar_binary64()
    if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
        raise ValueError("reference scores require float32 NumPy coordinate arrays")
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape or left.size == 0:
        raise ValueError("reference score vectors must have matching nonempty dimensions")
    for vector in (left, right):
        if vector.dtype.kind != "f" or vector.dtype.itemsize != 4:
            raise ValueError("reference score coordinates must be stored float32")
    accumulated = 0.0
    for index in range(left.size):
        left_coordinate = float(left[index])
        right_coordinate = float(right[index])
        if not math.isfinite(left_coordinate) or not math.isfinite(right_coordinate):
            raise ValueError("reference score coordinates must be finite")
        product = left_coordinate * right_coordinate
        accumulated = accumulated + product
    score = max(-1.0, min(1.0, accumulated))
    return 0.0 if score == 0.0 else score


def reference_select(data: SelectionInput) -> SelectionResult:
    """Exhaustively scan every eligible row against every phrase with scalar loops."""
    require_scalar_binary64()
    if not isinstance(data, SelectionInput):
        raise ValueError("reference selection requires validated SelectionInput")
    phrases = data.query.query.phrases
    thresholds = data.query.resolved_thresholds
    selected: dict[str, tuple[Passage, list[SourceOccurrence], dict[str, QualifyingMatch]]] = {}
    blocks: list[BlockCoverage] = []
    eligible_count = 0
    for row_index, row in enumerate(data.rows):
        eligible = matches_filter(data.query.query.filters, row.passage.filter_metadata())
        if eligible:
            eligible_count += 1
            qualifying: dict[str, QualifyingMatch] = {}
            for phrase_index, phrase in enumerate(phrases):
                threshold = thresholds[phrase_index].threshold
                score = reference_score(row.vector, data.phrase_vectors[phrase_index])
                # Keep this membership decision independent of the optimized path.
                if score >= threshold:
                    qualifying[phrase.phrase_id] = QualifyingMatch(
                        phrase_id=phrase.phrase_id, score=score, threshold=threshold
                    )
            if qualifying:
                if row.passage.passage_id not in selected:
                    selected[row.passage.passage_id] = (row.passage, [], {})
                _, occurrences, all_matches = selected[row.passage.passage_id]
                occurrences.append(row.occurrence)
                for phrase_id, match in qualifying.items():
                    all_matches[phrase_id] = match
        blocks.append(
            BlockCoverage(
                row_start=row_index,
                row_stop=row_index + 1,
                eligible_rows=int(eligible),
                filtered_rows=int(not eligible),
                batches=(
                    BatchCoverage(
                        phrase_start=0, phrase_stop=len(phrases), compared_rows=int(eligible)
                    ),
                ),
            )
        )
    members: list[SelectedPassage] = []
    for passage_id in sorted(selected):
        passage, occurrences, matches = selected[passage_id]
        ordered_matches = tuple(matches[phrase_id] for phrase_id in sorted(matches))
        best = min(ordered_matches, key=lambda match: (-match.score, match.phrase_id))
        members.append(
            SelectedPassage(
                passage=passage,
                occurrences=tuple(sorted(occurrences, key=lambda occurrence: occurrence.key)),
                matches=ordered_matches,
                best_phrase_id=best.phrase_id,
                best_score=best.score,
            )
        )
    return SelectionResult.create(
        input_sha256=data.input_sha256,
        query=data.query,
        bindings=data.bindings,
        members=tuple(members),
        coverage=SelectionCoverage(
            total_rows=len(data.rows),
            eligible_rows=eligible_count,
            filtered_rows=len(data.rows) - eligible_count,
            phrase_count=len(phrases),
            blocks=tuple(blocks),
        ),
    )
