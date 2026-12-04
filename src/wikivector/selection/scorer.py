"""Blocked exhaustive OR selection with a complete block/batch ledger."""

from __future__ import annotations

import numpy as np

from wikivector.contracts import Passage
from wikivector.filters import matches_filter
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.numerics import score_matrix
from wikivector.selection.records import (
    BatchCoverage,
    BlockCoverage,
    QualifyingMatch,
    SelectedPassage,
    SelectionCoverage,
    SelectionResult,
    SourceOccurrence,
)
from wikivector.selection.reference import require_scalar_binary64


def blocked_select(
    data: SelectionInput,
    *,
    passage_block_size: int = 256,
    phrase_batch_size: int = 32,
    force_reference: bool = False,
) -> SelectionResult:
    """Select the union over all eligible rows and all phrases, with no result cap.

    Completion is represented only after every row block and every phrase batch
    has been processed. Repeated passage IDs consolidate their qualifying matches
    while retaining each validated source occurrence.
    """
    if not isinstance(data, SelectionInput):
        raise ValueError("blocked selection requires validated SelectionInput")
    require_scalar_binary64()
    for label, value in (
        ("passage_block_size", passage_block_size),
        ("phrase_batch_size", phrase_batch_size),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    if type(force_reference) is not bool:
        raise ValueError("force_reference must be a boolean")
    phrase_count = len(data.phrase_ids)
    selected: dict[str, tuple[Passage, list[SourceOccurrence], dict[str, QualifyingMatch]]] = {}
    blocks: list[BlockCoverage] = []
    eligible_count = 0
    for row_start in range(0, len(data.rows), passage_block_size):
        row_stop = min(row_start + passage_block_size, len(data.rows))
        eligible = [
            row
            for row in data.rows[row_start:row_stop]
            if matches_filter(data.query.query.filters, row.passage.filter_metadata())
        ]
        eligible_count += len(eligible)
        qualifying: list[dict[str, QualifyingMatch]] = [{} for _ in eligible]
        passage_vectors = np.stack([row.vector for row in eligible]) if eligible else None
        batches: list[BatchCoverage] = []
        for phrase_start in range(0, phrase_count, phrase_batch_size):
            phrase_stop = min(phrase_start + phrase_batch_size, phrase_count)
            thresholds = data.query.resolved_thresholds[phrase_start:phrase_stop]
            if passage_vectors is not None:
                scores = score_matrix(
                    passage_vectors,
                    data.phrase_vectors[phrase_start:phrase_stop],
                    force_reference=force_reference,
                )
                limits = np.array([item.threshold for item in thresholds], dtype=np.float64)
                row_indices, phrase_indices = np.nonzero(scores >= limits[None, :])
                for row_index, phrase_index in zip(row_indices, phrase_indices, strict=True):
                    local_row, local_phrase = int(row_index), int(phrase_index)
                    threshold = thresholds[local_phrase]
                    qualifying[local_row][threshold.phrase_id] = QualifyingMatch(
                        phrase_id=threshold.phrase_id,
                        score=float(scores[local_row, local_phrase]),
                        threshold=threshold.threshold,
                    )
            batches.append(
                BatchCoverage(
                    phrase_start=phrase_start,
                    phrase_stop=phrase_stop,
                    compared_rows=len(eligible),
                )
            )
        for row, matches in zip(eligible, qualifying, strict=True):
            if not matches:
                continue
            prior = selected.setdefault(row.passage.passage_id, (row.passage, [], {}))
            prior[1].append(row.occurrence)
            prior[2].update(matches)
        blocks.append(
            BlockCoverage(
                row_start=row_start,
                row_stop=row_stop,
                eligible_rows=len(eligible),
                filtered_rows=row_stop - row_start - len(eligible),
                batches=tuple(batches),
            )
        )
    members: list[SelectedPassage] = []
    for passage_id in sorted(selected):
        passage, occurrences, matches = selected[passage_id]
        ordered_matches = tuple(matches[phrase_id] for phrase_id in sorted(matches))
        best = min(ordered_matches, key=lambda item: (-item.score, item.phrase_id))
        members.append(
            SelectedPassage(
                passage=passage,
                occurrences=tuple(sorted(occurrences, key=lambda item: item.key)),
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
            phrase_count=phrase_count,
            blocks=tuple(blocks),
        ),
    )
