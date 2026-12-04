"""Additive Phase 4 records; the Phase 1 selection schema remains frozen.

The logical result identity deliberately excludes execution coverage partitioning.
Coverage is nevertheless validated and retained in every serialized result.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from wikivector.contracts import (
    ArtifactRef,
    ContentRecord,
    CosineScore,
    NonBlank,
    Passage,
    Record,
    ResolvedQuery,
    Sha256,
    SnapshotId,
    SourceRevision,
)
from wikivector.filters import matches_filter
from wikivector.identity import canonical_json, sha256_text

type NumericalPolicy = Literal["f32-dot-f64-ordered-clamp-gte-v1"]
NUMERICAL_POLICY: NumericalPolicy = "f32-dot-f64-ordered-clamp-gte-v1"
SelectionId = Annotated[str, StringConstraints(pattern=r"^selection-result:v1:[0-9a-f]{64}$")]


class CorpusBinding(Record):
    """One complete, explicitly sized input source; rows use its zero-based slots."""

    source_id: NonBlank
    snapshot_id: SnapshotId
    row_count: int = Field(ge=0)
    kind: Literal["synthetic", "storage-release"]
    release: ArtifactRef | None = None
    documents: ArtifactRef | None = None
    traceable_passages: ArtifactRef | None = None

    @model_validator(mode="after")
    def complete_binding(self) -> Self:
        references = (self.release, self.documents, self.traceable_passages)
        if self.kind == "storage-release":
            if not re.fullmatch(r"storage-release:v1:[0-9a-f]{64}", self.source_id) or any(
                item is None for item in references
            ):
                raise ValueError(
                    "storage-release binding requires release and provenance references"
                )
            assert self.release is not None
            assert self.documents is not None
            assert self.traceable_passages is not None
            if (
                self.release.path != f"releases/{self.source_id.rsplit(':', 1)[1]}.json"
                or self.release.media_type != "application/json"
            ):
                raise ValueError("storage release reference path/media differs from its identity")
            for reference in (self.documents, self.traceable_passages):
                if (
                    reference.path != f"objects/sha256/{reference.sha256[:2]}/{reference.sha256}"
                    or reference.media_type != "application/x-ndjson"
                ):
                    raise ValueError(
                        "source provenance references must identify JSONL content objects"
                    )
        elif any(item is not None for item in references):
            raise ValueError("synthetic binding must not impersonate a storage release")
        return self


class SourceOccurrence(Record):
    """Retain snapshot/release occurrence and the complete revision/source URL."""

    source_id: NonBlank
    snapshot_id: SnapshotId
    row_index: int = Field(ge=0)
    revision: SourceRevision

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.source_id, self.snapshot_id, self.row_index)


def validate_occurrence(passage: Passage, occurrence: SourceOccurrence) -> None:
    for name in ("document_id", "revision_id", "title", "language", "namespace", "is_redirect"):
        if getattr(passage, name) != getattr(occurrence.revision, name):
            raise ValueError(f"passage/source occurrence mismatch: {name}")


class QualifyingMatch(Record):
    phrase_id: NonBlank
    score: CosineScore
    threshold: CosineScore

    @model_validator(mode="after")
    def actually_qualifies(self) -> Self:
        if self.score < self.threshold:
            raise ValueError("a qualifying match must satisfy score >= threshold exactly")
        return self


class SelectedPassage(Record):
    passage: Passage
    occurrences: tuple[SourceOccurrence, ...] = Field(min_length=1)
    matches: tuple[QualifyingMatch, ...] = Field(min_length=1)
    best_phrase_id: NonBlank
    best_score: CosineScore

    @property
    def passage_id(self) -> str:
        return self.passage.passage_id

    @model_validator(mode="after")
    def ordered_and_consistent(self) -> Self:
        keys = tuple(item.key for item in self.occurrences)
        if keys != tuple(sorted(set(keys))):
            raise ValueError("source occurrences must be unique and sorted by source/snapshot/row")
        for occurrence in self.occurrences:
            validate_occurrence(self.passage, occurrence)
        ids = tuple(item.phrase_id for item in self.matches)
        if ids != tuple(sorted(set(ids))):
            raise ValueError("qualifying matches must have unique, sorted phrase IDs")
        best = min(self.matches, key=lambda item: (-item.score, item.phrase_id))
        if self.best_phrase_id != best.phrase_id or self.best_score != best.score:
            raise ValueError("best match must be the strongest qualifying score, then smallest ID")
        return self


class BatchCoverage(Record):
    """One fully processed phrase interval within one passage block."""

    phrase_start: int = Field(ge=0)
    phrase_stop: int = Field(gt=0)
    compared_rows: int = Field(ge=0)

    @model_validator(mode="after")
    def nonempty_interval(self) -> Self:
        if self.phrase_stop <= self.phrase_start:
            raise ValueError("phrase batch interval must be nonempty")
        return self


class BlockCoverage(Record):
    """Input row positions, including explicitly accounted filter exclusions."""

    row_start: int = Field(ge=0)
    row_stop: int = Field(gt=0)
    eligible_rows: int = Field(ge=0)
    filtered_rows: int = Field(ge=0)
    batches: tuple[BatchCoverage, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def complete_block(self) -> Self:
        if self.row_stop <= self.row_start:
            raise ValueError("passage block interval must be nonempty")
        if self.eligible_rows + self.filtered_rows != self.row_stop - self.row_start:
            raise ValueError("eligible and filtered counts must cover every block row")
        start = 0
        for batch in self.batches:
            if batch.phrase_start != start or batch.compared_rows != self.eligible_rows:
                raise ValueError("phrase batches must be contiguous and compare all eligible rows")
            start = batch.phrase_stop
        return self


class SelectionCoverage(Record):
    total_rows: int = Field(ge=0)
    eligible_rows: int = Field(ge=0)
    filtered_rows: int = Field(ge=0)
    phrase_count: int = Field(ge=1)
    blocks: tuple[BlockCoverage, ...]

    @property
    def compared_pairs(self) -> int:
        return self.eligible_rows * self.phrase_count

    @model_validator(mode="after")
    def complete_cartesian_scan(self) -> Self:
        stop = eligible = filtered = 0
        for block in self.blocks:
            if block.row_start != stop:
                raise ValueError(
                    "passage blocks must be contiguous without duplicates or omissions"
                )
            if block.batches[-1].phrase_stop != self.phrase_count:
                raise ValueError("each passage block must account for every phrase batch")
            stop = block.row_stop
            eligible += block.eligible_rows
            filtered += block.filtered_rows
        if (stop, eligible, filtered) != (self.total_rows, self.eligible_rows, self.filtered_rows):
            raise ValueError("coverage totals differ from the completed block and batch ledger")
        if self.total_rows != self.eligible_rows + self.filtered_rows:
            raise ValueError("every input row must be either eligible or explicitly filtered")
        return self


def members_sha256(members: tuple[SelectedPassage, ...]) -> str:
    """Digest complete canonical rows, including every qualifying match/source link."""
    return sha256_text(
        "".join(canonical_json(item.model_dump(mode="json")) + "\n" for item in members)
    )


class SelectionResult(ContentRecord):
    record_type: Literal["selection_result"] = "selection_result"
    selection_id: SelectionId
    numerical_policy: NumericalPolicy = NUMERICAL_POLICY
    input_sha256: Sha256
    query: ResolvedQuery
    bindings: tuple[CorpusBinding, ...] = Field(min_length=1)
    members: tuple[SelectedPassage, ...]
    coverage: SelectionCoverage
    selection_mode: Literal["exact"] = "exact"
    completeness: Literal["exhaustive-for-inputs"] = "exhaustive-for-inputs"
    _id_field = "selection_id"
    _id_kind = "selection-result"

    def identity_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"selection_id", "coverage"})

    @property
    def members_sha256(self) -> str:
        return members_sha256(self.members)

    @model_validator(mode="after")
    def complete_consistent_result(self) -> Self:
        bindings = {item.source_id: item for item in self.bindings}
        if len(bindings) != len(self.bindings):
            raise ValueError("input source IDs must be unique")
        if tuple(bindings) != tuple(sorted(bindings)):
            raise ValueError("input bindings must be sorted by source ID")
        if sum(item.row_count for item in self.bindings) != self.coverage.total_rows:
            raise ValueError("coverage must account for every declared source row")
        if len(self.query.query.phrases) != self.coverage.phrase_count:
            raise ValueError("coverage phrase count differs from the query")
        ids = tuple(item.passage_id for item in self.members)
        if ids != tuple(sorted(set(ids))):
            raise ValueError("selected members must have unique, sorted passage IDs")
        thresholds = {item.phrase_id: item.threshold for item in self.query.resolved_thresholds}
        occurrence_keys: set[tuple[str, str, int]] = set()
        for member in self.members:
            if not matches_filter(self.query.query.filters, member.passage.filter_metadata()):
                raise ValueError("selected passage fails the query metadata filter")
            for match in member.matches:
                if (
                    match.phrase_id not in thresholds
                    or match.threshold != thresholds[match.phrase_id]
                ):
                    raise ValueError("qualifying phrase/threshold differs from the resolved query")
            for occurrence in member.occurrences:
                binding = bindings.get(occurrence.source_id)
                if (
                    binding is None
                    or occurrence.snapshot_id != binding.snapshot_id
                    or occurrence.row_index >= binding.row_count
                    or occurrence.key in occurrence_keys
                ):
                    raise ValueError(
                        "selected source occurrence is duplicated or outside input scope"
                    )
                occurrence_keys.add(occurrence.key)
        if len(occurrence_keys) > self.coverage.eligible_rows:
            raise ValueError("selected occurrences exceed the eligible row count")
        return self
