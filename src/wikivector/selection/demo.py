"""Hand-authored arithmetic expectations, independently checked through the CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from wikivector.config import load_record, resolve_query
from wikivector.contracts import (
    ArtifactRef,
    CosineScore,
    EmbeddingSpec,
    NonBlank,
    Passage,
    QueryPhrase,
    QuerySpec,
    Record,
    SourceRevision,
    SourceSnapshot,
)
from wikivector.identity import (
    canonical_document_id,
    canonical_json,
    document_id,
    passage_id,
    revision_id,
    sha256_text,
    stable_id,
)
from wikivector.selection.export import SelectionExportReader, export_selection
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.records import CorpusBinding, SourceOccurrence
from wikivector.selection.reference import reference_select
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import SelectionDataset, SerializedSelectionRow
from wikivector.storage.fs import FilesystemArtifactStore

OracleName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")]


class OraclePassage(Record):
    name: OracleName
    title: NonBlank
    text: NonBlank
    category: NonBlank
    vector: tuple[float, ...] = Field(min_length=1)


class OraclePhrase(Record):
    phrase_id: NonBlank
    text: NonBlank
    vector: tuple[float, ...] = Field(min_length=1)


class OracleThreshold(Record):
    phrase_id: NonBlank
    threshold: CosineScore


class OracleMatch(Record):
    phrase_id: NonBlank
    score: CosineScore


class OracleExpectedMember(Record):
    name: OracleName
    matches: tuple[OracleMatch, ...] = Field(min_length=1)
    best_phrase_id: NonBlank
    best_score: CosineScore


class OracleCase(Record):
    name: OracleName
    thresholds: tuple[OracleThreshold, ...] = Field(min_length=1)
    expected: tuple[OracleExpectedMember, ...]


class SelectionOracle(Record):
    record_type: Literal["selection_oracle"] = "selection_oracle"
    purpose: Literal["synthetic arithmetic oracle; no semantic retrieval claim"]
    dimension: int = Field(ge=1)
    passages: tuple[OraclePassage, ...] = Field(min_length=1)
    phrases: tuple[OraclePhrase, ...] = Field(min_length=1)
    cases: tuple[OracleCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unambiguous_oracle(self) -> Self:
        for values, label in (
            (tuple(item.name for item in self.passages), "passage aliases"),
            (tuple(item.phrase_id for item in self.phrases), "phrase IDs"),
            (tuple(item.name for item in self.cases), "case names"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"oracle {label} must be unique")
        phrase_ids = {item.phrase_id for item in self.phrases}
        names = {item.name for item in self.passages}
        for vector in (
            *(item.vector for item in self.passages),
            *(item.vector for item in self.phrases),
        ):
            if len(vector) != self.dimension:
                raise ValueError("oracle vector dimension mismatch")
        for case in self.cases:
            ids = tuple(item.phrase_id for item in case.thresholds)
            if len(set(ids)) != len(ids) or not set(ids) <= phrase_ids:
                raise ValueError("oracle thresholds have unknown or duplicate phrase IDs")
            expected_names = tuple(item.name for item in case.expected)
            if len(set(expected_names)) != len(expected_names) or not set(expected_names) <= names:
                raise ValueError("oracle expectations have unknown or duplicate passage aliases")
            for expected in case.expected:
                matches = tuple(item.phrase_id for item in expected.matches)
                if len(set(matches)) != len(matches) or not set(matches) <= set(ids):
                    raise ValueError("oracle expected match IDs differ from the case phrases")
        return self


class DemoCaseResult(Record):
    name: OracleName
    input_rows: int = Field(ge=0)
    selected_passages: int = Field(ge=0)
    selected_occurrences: int = Field(ge=0)
    compared_pairs: int = Field(ge=0)
    selection_id: NonBlank
    manifest: ArtifactRef


class SelectionDemoReport(Record):
    record_type: Literal["selection_demo_report"] = "selection_demo_report"
    numerical_policy: Literal["f32-dot-f64-ordered-clamp-gte-v1"] = (
        "f32-dot-f64-ordered-clamp-gte-v1"
    )
    purpose: Literal["synthetic arithmetic oracle; no semantic retrieval claim"] = (
        "synthetic arithmetic oracle; no semantic retrieval claim"
    )
    passed: Literal[True] = True
    passage_block_size: int = Field(gt=0)
    phrase_batch_size: int = Field(gt=0)
    part_rows: int = Field(gt=0)
    cases: tuple[DemoCaseResult, ...] = Field(min_length=1)


def oracle_dataset(oracle: SelectionOracle, case: OracleCase) -> SelectionDataset:
    """Create deterministic source records without computing any expected scores."""
    embedding = EmbeddingSpec(
        model_repository="wikivector/selection-oracle",
        model_revision="4" * 40,
        tokenizer_repository="wikivector/selection-oracle",
        tokenizer_revision="4" * 40,
        encoder_kind="test-fake",
        implementation_version="wikivector.handwritten.selection-oracle.v1",
        dimension=oracle.dimension,
        pooling="none",
    )
    sources: list[SourceRevision] = []
    passages: list[Passage] = []
    raw_source = "".join(
        canonical_json({"alias": item.name, "title": item.title, "text": item.text}) + "\n"
        for item in oracle.passages
    )
    snapshot = SourceSnapshot.create(
        wiki="selectionfixture",
        name="phase4-handwritten-v1",
        dump=ArtifactRef(
            path="phase4-synthetic-source.jsonl",
            sha256=sha256_text(raw_source),
            size_bytes=len(raw_source.encode()),
            media_type="application/x-ndjson",
        ),
    )
    for index, entry in enumerate(oracle.passages, start=1):
        doc = document_id("selectionfixture", index)
        source = SourceRevision(
            document_id=doc,
            revision_id=revision_id(doc, 4000 + index, sha256_text(entry.text)),
            wiki="selectionfixture",
            page_id=index,
            source_revision_id=4000 + index,
            content_sha256=sha256_text(entry.text),
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source_url=f"https://example.org/wiki/{entry.name}?oldid={4000 + index}",
            title=entry.title,
            language="en",
            namespace=0,
        )
        sources.append(source)
        canonical = canonical_document_id(
            source.revision_id, stable_id("parser-spec", {"oracle": 4})
        )
        chunking = stable_id("chunking-spec", {"oracle": 4})
        passages.append(
            Passage(
                passage_id=passage_id(
                    canonical, chunking, 0, 0, len(entry.text), sha256_text(entry.text)
                ),
                canonical_document_id=canonical,
                document_id=doc,
                revision_id=source.revision_id,
                chunking_spec_id=chunking,
                ordinal=0,
                char_start=0,
                char_end=len(entry.text),
                text=entry.text,
                text_sha256=sha256_text(entry.text),
                title=entry.title,
                language="en",
                namespace=0,
                section_path=("Synthetic examples",),
                categories=(entry.category,),
            )
        )
    binding = CorpusBinding(
        source_id=stable_id("selection-fixture", {"snapshot": snapshot.snapshot_id}),
        snapshot_id=snapshot.snapshot_id,
        row_count=len(passages),
        kind="synthetic",
    )
    phrases = {item.phrase_id: item for item in oracle.phrases}
    query = QuerySpec(
        query_id=f"phase4-{case.name}",
        embedding=embedding,
        phrases=tuple(
            QueryPhrase(
                phrase_id=item.phrase_id,
                text=phrases[item.phrase_id].text,
                threshold=item.threshold,
            )
            for item in case.thresholds
        ),
    )
    return SelectionDataset(
        purpose=oracle.purpose,
        embedding=embedding,
        bindings=(binding,),
        rows=tuple(
            SerializedSelectionRow(
                passage=passage,
                occurrence=SourceOccurrence(
                    source_id=binding.source_id,
                    snapshot_id=binding.snapshot_id,
                    row_index=index,
                    revision=source,
                ),
                vector=entry.vector,
            )
            for index, (passage, source, entry) in enumerate(
                zip(passages, sources, oracle.passages, strict=True)
            )
        ),
        query=resolve_query(query, corpus_embedding=embedding, encoder_embedding=embedding),
        phrase_ids=tuple(item.phrase_id for item in case.thresholds),
        phrase_vectors=tuple(phrases[item.phrase_id].vector for item in case.thresholds),
    )


def check_expected(data: SelectionInput, oracle: SelectionOracle, case: OracleCase) -> None:
    """Assert exact handwritten membership/scores; never derive expectations from scorer."""
    result = reference_select(data)
    aliases = {
        row.passage.passage_id: entry.name
        for row, entry in zip(data.rows, oracle.passages, strict=True)
    }
    actual = {
        aliases[member.passage_id]: (
            tuple((match.phrase_id, match.score) for match in member.matches),
            member.best_phrase_id,
            member.best_score,
        )
        for member in result.members
    }
    expected = {
        member.name: (
            tuple(sorted((match.phrase_id, match.score) for match in member.matches)),
            member.best_phrase_id,
            member.best_score,
        )
        for member in case.expected
    }
    if actual != expected:
        raise ValueError(f"selection differs from the handwritten {case.name} oracle: {actual!r}")


def run_demo(
    oracle_path: Path,
    output: Path,
    *,
    passage_block_size: int = 256,
    phrase_batch_size: int = 32,
    part_rows: int = 1000,
) -> SelectionDemoReport:
    oracle = load_record(oracle_path, SelectionOracle)
    reports = []
    for case in oracle.cases:
        data = oracle_dataset(oracle, case).prepare()
        check_expected(data, oracle, case)
        reference = reference_select(data)
        result = blocked_select(
            data, passage_block_size=passage_block_size, phrase_batch_size=phrase_batch_size
        )
        if result.members != reference.members or result.selection_id != reference.selection_id:
            raise ValueError(f"blocked selection differs from independent reference in {case.name}")
        store = FilesystemArtifactStore(output / case.name)
        publication = export_selection(result, store, part_rows=part_rows)
        SelectionExportReader(store).verify(publication.artifact)
        reports.append(
            DemoCaseResult(
                name=case.name,
                input_rows=len(data.rows),
                selected_passages=len(result.members),
                selected_occurrences=sum(len(item.occurrences) for item in result.members),
                compared_pairs=result.coverage.compared_pairs,
                selection_id=result.selection_id,
                manifest=publication.artifact,
            )
        )
    return SelectionDemoReport(
        passage_block_size=passage_block_size,
        phrase_batch_size=phrase_batch_size,
        part_rows=part_rows,
        cases=tuple(reports),
    )
