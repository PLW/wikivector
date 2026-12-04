"""Versioned, bounded records for the sequential dump ingestion journal.

The accepted batch receipt is the authority. Checkpoints and the local SQLite
index are disposable accelerators. A final manifest stores a journal head,
not an unbounded array of all sources, releases, or receipts.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from wikivector.contracts import (
    ArtifactRef,
    EmbeddingSpec,
    NonBlank,
    ParserSpec,
    Record,
    Sha256,
    SourceRevision,
)
from wikivector.embedding.input import InputPolicy
from wikivector.embedding.tokenization import TokenizerSpec
from wikivector.identity import config_hash
from wikivector.source.chunk import ChunkingPolicy
from wikivector.source.inventory import DumpInventory
from wikivector.source.xml_reader import SourceXmlRef, XmlReadPolicy


class DumpPipelineOptions(Record):
    namespace: Literal["dev", "prod"] = "dev"
    batch_records: int = Field(default=64, ge=1, le=10_000)
    batch_source_bytes: int = Field(default=16 * 1024**2, ge=1024, le=64 * 1024**2)
    batch_artifact_bytes: int = Field(default=64 * 1024**2, ge=16 * 1024, le=256 * 1024**2)
    batch_passages: int = Field(default=8192, ge=1, le=65_536)
    encode_batch_rows: int = Field(default=64, ge=1, le=4096)
    partition_rows: int = Field(default=4096, ge=1, le=65_536)
    worker_count: Literal[1] = 1


class DumpPipelineConfiguration(Record):
    record_type: Literal["dump_pipeline_configuration"] = "dump_pipeline_configuration"
    implementation: Literal["wikivector.dump.sequential.v1"] = "wikivector.dump.sequential.v1"
    package_version: NonBlank
    run_name: NonBlank
    inventory: DumpInventory
    read_policy: XmlReadPolicy
    parser_spec: ParserSpec
    input_policy: InputPolicy
    tokenizer_spec: TokenizerSpec
    chunking_policy: ChunkingPolicy
    embedding: EmbeddingSpec
    options: DumpPipelineOptions
    pyarrow_version: NonBlank
    numpy_version: NonBlank

    @property
    def configuration_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class DumpCursor(Record):
    file_index: int = Field(default=0, ge=0)
    next_ordinal: int = Field(default=1, ge=1)


class DumpCounts(Record):
    successful: int = Field(default=0, ge=0)
    excluded: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    pages: int = Field(default=0, ge=0)
    stream_errors: int = Field(default=0, ge=0)
    passages: int = Field(default=0, ge=0)
    completed_files: int = Field(default=0, ge=0)
    incomplete_files: int = Field(default=0, ge=0)

    @property
    def outcomes(self) -> int:
        return self.successful + self.excluded + self.failed

    @model_validator(mode="after")
    def balanced_outcomes(self) -> Self:
        if self.pages + self.stream_errors != self.outcomes:
            raise ValueError("page and stream outcome counts do not reconcile")
        if self.stream_errors > self.failed:
            raise ValueError("stream errors must be failed outcomes")
        return self


class DumpOutcome(Record):
    record_type: Literal["dump_outcome"] = "dump_outcome"
    occurrence_id: NonBlank
    ordinal: int = Field(ge=1)
    source_ref: SourceXmlRef
    scope: Literal["page", "stream"]
    status: Literal["successful", "excluded", "failed"]
    page_id: int | None = None
    source_revision_id: int | None = None
    title: str | None = None
    title_truncated: bool = False
    namespace: int | None = None
    revision: SourceRevision | None = None
    reason: NonBlank | None = None
    message: NonBlank | None = None
    terminal: bool = False
    duplicate_of: NonBlank | None = None
    passages: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def classified(self) -> Self:
        if self.terminal and self.status != "failed":
            raise ValueError("terminal source outcomes must be failed")
        if self.status == "successful":
            if self.revision is None or self.scope != "page" or self.duplicate_of is not None:
                raise ValueError("successful outcomes require one unique source revision")
        elif self.passages:
            raise ValueError("only successful records contribute passages")
        if self.status != "successful" and self.reason is None:
            raise ValueError("excluded and failed outcomes require an explicit reason")
        if self.scope == "stream" and (self.status != "failed" or not self.terminal):
            raise ValueError("stream outcomes are explicit terminal failures")
        if self.duplicate_of is not None and self.status != "excluded":
            raise ValueError("duplicate source occurrences must be deliberately excluded")
        return self


class DumpArtifactBinding(Record):
    relative_path: NonBlank
    artifact: ArtifactRef

    @model_validator(mode="after")
    def clean_path(self) -> Self:
        ArtifactRef.safe_relative_path(self.relative_path)
        return self


class PreparedDumpBatch(Record):
    record_type: Literal["prepared_dump_batch"] = "prepared_dump_batch"
    configuration_sha256: Sha256
    sequence: int = Field(ge=0)
    previous_receipt: ArtifactRef | None
    before: DumpCursor
    after: DumpCursor
    file_done: Literal["complete", "incomplete"] | None
    delta: DumpCounts
    outcomes: ArtifactRef
    build_receipt: ArtifactRef | None
    build_artifacts: tuple[DumpArtifactBinding, ...] = ()

    @model_validator(mode="after")
    def bounded_batch(self) -> Self:
        if (self.sequence == 0) != (self.previous_receipt is None):
            raise ValueError("only the first batch omits a previous receipt")
        if self.file_done is None:
            if self.after != DumpCursor(
                file_index=self.before.file_index,
                next_ordinal=self.before.next_ordinal + self.delta.outcomes,
            ):
                raise ValueError("batch cursor does not account for every outcome")
            if not self.delta.outcomes:
                raise ValueError("an empty nonterminal batch makes no progress")
        elif self.after != DumpCursor(file_index=self.before.file_index + 1):
            raise ValueError("file completion must advance exactly one input file")
        if self.delta.completed_files != int(self.file_done == "complete"):
            raise ValueError("completed file count differs from its terminal record")
        if self.delta.incomplete_files != int(self.file_done == "incomplete"):
            raise ValueError("incomplete file count differs from its terminal record")
        if (self.build_receipt is None) != (self.delta.successful == 0):
            raise ValueError("successful source records need a durable passage build")
        if self.build_receipt is None:
            if self.build_artifacts:
                raise ValueError("a batch without a passage build cannot bind build files")
        elif len(self.build_artifacts) != 4:
            raise ValueError("passage builds bind their four original artifacts")
        paths = [item.relative_path for item in self.build_artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate bound build paths")
        return self


class EncodedDumpBatch(Record):
    record_type: Literal["encoded_dump_batch"] = "encoded_dump_batch"
    prepared: ArtifactRef
    embedding_space_id: NonBlank
    rows: int = Field(ge=0)
    vectors: ArtifactRef | None
    vector_ids: ArtifactRef | None

    @model_validator(mode="after")
    def paired_inputs(self) -> Self:
        if (self.vectors is None) != (self.rows == 0):
            raise ValueError("only nonempty encoded batches have vector artifacts")
        if (self.vector_ids is None) != (self.rows == 0):
            raise ValueError("vector IDs and vector bytes must be paired")
        return self


class DumpBatchReceipt(Record):
    record_type: Literal["dump_batch_receipt"] = "dump_batch_receipt"
    configuration_sha256: Sha256
    sequence: int = Field(ge=0)
    previous_receipt: ArtifactRef | None
    prepared: ArtifactRef
    encoded: ArtifactRef
    release: ArtifactRef | None
    stage_receipt: ArtifactRef


class DumpCheckpoint(Record):
    record_type: Literal["dump_checkpoint"] = "dump_checkpoint"
    configuration_sha256: Sha256
    sequence: int = Field(ge=0)
    receipt: ArtifactRef
    cursor: DumpCursor
    counts: DumpCounts


class DumpRunManifest(Record):
    record_type: Literal["dump_run_manifest"] = "dump_run_manifest"
    configuration: ArtifactRef
    configuration_sha256: Sha256
    last_receipt: ArtifactRef
    batches: int = Field(ge=1)
    counts: DumpCounts
    cursor: DumpCursor
    source_exhausted: Literal[True] = True
    complete: bool

    @model_validator(mode="after")
    def completion_is_honest(self) -> Self:
        if self.complete != (self.counts.incomplete_files == 0):
            raise ValueError("a terminal input error precludes complete source ingestion")
        if self.cursor.next_ordinal != 1:
            raise ValueError("an exhausted inventory must end at a file boundary")
        if self.cursor.file_index != self.counts.completed_files + self.counts.incomplete_files:
            raise ValueError("all files must have a counted terminal disposition")
        return self


class DumpRunReport(Record):
    worker_count: Literal[1] = 1
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    recovery_seconds: float = Field(default=0.0, ge=0.0)
    parse_chunk_seconds: float = Field(default=0.0, ge=0.0)
    encoding_seconds: float = Field(default=0.0, ge=0.0)
    publication_seconds: float = Field(default=0.0, ge=0.0)
    newly_committed_batches: int = Field(default=0, ge=0)
    encoded_rows: int = Field(default=0, ge=0)
    staged_source_high_water_bytes: int = Field(default=0, ge=0)
    staged_artifact_high_water_bytes: int = Field(default=0, ge=0)
    staged_records_high_water: int = Field(default=0, ge=0)
    staged_passages_high_water: int = Field(default=0, ge=0)


class DumpPipelineResult(Record):
    record_type: Literal["dump_pipeline_result"] = "dump_pipeline_result"
    run_name: NonBlank
    configuration: ArtifactRef
    manifest: ArtifactRef | None
    counts: DumpCounts
    cursor: DumpCursor
    batches: int = Field(ge=0)
    complete: bool
    source_exhausted: bool
    reused: bool
    report: DumpRunReport


class DumpRunVerification(Record):
    record_type: Literal["dump_run_verification"] = "dump_run_verification"
    run_name: NonBlank
    configuration: ArtifactRef
    manifest: ArtifactRef | None
    counts: DumpCounts
    cursor: DumpCursor
    batches: int = Field(ge=0)
    vector_releases: int = Field(ge=0)
    complete: bool
    source_exhausted: bool
    verified: Literal[True] = True
