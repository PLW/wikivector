"""Additive records for the bounded, offline source-to-selection workflow.

The embedding space is a compatibility boundary; device and batch sizes are
execution choices. A completion record binds the source release, saved query
vectors, export, and replay evidence without changing the earlier schemas.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from wikivector.contracts import (
    ArtifactRef,
    ContentRecord,
    EmbeddingSpec,
    NonBlank,
    ParserSpec,
    QueryPhrase,
    QuerySpec,
    Record,
    Sha256,
    SourceSnapshot,
)
from wikivector.embedding.input import InputPolicy, RenderedInput
from wikivector.filters import FilterSpec
from wikivector.identity import config_hash
from wikivector.selection.export import ExportPublication, ExportVerification
from wikivector.selection.records import NUMERICAL_POLICY, NumericalPolicy, SelectionId
from wikivector.source.chunk import ChunkingPolicy
from wikivector.storage.importer import PublicationResult
from wikivector.validation import WorkflowValidationEvidence


class WorkflowQueryPlan(Record):
    """Phrase/filter intent, bound to the actual encoder specification at run time.

    This first application accepts explicit thresholds. Versioned policy
    resolution remains available through the lower-level query API; a workflow
    plan cannot silently consult a mutable threshold registry.
    """

    record_type: Literal["workflow_query_plan"] = "workflow_query_plan"
    query_id: NonBlank = "phase5-smoke"
    phrases: tuple[QueryPhrase, ...] = Field(min_length=1, max_length=256)
    filters: FilterSpec = FilterSpec()

    @model_validator(mode="after")
    def explicit_unique_phrases(self) -> Self:
        if len({item.phrase_id for item in self.phrases}) != len(self.phrases):
            raise ValueError("workflow phrase IDs must be unique")
        if any(item.threshold is None or item.policy is not None for item in self.phrases):
            raise ValueError("workflow phrases require explicit cosine thresholds")
        return self

    def bind(self, embedding: EmbeddingSpec) -> QuerySpec:
        return QuerySpec(
            query_id=self.query_id,
            embedding=embedding,
            phrases=self.phrases,
            filters=self.filters,
        )


class WorkflowOptions(Record):
    """Explicit bounds and execution choices for this in-memory pilot."""

    namespace: Literal["dev", "prod"] = "dev"
    passage_device: Literal["cpu", "cuda", "test"] = "cuda"
    query_device: Literal["cpu", "test"] = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1, le=4096)
    query_batch_size: int = Field(default=8, ge=1, le=4096)
    cpu_threads: int = Field(default=4, ge=1, le=256)
    minimum_documents: int = Field(default=1, ge=1, le=10_000)
    maximum_documents: int = Field(default=1000, ge=1, le=10_000)
    maximum_passages: int = Field(default=100_000, ge=1, le=1_000_000)
    shard_rows: int = Field(default=65_536, ge=1, le=1_000_000)
    passage_block_size: int = Field(default=256, ge=1, le=1_000_000)
    phrase_batch_size: int = Field(default=32, ge=1, le=256)
    part_rows: int = Field(default=1000, ge=1, le=1_000_000)

    @model_validator(mode="after")
    def ordered_bounds(self) -> Self:
        if self.minimum_documents > self.maximum_documents:
            raise ValueError("minimum_documents exceeds maximum_documents")
        return self


class WorkflowConfiguration(Record):
    implementation: Literal["wikivector.workflow.v1"] = "wikivector.workflow.v1"
    source_snapshot: SourceSnapshot
    query_plan: WorkflowQueryPlan
    embedding: EmbeddingSpec
    input_policy: InputPolicy
    chunking_policy: ChunkingPolicy
    parser_spec: ParserSpec
    options: WorkflowOptions

    @model_validator(mode="after")
    def declared_input(self) -> Self:
        if self.input_policy.specification != self.embedding.input:
            raise ValueError("workflow input policy and embedding specification differ")
        if self.embedding.vector_dtype != "float32":
            raise ValueError("workflow storage/selection requires float32 vectors")
        if self.embedding.encoder_kind == "test-fake":
            if (self.options.passage_device, self.options.query_device) != ("test", "test"):
                raise ValueError("fake encoders must declare test execution for both roles")
        elif self.options.passage_device == "test" or self.options.query_device != "cpu":
            raise ValueError("real workflow uses CPU queries and CPU or CUDA passages")
        return self

    @property
    def configuration_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class PreparedQuery(Record):
    phrase_id: NonBlank
    embedding_input: RenderedInput

    @model_validator(mode="after")
    def query_role(self) -> Self:
        if self.embedding_input.role != "query":
            raise ValueError("prepared query input must have query role")
        return self


class PreparedQueries(Record):
    rows: tuple[PreparedQuery, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_rows(self) -> Self:
        if len({row.phrase_id for row in self.rows}) != len(self.rows):
            raise ValueError("duplicate prepared query phrase ID")
        return self


class WorkflowCommands(Record):
    """Argument vectors run from the workflow directory; placeholders are explicit."""

    working_directory: Literal["workflow directory"] = "workflow directory"
    regeneration_requires: Literal["pinned model cache; a new output directory"] = (
        "pinned model cache; a new output directory"
    )
    regenerate: tuple[NonBlank, ...] = Field(min_length=1)
    replay: tuple[NonBlank, ...] = Field(min_length=1)


class WorkflowReplay(Record):
    selection_id: SelectionId
    members_sha256: Sha256
    total_rows: int = Field(ge=1)
    selected_passages: int = Field(ge=0)
    source_occurrences: int = Field(ge=0)
    compared_pairs: int = Field(ge=0)
    numerical_policy: NumericalPolicy = NUMERICAL_POLICY
    passage_block_size: int = Field(ge=1)
    phrase_batch_size: int = Field(ge=1)
    mode: Literal["saved-vectors; no encoder execution"] = "saved-vectors; no encoder execution"
    completion: Literal["verified"] = "verified"


class WorkflowManifest(ContentRecord):
    # This envelope is versioned independently of its unchanged child records.
    schema_version: Literal[1, 2] = 1  # type: ignore[assignment]
    record_type: Literal["workflow_manifest"] = "workflow_manifest"
    workflow_id: Annotated[str, StringConstraints(pattern=r"^workflow:v1:[0-9a-f]{64}$")]
    package_version: NonBlank
    configuration: WorkflowConfiguration
    configuration_sha256: Sha256
    artifacts: tuple[ArtifactRef, ...] = Field(min_length=15)
    source_store: Literal["store"] = "store"
    selection_store: Literal["selection"] = "selection"
    publication: PublicationResult
    selection: ExportPublication
    export_verification: ExportVerification | None
    replay: WorkflowReplay | None
    validation: WorkflowValidationEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    completion: Literal["complete"] = "complete"
    _id_field = "workflow_id"
    _id_kind = "workflow"

    @field_validator("schema_version", mode="before")
    @classmethod
    def exact_schema_version(cls, value: object) -> object:
        if type(value) is not int or value not in (1, 2):
            raise ValueError("workflow schema_version must be the integer 1 or 2")
        return value

    @model_validator(mode="after")
    def complete_and_consistent(self) -> Self:
        if self.schema_version == 1:
            if self.validation is not None:
                raise ValueError("workflow schema v1 cannot carry optional-check evidence")
            if self.export_verification is None or self.replay is None:
                raise ValueError("workflow schema v1 requires export verification and replay")
        else:
            if self.validation is None:
                raise ValueError("workflow schema v2 requires validation evidence")
            policy = self.validation.policy
            if (self.export_verification is not None) != policy.verify_export:
                raise ValueError("workflow export verification differs from validation policy")
            if (self.replay is not None) != policy.replay_selection:
                raise ValueError("workflow replay evidence differs from validation policy")
        if self.configuration_sha256 != self.configuration.configuration_sha256:
            raise ValueError("workflow configuration hash differs from its configuration")
        actual = {item.path: item for item in self.artifacts}
        if len(actual) != len(self.artifacts):
            raise ValueError("duplicate workflow artifact paths")
        expected = {
            "configuration.json": "application/json",
            "source-snapshot.json": "application/json",
            "query-plan.json": "application/json",
            "input-policy.json": "application/json",
            "chunking-policy.json": "application/json",
            "parser-spec.json": "application/json",
            "query.json": "application/json",
            "resolved-query.json": "application/json",
            "query-vectors.npy": "application/x-npy",
            "query-vector-ids.json": "application/json",
            "rendered-queries.json": "application/json",
            "passage-execution.json": "application/json",
            "query-execution.json": "application/json",
            "environment.json": "application/json",
            "commands.json": "application/json",
            "source/" + self.configuration.source_snapshot.dump.path: "application/x-ndjson",
        }
        if self.configuration.embedding.encoder_kind == "huggingface":
            expected["model-cache.json"] = "application/json"
        if self.schema_version == 2:
            expected["validation-policy.json"] = "application/json"
            expected["validation.json"] = "application/json"
        if set(expected) != set(actual) or any(
            actual[path].media_type != media for path, media in expected.items()
        ):
            raise ValueError("workflow must name exactly its complete declared artifact set")
        source = actual["source/" + self.configuration.source_snapshot.dump.path]
        original = self.configuration.source_snapshot.dump
        if (source.sha256, source.size_bytes) != (original.sha256, original.size_bytes):
            raise ValueError("workflow source bytes differ from the pinned snapshot")
        selection = self.selection.manifest
        verified = self.export_verification
        replay = self.replay
        if (
            not 0
            <= selection.member_count
            <= selection.occurrence_count
            <= self.publication.verification.vector_rows
            or (selection.member_count == 0) != (selection.occurrence_count == 0)
        ):
            raise ValueError("workflow selection counts exceed or contradict the published rows")
        if verified is not None and (
            verified.export_id != selection.export_id
            or verified.selection_id != selection.selection_id
            or verified.members_sha256 != selection.members_sha256
            or verified.member_count != selection.member_count
            or verified.occurrence_count != selection.occurrence_count
        ):
            raise ValueError("workflow publication and export counts/identities differ")
        if replay is not None and (
            replay.selection_id != selection.selection_id
            or replay.members_sha256 != selection.members_sha256
            or replay.selected_passages != selection.member_count
            or replay.source_occurrences != selection.occurrence_count
            or replay.total_rows != self.publication.verification.vector_rows
        ):
            raise ValueError("workflow publication, export and replay counts/identities differ")
        count = self.publication.verification.source_revisions
        options = self.configuration.options
        if selection.part_rows != options.part_rows:
            raise ValueError("workflow export partition size differs from its configuration")
        if not options.minimum_documents <= count <= options.maximum_documents:
            raise ValueError("workflow source count is outside its declared document bounds")
        if not 1 <= self.publication.verification.vector_rows <= options.maximum_passages:
            raise ValueError("workflow passage count is outside its declared row bound")
        return self
