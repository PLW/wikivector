"""Frozen submission, lease and output records; no database or encoder imports."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from wikivector.catalog.records import (
    CatalogLabel,
    CatalogNamespace,
    CatalogRelease,
    CatalogReleaseId,
    validate_record_reference,
)
from wikivector.config import require_embedding_compatibility
from wikivector.contracts import (
    ArtifactRef,
    ContentRecord,
    NonBlank,
    QuerySpec,
    Record,
    ResolvedQuery,
    ResolvedQueryId,
    Sha256,
)
from wikivector.identity import config_hash, stable_id
from wikivector.selection.export import ExportPublication
from wikivector.storage.base import content_key

JobId = Annotated[str, StringConstraints(pattern=r"^selection-job:v1:[0-9a-f]{64}$")]
PreparedJobQueryId = Annotated[
    str, StringConstraints(pattern=r"^prepared-job-query:v1:[0-9a-f]{64}$")
]
JobCompletionId = Annotated[str, StringConstraints(pattern=r"^job-completion:v1:[0-9a-f]{64}$")]
type JobState = Literal["queued", "running", "paused", "failed", "cancelled", "completed"]


class PreparedJobQuery(ContentRecord):
    record_type: Literal["prepared_job_query"] = "prepared_job_query"
    prepared_query_id: PreparedJobQueryId
    query: QuerySpec
    phrase_ids: tuple[NonBlank, ...] = Field(min_length=1, max_length=256)
    vectors: ArtifactRef
    vector_encoding: Literal["npy-float32-little-endian-v1"] = "npy-float32-little-endian-v1"
    _id_field = "prepared_query_id"
    _id_kind = "prepared-job-query"

    @model_validator(mode="after")
    def aligned_query(self) -> Self:
        if self.phrase_ids != tuple(phrase.phrase_id for phrase in self.query.phrases):
            raise ValueError("saved query vector IDs must match query phrase order exactly")
        if self.vectors.path != content_key(self.vectors.sha256):
            raise ValueError("saved query vectors must use a content-addressed object key")
        if self.vectors.media_type != "application/x-npy" or self.vectors.size_bytes == 0:
            raise ValueError("saved query vectors must reference a nonempty NPY object")
        if self.query.embedding.vector_dtype != "float32":
            raise ValueError("saved query vectors require float32 embeddings")
        return self


class ReleaseSelector(Record):
    release_id: CatalogReleaseId | None = None
    active_label: CatalogLabel | None = None

    @model_validator(mode="after")
    def exactly_one(self) -> Self:
        if (self.release_id is None) == (self.active_label is None):
            raise ValueError("specify exactly one immutable release ID or active release label")
        return self


class JobOptions(Record):
    passage_block_size: int = Field(default=256, ge=1, le=1_000_000)
    phrase_batch_size: int = Field(default=32, ge=1, le=256)
    part_rows: int = Field(default=1000, ge=1, le=1_000_000)


class SelectionJobRequest(Record):
    record_type: Literal["selection_job_request"] = "selection_job_request"
    namespace: CatalogNamespace = "dev"
    idempotency_key: NonBlank = Field(max_length=256)
    release: ReleaseSelector
    prepared_query: PreparedJobQuery
    options: JobOptions = JobOptions()

    @model_validator(mode="after")
    def clean_key(self) -> Self:
        if any(ord(char) < 32 or ord(char) == 127 for char in self.idempotency_key):
            raise ValueError("idempotency key must not contain control characters")
        return self

    @property
    def request_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))

    @property
    def job_id(self) -> str:
        return stable_id(
            "selection-job", {"namespace": self.namespace, "idempotency_key": self.idempotency_key}
        )


class JobCompletion(ContentRecord):
    """Deterministic candidate bytes. Catalog acceptance supplies fencing authority."""

    record_type: Literal["job_completion"] = "job_completion"
    completion_id: JobCompletionId
    job_id: JobId
    request_sha256: Sha256
    release_id: CatalogReleaseId
    prepared_query_id: PreparedJobQueryId
    resolved_query_id: ResolvedQueryId
    export: ExportPublication
    completion: Literal["complete"] = "complete"
    _id_field = "completion_id"
    _id_kind = "job-completion"

    @property
    def members_sha256(self) -> str:
        return self.export.manifest.members_sha256

    @property
    def member_count(self) -> int:
        return self.export.manifest.member_count

    @property
    def selection_id(self) -> str:
        return self.export.manifest.selection_id


class CandidateOutput(Record):
    completion: JobCompletion
    artifact: ArtifactRef

    @model_validator(mode="after")
    def exact_reference(self) -> Self:
        validate_record_reference(self.completion, self.artifact)
        return self


class JobSnapshot(Record):
    record_type: Literal["job_snapshot"] = "job_snapshot"
    job_id: JobId
    request: SelectionJobRequest
    request_sha256: Sha256
    release: CatalogRelease
    release_artifact: ArtifactRef
    resolved_query: ResolvedQuery
    state: JobState
    fencing_token: int = Field(ge=0, le=2**63 - 1)
    worker_id: NonBlank | None = None
    lease_expires_at: AwareDatetime | None = None
    heartbeat_at: AwareDatetime | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    attempt_count: int = Field(ge=0)
    resume_count: int = Field(default=0, ge=0)
    output: CandidateOutput | None = None
    accepted_worker_id: NonBlank | None = None
    accepted_fencing_token: int | None = Field(default=None, ge=1, le=2**63 - 1)
    accepted_at: AwareDatetime | None = None
    error_code: NonBlank | None = None
    error_message: NonBlank | None = Field(default=None, max_length=1200)

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.job_id != self.request.job_id or self.request_sha256 != self.request.request_sha256:
            raise ValueError("job identity or request checksum differs from immutable submission")
        validate_record_reference(self.release, self.release_artifact)
        if (
            self.request.release.release_id is not None
            and self.request.release.release_id != self.release.release_id
        ):
            raise ValueError("pinned release differs from the explicitly requested release")
        if self.resolved_query.query != self.request.prepared_query.query:
            raise ValueError("resolved query differs from immutable submitted query")
        require_embedding_compatibility(
            self.release.embedding, self.resolved_query.query.embedding, label="job/query"
        )
        lease_fields = (self.worker_id, self.lease_expires_at, self.heartbeat_at)
        if self.state == "running":
            if any(value is None for value in lease_fields) or self.fencing_token < 1:
                raise ValueError("running job requires a worker, fencing token and lease times")
            if self.attempt_count < 1:
                raise ValueError("running job requires at least one claim attempt")
        elif any(value is not None for value in lease_fields):
            raise ValueError("only running jobs retain live lease fields")
        accepted = (
            self.output,
            self.accepted_worker_id,
            self.accepted_fencing_token,
            self.accepted_at,
        )
        if self.state == "completed":
            if any(value is None for value in accepted):
                raise ValueError(
                    "completed job requires one accepted output and acceptance evidence"
                )
            if self.accepted_fencing_token != self.fencing_token:
                raise ValueError("accepted completion token must match the final fencing token")
            assert self.output is not None
            validate_completion_binding(self, self.output)
        elif any(value is not None for value in accepted):
            raise ValueError("incomplete jobs cannot expose an accepted completion")
        return self


def validate_completion_binding(job: JobSnapshot, output: CandidateOutput) -> None:
    result = output.completion
    if (
        result.job_id != job.job_id
        or result.request_sha256 != job.request_sha256
        or result.release_id != job.release.release_id
        or result.prepared_query_id != job.request.prepared_query.prepared_query_id
        or result.resolved_query_id != job.resolved_query.resolved_query_id
        or result.export.manifest.part_rows != job.request.options.part_rows
        or result.export.manifest.member_count > result.export.manifest.occurrence_count
        or result.export.manifest.occurrence_count > job.release.vector_rows
    ):
        raise ValueError("candidate output does not bind this job's immutable inputs")


class JobClaim(Record):
    job: JobSnapshot

    @model_validator(mode="after")
    def running(self) -> Self:
        if self.job.state != "running":
            raise ValueError("a job claim must capture a running lease")
        return self

    @property
    def job_id(self) -> str:
        return self.job.job_id

    @property
    def fencing_token(self) -> int:
        return self.job.fencing_token

    @property
    def worker_id(self) -> str:
        assert self.job.worker_id is not None
        return self.job.worker_id
