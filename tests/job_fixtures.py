"""Actual Phase 3 artifacts and a controlled queue for worker plumbing tests.

The fake queue does not establish PostgreSQL locking or transaction correctness;
those properties have separate live-server integration tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from wikivector.catalog.errors import CommitUncertain, LeaseLost
from wikivector.catalog.records import CatalogNamespace, CatalogRelease
from wikivector.config import load_record, resolve_query
from wikivector.contracts import ArtifactRef, QuerySpec
from wikivector.jobs.artifacts import publish_catalog_release, publish_prepared_query
from wikivector.jobs.records import (
    CandidateOutput,
    JobClaim,
    JobOptions,
    JobSnapshot,
    PreparedJobQuery,
    ReleaseSelector,
    SelectionJobRequest,
)
from wikivector.jobs.worker import JobFaultHook
from wikivector.storage.demo import prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import publish_passage_run

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def changed(job: JobSnapshot, **updates: Any) -> JobSnapshot:
    return JobSnapshot.model_validate({**job.model_dump(), **updates})


@dataclass(frozen=True)
class JobArtifacts:
    source_store: FilesystemArtifactStore
    result_store: FilesystemArtifactStore
    release: CatalogRelease
    release_ref: ArtifactRef
    prepared: PreparedJobQuery
    prepared_ref: ArtifactRef
    request: SelectionJobRequest
    job: JobSnapshot


def job_artifacts(root: Path, *, key: str = "unit-job") -> JobArtifacts:
    source = FilesystemArtifactStore(root / "source-store")
    result = FilesystemArtifactStore(root / "result-store")
    run, vectors_path, ids_path, embedding = prepare_oracle_inputs(EXAMPLES, root / "oracle")
    publication = publish_passage_run(
        source,
        run_root=run,
        vectors_path=vectors_path,
        vector_ids_path=ids_path,
        embedding=embedding,
        partition_rows=2,
    )
    release, reference = publish_catalog_release(source, [publication.release])
    query = load_record(EXAMPLES / "phase4/storage-query.json", QuerySpec)
    vectors = np.load(EXAMPLES / "phase4/storage-query-vectors.npy", allow_pickle=False)
    prepared, prepared_ref = publish_prepared_query(
        result, query, [phrase.phrase_id for phrase in query.phrases], vectors
    )
    request = SelectionJobRequest(
        idempotency_key=key,
        release=ReleaseSelector(active_label="current"),
        prepared_query=prepared,
        options=JobOptions(passage_block_size=2, phrase_batch_size=1, part_rows=2),
    )
    job = JobSnapshot(
        job_id=request.job_id,
        request=request,
        request_sha256=request.request_sha256,
        release=release,
        release_artifact=reference,
        resolved_query=resolve_query(
            query, corpus_embedding=embedding, encoder_embedding=embedding
        ),
        state="queued",
        fencing_token=0,
        created_at=NOW,
        updated_at=NOW,
        attempt_count=0,
    )
    return JobArtifacts(source, result, release, reference, prepared, prepared_ref, request, job)


class FakeQueue:
    """A deterministic test double; no concurrency/lease-transaction claims."""

    def __init__(self, job: JobSnapshot) -> None:
        self.catalog = self
        self.job = job
        self.schema_checks = 0
        self.heartbeat_calls = 0
        self.complete_calls = 0
        self.accepted_count = 0
        self.now = NOW

    def check_schema(self) -> object:
        self.schema_checks += 1
        return None

    def get(self, job_id: str) -> JobSnapshot:
        assert job_id == self.job.job_id
        return self.job

    def claim(
        self,
        worker_id: str,
        *,
        namespace: CatalogNamespace = "dev",
        lease_seconds: float = 60.0,
        job_id: str | None = None,
    ) -> JobClaim | None:
        if self.job.state != "queued" or namespace != self.job.request.namespace:
            return None
        if job_id is not None and job_id != self.job.job_id:
            return None
        self.job = changed(
            self.job,
            state="running",
            fencing_token=self.job.fencing_token + 1,
            worker_id=worker_id,
            lease_expires_at=self.now + timedelta(seconds=lease_seconds),
            heartbeat_at=self.now,
            updated_at=self.now,
            attempt_count=self.job.attempt_count + 1,
        )
        return JobClaim(job=self.job)

    def _current(self, claim: JobClaim) -> None:
        if (
            self.job.state != "running"
            or self.job.worker_id != claim.worker_id
            or self.job.fencing_token != claim.fencing_token
            or self.job.lease_expires_at is None
            or self.job.lease_expires_at <= self.now
        ):
            raise LeaseLost("test claim is not current")

    def heartbeat(self, claim: JobClaim, *, lease_seconds: float) -> JobClaim:
        self._current(claim)
        self.heartbeat_calls += 1
        self.job = changed(
            self.job,
            heartbeat_at=self.now,
            lease_expires_at=self.now + timedelta(seconds=lease_seconds),
        )
        return JobClaim(job=self.job)

    def complete(
        self,
        claim: JobClaim,
        output: CandidateOutput,
        *,
        fault_hook: JobFaultHook | None = None,
    ) -> JobSnapshot:
        self.complete_calls += 1
        self._current(claim)
        if fault_hook is not None:
            fault_hook("before_catalog_commit", claim)
        self._current(claim)
        self.job = changed(
            self.job,
            state="completed",
            worker_id=None,
            lease_expires_at=None,
            heartbeat_at=None,
            output=output,
            accepted_worker_id=claim.worker_id,
            accepted_fencing_token=claim.fencing_token,
            accepted_at=self.now,
        )
        self.accepted_count += 1
        if fault_hook is not None:
            try:
                fault_hook("after_catalog_commit", claim)
            except Exception as error:
                raise CommitUncertain("test response was lost") from error
        return self.job

    def _incomplete(self, claim: JobClaim, state: str, code: str, message: str) -> JobSnapshot:
        self._current(claim)
        self.job = changed(
            self.job,
            state=state,
            worker_id=None,
            lease_expires_at=None,
            heartbeat_at=None,
            error_code=code,
            error_message=message,
        )
        return self.job

    def pause(self, claim: JobClaim, *, code: str, message: str) -> JobSnapshot:
        return self._incomplete(claim, "paused", code, message)

    def fail(self, claim: JobClaim, *, code: str, message: str) -> JobSnapshot:
        return self._incomplete(claim, "failed", code, message)

    def resume(self) -> None:
        self.job = changed(
            self.job,
            state="queued",
            worker_id=None,
            lease_expires_at=None,
            heartbeat_at=None,
            resume_count=self.job.resume_count + 1,
            error_code=None,
            error_message=None,
        )
