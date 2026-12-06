"""Lease-fenced CPU selection over saved immutable source and query artifacts.

Only the final PostgreSQL completion transaction accepts an output. Files may
outlive a lost lease or a process interruption and are independently verified
before a later attempt reuses them.
"""

from __future__ import annotations

import errno
import shutil
import tempfile
import threading
from collections.abc import Callable
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from wikivector.catalog.errors import CatalogUnavailable, CommitUncertain, LeaseLost
from wikivector.catalog.records import CatalogNamespace
from wikivector.contracts import Record
from wikivector.jobs.artifacts import (
    load_job_input,
    publish_candidate,
    read_candidate,
    require_separate_stores,
    verify_candidate,
)
from wikivector.jobs.records import CandidateOutput, JobClaim, JobSnapshot
from wikivector.resources import runtime_limits
from wikivector.selection.scorer import blocked_select
from wikivector.storage.base import IntegrityError, StorageError
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import DEFAULT_READER_ROWS, record_bytes

JobFaultHook = Callable[[str, JobClaim], None]


class CapacityExceeded(RuntimeError):
    """An explicit worker budget was reached; pinned work remains resumable."""


class WorkerOptions(Record):
    lease_seconds: float = Field(default=60.0, ge=0.1, le=86_400, allow_inf_nan=False)
    heartbeat_seconds: float = Field(default=10.0, gt=0, le=3600, allow_inf_nan=False)
    maximum_rows: int = Field(default=DEFAULT_READER_ROWS, ge=1, le=DEFAULT_READER_ROWS)
    maximum_output_bytes: int = Field(default=512 * 1024 * 1024, ge=1)
    minimum_free_bytes: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def heartbeat_margin(self) -> Self:
        if self.heartbeat_seconds * 2 >= self.lease_seconds:
            raise ValueError("heartbeat interval must be less than half the lease duration")
        return self


class WorkerOutcome(Record):
    record_type: Literal["selection_worker_outcome"] = "selection_worker_outcome"
    status: Literal["idle", "completed", "paused", "failed", "lease_lost", "uncertain"]
    job: JobSnapshot | None = None
    reused_output: bool = False
    message: str | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.status == "idle") != (self.job is None):
            raise ValueError("only idle worker outcomes omit a job")
        if self.status in {"completed", "paused", "failed"}:
            assert self.job is not None
            if self.job.state != self.status:
                raise ValueError("worker outcome and recorded job state differ")
        return self

    @property
    def accepted(self) -> bool:
        return self.status == "completed"


class _SchemaChecker(Protocol):
    def check_schema(self) -> object: ...


class WorkerQueue(Protocol):
    """The worker uses the durable queue, with narrow controlled fakes in unit tests."""

    @property
    def catalog(self) -> _SchemaChecker: ...

    def claim(
        self,
        worker_id: str,
        *,
        namespace: CatalogNamespace = "dev",
        lease_seconds: float = 60.0,
        job_id: str | None = None,
    ) -> JobClaim | None: ...

    def heartbeat(self, claim: JobClaim, *, lease_seconds: float) -> JobClaim: ...

    def complete(
        self,
        claim: JobClaim,
        output: CandidateOutput,
        *,
        fault_hook: JobFaultHook | None = None,
    ) -> JobSnapshot: ...

    def pause(self, claim: JobClaim, *, code: str, message: str) -> JobSnapshot: ...

    def fail(self, claim: JobClaim, *, code: str, message: str) -> JobSnapshot: ...

    def get(self, job_id: str) -> JobSnapshot: ...


class _LeaseHeartbeat:
    """Each queue operation opens its own short PostgreSQL transaction/connection."""

    def __init__(self, queue: WorkerQueue, claim: JobClaim, options: WorkerOptions) -> None:
        self.queue = queue
        self.claim = claim
        self.options = options
        self.stop_event = threading.Event()
        self.failed = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name=f"wikivector-heartbeat-{claim.fencing_token}", daemon=True
        )

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_arguments: object) -> None:
        self.stop_event.set()
        # Connections have bounded connect/statement timeouts. A stuck network
        # thread must not prevent the process from recording its worker outcome.
        self.thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self.stop_event.wait(self.options.heartbeat_seconds):
            try:
                self.queue.heartbeat(self.claim, lease_seconds=self.options.lease_seconds)
            except Exception:
                # Even a transport error makes lease ownership uncertain. Never
                # keep publishing acceptance on the strength of a local clock.
                self.failed.set()
                return

    def check(self) -> None:
        if self.failed.is_set():
            raise LeaseLost("heartbeat failed; current lease ownership is not established")
        # Boundary checks also renew through PostgreSQL time and reject a lease
        # that expired between periodic heartbeats, before any new acceptance.
        self.queue.heartbeat(self.claim, lease_seconds=self.options.lease_seconds)
        if self.failed.is_set():
            raise LeaseLost("heartbeat failed; current lease ownership is not established")


def _capacity_error(error: BaseException) -> bool:
    return isinstance(error, (MemoryError, CapacityExceeded)) or (
        isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EDQUOT, errno.ENOMEM}
    )


def _output_size(candidate: CandidateOutput) -> int:
    manifest = candidate.completion.export.manifest
    references = (
        candidate.artifact,
        candidate.completion.export.artifact,
        manifest.result,
        *(part.artifact for part in manifest.parts),
    )
    unique = {reference.path: reference.size_bytes for reference in references}
    return sum(unique.values()) + len(record_bytes(candidate))


class SelectionWorker:
    def __init__(
        self,
        queue: WorkerQueue,
        source_store: FilesystemArtifactStore,
        result_store: FilesystemArtifactStore,
        *,
        options: WorkerOptions | None = None,
    ) -> None:
        require_separate_stores(source_store, result_store)
        queue.catalog.check_schema()
        self.queue = queue
        self.source_store = source_store
        self.result_store = result_store
        self.options = options or WorkerOptions()

    def _capacity(self, job: JobSnapshot) -> None:
        if job.release.vector_rows > self.options.maximum_rows:
            raise CapacityExceeded("pinned corpus exceeds this worker's row budget")
        if self.options.minimum_free_bytes:
            for path in (self.result_store.root, tempfile.gettempdir()):
                if shutil.disk_usage(path).free < self.options.minimum_free_bytes:
                    raise CapacityExceeded("available artifact or temporary disk is below budget")

    def _latest(self, claim: JobClaim) -> JobSnapshot:
        try:
            return self.queue.get(claim.job_id)
        except CatalogUnavailable:
            return claim.job

    def _incomplete(
        self,
        claim: JobClaim,
        *,
        paused: bool,
        code: str,
        message: str,
        reused_output: bool,
    ) -> WorkerOutcome:
        try:
            transition = self.queue.pause if paused else self.queue.fail
            job = transition(claim, code=code, message=message)
            return WorkerOutcome(
                status="paused" if paused else "failed",
                job=job,
                reused_output=reused_output,
                message=message,
            )
        except LeaseLost:
            return WorkerOutcome(
                status="lease_lost",
                job=self._latest(claim),
                reused_output=reused_output,
                message="The claim is no longer current; no output was accepted by this attempt.",
            )
        except CatalogUnavailable:
            return WorkerOutcome(
                status="uncertain",
                job=claim.job,
                reused_output=reused_output,
                message="Catalog access failed; inspect the durable job before retrying.",
            )

    def run_once(
        self,
        worker_id: str,
        *,
        namespace: CatalogNamespace = "dev",
        job_id: str | None = None,
        fault_hook: JobFaultHook | None = None,
    ) -> WorkerOutcome:
        claim = self.queue.claim(
            worker_id,
            namespace=namespace,
            lease_seconds=self.options.lease_seconds,
            job_id=job_id,
        )
        if claim is None:
            return WorkerOutcome(status="idle")
        candidate: CandidateOutput | None = None
        reused = False
        try:
            with _LeaseHeartbeat(self.queue, claim, self.options) as heartbeat:
                self._capacity(claim.job)
                data = load_job_input(
                    self.source_store,
                    self.result_store,
                    claim.job,
                    maximum_rows=self.options.maximum_rows,
                )
                heartbeat.check()
                candidate = read_candidate(self.result_store, claim.job)
                reused = candidate is not None
                result = blocked_select(
                    data,
                    passage_block_size=claim.job.request.options.passage_block_size,
                    phrase_batch_size=claim.job.request.options.phrase_batch_size,
                )
                if len(record_bytes(result)) > self.options.maximum_output_bytes:
                    raise CapacityExceeded("selection result exceeds this worker's output budget")
                heartbeat.check()
                if candidate is None:
                    if fault_hook is not None:
                        fault_hook("before_output", claim)
                    self._capacity(claim.job)
                    candidate = publish_candidate(self.result_store, claim.job, result)
                if _output_size(candidate) > self.options.maximum_output_bytes:
                    raise CapacityExceeded("complete export exceeds this worker's output budget")
                verify_candidate(
                    self.result_store,
                    claim.job,
                    candidate,
                    data,
                    expected=result,
                    maximum_rows=self.options.maximum_rows,
                    maximum_export_bytes=min(
                        runtime_limits().selection_result_bytes, self.options.maximum_output_bytes
                    ),
                    maximum_part_bytes=min(
                        runtime_limits().selection_part_bytes, self.options.maximum_output_bytes
                    ),
                )
                if fault_hook is not None:
                    fault_hook("after_output", claim)
                heartbeat.check()
                completed = self.queue.complete(claim, candidate, fault_hook=fault_hook)
                return WorkerOutcome(status="completed", job=completed, reused_output=reused)
        except CommitUncertain:
            # A successful commit whose response was lost is not another attempt.
            # Read the authoritative row and recognize only this exact acceptance.
            current = self._latest(claim)
            if (
                candidate is not None
                and current.state == "completed"
                and current.output == candidate
                and current.accepted_fencing_token == claim.fencing_token
                and current.accepted_worker_id == claim.worker_id
            ):
                return WorkerOutcome(status="completed", job=current, reused_output=reused)
            return WorkerOutcome(
                status="uncertain",
                job=current,
                reused_output=reused,
                message="Completion acknowledgement was lost; inspect the durable job before retrying.",
            )
        except LeaseLost:
            return WorkerOutcome(
                status="lease_lost",
                job=self._latest(claim),
                reused_output=reused,
                message="The claim is no longer current; no output was accepted by this attempt.",
            )
        except CatalogUnavailable:
            return WorkerOutcome(
                status="uncertain",
                job=claim.job,
                reused_output=reused,
                message="Catalog access failed; the running job remains recoverable after lease expiry.",
            )
        except Exception as error:
            if _capacity_error(error):
                return self._incomplete(
                    claim,
                    paused=True,
                    code="capacity_exhausted",
                    message="Worker capacity was exhausted; resume with sufficient resources.",
                    reused_output=reused,
                )
            invalid = isinstance(error, (IntegrityError, StorageError, ValueError))
            return self._incomplete(
                claim,
                paused=False,
                code="artifact_verification_failed" if invalid else "worker_failed",
                message=(
                    "Pinned artifacts or candidate output failed validation."
                    if invalid
                    else "Worker execution failed before an accepted completion."
                ),
                reused_output=reused,
            )
