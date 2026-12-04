"""Real subprocess interruption checks over an explicitly prepared fixture.

Only this harness's child processes and newly named jobs are interrupted. Source
and query vectors are reused; no model is loaded and no migration is applied.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from psycopg import sql
from pydantic import Field

from wikivector import __version__
from wikivector.catalog.errors import CatalogNotFound
from wikivector.catalog.repository import Catalog
from wikivector.config import load_record
from wikivector.contracts import ArtifactRef, NonBlank, Record, Sha256
from wikivector.identity import config_hash
from wikivector.jobs.application import ImportedWorkflow, import_workflow
from wikivector.jobs.artifacts import load_job_input, read_candidate, verify_candidate
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import (
    JobClaim,
    JobOptions,
    JobSnapshot,
    ReleaseSelector,
    SelectionJobRequest,
)
from wikivector.jobs.worker import SelectionWorker, WorkerOptions
from wikivector.storage.base import sha256_file
from wikivector.storage.fs import FilesystemArtifactStore

type KillBoundary = Literal["before_output", "after_output", "after_catalog_commit"]
BOUNDARIES: tuple[KillBoundary, ...] = ("before_output", "after_output", "after_catalog_commit")


class WorkerProcessSpec(Record):
    schema_name: NonBlank
    source_store: Path
    result_store: Path
    worker_id: NonBlank
    job_id: NonBlank
    boundary: KillBoundary
    options: WorkerOptions = WorkerOptions(lease_seconds=120.0, heartbeat_seconds=10.0)


class RecoveryCase(Record):
    boundary: KillBoundary
    job_id: NonBlank
    child_returncode: Literal[-9]
    interrupted_fencing_token: int = Field(ge=1)
    accepted_fencing_token: int = Field(ge=1)
    state_after_interruption: Literal["running", "completed"]
    durable_candidate_after_interruption: bool
    candidate_bytes_reused: bool
    accepted_completions: Literal[1]
    members_sha256: Sha256
    member_count: int = Field(ge=0)
    completion: ArtifactRef
    status: Literal["pass"] = "pass"


class CapacityCase(Record):
    job_id: NonBlank
    simulated_error: Literal["ENOSPC before output"] = "ENOSPC before output"
    state_when_exhausted: Literal["paused"]
    accepted_when_exhausted: Literal[0]
    accepted_after_resume: Literal[1]
    members_sha256: Sha256
    status: Literal["pass"] = "pass"


class JobRecoveryReport(Record):
    record_type: Literal["job_recovery_qualification"] = "job_recovery_qualification"
    package_version: NonBlank
    run_name: NonBlank
    catalog_schema: NonBlank
    postgres_version: int = Field(ge=160000)
    workload: ImportedWorkflow
    baseline_job_id: NonBlank
    cases: tuple[RecoveryCase, ...] = Field(min_length=3, max_length=3)
    capacity: CapacityCase
    unchanged_source_inventory_sha256: Sha256
    query_vectors_sha256: Sha256
    source_urls: tuple[NonBlank, ...]
    accepted_completions: Literal[5] = 5
    encoder_calls_during_worker_recovery: Literal[0] = 0
    status: Literal["pass"] = "pass"
    scope: Literal["process interruption; database and mounted storage remain available"] = (
        "process interruption; database and mounted storage remain available"
    )


def _inventory(store: FilesystemArtifactStore) -> dict[str, str]:
    return {key: sha256_file(store.root / key)[0] for key in store.list_keys()}


def _worker_process(specification: WorkerProcessSpec) -> int:
    dsn = os.environ.get("WV_POSTGRES_DSN")
    if not dsn:
        raise ValueError("worker process requires the PostgreSQL DSN through its environment")
    queue = JobQueue(Catalog(dsn, schema=specification.schema_name))
    worker = SelectionWorker(
        queue,
        FilesystemArtifactStore(specification.source_store),
        FilesystemArtifactStore(specification.result_store),
        options=specification.options,
    )

    def boundary(event: str, claim: JobClaim) -> None:
        if event == specification.boundary:
            print(
                json.dumps(
                    {
                        "ready": event,
                        "job_id": claim.job_id,
                        "fencing_token": claim.fencing_token,
                        "encoder_runtime_loaded": "torch" in sys.modules,
                    }
                ),
                flush=True,
            )
            # The parent kills only this known child after receiving this exact
            # handshake. No fixed delay is used to guess when publication ended.
            threading.Event().wait()

    outcome = worker.run_once(
        specification.worker_id, job_id=specification.job_id, fault_hook=boundary
    )
    print(outcome.model_dump_json(), flush=True)
    return 0 if outcome.accepted else 1


def _interrupt(
    specification: WorkerProcessSpec,
    *,
    dsn: str,
    timeout_seconds: float = 45.0,
) -> tuple[int, int]:
    with tempfile.TemporaryDirectory(prefix="wikivector-job-process-") as temporary:
        path = Path(temporary) / "worker.json"
        path.write_text(specification.model_dump_json())
        environment = dict(os.environ)
        environment["WV_POSTGRES_DSN"] = dsn
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        with (Path(temporary) / "stderr.log").open("wb") as errors:
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "wikivector.jobs.qualification", "worker", str(path)],
                stdout=subprocess.PIPE,
                stderr=errors,
                env=environment,
            )
            try:
                assert process.stdout is not None
                deadline = time.monotonic() + timeout_seconds
                ready: Mapping[str, object] | None = None
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while ready is None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise RuntimeError(
                                "worker did not reach the requested publication boundary"
                            )
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError(
                                "worker exited before the requested publication boundary"
                            )
                        value = json.loads(line)
                        if isinstance(value, dict) and value.get("ready") == specification.boundary:
                            ready = value
                if (
                    ready.get("job_id") != specification.job_id
                    or type(ready.get("fencing_token")) is not int
                ):
                    raise RuntimeError("worker boundary handshake differs from the requested job")
                token = int(str(ready["fencing_token"]))
                if ready.get("encoder_runtime_loaded") is not False:
                    raise RuntimeError(
                        "saved-vector worker unexpectedly loaded the encoder runtime"
                    )
                process.kill()
                returncode = process.wait(timeout=10)
                if returncode != -signal.SIGKILL:
                    raise RuntimeError("worker was not terminated by the requested SIGKILL")
                return returncode, token
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
                if process.stdout is not None:
                    process.stdout.close()


def _expire_owned_job(catalog: Catalog, job_id: str, fencing_token: int) -> None:
    """Controlled test time only, after the exact owner process has been killed."""
    with catalog.connection() as connection, connection.transaction():
        changed = connection.execute(
            sql.SQL(
                "UPDATE {} SET lease_expires_at = clock_timestamp() - interval '1 second' "
                "WHERE job_id = %s AND state = 'running' AND fencing_token = %s RETURNING job_id"
            ).format(catalog.table("jobs")),
            (job_id, fencing_token),
        ).fetchone()
        if changed is None:
            raise RuntimeError("interrupted test job no longer has the expected lease")


def _assert_complete(
    queue: JobQueue,
    job_id: str,
    workload: ImportedWorkflow,
    source: FilesystemArtifactStore,
    results: FilesystemArtifactStore,
) -> tuple[JobSnapshot, tuple[str, ...]]:
    job = queue.get(job_id)
    if job.state != "completed" or job.output is None or queue.acceptance_count(job_id) != 1:
        raise RuntimeError("job must have exactly one accepted completion")
    data = load_job_input(source, results, job)
    selected = verify_candidate(results, job, job.output, data)
    if (
        selected.selection_id != workload.baseline_selection_id
        or selected.members_sha256 != workload.baseline_members_sha256
        or len(selected.members) != workload.baseline_member_count
    ):
        raise RuntimeError("accepted membership differs from the saved workflow baseline")
    urls = tuple(
        sorted(
            {
                occurrence.revision.source_url
                for member in selected.members
                for occurrence in member.occurrences
            }
        )
    )
    return job, urls


def qualify_jobs_recovery(
    *,
    dsn: str,
    schema: str,
    workflow_root: Path,
    source_store: Path,
    result_store: Path,
    run_name: str,
    require_real_encoder: bool = True,
) -> JobRecoveryReport:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError(
            "qualification run name must contain 1-80 letters/digits/underscores/dashes"
        )
    catalog = Catalog(dsn, schema=schema)
    compatibility = catalog.check_schema()
    queue = JobQueue(catalog)
    source, results = FilesystemArtifactStore(source_store), FilesystemArtifactStore(result_store)
    workload = import_workflow(
        workflow_root, source, results, require_real_encoder=require_real_encoder
    )
    if workload.baseline_member_count == 0:
        raise ValueError("recovery qualification needs a nonempty fixture selection")
    catalog.register_release(workload.release.release, workload.release.artifact)
    options = JobOptions(passage_block_size=17, phrase_batch_size=2, part_rows=16)

    def request(name: str) -> SelectionJobRequest:
        return SelectionJobRequest(
            idempotency_key=f"qualification:{run_name}:{name}",
            release=ReleaseSelector(release_id=workload.release.release.release_id),
            prepared_query=workload.prepared_query,
            options=options,
        )

    for name in ("baseline", *BOUNDARIES, "capacity"):
        planned = request(name)
        try:
            queue.get(planned.job_id)
        except CatalogNotFound:
            pass
        else:
            raise ValueError("qualification run name is already used; choose a new run name")
        if results.list_keys(f"jobs/{planned.namespace}/{planned.job_id.rsplit(':', 1)[1]}/"):
            raise ValueError("qualification candidate already exists; choose a new run name")

    source_inventory = _inventory(source)
    worker = SelectionWorker(
        queue,
        source,
        results,
        options=WorkerOptions(
            lease_seconds=120.0,
            heartbeat_seconds=10.0,
        ),
    )
    baseline = queue.enqueue(request("baseline"))
    baseline_result = worker.run_once(f"{run_name}:baseline", job_id=baseline.job_id)
    if not baseline_result.accepted:
        raise RuntimeError("baseline selection did not complete")
    _, urls = _assert_complete(queue, baseline.job_id, workload, source, results)
    cases = []
    for boundary in BOUNDARIES:
        job = queue.enqueue(request(boundary))
        returncode, token = _interrupt(
            WorkerProcessSpec(
                schema_name=schema,
                source_store=source.root,
                result_store=results.root,
                worker_id=f"{run_name}:{boundary}:interrupted",
                job_id=job.job_id,
                boundary=boundary,
            ),
            dsn=dsn,
        )
        assert returncode == -9
        interrupted = queue.get(job.job_id)
        candidate = read_candidate(results, interrupted)
        inventory_before_resume = _inventory(results)
        if boundary == "before_output":
            if candidate is not None or interrupted.output is not None:
                raise RuntimeError("before-output interruption unexpectedly published a candidate")
        elif candidate is None:
            raise RuntimeError("durable candidate is missing after its publication boundary")
        if boundary == "after_catalog_commit":
            if interrupted.state != "completed" or queue.acceptance_count(job.job_id) != 1:
                raise RuntimeError("accepted commit did not survive worker interruption")
        else:
            if interrupted.state != "running" or queue.acceptance_count(job.job_id) != 0:
                raise RuntimeError("uncommitted candidate became an accepted completion")
            _expire_owned_job(catalog, job.job_id, token)
        resumed = worker.run_once(f"{run_name}:{boundary}:resumed", job_id=job.job_id)
        if resumed.status not in {"completed", "idle"}:
            raise RuntimeError("resumed worker did not finish the interrupted job")
        accepted, after_urls = _assert_complete(queue, job.job_id, workload, source, results)
        if urls != after_urls:
            raise RuntimeError("source links changed after interruption")
        assert accepted.output is not None and accepted.accepted_fencing_token is not None
        if boundary != "after_catalog_commit" and accepted.accepted_fencing_token <= token:
            raise RuntimeError("reclaimed work did not advance its fencing token")
        reused = candidate is not None
        if reused and _inventory(results) != inventory_before_resume:
            raise RuntimeError("recovery changed or duplicated already durable output bytes")
        cases.append(
            RecoveryCase(
                boundary=boundary,
                job_id=job.job_id,
                child_returncode=-9,
                interrupted_fencing_token=token,
                accepted_fencing_token=accepted.accepted_fencing_token,
                state_after_interruption=interrupted.state,
                durable_candidate_after_interruption=candidate is not None,
                candidate_bytes_reused=reused,
                accepted_completions=1,
                members_sha256=accepted.output.completion.members_sha256,
                member_count=accepted.output.completion.member_count,
                completion=accepted.output.artifact,
            )
        )

    capacity = queue.enqueue(request("capacity"))

    def exhaust(event: str, _claim: JobClaim) -> None:
        if event == "before_output":
            import errno

            raise OSError(errno.ENOSPC, "simulated qualification capacity exhaustion")

    paused = worker.run_once(f"{run_name}:capacity", job_id=capacity.job_id, fault_hook=exhaust)
    if paused.status != "paused" or paused.job is None or paused.job.output is not None:
        raise RuntimeError("capacity exhaustion did not leave an incomplete paused job")
    if queue.acceptance_count(capacity.job_id) != 0:
        raise RuntimeError("capacity exhaustion incorrectly accepted a completion")
    original_pins = (
        paused.job.release,
        paused.job.resolved_query,
        paused.job.request.prepared_query,
    )
    continued = queue.resume(capacity.job_id)
    if original_pins != (
        continued.release,
        continued.resolved_query,
        continued.request.prepared_query,
    ):
        raise RuntimeError("resume changed the job's pinned inputs")
    if not worker.run_once(f"{run_name}:capacity-resumed", job_id=capacity.job_id).accepted:
        raise RuntimeError("capacity-limited job did not complete after resume")
    accepted_capacity, _ = _assert_complete(queue, capacity.job_id, workload, source, results)
    if _inventory(source) != source_inventory:
        raise RuntimeError("worker recovery changed canonical source artifacts")
    assert accepted_capacity.output is not None
    return JobRecoveryReport(
        package_version=__version__,
        run_name=run_name,
        catalog_schema=schema,
        postgres_version=compatibility.server_version,
        workload=workload,
        baseline_job_id=baseline.job_id,
        cases=tuple(cases),
        capacity=CapacityCase(
            job_id=capacity.job_id,
            state_when_exhausted="paused",
            accepted_when_exhausted=0,
            accepted_after_resume=1,
            members_sha256=accepted_capacity.output.completion.members_sha256,
        ),
        unchanged_source_inventory_sha256=config_hash(source_inventory),
        query_vectors_sha256=workload.prepared_query.vectors.sha256,
        source_urls=urls,
    )


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("worker",))
    parser.add_argument("specification", type=Path)
    arguments = parser.parse_args()
    return _worker_process(load_record(arguments.specification, WorkerProcessSpec))


if __name__ == "__main__":
    raise SystemExit(_main())
