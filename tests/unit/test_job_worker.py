from __future__ import annotations

import errno
import threading
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.job_fixtures import FakeQueue, changed, job_artifacts
from wikivector.catalog.errors import CatalogUnavailable
from wikivector.jobs.artifacts import load_job_input, read_candidate, verify_candidate
from wikivector.jobs.records import JobClaim
from wikivector.jobs.worker import SelectionWorker, WorkerOptions
from wikivector.selection.scorer import blocked_select


def test_worker_publishes_and_accepts_one_complete_selection(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)
    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    boundaries: list[str] = []

    def hook(event: str, claim: JobClaim) -> None:
        boundaries.append(event)
        assert claim.job_id == sample.job.job_id
        assert (queue.job.output is not None) == (event == "after_catalog_commit")

    run = worker.run_once("worker-a", fault_hook=hook)
    assert run.status == "completed" and run.accepted and not run.reused_output
    assert queue.accepted_count == queue.complete_calls == queue.schema_checks == 1
    assert queue.heartbeat_calls >= 3
    assert boundaries == [
        "before_output",
        "after_output",
        "before_catalog_commit",
        "after_catalog_commit",
    ]
    assert run.job is not None and run.job.output is not None
    assert run.job.accepted_worker_id == "worker-a" and run.job.accepted_fencing_token == 1
    data = load_job_input(sample.source_store, sample.result_store, run.job)
    verified = verify_candidate(sample.result_store, run.job, run.job.output, data)
    assert verified.members
    before = sample.result_store.list_keys()
    assert worker.run_once("worker-b").status == "idle"
    assert sample.result_store.list_keys() == before
    assert queue.accepted_count == 1


@pytest.mark.parametrize("budget", ["rows", "output", "disk"])
def test_capacity_pause_is_incomplete_and_resumes_with_same_inputs(
    tmp_path: Path, budget: str
) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)
    options = WorkerOptions(
        maximum_rows=5 if budget == "rows" else 1000,
        maximum_output_bytes=1 if budget == "output" else 512 * 1024 * 1024,
        minimum_free_bytes=10**18 if budget == "disk" else 0,
    )
    worker = SelectionWorker(queue, sample.source_store, sample.result_store, options=options)
    run = worker.run_once("bounded-worker")
    assert run.status == "paused" and not run.accepted
    assert run.job is not None and run.job.output is None
    assert run.job.error_code == "capacity_exhausted"
    assert read_candidate(sample.result_store, run.job) is None
    assert queue.accepted_count == queue.complete_calls == 0
    queue.resume()
    resumed = SelectionWorker(queue, sample.source_store, sample.result_store).run_once(
        "larger-worker"
    )
    assert resumed.accepted and resumed.job is not None
    assert resumed.job.request == sample.job.request
    assert resumed.job.release == sample.job.release
    assert resumed.job.resolved_query == sample.job.resolved_query
    assert resumed.job.attempt_count == 2 and queue.accepted_count == 1


@pytest.mark.fault
@pytest.mark.parametrize(
    "failure", [MemoryError(), OSError(errno.ENOSPC, "full"), OSError(errno.EDQUOT, "quota")]
)
def test_storage_or_memory_exhaustion_pauses_without_acceptance(
    tmp_path: Path, failure: Exception
) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)

    def fault(event: str, _claim: JobClaim) -> None:
        if event == "before_output":
            raise failure

    outcome = SelectionWorker(queue, sample.source_store, sample.result_store).run_once(
        "worker", fault_hook=fault
    )
    assert outcome.status == "paused" and queue.job.output is None
    assert queue.job.error_code == "capacity_exhausted" and queue.accepted_count == 0


@pytest.mark.fault
def test_durable_output_survives_failed_commit_and_is_reused_on_resume(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)
    worker = SelectionWorker(queue, sample.source_store, sample.result_store)

    def fault(event: str, _claim: JobClaim) -> None:
        if event == "before_catalog_commit":
            raise RuntimeError("simulated rejected transaction")

    failed = worker.run_once("first", fault_hook=fault)
    assert failed.status == "failed" and not failed.accepted
    assert queue.job.output is None and queue.accepted_count == 0
    candidate = read_candidate(sample.result_store, queue.job)
    assert candidate is not None
    before = sample.result_store.list_keys()
    queue.resume()
    success = worker.run_once("second")
    assert success.accepted and success.reused_output
    assert queue.job.output == candidate and queue.accepted_count == 1
    assert sample.result_store.list_keys() == before


@pytest.mark.fault
def test_commit_response_loss_is_reconciled_without_second_acceptance(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)

    def fault(event: str, _claim: JobClaim) -> None:
        if event == "after_catalog_commit":
            raise ConnectionError("simulated lost response")

    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    outcome = worker.run_once("worker", fault_hook=fault)
    assert outcome.accepted and outcome.job == queue.job
    assert queue.accepted_count == queue.complete_calls == 1
    assert worker.run_once("worker").status == "idle"


@pytest.mark.fault
@pytest.mark.parametrize("action", ["expire", "cancel"])
def test_lost_claim_after_output_cannot_accept_but_new_claim_reuses_bytes(
    tmp_path: Path, action: str
) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)

    def fault(event: str, claim: JobClaim) -> None:
        if event != "after_output":
            return
        if action == "expire":
            queue.now += timedelta(seconds=120)
        else:
            queue.job = changed(
                queue.job,
                state="cancelled",
                worker_id=None,
                lease_expires_at=None,
                heartbeat_at=None,
            )

    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    lost = worker.run_once("old", fault_hook=fault)
    assert lost.status == "lease_lost" and not lost.accepted
    assert queue.accepted_count == 0 and queue.job.output is None
    candidate = read_candidate(sample.result_store, queue.job)
    assert candidate is not None
    before = sample.result_store.list_keys()
    queue.resume()
    resumed = worker.run_once("new")
    assert resumed.accepted and resumed.reused_output
    assert queue.job.accepted_fencing_token == 2 and queue.job.output == candidate
    assert sample.result_store.list_keys() == before


@pytest.mark.fault
def test_corrupt_durable_candidate_fails_instead_of_being_accepted(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)

    def fault(event: str, _claim: JobClaim) -> None:
        if event == "before_catalog_commit":
            raise RuntimeError("interrupted")

    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    worker.run_once("first", fault_hook=fault)
    candidate = read_candidate(sample.result_store, queue.job)
    assert candidate is not None
    part = candidate.completion.export.manifest.parts[0].artifact
    path = sample.result_store.root / part.path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1])
    queue.resume()
    failed = worker.run_once("second")
    assert failed.status == "failed" and failed.reused_output
    assert queue.job.error_code == "artifact_verification_failed"
    assert queue.job.output is None and queue.accepted_count == 0


def test_worker_heartbeats_while_cpu_computation_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)
    heartbeat_seen = threading.Event()
    original = queue.heartbeat

    def observed(claim: JobClaim, *, lease_seconds: float) -> JobClaim:
        updated = original(claim, lease_seconds=lease_seconds)
        if threading.current_thread().name.startswith("wikivector-heartbeat-"):
            heartbeat_seen.set()
        return updated

    def held_selection(*args, **kwargs):
        assert heartbeat_seen.wait(timeout=3), "background heartbeat was not observed"
        return blocked_select(*args, **kwargs)

    monkeypatch.setattr(queue, "heartbeat", observed)
    monkeypatch.setattr("wikivector.jobs.worker.blocked_select", held_selection)
    worker = SelectionWorker(
        queue,
        sample.source_store,
        sample.result_store,
        options=WorkerOptions(lease_seconds=1.0, heartbeat_seconds=0.01),
    )
    assert worker.run_once("worker").accepted
    assert heartbeat_seen.is_set()


def test_catalog_transport_failure_leaves_running_claim_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = job_artifacts(tmp_path)
    queue = FakeQueue(sample.job)

    def unavailable(*args, **kwargs):
        raise CatalogUnavailable("transport failed")

    monkeypatch.setattr(queue, "complete", unavailable)
    outcome = SelectionWorker(queue, sample.source_store, sample.result_store).run_once("worker")
    assert outcome.status == "uncertain" and not outcome.accepted
    assert queue.job.state == "running" and queue.job.output is None
    assert read_candidate(sample.result_store, queue.job) is not None


@pytest.mark.parametrize(
    "options",
    [
        {"heartbeat_seconds": 30.0},
        {"lease_seconds": float("nan")},
        {"lease_seconds": 0.05, "heartbeat_seconds": 0.01},
        {"maximum_rows": 0},
        {"maximum_output_bytes": 0},
    ],
)
def test_worker_options_reject_invalid_lease_margin_and_capacity(
    options: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        WorkerOptions.model_validate(options)
