"""Real PostgreSQL acceptance of actual selection artifacts, without an encoder."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from psycopg import sql

from tests.job_fixtures import EXAMPLES, JobArtifacts, job_artifacts
from wikivector.catalog.repository import Catalog
from wikivector.jobs.artifacts import (
    load_job_input,
    publish_catalog_release,
    read_candidate,
    verify_candidate,
)
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobClaim, SelectionJobRequest
from wikivector.jobs.worker import SelectionWorker, WorkerOptions
from wikivector.selection.reference import reference_select
from wikivector.storage.demo import prepare_oracle_inputs
from wikivector.storage.importer import publish_passage_run

pytestmark = pytest.mark.integration


@pytest.fixture
def live_job(tmp_path: Path) -> Iterator[tuple[Catalog, JobQueue, JobArtifacts]]:
    dsn = os.environ.get("WV_CATALOG_TEST_DSN") or os.environ.get("WV_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("explicit PostgreSQL catalog test DSN is required")
    catalog = Catalog(dsn, schema="wv_job_" + uuid.uuid4().hex)
    catalog.migrate()
    sample = job_artifacts(tmp_path)
    catalog.register_release(sample.release, sample.release_ref)
    catalog.activate("dev", "current", sample.release.release_id)
    queue = JobQueue(catalog)
    queue.enqueue(sample.request)
    try:
        yield catalog, queue, sample
    finally:
        with catalog.connection(check=False) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(catalog.schema))
            )


def _expire(catalog: Catalog, job_id: str) -> None:
    with catalog.connection() as connection:
        connection.execute(
            sql.SQL(
                "UPDATE {} SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE job_id = %s"
            ).format(catalog.table("jobs")),
            (job_id,),
        )


def _accepted(catalog: Catalog, job_id: str) -> int:
    with catalog.connection() as connection:
        row = connection.execute(
            sql.SQL("SELECT count(*) AS total FROM {} WHERE job_id = %s").format(
                catalog.table("job_completions")
            ),
            (job_id,),
        ).fetchone()
    assert row is not None
    return int(row["total"])


def test_two_real_workers_compete_for_one_job_and_accept_once(live_job) -> None:
    catalog, queue, sample = live_job
    barrier = threading.Barrier(2)

    def run(index: int):
        worker = SelectionWorker(JobQueue(catalog), sample.source_store, sample.result_store)
        barrier.wait(timeout=5)
        return worker.run_once(f"competing-{index}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(run, [1, 2]))
    assert sorted(item.status for item in outcomes) == ["completed", "idle"]
    job = queue.get(sample.job.job_id)
    assert job.attempt_count == 1 and job.output is not None
    assert _accepted(catalog, job.job_id) == 1
    data = load_job_input(sample.source_store, sample.result_store, job)
    result = verify_candidate(sample.result_store, job, job.output, data)
    assert result.members == reference_select(data).members


@pytest.mark.fault
def test_expired_worker_cannot_accept_durable_output_before_reclaim(live_job) -> None:
    catalog, queue, sample = live_job

    def expire_after_output(event: str, claim: JobClaim) -> None:
        if event == "after_output":
            _expire(catalog, claim.job_id)

    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    expired = worker.run_once("expired-worker", fault_hook=expire_after_output)
    assert expired.status == "lease_lost"
    before = queue.get(sample.job.job_id)
    candidate = read_candidate(sample.result_store, before)
    assert candidate is not None and before.output is None
    assert _accepted(catalog, before.job_id) == 0
    keys = sample.result_store.list_keys()
    recovered = worker.run_once("reclaimer")
    assert recovered.accepted and recovered.reused_output and recovered.job is not None
    assert recovered.job.fencing_token > before.fencing_token
    assert recovered.job.output == candidate
    assert sample.result_store.list_keys() == keys
    assert _accepted(catalog, before.job_id) == 1


@pytest.mark.fault
def test_actual_deferred_commit_failure_retains_candidate_for_recovery(live_job) -> None:
    catalog, queue, sample = live_job
    function = sql.Identifier(catalog.schema, "reject_acceptance")
    with catalog.connection() as connection:
        connection.execute(
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'injected deferred commit failure'; END $$"
            ).format(function)
        )
        connection.execute(
            sql.SQL(
                "CREATE CONSTRAINT TRIGGER reject_acceptance AFTER INSERT ON {} DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION {}()"
            ).format(catalog.table("job_completions"), function)
        )
    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    failed = worker.run_once("rejected-commit")
    assert failed.status == "uncertain" and not failed.accepted
    current = queue.get(sample.job.job_id)
    assert current.state == "running" and current.output is None
    assert _accepted(catalog, current.job_id) == 0
    candidate = read_candidate(sample.result_store, current)
    assert candidate is not None
    keys = sample.result_store.list_keys()
    with catalog.connection() as connection:
        connection.execute(
            sql.SQL("DROP TRIGGER reject_acceptance ON {}").format(catalog.table("job_completions"))
        )
        connection.execute(sql.SQL("DROP FUNCTION {}()").format(function))
    _expire(catalog, current.job_id)
    recovered = worker.run_once("recovered-commit")
    assert recovered.accepted and recovered.reused_output
    assert recovered.job is not None and recovered.job.output == candidate
    assert _accepted(catalog, current.job_id) == 1
    assert sample.result_store.list_keys() == keys


@pytest.mark.fault
def test_accepted_commit_with_lost_response_is_read_back_exactly(live_job) -> None:
    catalog, queue, sample = live_job

    def lose_response(event: str, _claim: JobClaim) -> None:
        if event == "after_catalog_commit":
            raise ConnectionResetError("injected after accepted commit")

    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    first = worker.run_once("lost-response", fault_hook=lose_response)
    assert first.accepted and first.job is not None
    assert first.job == queue.get(first.job.job_id)
    assert _accepted(catalog, first.job.job_id) == 1
    keys = sample.result_store.list_keys()
    assert worker.run_once("retry").status == "idle"
    assert sample.result_store.list_keys() == keys


@pytest.mark.fault
def test_cancel_after_publication_and_resume_preserve_all_pins(live_job) -> None:
    catalog, queue, sample = live_job

    def cancel(event: str, claim: JobClaim) -> None:
        if event == "after_output":
            queue.cancel(claim.job_id)

    worker = SelectionWorker(queue, sample.source_store, sample.result_store)
    interrupted = worker.run_once("cancelled", fault_hook=cancel)
    assert interrupted.status == "lease_lost"
    stopped = queue.get(sample.job.job_id)
    assert stopped.state == "cancelled" and stopped.output is None
    candidate = read_candidate(sample.result_store, stopped)
    assert candidate is not None and _accepted(catalog, stopped.job_id) == 0
    queue.resume(stopped.job_id)
    completed = worker.run_once("resumed")
    assert completed.accepted and completed.reused_output and completed.job is not None
    assert completed.job.request == stopped.request
    assert completed.job.release == stopped.release
    assert completed.job.resolved_query == stopped.resolved_query
    assert completed.job.output == candidate
    assert _accepted(catalog, stopped.job_id) == 1


def test_active_release_change_cannot_retarget_a_submitted_worker_job(
    live_job, tmp_path: Path
) -> None:
    catalog, queue, sample = live_job
    run, vectors, ids, embedding = prepare_oracle_inputs(EXAMPLES, tmp_path / "other-oracle")
    alternate = publish_passage_run(
        sample.source_store,
        run_root=run,
        vectors_path=vectors,
        vector_ids_path=ids,
        embedding=embedding,
        partition_rows=3,
        namespace="prod",
    )
    release, reference = publish_catalog_release(sample.source_store, [alternate.release])
    assert release.release_id != sample.release.release_id
    catalog.register_release(release, reference)
    catalog.activate("dev", "current", release.release_id)
    assert queue.enqueue(sample.request).release == sample.release
    other_request = SelectionJobRequest.model_validate(
        {**sample.request.model_dump(), "idempotency_key": "later-submission"}
    )
    assert queue.enqueue(other_request).release == release
    completed = SelectionWorker(queue, sample.source_store, sample.result_store).run_once(
        "pinned", job_id=sample.job.job_id
    )
    assert completed.accepted and completed.job is not None
    assert completed.job.release == sample.release
    assert completed.job.output is not None
    assert completed.job.output.completion.release_id == sample.release.release_id
    assert _accepted(catalog, sample.job.job_id) == 1


def test_capacity_exhaustion_records_paused_incomplete_job_on_postgres(live_job) -> None:
    catalog, queue, sample = live_job
    bounded = SelectionWorker(
        queue,
        sample.source_store,
        sample.result_store,
        options=WorkerOptions(maximum_output_bytes=1),
    )
    paused = bounded.run_once("small-budget")
    assert paused.status == "paused" and paused.job is not None
    assert paused.job.output is None and paused.job.error_code == "capacity_exhausted"
    assert _accepted(catalog, paused.job.job_id) == 0
    queue.resume(paused.job.job_id)
    resumed = SelectionWorker(queue, sample.source_store, sample.result_store).run_once(
        "adequate-budget"
    )
    assert resumed.accepted and resumed.job is not None
    assert resumed.job.request == paused.job.request
    assert _accepted(catalog, paused.job.job_id) == 1
