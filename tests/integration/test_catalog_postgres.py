"""Real PostgreSQL transactions, queue locking and fencing; no SQLite fallback."""

from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from psycopg import sql

from tests.catalog_fixtures import output_for, reference, submission
from wikivector.catalog.errors import (
    CatalogConflict,
    CatalogNotFound,
    CatalogUnavailable,
    CommitUncertain,
    LeaseLost,
    SchemaMismatch,
)
from wikivector.catalog.records import record_reference
from wikivector.catalog.repository import SCHEMA_VERSION, Catalog
from wikivector.contracts import QueryPhrase, QuerySpec, ThresholdPolicy
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobClaim, JobOptions, PreparedJobQuery, SelectionJobRequest

pytestmark = pytest.mark.integration


@pytest.fixture
def catalog_unmigrated():
    dsn = os.environ.get("WV_CATALOG_TEST_DSN") or os.environ.get("WV_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("explicit PostgreSQL integration requires WV_CATALOG_TEST_DSN")
    catalog = Catalog(dsn, schema="test_catalog_" + uuid.uuid4().hex)
    try:
        yield catalog
    finally:
        with catalog.connection(check=False) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(catalog.schema))
            )


@pytest.fixture
def catalog(catalog_unmigrated: Catalog) -> Catalog:
    catalog_unmigrated.migrate()
    return catalog_unmigrated


def enqueue(catalog: Catalog, key: str = "job-one", *, active: bool = False):
    registered, request = submission(key, active=active)
    catalog.register_release(registered.release, registered.artifact)
    if active:
        catalog.activate("dev", "active", registered.release.release_id)
    queue = JobQueue(catalog)
    return queue, queue.enqueue(request)


def expire(catalog: Catalog, claim: JobClaim) -> None:
    with catalog.connection() as connection:
        connection.execute(
            sql.SQL(
                "UPDATE {} SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE job_id = %s"
            ).format(catalog.table("jobs")),
            (claim.job_id,),
        )


def accepted_count(catalog: Catalog, job_id: str) -> int:
    with catalog.connection() as connection:
        row = connection.execute(
            sql.SQL("SELECT count(*) AS count FROM {} WHERE job_id = %s").format(
                catalog.table("job_completions")
            ),
            (job_id,),
        ).fetchone()
        return row["count"]


def test_only_explicit_migration_installs_schema(catalog_unmigrated: Catalog) -> None:
    catalog = catalog_unmigrated
    with pytest.raises(SchemaMismatch, match="migrate"):
        catalog.check_schema()
    with pytest.raises(SchemaMismatch):
        JobQueue(catalog)
    first = catalog.migrate()
    assert first.compatible and first.server_version >= 160000
    assert catalog.migrate() == first == catalog.check_schema()


def test_competing_explicit_migrations_are_serialized(catalog_unmigrated: Catalog) -> None:
    barrier = threading.Barrier(2)

    def migrate():
        barrier.wait(timeout=5)
        return catalog_unmigrated.migrate()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(migrate) for _ in range(2)]
        states = [future.result(timeout=15) for future in futures]
    assert states[0] == states[1]


def test_unknown_schema_version_fails_startup(catalog: Catalog) -> None:
    with catalog.connection() as connection:
        connection.execute(
            sql.SQL("INSERT INTO {} (version, checksum) VALUES (%s, %s)").format(
                catalog.table("schema_migrations")
            ),
            (SCHEMA_VERSION + 1, "f" * 64),
        )
    with pytest.raises(SchemaMismatch, match="version"):
        JobQueue(catalog)
    with pytest.raises(SchemaMismatch, match="version"):
        catalog.migrate()


def test_wrong_migration_checksum_is_not_repaired_implicitly(catalog_unmigrated: Catalog) -> None:
    catalog = catalog_unmigrated
    with catalog.connection(check=False) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(catalog.schema)))
        connection.execute(
            sql.SQL("CREATE TABLE {} (version integer PRIMARY KEY, checksum text)").format(
                catalog.table("schema_migrations")
            )
        )
        connection.execute(
            sql.SQL("INSERT INTO {} VALUES (1, %s)").format(catalog.table("schema_migrations")),
            ("0" * 64,),
        )
    for operation in (catalog.check_schema, catalog.migrate):
        with pytest.raises(SchemaMismatch, match="checksum"):
            operation()


@pytest.mark.parametrize("jobs", [1, 2])
def test_two_workers_compete_without_duplicate_claims(catalog: Catalog, jobs: int) -> None:
    queue, _ = enqueue(catalog)
    if jobs == 2:
        enqueue(catalog, "job-two")
    barrier = threading.Barrier(2)

    def claim(worker: str):
        barrier.wait(timeout=5)
        return queue.claim(worker)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(claim, worker) for worker in ("worker-a", "worker-b")]
        claims = [future.result(timeout=10) for future in futures]
    accepted = [claim for claim in claims if claim is not None]
    assert len(accepted) == jobs
    assert len({claim.job_id for claim in accepted}) == jobs
    assert len({claim.fencing_token for claim in accepted}) == jobs


def test_skip_locked_claims_another_job_without_waiting(catalog: Catalog) -> None:
    queue, first = enqueue(catalog)
    _, second = enqueue(catalog, "job-two")
    with catalog.connection() as connection, connection.transaction():
        connection.execute(
            sql.SQL("SELECT job_id FROM {} WHERE job_id = %s FOR UPDATE").format(
                catalog.table("jobs")
            ),
            (first.job_id,),
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            claim = pool.submit(queue.claim, "worker-b").result(timeout=3)
        assert claim is not None and claim.job_id == second.job_id
    next_claim = queue.claim("worker-a")
    assert next_claim is not None and next_claim.job_id == first.job_id


def test_expiry_reclaim_rejects_old_worker_and_accepts_only_current(
    catalog: Catalog, tmp_path: Path
) -> None:
    queue, job = enqueue(catalog)
    first = queue.claim("worker-old")
    assert first is not None
    output = output_for(first.job, tmp_path)
    expire(catalog, first)
    second = queue.claim("worker-new")
    assert second is not None and second.fencing_token > first.fencing_token
    with pytest.raises(LeaseLost):
        queue.complete(first, output)
    with pytest.raises(LeaseLost):
        queue.heartbeat(first)
    completed = queue.complete(second, output)
    assert completed.state == "completed" and completed.output == output
    assert completed.accepted_worker_id == "worker-new"
    assert accepted_count(catalog, job.job_id) == 1


def test_expired_worker_cannot_complete_before_reclaim(catalog: Catalog, tmp_path: Path) -> None:
    queue, job = enqueue(catalog)
    claim = queue.claim("worker-one")
    assert claim is not None
    output = output_for(claim.job, tmp_path)
    expire(catalog, claim)
    with pytest.raises(LeaseLost, match="expired"):
        queue.complete(claim, output)
    with pytest.raises(LeaseLost, match="expired"):
        queue.heartbeat(claim)
    with pytest.raises(LeaseLost, match="expired"):
        queue.pause(claim, code="capacity", message="Out of capacity")
    assert queue.get(job.job_id).state == "running"
    assert queue.get(job.job_id).output is None and accepted_count(catalog, job.job_id) == 0


def test_expiry_is_checked_after_waiting_for_the_job_lock(catalog: Catalog, tmp_path: Path) -> None:
    queue, job = enqueue(catalog)
    claim = queue.claim("worker-one")
    assert claim is not None
    output = output_for(claim.job, tmp_path)
    entered = threading.Event()

    def finish():
        entered.set()
        return queue.complete(claim, output)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with catalog.connection() as connection, connection.transaction():
            connection.execute(
                sql.SQL("SELECT job_id FROM {} WHERE job_id = %s FOR UPDATE").format(
                    catalog.table("jobs")
                ),
                (job.job_id,),
            )
            future = pool.submit(finish)
            assert entered.wait(timeout=2)
            connection.execute(
                sql.SQL(
                    "UPDATE {} SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE job_id = %s"
                ).format(catalog.table("jobs")),
                (job.job_id,),
            )
        with pytest.raises(LeaseLost):
            future.result(timeout=5)
    assert accepted_count(catalog, job.job_id) == 0


def test_database_clock_heartbeat_extends_without_new_fence(catalog: Catalog) -> None:
    queue, _ = enqueue(catalog)
    with catalog.connection() as connection:
        before = connection.execute("SELECT clock_timestamp() AS value").fetchone()["value"]
    claim = queue.claim("worker-one", lease_seconds=60)
    assert claim is not None
    assert before < claim.job.lease_expires_at < before + timedelta(seconds=65)
    heartbeat = queue.heartbeat(claim, lease_seconds=120)
    assert heartbeat.fencing_token == claim.fencing_token
    assert heartbeat.job.lease_expires_at > claim.job.lease_expires_at
    assert heartbeat.job.attempt_count == 1


@pytest.mark.fault
def test_durable_output_before_failed_commit_stays_unaccepted(
    catalog: Catalog, tmp_path: Path
) -> None:
    queue, job = enqueue(catalog)
    claim = queue.claim("worker-one")
    assert claim is not None
    output = output_for(claim.job, tmp_path)
    assert (tmp_path / output.artifact.path).exists()

    def fail(event: str, _: JobClaim) -> None:
        if event == "before_catalog_commit":
            raise RuntimeError("injected commit failure")

    with pytest.raises(RuntimeError, match="injected"):
        queue.complete(claim, output, fault_hook=fail)
    assert queue.get(job.job_id).state == "running" and queue.get(job.job_id).output is None
    assert accepted_count(catalog, job.job_id) == 0
    expire(catalog, claim)
    second = queue.claim("worker-two")
    assert second is not None
    assert queue.complete(second, output).output == output
    assert accepted_count(catalog, job.job_id) == 1


@pytest.mark.fault
def test_accepted_commit_with_lost_response_is_exactly_idempotent(
    catalog: Catalog, tmp_path: Path
) -> None:
    queue, job = enqueue(catalog)
    claim = queue.claim("worker-one")
    assert claim is not None
    output = output_for(claim.job, tmp_path)

    def lose_reply(event: str, _: JobClaim) -> None:
        if event == "after_catalog_commit":
            raise ConnectionError("do not expose secret dsn")

    with pytest.raises(CommitUncertain) as error:
        queue.complete(claim, output, fault_hook=lose_reply)
    assert "secret" not in str(error.value)
    accepted = queue.get(job.job_id)
    assert accepted.state == "completed" and accepted.output == output
    assert queue.complete(claim, output) == accepted
    assert accepted_count(catalog, job.job_id) == 1 and queue.claim("worker-other") is None
    with pytest.raises(CatalogConflict):
        queue.cancel(job.job_id)
    with pytest.raises(CatalogConflict):
        queue.resume(job.job_id)


def test_idempotency_key_concurrency_and_payload_conflict(catalog: Catalog) -> None:
    registered, request = submission()
    catalog.register_release(registered.release, registered.artifact)
    queue = JobQueue(catalog)
    barrier = threading.Barrier(2)

    def submit():
        barrier.wait(timeout=5)
        return queue.enqueue(request)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(submit) for _ in range(2)]
        first, repeated = [future.result(timeout=10) for future in futures]
    assert first == repeated == queue.enqueue(request)
    changed = SelectionJobRequest.model_validate(
        {**request.model_dump(), "options": JobOptions(part_rows=7)}
    )
    with pytest.raises(CatalogConflict, match="payload"):
        queue.enqueue(changed)
    other_namespace = SelectionJobRequest.model_validate(
        {**request.model_dump(), "namespace": "prod"}
    )
    assert queue.enqueue(other_namespace).job_id != first.job_id


def test_cancel_resume_keeps_pins_and_invalidates_old_claim(
    catalog: Catalog, tmp_path: Path
) -> None:
    queue, job = enqueue(catalog)
    first = queue.claim("worker-old")
    assert first is not None
    output = output_for(first.job, tmp_path)
    cancelled = queue.cancel(job.job_id)
    assert cancelled.state == "cancelled" and queue.cancel(job.job_id) == cancelled
    with pytest.raises(LeaseLost):
        queue.complete(first, output)
    resumed = queue.resume(job.job_id)
    assert resumed.state == "queued" and queue.resume(job.job_id).resume_count == 1
    assert resumed.request == job.request and resumed.release == job.release
    assert resumed.resolved_query == job.resolved_query
    second = queue.claim("worker-new")
    assert second is not None and second.fencing_token > first.fencing_token
    with pytest.raises(LeaseLost):
        queue.heartbeat(first)
    assert queue.complete(second, output).state == "completed"


@pytest.mark.parametrize("operation", ["pause", "fail"])
def test_incomplete_capacity_states_can_resume(catalog: Catalog, operation: str) -> None:
    queue, job = enqueue(catalog)
    claim = queue.claim("worker-one")
    assert claim is not None
    stopped = getattr(queue, operation)(claim, code="capacity", message="Synthetic capacity limit")
    assert stopped.state in ("paused", "failed") and stopped.output is None
    assert accepted_count(catalog, job.job_id) == 0 and queue.claim("worker-two") is None
    resumed = queue.resume(job.job_id)
    assert resumed.request == job.request and resumed.resolved_query == job.resolved_query
    assert queue.claim("worker-two") is not None


def test_active_release_changes_do_not_repin_an_existing_job(
    catalog: Catalog, tmp_path: Path
) -> None:
    queue, original = enqueue(catalog, active=True)
    other, _ = submission(marker="second")
    catalog.register_release(other.release, other.artifact)
    pointer = catalog.activate("dev", "active", other.release.release_id, expected_generation=1)
    assert pointer.generation == 2
    with pytest.raises(CatalogConflict, match="generation"):
        catalog.activate("dev", "active", original.release.release_id, expected_generation=1)
    assert queue.enqueue(original.request) == original
    changed_key = SelectionJobRequest.model_validate(
        {**original.request.model_dump(), "idempotency_key": "new-job"}
    )
    assert queue.enqueue(changed_key).release == other.release
    claim = queue.claim("worker", job_id=original.job_id)
    assert claim is not None and claim.job.release == original.release
    assert queue.complete(claim, output_for(claim.job, tmp_path)).release == original.release


def test_versioned_policy_resolution_and_immutability(catalog: Catalog) -> None:
    registered, request = submission()
    catalog.register_release(registered.release, registered.artifact)
    policy = ThresholdPolicy(
        policy_id="test-policy",
        version=1,
        embedding_space_id=registered.release.embedding.embedding_space_id,
        threshold=0.75,
    )
    assert catalog.register_policy(policy) == catalog.register_policy(policy)
    query = QuerySpec.model_validate(
        {
            **request.prepared_query.query.model_dump(),
            "phrases": (
                QueryPhrase(phrase_id="q0", text="Arithmetic phrase q0", policy=policy.ref),
            ),
        }
    )
    prepared = PreparedJobQuery.create(
        **{**request.prepared_query.model_dump(exclude={"prepared_query_id"}), "query": query}
    )
    request = SelectionJobRequest.model_validate(
        {**request.model_dump(), "prepared_query": prepared}
    )
    queued = JobQueue(catalog).enqueue(request)
    assert queued.resolved_query.resolved_thresholds[0].threshold == 0.75
    changed = ThresholdPolicy.model_validate({**policy.model_dump(), "threshold": 0.1})
    with pytest.raises(CatalogConflict):
        catalog.register_policy(changed)
    assert JobQueue(catalog).get(queued.job_id).resolved_query == queued.resolved_query


def test_saved_query_vectors_and_descriptor_remain_pinned(catalog: Catalog) -> None:
    queue, original = enqueue(catalog)
    prepared = original.request.prepared_query
    with catalog.connection() as connection:
        rows = connection.execute(
            sql.SQL("SELECT path FROM {} WHERE store_kind = 'result' ORDER BY path").format(
                catalog.table("artifact_references")
            )
        ).fetchall()
    assert {row["path"] for row in rows} == {prepared.vectors.path, record_reference(prepared).path}
    changed = PreparedJobQuery.create(
        **{
            **prepared.model_dump(exclude={"prepared_query_id"}),
            "vectors": reference(b"different saved query vector bytes", "application/x-npy"),
        }
    )
    request = SelectionJobRequest.model_validate(
        {**original.request.model_dump(), "prepared_query": changed}
    )
    with pytest.raises(CatalogConflict, match="payload"):
        queue.enqueue(request)
    assert queue.get(original.job_id).request.prepared_query == prepared
    assert queue.acceptance_count(original.job_id) == 0


@pytest.mark.parametrize("failure", ["missing", "incompatible"])
def test_missing_or_incompatible_policy_does_not_enqueue(catalog: Catalog, failure: str) -> None:
    registered, request = submission()
    catalog.register_release(registered.release, registered.artifact)
    policy = ThresholdPolicy(
        policy_id="required-policy",
        version=1,
        embedding_space_id="embedding-space:v1:" + "e" * 64,
        threshold=0.7,
    )
    if failure == "incompatible":
        catalog.register_policy(policy)
    query = QuerySpec.model_validate(
        {
            **request.prepared_query.query.model_dump(),
            "phrases": (
                QueryPhrase(phrase_id="q0", text="Arithmetic phrase q0", policy=policy.ref),
            ),
        }
    )
    prepared = PreparedJobQuery.create(
        **{**request.prepared_query.model_dump(exclude={"prepared_query_id"}), "query": query}
    )
    request = SelectionJobRequest.model_validate(
        {**request.model_dump(), "prepared_query": prepared}
    )
    queue = JobQueue(catalog)
    with pytest.raises((CatalogNotFound, ValueError)):
        queue.enqueue(request)
    with pytest.raises(CatalogNotFound):
        queue.get(request.job_id)


def test_database_rejects_job_input_changes_and_decreasing_fence(catalog: Catalog) -> None:
    queue, job = enqueue(catalog)
    claim = queue.claim("worker-one")
    assert claim is not None
    for statement in (
        "UPDATE {} SET request_sha256 = %s WHERE job_id = %s",
        "UPDATE {} SET fencing_token = %s WHERE job_id = %s",
    ):
        value = "f" * 64 if "request_sha256" in statement else claim.fencing_token - 1
        with pytest.raises(CatalogUnavailable, match="ObjectNotInPrerequisiteState"):
            with catalog.connection() as connection:
                connection.execute(
                    sql.SQL(statement).format(catalog.table("jobs")), (value, job.job_id)
                )
    assert queue.get(job.job_id).request == job.request


@pytest.mark.parametrize(
    "table", ["releases", "policies", "artifact_references", "schema_migrations"]
)
def test_database_rejects_immutable_record_updates(catalog: Catalog, table: str) -> None:
    queue, _ = enqueue(catalog)
    policy = ThresholdPolicy(
        policy_id="p",
        version=1,
        embedding_space_id=queue.get(submission()[1].job_id).release.embedding.embedding_space_id,
        threshold=0.5,
    )
    catalog.register_policy(policy)
    column = "checksum" if table == "schema_migrations" else "record"
    with pytest.raises(CatalogUnavailable, match="ObjectNotInPrerequisiteState"):
        with catalog.connection() as connection:
            connection.execute(
                sql.SQL("UPDATE {} SET {} = {}").format(
                    catalog.table(table), sql.Identifier(column), sql.Identifier(column)
                )
            )


def test_missing_records_and_completed_job_trigger(catalog: Catalog, tmp_path: Path) -> None:
    with pytest.raises(CatalogNotFound):
        catalog.get_release("unknown")
    with pytest.raises(CatalogNotFound):
        catalog.get_policy("unknown", 1)
    queue, job = enqueue(catalog)
    with pytest.raises(CatalogNotFound):
        queue.get("unknown")
    claim = queue.claim("worker")
    assert claim is not None
    queue.complete(claim, output_for(claim.job, tmp_path))
    for query in (
        sql.SQL("UPDATE {} SET state = 'queued' WHERE job_id = %s").format(catalog.table("jobs")),
        sql.SQL("DELETE FROM {} WHERE job_id = %s").format(catalog.table("job_completions")),
    ):
        with pytest.raises(CatalogUnavailable, match="ObjectNotInPrerequisiteState"):
            with catalog.connection() as connection:
                connection.execute(query, (job.job_id,))
