"""PostgreSQL queue with immutable input pins and database-clock lease fencing."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from psycopg import sql
from psycopg.types.json import Jsonb

from wikivector.catalog.errors import (
    CatalogConflict,
    CatalogNotFound,
    CatalogUnavailable,
    CommitUncertain,
    LeaseLost,
)
from wikivector.catalog.records import CatalogNamespace, record_reference
from wikivector.catalog.repository import Catalog, CatalogConnection, advisory_key
from wikivector.config import resolve_query
from wikivector.jobs.records import (
    CandidateOutput,
    JobClaim,
    JobSnapshot,
    SelectionJobRequest,
    validate_completion_binding,
)

type CompletionFaultHook = Callable[[str, JobClaim], None]


def _lease_seconds(value: float) -> float:
    if type(value) not in (int, float) or not 0.1 <= value <= 86400 or not math.isfinite(value):
        raise ValueError("lease seconds must be finite and between 0.1 and 86400")
    return float(value)


def _worker_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 256
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError("worker ID must be nonblank, at most 256 chars, without controls")
    return value


def _namespace(value: CatalogNamespace) -> CatalogNamespace:
    if value not in ("dev", "prod"):
        raise ValueError("job namespace must be dev or prod")
    return value


def _snapshot(row: Mapping[str, Any]) -> JobSnapshot:
    fields = set(JobSnapshot.model_fields) - {"schema_version", "record_type", "release"}
    payload = {name: row[name] for name in fields}
    payload["release"] = row["release_record"]
    for name, value in payload.items():
        if isinstance(value, datetime):
            payload[name] = value.isoformat()
    return JobSnapshot.model_validate_json(json.dumps(payload, allow_nan=False))


class JobQueue:
    """One lease per job; each call commits and closes before computation begins."""

    def __init__(self, catalog: Catalog) -> None:
        catalog.check_schema()
        self.catalog = catalog

    def _row(
        self, connection: CatalogConnection, job_id: str, *, lock: bool = False
    ) -> dict[str, Any]:
        query = sql.SQL("SELECT * FROM {} WHERE job_id = %s{}").format(
            self.catalog.table("jobs"), sql.SQL(" FOR UPDATE" if lock else "")
        )
        row = connection.execute(query, (job_id,)).fetchone()
        if row is None:
            raise CatalogNotFound("selection job does not exist")
        return row

    def get(self, job_id: str) -> JobSnapshot:
        with self.catalog.connection() as connection:
            return _snapshot(self._row(connection, job_id))

    def acceptance_count(self, job_id: str) -> int:
        """Reconciliation evidence: at most one accepted publication per job."""
        with self.catalog.connection() as connection:
            self._row(connection, job_id)
            row = connection.execute(
                sql.SQL("SELECT count(*) AS count FROM {} WHERE job_id = %s").format(
                    self.catalog.table("job_completions")
                ),
                (job_id,),
            ).fetchone()
            assert row is not None
            return int(row["count"])

    def enqueue(self, request: SelectionJobRequest) -> JobSnapshot:
        request = SelectionJobRequest.model_validate(request)
        catalog = self.catalog
        with catalog.connection() as connection, connection.transaction():
            # Lock an absent logical key too. Resolution happens only for the
            # first accepted submission, never when an idempotent caller retries.
            connection.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (advisory_key(f"wikivector-job:{catalog.schema}:{request.job_id}"),),
            )
            previous = connection.execute(
                sql.SQL("SELECT * FROM {} WHERE job_id = %s").format(catalog.table("jobs")),
                (request.job_id,),
            ).fetchone()
            if previous is not None:
                job = _snapshot(previous)
                if job.request_sha256 != request.request_sha256 or job.request != request:
                    raise CatalogConflict("idempotency key already identifies a different payload")
                return job
            release_id = request.release.release_id
            if request.release.active_label is not None:
                pointer = connection.execute(
                    sql.SQL(
                        "SELECT release_id FROM {} WHERE namespace = %s AND label = %s FOR SHARE"
                    ).format(catalog.table("active_releases")),
                    (request.namespace, request.release.active_label),
                ).fetchone()
                if pointer is None:
                    raise CatalogNotFound("active release label does not exist")
                release_id = pointer["release_id"]
            assert release_id is not None
            registered = catalog._get_release(connection, release_id)
            query = request.prepared_query.query
            policy_keys = {
                (phrase.policy.policy_id, phrase.policy.version)
                for phrase in query.phrases
                if phrase.policy is not None
            }
            policies = tuple(
                catalog._get_policy(connection, key, version)
                for key, version in sorted(policy_keys)
            )
            resolved = resolve_query(
                query,
                corpus_embedding=registered.release.embedding,
                encoder_embedding=query.embedding,
                policies=policies,
            )
            catalog._register_artifact(connection, "result", request.prepared_query.vectors)
            catalog._register_artifact(
                connection, "result", record_reference(request.prepared_query)
            )
            row = connection.execute(
                sql.SQL(
                    "INSERT INTO {} (job_id, namespace, idempotency_key, request_sha256, request, "
                    "release_id, release_record, release_artifact, resolved_query, state) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'queued') RETURNING *"
                ).format(catalog.table("jobs")),
                (
                    request.job_id,
                    request.namespace,
                    request.idempotency_key,
                    request.request_sha256,
                    Jsonb(request.model_dump(mode="json")),
                    registered.release.release_id,
                    Jsonb(registered.release.model_dump(mode="json")),
                    Jsonb(registered.artifact.model_dump(mode="json")),
                    Jsonb(resolved.model_dump(mode="json")),
                ),
            ).fetchone()
            assert row is not None
            return _snapshot(row)

    def claim(
        self,
        worker_id: str,
        *,
        namespace: CatalogNamespace = "dev",
        lease_seconds: float = 60.0,
        job_id: str | None = None,
    ) -> JobClaim | None:
        worker_id = _worker_id(worker_id)
        lease_seconds = _lease_seconds(lease_seconds)
        namespace = _namespace(namespace)
        with self.catalog.connection() as connection, connection.transaction():
            row = connection.execute(
                sql.SQL(
                    "WITH candidate AS (SELECT job_id FROM {jobs} WHERE namespace = %s "
                    "AND (%s::text IS NULL OR job_id = %s) "
                    "AND (state = 'queued' OR (state = 'running' AND lease_expires_at <= clock_timestamp())) "
                    "ORDER BY created_at, job_id FOR UPDATE SKIP LOCKED LIMIT 1) "
                    "UPDATE {jobs} AS job SET state = 'running', worker_id = %s, "
                    "fencing_token = nextval({sequence}), "
                    "lease_expires_at = clock_timestamp() + %s * interval '1 second', "
                    "heartbeat_at = clock_timestamp(), updated_at = clock_timestamp(), "
                    "attempt_count = attempt_count + 1, error_code = NULL, error_message = NULL "
                    "FROM candidate WHERE job.job_id = candidate.job_id RETURNING job.*"
                ).format(
                    jobs=self.catalog.table("jobs"),
                    sequence=sql.Literal(f"{self.catalog.schema}.fencing_tokens"),
                ),
                (namespace, job_id, job_id, worker_id, lease_seconds),
            ).fetchone()
            return JobClaim(job=_snapshot(row)) if row is not None else None

    @staticmethod
    def _require_identity(row: Mapping[str, Any], claim: JobClaim) -> None:
        if (
            row["state"] != "running"
            or row["worker_id"] != claim.worker_id
            or row["fencing_token"] != claim.fencing_token
        ):
            raise LeaseLost("worker no longer owns the current running job lease")

    def heartbeat(self, claim: JobClaim, *, lease_seconds: float = 60.0) -> JobClaim:
        lease_seconds = _lease_seconds(lease_seconds)
        with self.catalog.connection() as connection, connection.transaction():
            row = self._row(connection, claim.job_id, lock=True)
            self._require_identity(row, claim)
            updated = connection.execute(
                sql.SQL(
                    "UPDATE {} SET lease_expires_at = GREATEST(lease_expires_at, "
                    "clock_timestamp() + %s * interval '1 second'), "
                    "heartbeat_at = clock_timestamp(), updated_at = clock_timestamp() "
                    "WHERE job_id = %s AND state = 'running' AND worker_id = %s "
                    "AND fencing_token = %s AND lease_expires_at > clock_timestamp() RETURNING *"
                ).format(self.catalog.table("jobs")),
                (lease_seconds, claim.job_id, claim.worker_id, claim.fencing_token),
            ).fetchone()
            if updated is None:
                raise LeaseLost("expired lease cannot be renewed")
            return JobClaim(job=_snapshot(updated))

    def complete(
        self,
        claim: JobClaim,
        output: CandidateOutput,
        *,
        fault_hook: CompletionFaultHook | None = None,
    ) -> JobSnapshot:
        """Accept a previously verified durable candidate using the current lease.

        Artifact verification/publication is the worker's responsibility before
        entering this transaction. Exact retries after an accepted commit return
        the existing completion; another worker/token is never treated as a retry.
        """
        output = CandidateOutput.model_validate(output)
        validate_completion_binding(claim.job, output)
        try:
            with self.catalog.connection() as connection, connection.transaction():
                row = self._row(connection, claim.job_id, lock=True)
                job = _snapshot(row)
                if job.state == "completed":
                    if (
                        job.accepted_fencing_token == claim.fencing_token
                        and job.accepted_worker_id == claim.worker_id
                        and job.output == output
                    ):
                        return job
                    raise LeaseLost("job has already completed under a different acceptance")
                self._require_identity(row, claim)
                validate_completion_binding(job, output)
                # Register only roots. The existing immutable export manifest
                # inventories its parts; millions of body/vector rows never enter SQL.
                for artifact in (output.artifact, output.completion.export.artifact):
                    self.catalog._register_artifact(connection, "result", artifact)
                updated = connection.execute(
                    sql.SQL(
                        "UPDATE {} SET state = 'completed', output = %s, accepted_worker_id = worker_id, "
                        "accepted_fencing_token = fencing_token, accepted_at = clock_timestamp(), "
                        "worker_id = NULL, lease_expires_at = NULL, heartbeat_at = NULL, "
                        "updated_at = clock_timestamp(), error_code = NULL, error_message = NULL "
                        "WHERE job_id = %s AND state = 'running' AND worker_id = %s "
                        "AND fencing_token = %s AND lease_expires_at > clock_timestamp() RETURNING *"
                    ).format(self.catalog.table("jobs")),
                    (
                        Jsonb(output.model_dump(mode="json")),
                        claim.job_id,
                        claim.worker_id,
                        claim.fencing_token,
                    ),
                ).fetchone()
                if updated is None:
                    raise LeaseLost("expired lease cannot complete, even before reclaim")
                connection.execute(
                    sql.SQL(
                        "INSERT INTO {} (job_id, output, worker_id, fencing_token, accepted_at) VALUES (%s, %s, %s, %s, %s)"
                    ).format(self.catalog.table("job_completions")),
                    (
                        claim.job_id,
                        Jsonb(output.model_dump(mode="json")),
                        claim.worker_id,
                        claim.fencing_token,
                        updated["accepted_at"],
                    ),
                )
                if fault_hook is not None:
                    fault_hook("before_catalog_commit", claim)
                # A hook or blocked operation must not stretch an expired lease
                # into successful acceptance. Use current DB time, not txn start.
                remaining = connection.execute(
                    "SELECT clock_timestamp() < %s AS valid", (row["lease_expires_at"],)
                ).fetchone()
                assert remaining is not None
                if not remaining["valid"]:
                    raise LeaseLost("lease expired before the completion transaction finished")
                accepted = _snapshot(updated)
        except CatalogUnavailable:
            raise CommitUncertain(
                "completion acknowledgement is uncertain; read the job before retrying"
            ) from None
        if fault_hook is not None:
            try:
                fault_hook("after_catalog_commit", claim)
            except Exception:
                raise CommitUncertain(
                    "completion was committed but its acknowledgement was lost"
                ) from None
        return accepted

    def _stop(self, claim: JobClaim, *, state: str, code: str, message: str) -> JobSnapshot:
        if (
            not isinstance(code, str)
            or not isinstance(message, str)
            or not code.strip()
            or len(code) > 128
            or not message.strip()
            or len(message) > 1200
        ):
            raise ValueError("job error code/message must be nonempty and bounded")
        if any(ord(char) < 32 and char not in "\n\t" for char in code + message):
            raise ValueError("job error fields must not contain control characters")
        with self.catalog.connection() as connection, connection.transaction():
            row = self._row(connection, claim.job_id, lock=True)
            self._require_identity(row, claim)
            updated = connection.execute(
                sql.SQL(
                    "UPDATE {} SET state = %s, worker_id = NULL, lease_expires_at = NULL, "
                    "heartbeat_at = NULL, error_code = %s, error_message = %s, updated_at = clock_timestamp() "
                    "WHERE job_id = %s AND state = 'running' AND worker_id = %s "
                    "AND fencing_token = %s AND lease_expires_at > clock_timestamp() RETURNING *"
                ).format(self.catalog.table("jobs")),
                (state, code, message, claim.job_id, claim.worker_id, claim.fencing_token),
            ).fetchone()
            if updated is None:
                raise LeaseLost("expired lease cannot change the job state")
            return _snapshot(updated)

    def pause(self, claim: JobClaim, *, code: str, message: str) -> JobSnapshot:
        return self._stop(claim, state="paused", code=code, message=message)

    def fail(self, claim: JobClaim, *, code: str, message: str) -> JobSnapshot:
        return self._stop(claim, state="failed", code=code, message=message)

    def cancel(self, job_id: str) -> JobSnapshot:
        with self.catalog.connection() as connection, connection.transaction():
            row = self._row(connection, job_id, lock=True)
            if row["state"] == "completed":
                raise CatalogConflict("a completed job cannot be cancelled")
            if row["state"] == "cancelled":
                return _snapshot(row)
            updated = connection.execute(
                sql.SQL(
                    "UPDATE {} SET state = 'cancelled', worker_id = NULL, lease_expires_at = NULL, heartbeat_at = NULL, error_code = 'cancelled', error_message = 'Cancellation requested', updated_at = clock_timestamp() WHERE job_id = %s RETURNING *"
                ).format(self.catalog.table("jobs")),
                (job_id,),
            ).fetchone()
            assert updated is not None
            return _snapshot(updated)

    def resume(self, job_id: str) -> JobSnapshot:
        with self.catalog.connection() as connection, connection.transaction():
            row = self._row(connection, job_id, lock=True)
            if row["state"] == "queued":
                return _snapshot(row)
            if row["state"] not in ("paused", "failed", "cancelled"):
                raise CatalogConflict("only paused, failed or cancelled jobs can resume")
            updated = connection.execute(
                sql.SQL(
                    "UPDATE {} SET state = 'queued', error_code = NULL, error_message = NULL, resume_count = resume_count + 1, updated_at = clock_timestamp() WHERE job_id = %s RETURNING *"
                ).format(self.catalog.table("jobs")),
                (job_id,),
            ).fetchone()
            assert updated is not None
            return _snapshot(updated)
