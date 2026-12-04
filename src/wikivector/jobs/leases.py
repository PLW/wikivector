"""Pure lease decisions with an injectable clock; SQL remains authoritative."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

from wikivector.jobs.records import JobClaim, JobSnapshot


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


def owns_lease(job: JobSnapshot, claim: JobClaim, *, clock: Clock) -> bool:
    """Exactly at the expiry boundary a lease is invalid, without a tolerance.

    This pure rule supports deterministic unit tests and advisory local checks.
    Production claims/heartbeats/completion always use PostgreSQL database time.
    """
    now = clock.now()
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("lease clock must return an aware datetime")
    return (
        job.job_id == claim.job_id
        and job.state == "running"
        and job.worker_id == claim.worker_id
        and job.fencing_token == claim.fencing_token
        and job.lease_expires_at is not None
        and job.lease_expires_at > now
    )
