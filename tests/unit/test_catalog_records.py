from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.catalog_fixtures import output_for, record_reference, submission
from wikivector.catalog.records import CatalogRelease, RegisteredRelease
from wikivector.catalog.repository import Catalog
from wikivector.config import resolve_query
from wikivector.jobs.leases import owns_lease
from wikivector.jobs.queue import _lease_seconds, _worker_id
from wikivector.jobs.records import (
    CandidateOutput,
    JobClaim,
    JobOptions,
    JobSnapshot,
    PreparedJobQuery,
    ReleaseSelector,
    SelectionJobRequest,
    validate_completion_binding,
)


def running_job() -> JobSnapshot:
    registered, request = submission()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return JobSnapshot(
        job_id=request.job_id,
        request=request,
        request_sha256=request.request_sha256,
        release=registered.release,
        release_artifact=registered.artifact,
        resolved_query=resolve_query(
            request.prepared_query.query,
            corpus_embedding=registered.release.embedding,
            encoder_embedding=registered.release.embedding,
        ),
        state="running",
        fencing_token=1,
        worker_id="worker-one",
        lease_expires_at=now + timedelta(seconds=10),
        heartbeat_at=now,
        created_at=now,
        updated_at=now,
        attempt_count=1,
    )


def test_records_round_trip_and_content_identity() -> None:
    registered, request = submission()
    for record in (registered, registered.release, request, request.prepared_query):
        assert type(record).model_validate_json(record.model_dump_json()) == record
    payload = request.model_dump(mode="json")
    reordered = dict(reversed(list(payload.items())))
    assert (
        SelectionJobRequest.model_validate_json(json.dumps(reordered)).request_sha256
        == request.request_sha256
    )
    changed = SelectionJobRequest.model_validate(
        {**request.model_dump(), "options": JobOptions(part_rows=7)}
    )
    assert changed.job_id == request.job_id and changed.request_sha256 != request.request_sha256
    assert (
        SelectionJobRequest.model_validate({**request.model_dump(), "namespace": "prod"}).job_id
        != request.job_id
    )


@pytest.mark.parametrize(
    "values", [{}, {"release_id": "catalog-release:v1:" + "0" * 64, "active_label": "active"}]
)
def test_release_selector_requires_exactly_one(values: dict) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        ReleaseSelector(**values)


def test_query_vectors_bind_phrase_order_and_content_key() -> None:
    _, request = submission()
    values = request.prepared_query.model_dump(exclude={"prepared_query_id"})
    with pytest.raises(ValueError, match="phrase order"):
        PreparedJobQuery.create(**{**values, "phrase_ids": ("wrong",)})
    vectors = request.prepared_query.vectors
    wrong = vectors.model_validate({**vectors.model_dump(), "path": "mutable/query.npy"})
    with pytest.raises(ValueError, match="content-addressed"):
        PreparedJobQuery.create(**{**values, "vectors": wrong})


def test_release_rejects_duplicate_sources_and_wrong_reference() -> None:
    registered, _ = submission()
    with pytest.raises(ValueError, match="unique"):
        CatalogRelease.create(
            embedding=registered.release.embedding,
            sources=registered.release.sources * 2,
            vector_rows=2,
        )
    with pytest.raises(ValueError, match="exact canonical"):
        RegisteredRelease(release=registered.release, artifact=registered.release.sources[0])


@pytest.mark.parametrize("key", ["", " ", "a\x00b", "a\nb", "x" * 257])
def test_invalid_idempotency_keys_fail(key: str) -> None:
    _, request = submission()
    with pytest.raises(ValueError):
        SelectionJobRequest.model_validate({**request.model_dump(), "idempotency_key": key})


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf"), True, "10", 86401])
def test_invalid_lease_duration_fails(seconds: object) -> None:
    with pytest.raises(ValueError):
        _lease_seconds(seconds)


@pytest.mark.parametrize("worker", ["", " ", "a\x00b", "x" * 257])
def test_invalid_worker_id_fails(worker: str) -> None:
    with pytest.raises(ValueError):
        _worker_id(worker)


@pytest.mark.parametrize("schema", ["", "public; DROP SCHEMA public", "a.b", "UPPER", "x" * 64])
def test_schema_identifier_validation_is_offline(schema: str) -> None:
    with pytest.raises(ValueError, match="identifier"):
        Catalog("postgresql://unused.invalid/db", schema=schema)


@pytest.mark.parametrize("offset,expected", [(9.999999, True), (10, False), (10.000001, False)])
def test_injectable_clock_has_exact_expiry_boundary(offset: float, expected: bool) -> None:
    job = running_job()

    class Clock:
        def now(self) -> datetime:
            return job.created_at + timedelta(seconds=offset)

    assert owns_lease(job, JobClaim(job=job), clock=Clock()) is expected


def test_stale_token_worker_and_cancelled_state_never_own_lease() -> None:
    job = running_job()
    claim = JobClaim(job=job)

    class Clock:
        def now(self) -> datetime:
            return job.created_at

    for changes in (
        {"fencing_token": 2},
        {"worker_id": "different"},
        {"state": "cancelled", "worker_id": None, "lease_expires_at": None, "heartbeat_at": None},
    ):
        other = JobSnapshot.model_validate({**job.model_dump(), **changes})
        assert not owns_lease(other, claim, clock=Clock())


def test_naive_clock_is_rejected() -> None:
    job = running_job()

    class Clock:
        def now(self) -> datetime:
            return datetime(2026, 1, 1)

    with pytest.raises(ValueError, match="aware"):
        owns_lease(job, JobClaim(job=job), clock=Clock())


def test_completion_round_trip_and_immutable_input_binding(tmp_path: Path) -> None:
    job = running_job()
    output = output_for(job, tmp_path)
    assert CandidateOutput.model_validate_json(output.model_dump_json()) == output
    validate_completion_binding(job, output)
    changed = output.completion.create(
        **{**output.completion.model_dump(exclude={"completion_id"}), "request_sha256": "f" * 64}
    )
    candidate = CandidateOutput(completion=changed, artifact=record_reference(changed))
    with pytest.raises(ValueError, match="immutable inputs"):
        validate_completion_binding(job, candidate)


def test_incomplete_snapshot_cannot_expose_accepted_output(tmp_path: Path) -> None:
    job = running_job()
    output = output_for(job, tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        JobSnapshot.model_validate({**job.model_dump(), "output": output})
