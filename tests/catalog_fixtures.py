"""Handwritten metadata/vector fixtures for catalog transaction tests.

The worker qualification separately verifies real source releases. These helpers
test catalog metadata and fenced acceptance without an encoder or database body
storage; output exports are real filesystem artifacts.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.selection_fixtures import make_input
from wikivector.catalog.records import CatalogRelease, RegisteredRelease
from wikivector.contracts import ArtifactRef, Record
from wikivector.jobs.records import (
    CandidateOutput,
    JobCompletion,
    JobSnapshot,
    PreparedJobQuery,
    ReleaseSelector,
    SelectionJobRequest,
)
from wikivector.selection.export import export_selection
from wikivector.selection.reference import reference_select
from wikivector.storage.base import content_key, publish_bytes
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import record_bytes


def reference(payload: bytes, media_type: str = "application/json") -> ArtifactRef:
    digest = hashlib.sha256(payload).hexdigest()
    return ArtifactRef(
        path=content_key(digest), sha256=digest, size_bytes=len(payload), media_type=media_type
    )


def record_reference(record: Record) -> ArtifactRef:
    return reference(record_bytes(record))


def submission(
    key: str = "job-one", *, marker: str = "one", active: bool = False
) -> tuple[RegisteredRelease, SelectionJobRequest]:
    data = make_input([[1.0, 0.0]], [[1.0, 0.0]], [0.5])
    source = reference(("controlled-release-" + marker).encode())
    release = CatalogRelease.create(embedding=data.embedding, sources=(source,), vector_rows=1)
    registered = RegisteredRelease(release=release, artifact=record_reference(release))
    stream = io.BytesIO()
    np.save(stream, np.asarray([[1.0, 0.0]], dtype="<f4"), allow_pickle=False)
    prepared = PreparedJobQuery.create(
        query=data.query.query,
        phrase_ids=data.phrase_ids,
        vectors=reference(stream.getvalue(), "application/x-npy"),
    )
    request = SelectionJobRequest(
        idempotency_key=key,
        release=ReleaseSelector(active_label="active")
        if active
        else ReleaseSelector(release_id=release.release_id),
        prepared_query=prepared,
    )
    return registered, request


def output_for(job: JobSnapshot, root: Path) -> CandidateOutput:
    data = make_input([[1.0, 0.0]], [[1.0, 0.0]], [0.5])
    data = replace(data, query=job.resolved_query)
    result = reference_select(data)
    store = FilesystemArtifactStore(root)
    export = export_selection(result, store, part_rows=job.request.options.part_rows)
    completion = JobCompletion.create(
        job_id=job.job_id,
        request_sha256=job.request_sha256,
        release_id=job.release.release_id,
        prepared_query_id=job.request.prepared_query.prepared_query_id,
        resolved_query_id=job.resolved_query.resolved_query_id,
        export=export,
    )
    artifact = publish_bytes(store, record_bytes(completion), media_type="application/json")
    return CandidateOutput(completion=completion, artifact=artifact)
