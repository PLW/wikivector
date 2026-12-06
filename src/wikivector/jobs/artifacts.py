"""Immutable inputs and candidate output for catalog selection jobs.

A candidate is durable evidence, not catalog acceptance. All workers use the
saved query bytes and pinned source releases; retrying publication preserves
logical keys and the Phase 4 numerical rule.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from wikivector.catalog.records import CatalogRelease
from wikivector.config import require_embedding_compatibility
from wikivector.contracts import ArtifactRef, QuerySpec, Record
from wikivector.jobs.records import CandidateOutput, JobCompletion, JobSnapshot, PreparedJobQuery
from wikivector.resources import runtime_limits
from wikivector.selection.export import SelectionExportReader, export_selection
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.records import SelectionResult
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import from_storage_releases
from wikivector.storage.base import (
    IntegrityError,
    ReadableArtifactStore,
    content_key,
    publish_bytes,
    publish_file,
    ref_for_file,
)
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import (
    ReleaseReader,
    StorageRelease,
    record_bytes,
)
from wikivector.storage.shards import read_embedding_shard, validate_vectors

MAX_JOB_METADATA_BYTES = 16 * 1024 * 1024
MAX_QUERY_VECTOR_BYTES = 16 * 1024 * 1024
MAX_EXPORT_BYTES = 256 * 1024 * 1024


def record_reference(record: Record) -> ArtifactRef:
    """Derive the canonical content reference without writing to the store."""
    payload = record_bytes(record)
    digest = hashlib.sha256(payload).hexdigest()
    return ArtifactRef(
        path=content_key(digest),
        sha256=digest,
        size_bytes=len(payload),
        media_type="application/json",
    )


def _read_record[T: Record](
    store: ReadableArtifactStore,
    reference: ArtifactRef,
    schema: type[T],
    *,
    max_bytes: int | None = None,
) -> T:
    if reference.media_type != "application/json":
        raise IntegrityError("job metadata must identify JSON bytes")
    limit = runtime_limits().artifact_json_bytes if max_bytes is None else max_bytes
    raw = store.read_bytes(reference, max_bytes=limit)
    try:
        record = schema.model_validate_json(raw)
    except ValueError as error:
        raise IntegrityError("job metadata does not satisfy its declared schema") from error
    if raw != record_bytes(record):
        raise IntegrityError("job metadata is not the canonical serialized record")
    return record


def _row_budget(value: int | None) -> int:
    configured = runtime_limits().reader_rows
    value = configured if value is None else value
    if type(value) is not int or not 1 <= value <= configured:
        raise ValueError("maximum_rows exceeds the configured source reader policy")
    return value


def publish_catalog_release(
    source_store: ReadableArtifactStore,
    releases: Sequence[ArtifactRef],
    *,
    maximum_rows: int | None = None,
) -> tuple[CatalogRelease, ArtifactRef]:
    """Verify every source release before publishing an immutable corpus descriptor."""
    maximum_rows = _row_budget(maximum_rows)
    if not releases:
        raise ValueError("a catalog release requires at least one source release")
    references = tuple(sorted(releases, key=lambda item: item.path))
    if len({item.path for item in references}) != len(references):
        raise ValueError("duplicate source release reference")
    reader = ReleaseReader(source_store, max_rows=maximum_rows)
    embeddings = []
    count = 0
    ids: set[str] = set()
    for reference in references:
        verification = reader.verify(reference)
        release = StorageRelease.model_validate_json(source_store.read_bytes(reference))
        if release.release_id in ids:
            raise ValueError("duplicate source release identity")
        ids.add(release.release_id)
        embeddings.append(release.embedding)
        count += verification.vector_rows
        if count > maximum_rows:
            raise ValueError("catalog release exceeds the explicit combined row limit")
    embedding = embeddings[0]
    for other in embeddings[1:]:
        require_embedding_compatibility(embedding, other, label="catalog source releases")
    record = CatalogRelease.create(embedding=embedding, sources=references, vector_rows=count)
    reference = publish_bytes(source_store, record_bytes(record), media_type="application/json")
    return record, reference


def verify_catalog_release(
    source_store: ReadableArtifactStore,
    release: CatalogRelease,
    *,
    maximum_rows: int | None = None,
) -> None:
    """Reconcile catalog metadata with the complete canonical source inventory."""
    maximum_rows = _row_budget(maximum_rows)
    release = CatalogRelease.model_validate(release)
    if release.vector_rows > maximum_rows:
        raise ValueError("catalog release exceeds the worker's explicit row limit")
    saved = _read_record(source_store, record_reference(release), CatalogRelease)
    if saved != release:
        raise IntegrityError("saved corpus descriptor differs from the pinned release")
    reader = ReleaseReader(source_store, max_rows=maximum_rows)
    rows = 0
    ids: set[str] = set()
    for reference in release.sources:
        verification = reader.verify(reference)
        source = StorageRelease.model_validate_json(source_store.read_bytes(reference))
        require_embedding_compatibility(source.embedding, release.embedding, label="catalog/source")
        if source.release_id in ids:
            raise IntegrityError("catalog repeats a source release identity")
        ids.add(source.release_id)
        rows += verification.vector_rows
        if rows > maximum_rows:
            raise ValueError("catalog releases exceed the worker's combined row limit")
    if rows != release.vector_rows:
        raise IntegrityError("catalog row count differs from its source releases")


def publish_prepared_query(
    result_store: ReadableArtifactStore,
    query: QuerySpec,
    phrase_ids: Sequence[str],
    vectors: npt.NDArray[np.float32],
) -> tuple[PreparedJobQuery, ArtifactRef]:
    """Publish actual query vectors once; no tokenizer, encoder or network is used."""
    query = QuerySpec.model_validate(query)
    ids = tuple(phrase_ids)
    if not 1 <= len(ids) <= 256:
        raise ValueError("prepared query requires between one and 256 phrase vectors")
    if ids != tuple(phrase.phrase_id for phrase in query.phrases):
        raise ValueError("query vector IDs must exactly match the declared phrase order")
    validated = validate_vectors(vectors, specification=query.embedding, expected_rows=len(ids))
    limits = runtime_limits()
    if validated.nbytes > limits.query_vectors_bytes:
        raise ValueError("saved query vectors exceed the explicit byte limit")
    # Freeze caller-owned arrays before writing. Only byte-order/layout conversion
    # is permitted: the stored values are already declared float32.
    frozen = np.array(validated, dtype="<f4", order="C", copy=True)
    with tempfile.TemporaryDirectory(prefix="wikivector-job-query-") as temporary:
        path = Path(temporary) / "vectors.npy"
        with path.open("wb") as stream:
            np.lib.format.write_array(stream, frozen, version=(1, 0), allow_pickle=False)
        read_embedding_shard(path, specification=query.embedding, expected_rows=len(ids))
        provisional = ref_for_file(path, "vectors.npy", "application/x-npy")
        if provisional.size_bytes > limits.query_vectors_bytes:
            raise ValueError("saved query vectors exceed the explicit byte limit")
        vector_ref = ArtifactRef(
            path=content_key(provisional.sha256),
            sha256=provisional.sha256,
            size_bytes=provisional.size_bytes,
            media_type=provisional.media_type,
        )
        record = PreparedJobQuery.create(query=query, phrase_ids=ids, vectors=vector_ref)
        if len(record_bytes(record)) > limits.artifact_json_bytes:
            raise ValueError("prepared query metadata exceeds the explicit byte limit")
        if publish_file(result_store, path, media_type="application/x-npy") != vector_ref:
            raise IntegrityError("published query vector bytes differ from the verified input")
        reference = publish_bytes(result_store, record_bytes(record), media_type="application/json")
    return record, reference


def read_prepared_query(
    result_store: ReadableArtifactStore, prepared: PreparedJobQuery
) -> npt.NDArray[np.float32]:
    prepared = PreparedJobQuery.model_validate(prepared)
    if prepared.vectors.size_bytes > runtime_limits().query_vectors_bytes:
        raise IntegrityError("saved query vectors exceed the explicit byte limit")
    if _read_record(result_store, record_reference(prepared), PreparedJobQuery) != prepared:
        raise IntegrityError("saved query descriptor differs from the submitted input")
    with tempfile.TemporaryDirectory(prefix="wikivector-job-query-read-") as temporary:
        path = Path(temporary) / "vectors.npy"
        result_store.restore(prepared.vectors, path)
        vectors = read_embedding_shard(
            path,
            specification=prepared.query.embedding,
            expected_rows=len(prepared.phrase_ids),
            artifact=prepared.vectors,
        )
        # Return independent immutable bytes rather than a mapping to the
        # temporary file, or an array whose write flag the caller can re-enable.
        raw = vectors.astype("<f4", copy=False).tobytes(order="C")
        return np.frombuffer(raw, dtype=np.float32).reshape(vectors.shape)


def load_job_input(
    source_store: ReadableArtifactStore,
    result_store: ReadableArtifactStore,
    job: JobSnapshot,
    *,
    maximum_rows: int | None = None,
) -> SelectionInput:
    maximum_rows = _row_budget(maximum_rows)
    job = JobSnapshot.model_validate(job)
    verify_catalog_release(source_store, job.release, maximum_rows=maximum_rows)
    prepared = job.request.prepared_query
    vectors = read_prepared_query(result_store, prepared)
    data = from_storage_releases(
        source_store,
        job.release.sources,
        query=job.resolved_query,
        phrase_ids=prepared.phrase_ids,
        phrase_vectors=vectors,
        max_rows=maximum_rows,
    )
    if len(data.rows) != job.release.vector_rows:
        raise IntegrityError("selection rows differ from the pinned catalog release")
    return data


def candidate_key(job: JobSnapshot) -> str:
    return f"jobs/{job.request.namespace}/{job.job_id.rsplit(':', 1)[1]}/candidate.json"


def read_candidate(result_store: ReadableArtifactStore, job: JobSnapshot) -> CandidateOutput | None:
    """Read only this job's guarded candidate; directory contents imply no acceptance."""
    try:
        raw = result_store.read_key(
            candidate_key(job), max_bytes=runtime_limits().artifact_json_bytes
        )
    except FileNotFoundError:
        return None
    try:
        candidate = CandidateOutput.model_validate_json(raw)
    except ValueError as error:
        raise IntegrityError("job candidate pointer is invalid") from error
    if raw != record_bytes(candidate):
        raise IntegrityError("job candidate pointer is not canonically serialized")
    return candidate


def verify_candidate(
    result_store: ReadableArtifactStore,
    job: JobSnapshot,
    candidate: CandidateOutput,
    data: SelectionInput,
    *,
    expected: SelectionResult | None = None,
    maximum_rows: int | None = None,
    maximum_export_bytes: int | None = None,
    maximum_part_bytes: int | None = None,
) -> SelectionResult:
    """Verify a candidate against the pinned input and authoritative CPU result.

    A recovered candidate saves artifact publication. Replaying CPU selection is
    deliberate: checksums alone cannot establish that the result is complete for
    the pinned input. Actual query vectors and passage vectors are never encoded
    again during recovery.
    """
    maximum_rows = _row_budget(maximum_rows)
    limits = runtime_limits()
    maximum_export_bytes = (
        limits.selection_result_bytes if maximum_export_bytes is None else maximum_export_bytes
    )
    maximum_part_bytes = (
        limits.selection_part_bytes if maximum_part_bytes is None else maximum_part_bytes
    )
    candidate = CandidateOutput.model_validate(candidate)
    completion = candidate.completion
    if (
        completion.job_id != job.job_id
        or completion.request_sha256 != job.request_sha256
        or completion.release_id != job.release.release_id
        or completion.prepared_query_id != job.request.prepared_query.prepared_query_id
        or completion.resolved_query_id != job.resolved_query.resolved_query_id
    ):
        raise IntegrityError("candidate completion differs from the job's immutable pins")
    if _read_record(result_store, candidate.artifact, JobCompletion) != completion:
        raise IntegrityError("candidate completion artifact differs from its pointer")
    reader = SelectionExportReader(
        result_store,
        max_rows=maximum_rows,
        max_result_bytes=maximum_export_bytes,
        max_part_bytes=maximum_part_bytes,
    )
    reader.verify(completion.export.artifact)
    actual = _read_record(
        result_store,
        completion.export.manifest.result,
        SelectionResult,
        max_bytes=maximum_export_bytes,
    )
    options = job.request.options
    authoritative = expected or blocked_select(
        data,
        passage_block_size=options.passage_block_size,
        phrase_batch_size=options.phrase_batch_size,
    )
    if actual != authoritative:
        raise IntegrityError("candidate selection differs from the complete authoritative result")
    return actual


def publish_candidate(
    result_store: ReadableArtifactStore,
    job: JobSnapshot,
    result: SelectionResult,
) -> CandidateOutput:
    """Publish immutable export and completion bytes, then this job's guarded pointer."""
    publication = export_selection(result, result_store, part_rows=job.request.options.part_rows)
    completion = JobCompletion.create(
        job_id=job.job_id,
        request_sha256=job.request_sha256,
        release_id=job.release.release_id,
        prepared_query_id=job.request.prepared_query.prepared_query_id,
        resolved_query_id=job.resolved_query.resolved_query_id,
        export=publication,
    )
    reference = publish_bytes(result_store, record_bytes(completion), media_type="application/json")
    candidate = CandidateOutput(completion=completion, artifact=reference)
    publish_bytes(
        result_store,
        record_bytes(candidate),
        media_type="application/json",
        path=candidate_key(job),
    )
    return candidate


def require_separate_stores(
    source_store: FilesystemArtifactStore, result_store: FilesystemArtifactStore
) -> None:
    left, right = source_store.root.resolve(), result_store.root.resolve()
    if left == right or left.is_relative_to(right) or right.is_relative_to(left):
        raise ValueError("source and job result stores must have separate nonoverlapping roots")
