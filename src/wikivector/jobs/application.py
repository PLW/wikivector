"""Import verified saved workflow inputs without repeating model execution."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal

from pydantic import Field

from wikivector.catalog.records import RegisteredRelease, validate_record_reference
from wikivector.config import load_record, require_embedding_compatibility
from wikivector.contracts import ArtifactRef, NonBlank, QuerySpec, Record, Sha256
from wikivector.jobs.artifacts import publish_catalog_release, publish_prepared_query
from wikivector.jobs.records import PreparedJobQuery
from wikivector.resources import runtime_limits
from wikivector.selection.source import QueryVectorIds
from wikivector.storage.base import check_no_symlink_components, open_regular, ref_for_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import ReleaseReader
from wikivector.storage.shards import read_embedding_shard
from wikivector.workflow import load_workflow_manifest, replay_workflow


class ImportedWorkflow(Record):
    record_type: Literal["catalog_workflow_import"] = "catalog_workflow_import"
    workflow_id: NonBlank
    source_documents: int = Field(ge=1)
    real_encoder: bool
    release: RegisteredRelease
    prepared_query: PreparedJobQuery
    query_artifact: ArtifactRef
    baseline_selection_id: NonBlank
    baseline_members_sha256: Sha256
    baseline_member_count: int = Field(ge=0)
    baseline_occurrence_count: int = Field(ge=0)
    verified_source_artifacts: int = Field(ge=1)


def manifest_reference(store: FilesystemArtifactStore, key: str) -> ArtifactRef:
    """Read a bounded JSON manifest, retaining its exact on-disk byte identity."""
    raw = store.read_key(key)
    return ArtifactRef(
        path=key,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        media_type="application/json",
    )


def prepare_query_files(
    result_store: FilesystemArtifactStore,
    *,
    query_path: Path,
    vectors_path: Path,
    vector_ids_path: Path,
) -> tuple[PreparedJobQuery, ArtifactRef]:
    """Validate existing NPY coordinates and their declared phrase/spec mapping."""
    limits = runtime_limits()
    query = load_record(query_path, QuerySpec)
    ids = load_record(vector_ids_path, QueryVectorIds, max_bytes=limits.artifact_json_bytes)
    require_embedding_compatibility(ids.embedding, query.embedding, label="saved query/query")
    if ids.phrase_ids != tuple(phrase.phrase_id for phrase in query.phrases):
        raise ValueError("saved query vector IDs differ from the exact query phrase order")
    with open_regular(vectors_path) as handle:
        if os.fstat(handle.fileno()).st_size > limits.query_vectors_bytes:
            raise ValueError("saved query vectors exceed the configured query_vectors_bytes limit")
    vectors = read_embedding_shard(
        vectors_path, specification=ids.embedding, expected_rows=len(ids.phrase_ids)
    )
    return publish_prepared_query(result_store, query, ids.phrase_ids, vectors)


def import_workflow(
    workflow_root: Path,
    source_store: FilesystemArtifactStore,
    result_store: FilesystemArtifactStore,
    *,
    maximum_rows: int | None = None,
    require_real_encoder: bool = False,
) -> ImportedWorkflow:
    """Copy a verified release graph, preserve logical keys, and save query bytes.

    Model/tokenizer caches are never consulted. The original workflow remains a
    separate immutable record. Repeated imports validate and reuse existing bytes.
    """
    limits = runtime_limits()
    maximum_rows = limits.reader_rows if maximum_rows is None else maximum_rows
    if type(maximum_rows) is not int or not 1 <= maximum_rows <= limits.reader_rows:
        raise ValueError("maximum_rows exceeds the configured reader_rows policy")
    root = workflow_root.resolve()
    roots = (source_store.root.resolve(), result_store.root.resolve())
    for target in roots:
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError("catalog stores must be separate from the immutable workflow")
    if roots[0].is_relative_to(roots[1]) or roots[1].is_relative_to(roots[0]):
        raise ValueError("catalog source and result stores must be separate")
    manifest = load_workflow_manifest(root / "workflow.json")
    if manifest.publication.verification.vector_rows > maximum_rows:
        raise ValueError("workflow exceeds the explicit import row limit")
    real = manifest.configuration.embedding.encoder_kind != "test-fake"
    if require_real_encoder and not real:
        raise ValueError("real fixture qualification requires a workflow from the actual encoder")
    # A valid manifest identity does not prove its claimed counts. Apply the
    # caller's bound to the actual stored release before replay can materialize
    # inputs under the original workflow's potentially larger execution budget.
    origin = FilesystemArtifactStore(root / manifest.source_store)
    reference = manifest.publication.release
    verified = ReleaseReader(origin, max_rows=maximum_rows).verify(reference)
    if verified != manifest.publication.verification:
        raise ValueError("workflow source counts differ from its verified release")
    # This independently verifies every workflow artifact and replays membership
    # from the saved corpus/query vectors under the established numerical policy.
    replay = replay_workflow(root / "workflow.json")
    for key in verified.reachable_keys:
        path = origin.root / key
        check_no_symlink_components(path)
        # The stored release graph carries its original media types. Copying
        # bytes does not reinterpret or rewrite those immutable references.
        copied = ref_for_file(path, key)
        source_store.publish(path, copied)
    target_verification = ReleaseReader(source_store, max_rows=maximum_rows).verify(reference)
    if target_verification != verified:
        raise ValueError("imported release does not reconcile with its original source")
    release, release_artifact = publish_catalog_release(
        source_store, (reference,), maximum_rows=maximum_rows
    )
    prepared, query_artifact = prepare_query_files(
        result_store,
        query_path=root / "query.json",
        vectors_path=root / "query-vectors.npy",
        vector_ids_path=root / "query-vector-ids.json",
    )
    validate_record_reference(prepared, query_artifact)
    return ImportedWorkflow(
        workflow_id=manifest.workflow_id,
        source_documents=manifest.publication.verification.source_revisions,
        real_encoder=real,
        release=RegisteredRelease(release=release, artifact=release_artifact),
        prepared_query=prepared,
        query_artifact=query_artifact,
        baseline_selection_id=replay.replay.selection_id,
        baseline_members_sha256=replay.replay.members_sha256,
        baseline_member_count=replay.replay.selected_passages,
        baseline_occurrence_count=replay.replay.source_occurrences,
        verified_source_artifacts=verified.verified_artifacts,
    )
