from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.job_fixtures import job_artifacts
from wikivector.catalog.records import CatalogRelease
from wikivector.jobs.artifacts import (
    candidate_key,
    load_job_input,
    publish_candidate,
    publish_catalog_release,
    publish_prepared_query,
    read_candidate,
    read_prepared_query,
    record_reference,
    require_separate_stores,
    verify_candidate,
    verify_catalog_release,
)
from wikivector.jobs.records import CandidateOutput, JobCompletion
from wikivector.selection.records import SelectionResult
from wikivector.selection.reference import reference_select
from wikivector.selection.scorer import blocked_select
from wikivector.storage.base import IntegrityError, publish_bytes
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import record_bytes


def test_saved_query_and_catalog_release_round_trip_and_republication(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    before_source, before_results = sample.source_store.list_keys(), sample.result_store.list_keys()
    vectors = read_prepared_query(sample.result_store, sample.prepared)
    np.testing.assert_array_equal(vectors, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
    assert not vectors.flags.writeable
    with pytest.raises(ValueError):
        vectors.setflags(write=True)
    assert publish_prepared_query(
        sample.result_store, sample.prepared.query, sample.prepared.phrase_ids, vectors
    ) == (sample.prepared, sample.prepared_ref)
    assert publish_catalog_release(sample.source_store, sample.release.sources) == (
        sample.release,
        sample.release_ref,
    )
    verify_catalog_release(sample.source_store, sample.release)
    assert sample.prepared_ref == record_reference(sample.prepared)
    assert sample.release_ref == record_reference(sample.release)
    assert sample.source_store.list_keys() == before_source
    assert sample.result_store.list_keys() == before_results


@pytest.mark.parametrize("case", ["nan", "infinity", "zero", "dimension", "row-count", "float64"])
def test_bad_query_vectors_fail_before_publishing(tmp_path: Path, case: str) -> None:
    sample = job_artifacts(tmp_path)
    vectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    if case == "nan":
        vectors[0, 0] = np.nan
    elif case == "infinity":
        vectors[0, 0] = np.inf
    elif case == "zero":
        vectors[0] = 0
    elif case == "dimension":
        vectors = vectors[:, :2]
    elif case == "row-count":
        vectors = vectors[:1]
    else:
        vectors = vectors.astype(np.float64)
    before = sample.result_store.list_keys()
    with pytest.raises(ValueError):
        publish_prepared_query(
            sample.result_store, sample.prepared.query, sample.prepared.phrase_ids, vectors
        )
    assert sample.result_store.list_keys() == before


def test_query_order_and_declared_source_limits_are_explicit(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    vectors = read_prepared_query(sample.result_store, sample.prepared)
    with pytest.raises(ValueError, match="phrase order"):
        publish_prepared_query(
            sample.result_store,
            sample.prepared.query,
            tuple(reversed(sample.prepared.phrase_ids)),
            vectors,
        )
    with pytest.raises(ValueError, match="duplicate"):
        publish_catalog_release(sample.source_store, sample.release.sources * 2)
    with pytest.raises(ValueError, match="row limit"):
        publish_catalog_release(sample.source_store, sample.release.sources, maximum_rows=5)
    with pytest.raises(ValueError, match="at least one"):
        publish_catalog_release(sample.source_store, [])


def test_catalog_count_is_reconciled_with_canonical_sources(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    changed = CatalogRelease.create(
        embedding=sample.release.embedding,
        sources=sample.release.sources,
        vector_rows=sample.release.vector_rows + 1,
    )
    publish_bytes(sample.source_store, record_bytes(changed), media_type="application/json")
    with pytest.raises(IntegrityError, match="row count"):
        verify_catalog_release(sample.source_store, changed)


def test_query_vector_corruption_is_detected(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    path = sample.result_store.root / sample.prepared.vectors.path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(IntegrityError):
        read_prepared_query(sample.result_store, sample.prepared)


def test_query_artifacts_follow_separate_metadata_and_vector_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = job_artifacts(tmp_path)
    vectors = read_prepared_query(sample.result_store, sample.prepared)
    policy = tmp_path / "resource-limits.yaml"
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    for field in ("artifact_json_bytes", "query_vectors_bytes"):
        policy.write_text(f"{field}: 1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="limit"):
            read_prepared_query(sample.result_store, sample.prepared)
        clean_store = FilesystemArtifactStore(tmp_path / field)
        with pytest.raises(ValueError, match="limit"):
            publish_prepared_query(
                clean_store, sample.prepared.query, sample.prepared.phrase_ids, vectors
            )
        assert clean_store.list_keys() == ()
    policy.write_text("schema_version: 1\n", encoding="utf-8")
    np.testing.assert_array_equal(
        read_prepared_query(sample.result_store, sample.prepared), vectors
    )
    policy.write_text(
        f"query_vectors_bytes: {sample.prepared.vectors.size_bytes}\n", encoding="utf-8"
    )
    prepared, _ = publish_prepared_query(
        sample.result_store, sample.prepared.query, sample.prepared.phrase_ids, vectors
    )
    assert prepared == sample.prepared


def test_candidate_exports_all_members_links_and_reuses_identical_bytes(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    data = load_job_input(sample.source_store, sample.result_store, sample.job)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=1)
    reference = reference_select(data)
    assert result.members == reference.members
    assert result.members_sha256 == reference.members_sha256
    assert result.members
    assert all(member.occurrences[0].revision.source_url for member in result.members)
    first = publish_candidate(sample.result_store, sample.job, result)
    assert read_candidate(sample.result_store, sample.job) == first
    assert verify_candidate(sample.result_store, sample.job, first, data) == result
    before = sample.result_store.list_keys()
    assert publish_candidate(sample.result_store, sample.job, result) == first
    assert sample.result_store.list_keys() == before
    assert candidate_key(sample.job) in before


def test_valid_but_omitted_member_cannot_be_accepted_from_a_candidate(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    data = load_job_input(sample.source_store, sample.result_store, sample.job)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=1)
    assert result.members
    omitted = SelectionResult.create(
        input_sha256=result.input_sha256,
        query=result.query,
        bindings=result.bindings,
        members=result.members[1:],
        coverage=result.coverage,
    )
    candidate = publish_candidate(sample.result_store, sample.job, omitted)
    with pytest.raises(IntegrityError, match="authoritative result"):
        verify_candidate(sample.result_store, sample.job, candidate, data)


def test_candidate_from_other_job_cannot_be_accepted(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    data = load_job_input(sample.source_store, sample.result_store, sample.job)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=1)
    candidate = publish_candidate(sample.result_store, sample.job, result)
    values = candidate.completion.model_dump(exclude={"completion_id"})
    values["job_id"] = "selection-job:v1:" + "0" * 64
    wrong = JobCompletion.create(**values)
    reference = publish_bytes(
        sample.result_store, record_bytes(wrong), media_type="application/json"
    )
    with pytest.raises(IntegrityError, match="immutable pins"):
        verify_candidate(
            sample.result_store,
            sample.job,
            CandidateOutput(completion=wrong, artifact=reference),
            data,
        )


def test_corrupt_export_part_is_rejected_before_any_acceptance(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    data = load_job_input(sample.source_store, sample.result_store, sample.job)
    result = blocked_select(data, passage_block_size=2, phrase_batch_size=1)
    candidate = publish_candidate(sample.result_store, sample.job, result)
    part = candidate.completion.export.manifest.parts[-1]
    path = sample.result_store.root / part.artifact.path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(IntegrityError):
        verify_candidate(sample.result_store, sample.job, candidate, data)


def test_invalid_candidate_pointer_never_becomes_a_completion(tmp_path: Path) -> None:
    sample = job_artifacts(tmp_path)
    assert read_candidate(sample.result_store, sample.job) is None
    publish_bytes(sample.result_store, b"{}", path=candidate_key(sample.job))
    with pytest.raises(IntegrityError):
        read_candidate(sample.result_store, sample.job)


@pytest.mark.parametrize("nested", ["same", "child", "parent"])
def test_source_and_result_stores_must_not_overlap(tmp_path: Path, nested: str) -> None:
    source = FilesystemArtifactStore(tmp_path / "source")
    result = FilesystemArtifactStore(
        source.root
        if nested == "same"
        else source.root / "child"
        if nested == "child"
        else tmp_path
    )
    with pytest.raises(ValueError, match="nonoverlapping"):
        require_separate_stores(source, result)
