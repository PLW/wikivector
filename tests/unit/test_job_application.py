from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_workflow import source as workflow_fixture
from wikivector.jobs.application import import_workflow, prepare_query_files
from wikivector.jobs.artifacts import read_prepared_query
from wikivector.storage.base import sha256_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.workflow_records import WorkflowManifest


def test_workflow_import_preserves_artifact_bytes_and_saved_query_coordinates(
    tmp_path: Path,
) -> None:
    workflow = workflow_fixture.__wrapped__(tmp_path).run(tmp_path / "workflow")
    source, result = (
        FilesystemArtifactStore(tmp_path / "corpus"),
        FilesystemArtifactStore(tmp_path / "jobs"),
    )
    first = import_workflow(workflow.root, source, result)
    before = {key: sha256_file(result.root / key) for key in result.list_keys()}
    second = import_workflow(workflow.root, source, result)
    assert first == second and first.baseline_member_count == 2
    assert first.baseline_members_sha256 == workflow.manifest.replay.members_sha256
    assert before == {key: sha256_file(result.root / key) for key in result.list_keys()}
    np.testing.assert_array_equal(
        read_prepared_query(result, first.prepared_query),
        np.load(workflow.root / "query-vectors.npy", allow_pickle=False),
    )
    for key in source.list_keys():
        original = workflow.root / "store" / key
        if original.exists():
            assert (source.root / key).read_bytes() == original.read_bytes()


def test_import_capacity_and_real_encoder_checks_happen_before_replay(
    tmp_path: Path, monkeypatch
) -> None:
    workflow = workflow_fixture.__wrapped__(tmp_path).run(tmp_path / "workflow")
    source, result = (
        FilesystemArtifactStore(tmp_path / "corpus"),
        FilesystemArtifactStore(tmp_path / "jobs"),
    )
    monkeypatch.setattr(
        "wikivector.jobs.application.replay_workflow", lambda *_: pytest.fail("must not replay")
    )
    with pytest.raises(ValueError, match="row limit"):
        import_workflow(workflow.root, source, result, maximum_rows=1)
    with pytest.raises(ValueError, match="actual encoder"):
        import_workflow(workflow.root, source, result, require_real_encoder=True)
    assert source.list_keys() == result.list_keys() == ()


def test_import_requires_separate_immutable_roots(tmp_path: Path) -> None:
    for source_path, result_path in (
        (tmp_path / "workflow/store", tmp_path / "results"),
        (tmp_path / "corpus", tmp_path / "corpus/results"),
    ):
        with pytest.raises(ValueError, match="separate"):
            import_workflow(
                tmp_path / "workflow",
                FilesystemArtifactStore(source_path),
                FilesystemArtifactStore(result_path),
            )


@pytest.mark.parametrize("maximum_rows", [2, 1_000_000])
def test_understated_workflow_counts_cannot_bypass_bounded_release_verification(
    tmp_path: Path, monkeypatch, maximum_rows: int
) -> None:
    workflow = workflow_fixture.__wrapped__(tmp_path).run(tmp_path / "workflow")
    payload = workflow.manifest.model_dump(exclude={"workflow_id"})
    payload["publication"]["verification"]["vector_rows"] = 2
    payload["replay"]["total_rows"] = 2
    # Recompute a valid content identity: schema validity alone cannot establish
    # the actual three rows in the release. The forged count still covers the
    # two selected occurrences, so the cheap schema check alone cannot catch it.
    altered = WorkflowManifest.create(**payload)
    (workflow.root / "workflow.json").chmod(0o644)
    (workflow.root / "workflow.json").write_text(altered.model_dump_json())
    source, result = (
        FilesystemArtifactStore(tmp_path / "corpus"),
        FilesystemArtifactStore(tmp_path / "jobs"),
    )
    monkeypatch.setattr(
        "wikivector.jobs.application.replay_workflow", lambda *_: pytest.fail("must not replay")
    )
    with pytest.raises(ValueError, match="reader row limit|counts differ"):
        import_workflow(workflow.root, source, result, maximum_rows=maximum_rows)
    assert source.list_keys() == result.list_keys() == ()


def test_saved_query_import_rejects_reordered_phrase_ids_before_publication(tmp_path: Path) -> None:
    workflow = workflow_fixture.__wrapped__(tmp_path).run(tmp_path / "workflow")
    ids = json.loads((workflow.root / "query-vector-ids.json").read_text())
    ids["phrase_ids"].reverse()
    invalid = tmp_path / "wrong-ids.json"
    invalid.write_text(json.dumps(ids))
    result = FilesystemArtifactStore(tmp_path / "results")
    with pytest.raises(ValueError, match="phrase order"):
        prepare_query_files(
            result,
            query_path=workflow.root / "query.json",
            vectors_path=workflow.root / "query-vectors.npy",
            vector_ids_path=invalid,
        )
    assert not result.list_keys()
