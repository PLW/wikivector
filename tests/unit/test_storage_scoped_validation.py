"""Operation-scoped verification preserves publication and selection guarantees."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from tests.unit.test_selection_source import (
    published as published,
)
from tests.unit.test_selection_source import selection_from_published
from tests.unit.test_storage_importer import (
    _publish,
)
from tests.unit.test_storage_importer import (
    inputs as inputs,
)
from tests.unit.test_storage_importer import (
    store as store,
)
from tests.unit.test_storage_manifests import assembled as assembled
from wikivector.selection.reference import reference_select
from wikivector.storage.base import IntegrityError
from wikivector.storage.manifests import ReleaseReader, publish_release_verified
from wikivector.storage.shards import ShardDescriptor


def _count_loads(monkeypatch):
    calls = []
    original = ReleaseReader._load

    def counted(self, release):
        calls.append(release.release_id)
        return original(self, release)

    monkeypatch.setattr(ReleaseReader, "_load", counted)
    return calls


def test_scoped_rows_match_independent_verification_with_one_full_load(assembled, monkeypatch):
    reader = ReleaseReader(assembled.store)
    expected = reader.verify(assembled.release_ref)
    calls = _count_loads(monkeypatch)
    actual, stream = reader.verified_rows(assembled.release_ref)
    assert len(calls) == 1
    rows = tuple(stream)
    assert len(calls) == 1
    assert actual == expected
    assert actual.vector_rows == len(rows)
    assert assembled.release_ref.path in actual.reachable_keys
    assert actual.verified_artifacts == len(actual.reachable_keys)
    assert tuple(row.passage for row in rows) == tuple(row.passage for row in assembled.passages)
    assert all(row.source_revision.revision_id == row.passage.revision_id for row in rows)
    assert all(not row.vector.flags.writeable for row in rows)
    np.testing.assert_array_equal(np.stack([row.vector for row in rows]), assembled.vectors)


def test_scoped_rows_validate_again_on_each_new_operation(assembled, monkeypatch):
    reader = ReleaseReader(assembled.store)
    calls = _count_loads(monkeypatch)
    for _ in range(2):
        _, rows = reader.verified_rows(assembled.release_ref)
        assert len(tuple(rows)) == len(assembled.passages)
    assert len(calls) == 2


def test_posix_reader_validates_without_restoring_disposable_partition_copies(
    assembled, monkeypatch
):
    def no_restore(*args, **kwargs):
        pytest.fail("local immutable partitions should be read in place")

    monkeypatch.setattr(assembled.store, "restore", no_restore)
    reader = ReleaseReader(assembled.store)
    verification, stream = reader.verified_rows(assembled.release_ref)
    rows = tuple(stream)
    assert verification.vector_rows == len(rows)
    np.testing.assert_array_equal(np.stack([row.vector for row in rows]), assembled.vectors)


def test_duplicate_inventory_hashes_are_shared_only_within_one_load(assembled, monkeypatch):
    counts: Counter[str] = Counter()
    verify = assembled.store.verify

    def counted(reference):
        counts[reference.path] += 1
        verify(reference)

    monkeypatch.setattr(assembled.store, "verify", counted)
    reader = ReleaseReader(assembled.store)
    first = reader.verify(assembled.release_ref)
    assert counts and set(counts.values()) == {1}
    second = reader.verify(assembled.release_ref)
    assert second == first
    assert set(counts.values()) == {2}


def test_nonfilesystem_reader_keeps_verified_restore_path(assembled):
    class RestoringStore:
        def __init__(self, inner):
            self.inner = inner
            self.restores = 0

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def restore(self, reference, destination):
            self.restores += 1
            self.inner.restore(reference, destination)

    store = RestoringStore(assembled.store)
    rows = tuple(ReleaseReader(store).iter_rows(assembled.release_ref))
    assert store.restores > 0
    np.testing.assert_array_equal(np.stack([row.vector for row in rows]), assembled.vectors)


@pytest.mark.fault
@pytest.mark.parametrize("mutation", ["truncate", "same-size"])
def test_scoped_validation_rejects_corrupt_last_partition_before_return(assembled, mutation):
    descriptor = ShardDescriptor.model_validate_json(
        assembled.store.read_bytes(assembled.release.shards[-1])
    )
    path = assembled.store.root / descriptor.manifest.artifact.path
    original = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(original[:-1] if mutation == "truncate" else b"x" + original[1:])
    with pytest.raises(IntegrityError, match="mismatch"):
        ReleaseReader(assembled.store).verified_rows(assembled.release_ref)


@pytest.mark.fault
def test_scoped_stream_rechecks_vector_bytes_after_initial_validation(assembled):
    reader = ReleaseReader(assembled.store)
    _, rows = reader.verified_rows(assembled.release_ref)
    descriptors = (
        ShardDescriptor.model_validate_json(assembled.store.read_bytes(reference))
        for reference in assembled.release.shards
    )
    first_vectors = next(item for item in descriptors if item.manifest.kind == "embeddings")
    path = assembled.store.root / first_vectors.manifest.artifact.path
    path.chmod(0o644)
    path.write_bytes(b"corrupt after validation")
    with pytest.raises(IntegrityError, match="mismatch"):
        next(rows)


def test_publication_returns_exact_verification_without_reloading_provenance(
    assembled, monkeypatch
):
    expected = ReleaseReader(assembled.store).verify(assembled.release_ref)
    before = assembled.store.list_keys()
    calls = _count_loads(monkeypatch)
    reference, verification = publish_release_verified(assembled.store, assembled.release)
    assert len(calls) == 1
    assert reference == assembled.release_ref
    assert verification == expected
    assert assembled.store.list_keys() == before


@pytest.mark.parametrize("repeat,expected_loads", [(True, 2), (False, 1)])
def test_importer_only_eliminates_the_optional_repeat(
    store, inputs, monkeypatch, repeat, expected_loads
):
    calls = _count_loads(monkeypatch)
    result = _publish(store, inputs, repeat_verification=repeat)
    assert len(calls) == expected_loads
    assert result.verification.vector_rows == 6
    assert ReleaseReader(store).verify(result.release) == result.verification
    assert len(tuple(ReleaseReader(store).iter_rows(result.release))) == 6


def test_importer_profiles_publish_identical_records(store, inputs):
    strict = _publish(store, inputs)
    scoped = _publish(store, inputs, repeat_verification=False)
    assert scoped == strict


def test_selection_profiles_preserve_input_fingerprint_and_exact_members(published, monkeypatch):
    strict = selection_from_published(published)
    calls = _count_loads(monkeypatch)
    scoped = selection_from_published(published, repeat_verification=False)
    assert len(calls) == 1
    assert scoped.input_sha256 == strict.input_sha256
    assert scoped.bindings == strict.bindings
    assert reference_select(scoped) == reference_select(strict)


def test_selection_default_retains_both_independent_loads(published, monkeypatch):
    calls = _count_loads(monkeypatch)
    selection_from_published(published)
    assert len(calls) == 2


def test_selection_scoped_validation_still_enforces_aggregate_rows(published):
    second = published.another_release(namespace="prod")
    with pytest.raises(ValueError, match="combined releases"):
        selection_from_published(
            published,
            releases=(published.publication.release, second.release),
            max_rows=7,
            repeat_verification=False,
        )


@pytest.mark.parametrize("invalid", [0, 1, "false", None])
def test_importer_repeat_verification_requires_an_actual_boolean(store, inputs, invalid):
    with pytest.raises(ValueError, match="must be a boolean"):
        _publish(store, inputs, repeat_verification=invalid)


@pytest.mark.parametrize("invalid", [0, 1, "false", None])
def test_selection_repeat_verification_requires_an_actual_boolean(published, invalid):
    with pytest.raises(ValueError, match="must be a boolean"):
        selection_from_published(published, repeat_verification=invalid)
