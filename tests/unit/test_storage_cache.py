from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from wikivector.storage.base import IntegrityError, StorageError, publish_bytes
from wikivector.storage.fs import BoundedArtifactCache, FilesystemArtifactStore


def cache_bytes(root: Path) -> int:
    return sum(
        path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and path.name != ".wv-cache.lock"
    )


def test_cache_roundtrip_hits_and_eviction_stay_within_budget(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    one = publish_bytes(store, b"1111")
    two = publish_bytes(store, b"2222")
    three = publish_bytes(store, b"3333")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=8)
    with cache.materialize(one) as first:
        assert first.read_bytes() == b"1111"
        assert cache_bytes(cache.root) == 4
    with cache.materialize(two) as second:
        assert second.read_bytes() == b"2222"
    os.utime(first, ns=(1, 1))
    with cache.materialize(three) as third:
        assert third.read_bytes() == b"3333"
        assert not first.exists()
        assert second.exists()
        assert cache_bytes(cache.root) == 8
    with cache.materialize(three) as hit:
        assert hit == third
        assert cache_bytes(cache.root) == 8
    assert store.read_bytes(one) == b"1111"


def test_incoming_bytes_reserved_before_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    one = publish_bytes(store, b"111111")
    two = publish_bytes(store, b"222222")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=6)
    with cache.materialize(one) as path:
        assert path.exists()
    original_restore = store.restore

    def restore(artifact: object, destination: Path) -> None:
        assert cache_bytes(cache.root) == 0
        original_restore(two, destination)
        assert cache_bytes(cache.root) == 6

    monkeypatch.setattr(store, "restore", restore)
    with cache.materialize(two) as second:
        assert second.read_bytes() == b"222222"


def test_oversized_artifact_is_rejected_without_eviction_or_copy(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    small = publish_bytes(store, b"small")
    large = publish_bytes(store, b"too large")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=5)
    with cache.materialize(small) as path:
        assert path.exists()
    with pytest.raises(StorageError, match="exceeds cache"):
        with cache.materialize(large):
            pytest.fail("oversized cache object returned")
    assert path.exists()
    assert cache_bytes(cache.root) == 5


def test_corrupted_cache_is_repaired_from_verified_durable_copy(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    artifact = publish_bytes(store, b"correct")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=20)
    with cache.materialize(artifact) as path:
        assert path.read_bytes() == b"correct"
    path.chmod(0o644)
    path.write_bytes(b"corrupt")
    with cache.materialize(artifact) as repaired:
        assert repaired.read_bytes() == b"correct"


def test_corrupted_durable_copy_does_not_create_cache_entry(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    artifact = publish_bytes(store, b"correct")
    durable = store.verified_path(artifact)
    durable.chmod(0o644)
    durable.write_bytes(b"corrupt")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=20)
    with pytest.raises(IntegrityError):
        with cache.materialize(artifact):
            pytest.fail("corrupt durable bytes became a cache entry")
    assert cache_bytes(cache.root) == 0


def test_cache_does_not_replace_durable_storage_or_allow_root_overlap(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    for root in (store.root, store.root / "cache", tmp_path):
        with pytest.raises(StorageError, match="overlap"):
            BoundedArtifactCache(store, root, max_bytes=20)
    for budget in (0, -1, True):
        with pytest.raises(StorageError, match="positive integer"):
            BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=budget)


def test_interrupted_cache_temporary_files_are_reclaimed_under_lock(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    artifact = publish_bytes(store, b"done")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=4)
    orphan = cache.root / ".wv-interrupted.tmp"
    orphan.write_bytes(b"part")
    with cache.materialize(artifact) as path:
        assert not orphan.exists()
        assert path.read_bytes() == b"done"
        assert cache_bytes(cache.root) == 4


def test_nested_leases_fail_instead_of_deadlocking(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    artifact = publish_bytes(store, b"record")
    first = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=20)
    second = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=20)
    with first.materialize(artifact):
        with pytest.raises(StorageError, match="nested"):
            with second.materialize(artifact):
                pytest.fail("nested lease acquired")
    with second.materialize(artifact) as path:
        assert path.exists()


def test_active_lease_is_pinned_until_reader_releases_it(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    one = publish_bytes(store, b"1111")
    two = publish_bytes(store, b"2222")
    first = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=4)
    second = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=4)
    started = Event()
    acquired = Event()

    def wait_for_second() -> bytes:
        started.set()
        with second.materialize(two) as path:
            acquired.set()
            return path.read_bytes()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with first.materialize(one) as pinned:
            future = pool.submit(wait_for_second)
            assert started.wait(timeout=5)
            assert not acquired.wait(timeout=0.05)
            assert pinned.read_bytes() == b"1111"
        assert future.result(timeout=5) == b"2222"
    assert acquired.is_set()
    assert not pinned.exists()


def test_cache_symlink_is_not_followed(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "durable")
    artifact = publish_bytes(store, b"data")
    cache = BoundedArtifactCache(store, tmp_path / "ssd", max_bytes=20)
    outside = tmp_path / "outside"
    outside.mkdir()
    (cache.root / "objects").symlink_to(outside, target_is_directory=True)
    with pytest.raises(StorageError):
        with cache.materialize(artifact):
            pytest.fail("cache followed a symlink")
    assert list(outside.iterdir()) == []
