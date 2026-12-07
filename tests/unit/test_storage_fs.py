from __future__ import annotations

import hashlib
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from wikivector.contracts import ArtifactRef
from wikivector.protocols import ArtifactStore
from wikivector.storage import fs as fs_module
from wikivector.storage.base import (
    ArtifactConflictError,
    IntegrityError,
    ReadableArtifactStore,
    StorageError,
    content_key,
    publish_bytes,
    publish_file,
    ref_for_file,
    sha256_file,
)
from wikivector.storage.fs import FilesystemArtifactStore


def test_publish_roundtrip_restore_and_root_independent_references(tmp_path: Path) -> None:
    source = tmp_path / "scratch" / "source"
    source.parent.mkdir()
    source.write_bytes("Math café ∑𝛼\n".encode())
    store: ReadableArtifactStore = FilesystemArtifactStore(tmp_path / "archive")
    legacy: ArtifactStore = store
    artifact = publish_file(store, source, media_type="text/plain")
    assert sha256_file(source) == (artifact.sha256, artifact.size_bytes)
    assert artifact.path == content_key(artifact.sha256)
    assert store.read_bytes(artifact) == source.read_bytes()
    assert store.list_keys() == (artifact.path,)
    local = tmp_path / "restored" / "payload"
    legacy.restore(artifact, local)
    assert local.read_bytes() == source.read_bytes()
    other_store = FilesystemArtifactStore(tmp_path / "other-archive")
    other_store.publish(local, artifact)
    assert other_store.read_bytes(artifact) == source.read_bytes()


def test_existing_matching_bytes_are_idempotent_and_readonly(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    first = publish_bytes(store, b"one", path="namespaces/dev/stages/one.json")
    path = store.verified_path(first)
    before = path.stat()
    second = publish_bytes(store, b"one", path=first.path)
    after = path.stat()
    assert first == second
    assert before.st_ino == after.st_ino
    assert stat.S_IMODE(after.st_mode) == 0o444
    assert store.list_keys() == (first.path,)


def test_conflict_never_overwrites_existing_key(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    first = publish_bytes(store, b"first", path="accepted/result.json")
    with pytest.raises(ArtifactConflictError, match="immutable key"):
        publish_bytes(store, b"other", path=first.path)
    assert store.read_bytes(first) == b"first"
    assert store.list_keys() == (first.path,)


def test_restore_is_idempotent_and_refuses_conflicting_destination(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    artifact = publish_bytes(store, b"immutable")
    target = tmp_path / "restored"
    store.restore(artifact, target)
    inode = target.stat().st_ino
    store.restore(artifact, target)
    assert inode == target.stat().st_ino
    other = tmp_path / "other"
    other.write_bytes(b"keep me")
    with pytest.raises(ArtifactConflictError):
        store.restore(artifact, other)
    assert other.read_bytes() == b"keep me"


@pytest.mark.parametrize("mutation", [b"ab", b"xxxx", b"abcde"])
def test_truncated_wrong_hash_and_oversized_payload_fail(tmp_path: Path, mutation: bytes) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    source = tmp_path / "source"
    source.write_bytes(b"abcd")
    expected = ref_for_file(source, "records/one")
    source.write_bytes(mutation)
    with pytest.raises(IntegrityError):
        store.publish(source, expected)
    assert store.list_keys() == ()


def test_reads_detect_external_corruption_before_return_or_restore(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    artifact = publish_bytes(store, b"original")
    stored = store.verified_path(artifact)
    stored.chmod(0o644)
    stored.write_bytes(b"corrupt!")
    with pytest.raises(IntegrityError, match="SHA-256"):
        store.read_bytes(artifact)
    with pytest.raises(IntegrityError):
        store.verify(artifact)
    with pytest.raises(IntegrityError):
        store.restore(artifact, tmp_path / "restore")
    assert not (tmp_path / "restore").exists()


def test_publish_validates_source_even_when_existing_destination_matches(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    reference = publish_bytes(store, b"correct")
    source = tmp_path / "wrong"
    source.write_bytes(b"invalid")
    with pytest.raises(IntegrityError):
        store.publish(source, reference)
    assert store.read_bytes(reference) == b"correct"


def test_identical_retry_avoids_copy_and_resynchronizes_existing_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    reference = publish_bytes(store, b"immutable payload")
    source = tmp_path / "source"
    source.write_bytes(b"immutable payload")
    destination = store.root / reference.path
    inode = destination.stat().st_ino
    parent_inode = destination.parent.stat().st_ino
    synchronized: list[int] = []
    original_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        synchronized.append(os.fstat(descriptor).st_ino)
        original_fsync(descriptor)

    def reject_copy(*args, **kwargs):
        pytest.fail("an identical retry copied its payload to a new temporary file")

    monkeypatch.setattr(fs_module.tempfile, "mkstemp", reject_copy)
    monkeypatch.setattr(os, "fsync", fsync)
    store.publish(source, reference)
    assert destination.stat().st_ino == inode
    assert inode in synchronized and parent_inode in synchronized
    assert store.read_bytes(reference) == source.read_bytes()


def test_identical_retry_propagates_existing_file_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    reference = publish_bytes(store, b"immutable payload")
    source = tmp_path / "source"
    source.write_bytes(b"immutable payload")
    inode = (store.root / reference.path).stat().st_ino
    original_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        if os.fstat(descriptor).st_ino == inode:
            raise OSError("uncertain file synchronization")
        original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(OSError, match="uncertain file"):
        store.publish(source, reference)
    assert store.read_bytes(reference) == b"immutable payload"
    monkeypatch.setattr(os, "fsync", original_fsync)
    store.publish(source, reference)


def test_zero_length_artifact_and_bounded_reads(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    empty = publish_bytes(store, b"")
    assert store.read_bytes(empty, max_bytes=0) == b""
    nonempty = publish_bytes(store, b"12345")
    with pytest.raises(StorageError, match="bounded read"):
        store.read_bytes(nonempty, max_bytes=4)
    with pytest.raises(StorageError, match="bounded read"):
        store.read_key(nonempty.path, max_bytes=4)
    assert store.read_key(nonempty.path, max_bytes=5) == b"12345"
    for bad_limit in (-1, True):
        with pytest.raises(StorageError, match="read limit"):
            store.read_key(nonempty.path, max_bytes=bad_limit)


def test_metadata_budget_resolves_from_policy_for_each_read(tmp_path: Path, monkeypatch) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    reference = publish_bytes(store, b"12345")
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text("artifact_json_bytes: 4\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(StorageError, match="bounded read"):
        store.read_bytes(reference)
    with pytest.raises(StorageError, match="bounded read"):
        store.read_key(reference.path)
    assert store.read_bytes(reference, max_bytes=5) == b"12345"
    policy.write_text("artifact_json_bytes: 5\n", encoding="utf-8")
    assert store.read_bytes(reference) == b"12345"
    assert store.read_key(reference.path) == b"12345"


@pytest.mark.parametrize(
    "key", ["", "../escape", "/absolute", "a//b", "a/./b", "a\\b", "a:b", "a/../b", ".wv-temp"]
)
def test_raw_key_reads_reject_unsafe_paths(tmp_path: Path, key: str) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    with pytest.raises(StorageError):
        store.read_key(key)
    with pytest.raises(StorageError):
        publish_bytes(store, b"value", path=key)


def test_symlinked_root_parent_and_leaf_are_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(StorageError):
        FilesystemArtifactStore(link / "archive")
    store = FilesystemArtifactStore(tmp_path / "archive")
    (store.root / "escape").symlink_to(real, target_is_directory=True)
    with pytest.raises(StorageError):
        publish_bytes(store, b"value", path="escape/out")
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep")
    (store.root / "leaf").symlink_to(outside)
    with pytest.raises(StorageError):
        publish_bytes(store, b"value", path="leaf")
    assert outside.read_bytes() == b"keep"
    with pytest.raises(StorageError):
        store.list_keys()


def test_source_symlink_and_nonregular_objects_fail_without_hanging(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"bytes")
    linked = tmp_path / "linked"
    linked.symlink_to(source)
    with pytest.raises(StorageError):
        sha256_file(linked)
    pipe = tmp_path / "fifo"
    os.mkfifo(pipe)
    with pytest.raises(StorageError, match="regular file"):
        sha256_file(pipe)


def test_restore_rejects_parent_symlink(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    artifact = publish_bytes(store, b"data")
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(StorageError):
        store.restore(artifact, linked / "output")
    assert list(real.iterdir()) == []


@pytest.mark.fault
@pytest.mark.parametrize("boundary", ["after_target_copy", "after_file_fsync", "after_verify"])
def test_prepublication_interruptions_leave_no_object(tmp_path: Path, boundary: str) -> None:
    def fail(event: str, path: Path) -> None:
        if event == boundary:
            assert path.parent.is_relative_to(tmp_path / "archive")
            raise RuntimeError("simulated interruption")

    store = FilesystemArtifactStore(tmp_path / "archive", fault_hook=fail)
    with pytest.raises(RuntimeError, match="simulated"):
        publish_bytes(store, b"payload", path="records/one")
    assert store.list_keys() == ()


@pytest.mark.fault
@pytest.mark.parametrize("boundary", ["after_link", "after_directory_fsync"])
def test_postlink_interruption_leaves_complete_orphan_and_retry_is_safe(
    tmp_path: Path, boundary: str
) -> None:
    def fail(event: str, path: Path) -> None:
        if event == boundary:
            assert path.read_bytes() == b"payload"
            raise RuntimeError("lost acknowledgement")

    store = FilesystemArtifactStore(tmp_path / "archive", fault_hook=fail)
    with pytest.raises(RuntimeError, match="lost acknowledgement"):
        publish_bytes(store, b"payload", path="records/one")
    retry = FilesystemArtifactStore(store.root)
    artifact = publish_bytes(retry, b"payload", path="records/one")
    assert retry.read_bytes(artifact) == b"payload"
    assert retry.list_keys() == (artifact.path,)


@pytest.mark.fault
def test_directory_sync_failure_propagates_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    original = os.fsync

    def fsync(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode) and (store.root / "key").exists():
            raise OSError("directory synchronization unsupported")
        original(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(OSError, match="unsupported"):
        publish_bytes(store, b"payload", path="key")
    assert (store.root / "key").read_bytes() == b"payload"
    monkeypatch.setattr(os, "fsync", original)
    assert publish_bytes(store, b"payload", path="key").size_bytes == 7


def test_target_temporary_file_is_on_destination_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = os.link
    links: list[tuple[Path, Path]] = []

    def link(source: str | Path, target: str | Path, *, follow_symlinks: bool = True) -> None:
        src, dst = Path(source), Path(target)
        assert src.parent == dst.parent
        assert src.stat().st_dev == dst.parent.stat().st_dev
        assert src.name.startswith(".wv-")
        links.append((src, dst))
        original(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "link", link)
    store = FilesystemArtifactStore(tmp_path / "durable")
    artifact = publish_bytes(store, b"target-side copy")
    assert len(links) == 1
    assert store.read_bytes(artifact) == b"target-side copy"


def test_concurrent_conflicting_writers_accept_exactly_one(tmp_path: Path) -> None:
    barrier = Barrier(2)

    def hook(event: str, path: Path) -> None:
        if event == "after_verify":
            barrier.wait(timeout=10)

    store = FilesystemArtifactStore(tmp_path / "archive", fault_hook=hook)

    def attempt(data: bytes) -> ArtifactRef | ArtifactConflictError:
        try:
            return publish_bytes(store, data, path="accepted/result")
        except ArtifactConflictError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [b"alpha", b"bravo"]))
    accepted = [result for result in results if isinstance(result, ArtifactRef)]
    rejected = [result for result in results if isinstance(result, ArtifactConflictError)]
    assert len(accepted) == len(rejected) == 1
    assert store.read_bytes(accepted[0]) in {b"alpha", b"bravo"}
    assert store.list_keys() == ("accepted/result",)


def test_concurrent_identical_writers_are_idempotent(tmp_path: Path) -> None:
    barrier = Barrier(2)

    def hook(event: str, path: Path) -> None:
        if event == "after_verify":
            barrier.wait(timeout=10)

    store = FilesystemArtifactStore(tmp_path / "archive", fault_hook=hook)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: publish_bytes(store, b"same", path="key"), range(2)))
    assert results[0] == results[1]
    assert store.list_keys() == ("key",)


def test_inventory_includes_uncommitted_temporary_files(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "archive")
    artifact = publish_bytes(store, b"record", path="namespace/a/one")
    (store.root / "namespace/a/.wv-crashed.tmp").write_bytes(b"partial")
    publish_bytes(store, b"other", path="namespace/b/two")
    assert store.list_keys("namespace/a/") == ("namespace/a/.wv-crashed.tmp", artifact.path)


def test_content_key_requires_lowercase_digest() -> None:
    digest = hashlib.sha256(b"hello").hexdigest()
    assert content_key(digest) == f"objects/sha256/{digest[:2]}/{digest}"
    for invalid in ("x" * 64, digest.upper(), "abcd", "../escaped"):
        with pytest.raises(StorageError):
            content_key(invalid)
