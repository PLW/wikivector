"""POSIX publication with no-replace links and a separately bounded SSD cache.

New objects are copied to a unique file in the destination directory. A hard
link publishes already closed and verified bytes without overwriting an
existing key. An identical retry verifies both its supplied source and existing
destination without copying the payload again. File and directory fsync failures
propagate, including retries after an uncertain acknowledgement. Higher layers
publish their receipt last and never infer acceptance from an unreferenced file.

This backend assumes cooperating writers and a stable directory hierarchy.
It is not protection against an administrator modifying files in place. Its
no-replace, synchronization and interruption behavior must be qualified on the
actual mounted filesystem, not inferred from a successful local test.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import stat
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from wikivector.contracts import ArtifactRef
from wikivector.resources import runtime_limits
from wikivector.storage.base import (
    COPY_BUFFER_BYTES,
    ArtifactConflictError,
    IntegrityError,
    ReadableArtifactStore,
    StorageError,
    check_no_symlink_components,
    open_regular,
    validate_key,
    verify_file,
)

PublicationHook = Callable[[str, Path], None]
_cache_leases = threading.local()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_directory(path: Path) -> None:
    """Create ancestors and synchronize entries, including ambiguous retries.

    An existing entry may have been created by an interrupted competing writer
    before that writer synchronized its parent. Treat existence as a namespace
    fact, not proof of durable acknowledgement.
    """
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        parent = current
        current /= component
        try:
            current.mkdir(mode=0o750)
        except FileExistsError:
            mode = current.lstat().st_mode
            if not stat.S_ISDIR(mode):
                raise StorageError(
                    f"storage directory must not be a symlink or file: {current}"
                ) from None
        _fsync_directory(parent)
    _fsync_directory(current)


def _inventory_error(error: OSError) -> None:
    raise error


def _read_bounded(path: Path, max_bytes: int) -> bytes:
    if type(max_bytes) is not int or max_bytes < 0:
        raise StorageError("read limit must be a nonnegative integer")
    with open_regular(path) as stream:
        if os.fstat(stream.fileno()).st_size > max_bytes:
            raise StorageError(f"artifact exceeds bounded read limit: {path.name}")
        payload = stream.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise StorageError(f"artifact exceeds bounded read limit: {path.name}")
        return payload


def _sync_existing(destination: Path, artifact: ArtifactRef) -> None:
    try:
        verify_file(destination, artifact)
    except (IntegrityError, StorageError) as error:
        raise ArtifactConflictError(
            f"immutable key already names different bytes: {artifact.path}"
        ) from error
    with open_regular(destination) as stream:
        os.fsync(stream.fileno())


def _publish_to_path(
    source: Path,
    destination: Path,
    artifact: ArtifactRef,
    hook: PublicationHook | None,
) -> None:
    """The same guarded target-side algorithm serves publication and restore."""
    check_no_symlink_components(destination)
    _ensure_directory(destination.parent)
    temporary: Path | None = None
    completed = False

    def event(name: str) -> None:
        if hook is not None:
            hook(name, destination)

    if hook is None and destination.exists():
        # A matching destination never excuses an invalid caller source. Keep
        # the existing file and parent synchronization: this may be a retry of
        # an interrupted link whose durability was not yet acknowledged. Fault
        # hooks retain the complete target-copy path and its original events.
        verify_file(source, artifact)
        _sync_existing(destination, artifact)
        _fsync_directory(destination.parent)
        return

    try:
        with open_regular(source) as input_stream:
            descriptor, filename = tempfile.mkstemp(
                prefix=".wv-", suffix=".tmp", dir=destination.parent
            )
            temporary = Path(filename)
            with os.fdopen(descriptor, "wb") as output:
                size = 0
                while block := input_stream.read(COPY_BUFFER_BYTES):
                    size += len(block)
                    if size > artifact.size_bytes:
                        raise IntegrityError(f"artifact size mismatch: {artifact.path}")
                    output.write(block)
                event("after_target_copy")
                output.flush()
                os.fchmod(output.fileno(), 0o444)
                os.fsync(output.fileno())
                event("after_file_fsync")
        verify_file(temporary, artifact)
        event("after_verify")
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError:
            _sync_existing(destination, artifact)
        else:
            event("after_link")
        _fsync_directory(destination.parent)
        event("after_directory_fsync")
        completed = True
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # A leftover attempt has no receipt and is inventory/cleanup
                # material. Never hide the original publication exception.
                if completed:
                    raise
            if completed:
                _fsync_directory(destination.parent)


class FilesystemArtifactStore:
    """Immutable logical keys rooted at an explicitly selected POSIX directory."""

    def __init__(self, root: Path, *, fault_hook: PublicationHook | None = None) -> None:
        self._root = Path(os.path.abspath(root))
        self._fault_hook = fault_hook
        _ensure_directory(self._root)

    @property
    def root(self) -> Path:
        return self._root

    def _path(self, key: str) -> Path:
        result = self._root / validate_key(key)
        check_no_symlink_components(result)
        return result

    def publish(self, source: Path, artifact: ArtifactRef) -> None:
        _publish_to_path(source, self._path(artifact.path), artifact, self._fault_hook)

    def restore(self, artifact: ArtifactRef, destination: Path) -> None:
        source = self.verified_path(artifact)
        target = Path(os.path.abspath(destination))
        _publish_to_path(source, target, artifact, None)

    def verified_path(self, artifact: ArtifactRef) -> Path:
        """Return a checksum-verified path; callers must treat its bytes as immutable."""
        path = self._path(artifact.path)
        verify_file(path, artifact)
        return path

    def verify(self, artifact: ArtifactRef) -> None:
        self.verified_path(artifact)

    def read_bytes(self, artifact: ArtifactRef, *, max_bytes: int | None = None) -> bytes:
        limit = runtime_limits().artifact_json_bytes if max_bytes is None else max_bytes
        payload = _read_bounded(self._path(artifact.path), limit)
        if len(payload) != artifact.size_bytes:
            raise IntegrityError(f"artifact size mismatch: {artifact.path}")
        if hashlib.sha256(payload).hexdigest() != artifact.sha256:
            raise IntegrityError(f"artifact SHA-256 mismatch: {artifact.path}")
        return payload

    def read_key(self, key: str, *, max_bytes: int | None = None) -> bytes:
        limit = runtime_limits().artifact_json_bytes if max_bytes is None else max_bytes
        return _read_bounded(self._path(key), limit)

    def list_keys(self, prefix: str = "") -> tuple[str, ...]:
        if prefix:
            validate_key(prefix.rstrip("/"))
        check_no_symlink_components(self._root)
        if not self._root.is_dir():
            raise StorageError("artifact root is missing or is not a directory")
        keys: list[str] = []
        for directory, subdirectories, filenames in os.walk(
            self._root, followlinks=False, onerror=_inventory_error
        ):
            base = Path(directory)
            for name in subdirectories:
                if not stat.S_ISDIR((base / name).lstat().st_mode):
                    raise StorageError("store inventory encountered a symlink directory")
            for name in filenames:
                item = base / name
                if not stat.S_ISREG(item.lstat().st_mode):
                    raise StorageError("store inventory encountered a nonregular file")
                key = item.relative_to(self._root).as_posix()
                if key.startswith(prefix):
                    keys.append(key)
        return tuple(sorted(keys))


class BoundedArtifactCache:
    """Verified disposable files, with one SSD-local lock held through each lease.

    The conservative first implementation serializes leases across processes;
    this makes eviction and incoming-byte reservation exact and prevents an
    active reader's file from being evicted. A future concurrent lease table
    can improve throughput without changing artifact keys or manifests.
    The limit covers payload and temporary file bytes, not filesystem metadata.
    The root must be dedicated to this cache. It must not be on the durable
    archive or contain valuable unrelated files. Do not nest leases for a root.
    """

    def __init__(self, store: ReadableArtifactStore, root: Path, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes <= 0:
            raise StorageError("cache max_bytes must be a positive integer")
        self._store = store
        self._root = Path(os.path.abspath(root))
        self._max_bytes = max_bytes
        if isinstance(store, FilesystemArtifactStore) and (
            self._root.is_relative_to(store.root) or store.root.is_relative_to(self._root)
        ):
            raise StorageError("cache and durable artifact roots must not overlap")
        _ensure_directory(self._root)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def _files(self) -> list[Path]:
        result: list[Path] = []
        for directory, subdirectories, filenames in os.walk(
            self._root, followlinks=False, onerror=_inventory_error
        ):
            base = Path(directory)
            for name in subdirectories:
                if not stat.S_ISDIR((base / name).lstat().st_mode):
                    raise StorageError("cache directory must not be a symlink")
            for name in filenames:
                path = base / name
                if not stat.S_ISREG(path.lstat().st_mode):
                    raise StorageError("cache payload must be a regular file")
                if path == self._root / ".wv-cache.lock":
                    continue
                if name.startswith(".wv-"):
                    path.unlink()
                    _fsync_directory(base)
                else:
                    result.append(path)
        return result

    def _evict(self, *, reserve_bytes: int, pinned: Path | None) -> None:
        files = self._files()
        total = sum(path.stat().st_size for path in files)
        candidates = sorted(
            (path for path in files if path != pinned),
            key=lambda path: (path.stat().st_mtime_ns, path.as_posix()),
        )
        for candidate in candidates:
            if total + reserve_bytes <= self._max_bytes:
                break
            size = candidate.stat().st_size
            candidate.unlink()
            _fsync_directory(candidate.parent)
            total -= size
        if total + reserve_bytes > self._max_bytes:
            raise StorageError("cache cannot admit artifact within its byte budget")

    @contextmanager
    def materialize(self, artifact: ArtifactRef) -> Iterator[Path]:
        if artifact.size_bytes > self._max_bytes:
            raise StorageError("artifact exceeds cache byte budget")
        active: set[Path] = getattr(_cache_leases, "roots", set())
        if self._root in active:
            raise StorageError("nested cache leases for the same root are unsupported")
        check_no_symlink_components(self._root)
        lock_path = self._root / ".wv-cache.lock"
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise StorageError("cache lock must be a regular file")
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            _cache_leases.roots = active | {self._root}
            path = self._root / "objects" / artifact.sha256[:2] / artifact.sha256
            check_no_symlink_components(path)
            hit = False
            if path.exists():
                try:
                    verify_file(path, artifact)
                except IntegrityError:
                    path.unlink()
                    _fsync_directory(path.parent)
                else:
                    hit = True
            self._evict(
                reserve_bytes=0 if hit else artifact.size_bytes, pinned=path if hit else None
            )
            if not hit:
                self._store.restore(artifact, path)
                verify_file(path, artifact)
            os.utime(path, None)
            yield path
        finally:
            _cache_leases.roots = active
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
