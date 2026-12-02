"""Logical artifact keys and small boundaries shared by storage backends."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Protocol

from wikivector.contracts import ArtifactRef
from wikivector.protocols import ArtifactStore

MAX_METADATA_BYTES = 16 * 1024 * 1024
COPY_BUFFER_BYTES = 1024 * 1024


class StorageError(ValueError):
    """A storage invariant or backend precondition failed."""


class IntegrityError(StorageError):
    """Stored or supplied bytes do not match their declared reference."""


class ArtifactConflictError(StorageError):
    """An immutable key already names different bytes."""


class ReadableArtifactStore(ArtifactStore, Protocol):
    """Root-independent verified reads in addition to the frozen v1 protocol.

    ``read_key`` is for explicitly selected receipts/manifests whose reference
    is not yet known. Its caller must validate their schema and content identity.
    No method treats an arbitrary directory listing as a committed release.
    """

    def verify(self, artifact: ArtifactRef) -> None:
        """Verify a stored object's byte count and SHA-256."""
        ...

    def read_bytes(self, artifact: ArtifactRef, *, max_bytes: int = MAX_METADATA_BYTES) -> bytes:
        """Read a bounded object and verify its reference before returning it."""
        ...

    def read_key(self, key: str, *, max_bytes: int = MAX_METADATA_BYTES) -> bytes:
        """Read bounded bytes at a logical key; no implied schema validation."""
        ...

    def list_keys(self, prefix: str = "") -> tuple[str, ...]:
        """Inventory files, including orphan attempts; not release discovery."""
        ...


def validate_key(key: str) -> str:
    """Apply the v1 relative POSIX key rules and reserve attempt filenames."""
    if not isinstance(key, str):
        raise StorageError("artifact key must be a string")
    try:
        ArtifactRef.safe_relative_path(key)
    except ValueError as error:
        raise StorageError(str(error)) from error
    if not key or not key.strip():
        raise StorageError("artifact key must not be empty")
    try:
        key.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise StorageError("artifact key must contain valid Unicode") from error
    if any(part.startswith(".wv-") for part in key.split("/")):
        raise StorageError("artifact key uses a reserved temporary-file name")
    return key


def content_key(sha256: str) -> str:
    """One location per digest, independent of namespaces, suffixes and roots."""
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise StorageError("content key requires a lowercase SHA-256 digest")
    return f"objects/sha256/{sha256[:2]}/{sha256}"


def check_no_symlink_components(path: Path) -> None:
    """Reject existing symlinks rather than silently following a different root.

    The store is for cooperating processes, not mutually hostile writers that
    can rename its directory hierarchy between checks. Final file opens also
    use O_NOFOLLOW on the supported Linux platform.
    """
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            return
        if stat.S_ISLNK(mode):
            raise StorageError(f"symlink traversal is not allowed: {current}")


@contextmanager
def open_regular(path: Path) -> Iterator[BinaryIO]:
    """Open a regular file without following a leaf or parent symlink."""
    check_no_symlink_components(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise StorageError(f"artifact must be a regular file: {path}")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            yield stream
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def sha256_file(path: Path) -> tuple[str, int]:
    """Stream a regular file, returning its digest and actual byte count."""
    digest = hashlib.sha256()
    size = 0
    with open_regular(path) as stream:
        while block := stream.read(COPY_BUFFER_BYTES):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def verify_file(path: Path, artifact: ArtifactRef) -> None:
    digest, size = sha256_file(path)
    if size != artifact.size_bytes:
        raise IntegrityError(f"artifact size mismatch: {artifact.path}")
    if digest != artifact.sha256:
        raise IntegrityError(f"artifact SHA-256 mismatch: {artifact.path}")


def ref_for_file(
    source: Path, path: str, media_type: str = "application/octet-stream"
) -> ArtifactRef:
    validate_key(path)
    digest, size = sha256_file(source)
    return ArtifactRef(path=path, sha256=digest, size_bytes=size, media_type=media_type)


def publish_file(
    store: ArtifactStore,
    source: Path,
    *,
    media_type: str = "application/octet-stream",
    path: str | None = None,
) -> ArtifactRef:
    """Publish a supplied regular file under its digest or an explicit guard key."""
    digest, size = sha256_file(source)
    reference = ArtifactRef(
        path=validate_key(path) if path is not None else content_key(digest),
        sha256=digest,
        size_bytes=size,
        media_type=media_type,
    )
    store.publish(source, reference)
    return reference


def publish_bytes(
    store: ArtifactStore,
    payload: bytes,
    *,
    media_type: str = "application/json",
    path: str | None = None,
) -> ArtifactRef:
    """Prepare bytes locally; the backend supplies target-side durable publication."""
    if not isinstance(payload, bytes):
        raise StorageError("publication payload must be bytes")
    with tempfile.TemporaryDirectory(prefix="wikivector-artifact-") as temporary:
        source = Path(temporary) / "payload"
        source.write_bytes(payload)
        return publish_file(store, source, media_type=media_type, path=path)
