"""Observable, isolated qualification of publication on the selected mount.

The subprocesses deliberately die at publication boundaries. This establishes
single-client process-interruption behavior on the selected mount; it does not
simulate a storage-server power failure or independently validate another host.
Evidence directories and orphan attempts are retained for inspection.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import selectors
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, StringConstraints

from wikivector import __version__
from wikivector.contracts import ArtifactRef, NonBlank, Record, StageReceipt
from wikivector.identity import config_hash
from wikivector.storage.base import (
    ArtifactConflictError,
    check_no_symlink_components,
    content_key,
    publish_bytes,
    publish_file,
)
from wikivector.storage.fs import BoundedArtifactCache, FilesystemArtifactStore

SCOPE: Literal[
    "single-client process interruption; not server power loss or independent host validation"
] = "single-client process interruption; not server power loss or independent host validation"
FAULT_EVENTS = (
    "after_target_copy",
    "after_file_fsync",
    "after_verify",
    "after_link",
    "after_directory_fsync",
)
_NETWORK_FILESYSTEMS = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "ceph",
        "glusterfs",
        "fuse.glusterfs",
        "fuse.sshfs",
        "afs",
        "9p",
        "lustre",
        "beegfs",
        "panfs",
        "gpfs",
    }
)
_LOCAL_CACHE_FILESYSTEMS = frozenset(
    {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "overlay", "tmpfs", "ramfs", "f2fs"}
)


class MountRecord(Record):
    mount_id: int = Field(gt=0)
    parent_id: int = Field(ge=0)
    major_minor: Annotated[str, StringConstraints(pattern=r"^[0-9]+:[0-9]+$")]
    root: NonBlank
    mount_point: NonBlank
    filesystem: NonBlank
    source: NonBlank
    mount_options: tuple[NonBlank, ...]


class FilesystemObservation(Record):
    path: NonBlank
    st_dev: int = Field(ge=0)
    mount: MountRecord
    is_network: bool


class QualificationCount(Record):
    name: NonBlank
    value: int = Field(ge=0)


class QualificationCheck(Record):
    name: NonBlank
    status: Literal["pass", "fail", "skip"]
    message: NonBlank
    counts: tuple[QualificationCount, ...] = ()


class PackageVersion(Record):
    name: NonBlank
    version: NonBlank


class QualificationReport(Record):
    record_type: Literal["storage_qualification"] = "storage_qualification"
    qualification_id: NonBlank
    recorded_at: AwareDatetime
    status: Literal["pass", "fail"]
    scope: Literal[
        "single-client process interruption; not server power loss or independent host validation"
    ] = SCOPE
    require_network_mount: bool
    network_mount_qualified: bool
    artifact_root: NonBlank
    cache_root: NonBlank
    output_root: NonBlank
    store_root: NonBlank
    scratch_root: NonBlank
    target_filesystem: FilesystemObservation | None
    cache_filesystem: FilesystemObservation | None
    checks: tuple[QualificationCheck, ...]
    oracle_release: ArtifactRef | None = None
    python_version: NonBlank
    platform: NonBlank
    versions: tuple[PackageVersion, ...]
    image_id: str | None = None
    image_digest: str | None = None
    source_revision: str | None = None
    dependency_lock_sha256: str | None = None


class _Worker(Record):
    operation: Literal["attempt", "race"]
    store_root: NonBlank
    source: NonBlank
    artifact: ArtifactRef
    receipt: StageReceipt | None = None
    kill_event: str | None = None
    kill_scope: Literal["payload", "receipt"] | None = None
    ready_fd: int | None = None
    go_fd: int | None = None


def _unescape_mount(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)


def parse_mountinfo(text: str) -> tuple[MountRecord, ...]:
    """Parse kernel mountinfo, preserving bind-root and actual mountpoint fields."""
    mounts: list[MountRecord] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        left, separator, right = line.partition(" - ")
        before, after = left.split(), right.split()
        if not separator or len(before) < 6 or len(after) < 3:
            raise ValueError("invalid /proc/self/mountinfo record")
        mounts.append(
            MountRecord(
                mount_id=int(before[0]),
                parent_id=int(before[1]),
                major_minor=before[2],
                root=_unescape_mount(before[3]),
                mount_point=_unescape_mount(before[4]),
                filesystem=after[0],
                source=_unescape_mount(after[1]),
                mount_options=tuple(before[5].split(",")),
            )
        )
    if not mounts:
        raise ValueError("no filesystem mounts were reported")
    return tuple(mounts)


def observe_filesystem(
    path: Path, *, mountinfo_path: Path = Path("/proc/self/mountinfo")
) -> FilesystemObservation:
    """Select the longest containing mount with the observed device identity.

    In a container, a bind mount can have a non-root ``root`` field. That field
    is retained as evidence; it must not be mistaken for the visible mountpoint.
    """
    actual = path.resolve(strict=True)
    device = actual.stat().st_dev
    major_minor = f"{os.major(device)}:{os.minor(device)}"
    candidates = [
        mount
        for mount in parse_mountinfo(mountinfo_path.read_text(encoding="utf-8"))
        if actual.is_relative_to(Path(mount.mount_point)) and mount.major_minor == major_minor
    ]
    if not candidates:
        raise ValueError("no containing mount matches the observed filesystem device")
    selected = max(candidates, key=lambda item: (len(Path(item.mount_point).parts), item.mount_id))
    return FilesystemObservation(
        path=str(actual),
        st_dev=device,
        mount=selected,
        is_network=selected.filesystem in _NETWORK_FILESYSTEMS,
    )


def _counts(**values: int) -> tuple[QualificationCount, ...]:
    return tuple(QualificationCount(name=name, value=value) for name, value in values.items())


def _worker_command(specification: _Worker) -> list[str]:
    return [
        sys.executable,
        "-m",
        "wikivector.storage.qualification",
        "--worker",
        specification.model_dump_json(),
    ]


def _run_worker(specification: _Worker) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _worker_command(specification), capture_output=True, text=True, timeout=20, check=False
    )


def _execute_worker(specification: _Worker) -> int:
    from wikivector.storage.manifests import publish_stage, stage_key

    root = Path(specification.store_root)
    receipt_key = stage_key(specification.receipt) if specification.receipt is not None else None

    def hook(event: str, destination: Path) -> None:
        key = destination.relative_to(root).as_posix()
        if specification.operation == "race" and event == "after_verify":
            if specification.ready_fd is None or specification.go_fd is None:
                raise ValueError("race worker lacks synchronization pipes")
            os.write(specification.ready_fd, b"R")
            if os.read(specification.go_fd, 1) != b"G":
                raise RuntimeError("race worker did not receive publication permission")
            os.close(specification.ready_fd)
            os.close(specification.go_fd)
        selected = (
            specification.artifact.path if specification.kill_scope == "payload" else receipt_key
        )
        if specification.kill_event == event and key == selected:
            os.kill(os.getpid(), signal.SIGKILL)

    store = FilesystemArtifactStore(root, fault_hook=hook)
    try:
        store.publish(Path(specification.source), specification.artifact)
        if specification.receipt is not None:
            publish_stage(store, specification.receipt)
    except ArtifactConflictError:
        print(json.dumps({"status": "conflict"}))
        return 3
    print(json.dumps({"status": "accepted", "sha256": specification.artifact.sha256}))
    return 0


def _interruption_case(
    store: FilesystemArtifactStore,
    scratch: Path,
    input_reference: ArtifactRef,
    *,
    scope: Literal["payload", "receipt"],
    event: str,
) -> QualificationCheck:
    from wikivector.storage.manifests import reconcile_inventory, stage_key

    label = f"{scope}-{event}"
    source = scratch / f"{label}.bin"
    payload = f"WikiVector mount qualification payload: {label}\n".encode()
    source.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    output = ArtifactRef(
        path=content_key(digest),
        sha256=digest,
        size_bytes=len(payload),
        media_type="application/octet-stream",
    )
    receipt = StageReceipt.create(
        stage="export",
        implementation="wikivector.storage.qualification",
        implementation_version="1",
        configuration_sha256=config_hash({"case": label}),
        inputs=(input_reference,),
        outputs=(output,),
    )
    specification = _Worker(
        operation="attempt",
        store_root=str(store.root),
        source=str(source),
        artifact=output,
        receipt=receipt,
        kill_event=event,
        kill_scope=scope,
    )
    result = _run_worker(specification)
    if result.returncode != -signal.SIGKILL:
        raise RuntimeError(
            f"worker did not reach SIGKILL boundary: {result.returncode}; {result.stderr[-600:]}"
        )
    before = reconcile_inventory(store)
    if not before.ok:
        raise RuntimeError("inventory did not reconcile after process interruption")
    accepted_before_retry = stage_key(receipt) in store.list_keys()
    expected_accepted = scope == "receipt" and event in {"after_link", "after_directory_fsync"}
    if accepted_before_retry != expected_accepted:
        raise RuntimeError("receipt acceptance differs from the observed publication boundary")
    retry = _Worker(
        operation="attempt",
        store_root=str(store.root),
        source=str(source),
        artifact=output,
        receipt=receipt,
    )
    for _ in range(2):
        resumed = _run_worker(retry)
        if resumed.returncode != 0:
            raise RuntimeError(f"retry failed: {resumed.returncode}; {resumed.stderr[-600:]}")
    after = reconcile_inventory(store)
    if not after.ok or store.list_keys().count(stage_key(receipt)) != 1:
        raise RuntimeError("retry did not leave exactly one valid accepted stage receipt")
    stored = StageReceipt.model_validate_json(store.read_key(stage_key(receipt)))
    if stored != receipt or store.read_bytes(output) != payload:
        raise RuntimeError("retry changed committed receipt or payload bytes")
    return QualificationCheck(
        name=label,
        status="pass",
        message=(
            "SIGKILL left a complete receipt with an uncertain acknowledgement; retries verified it."
            if expected_accepted
            else "SIGKILL left no accepted receipt; retries accepted exactly one verified output."
        ),
        counts=_counts(
            accepted_before_retry=int(accepted_before_retry),
            accepted_after_retry=1,
            unreferenced_after_kill=len(before.unreferenced),
            temporary_after_kill=len(before.temporary),
        ),
    )


def _race_case(
    store: FilesystemArtifactStore, scratch: Path, *, identical: bool
) -> QualificationCheck:
    label = "identical" if identical else "conflicting"
    key = f"qualification/races/{label}.bin"
    payloads = (b"writer-alpha", b"writer-alpha" if identical else b"writer-bravo")
    processes: list[subprocess.Popen[str]] = []
    ready_descriptors: list[int] = []
    go_descriptors: list[int] = []
    references: list[ArtifactRef] = []
    deadline = time.monotonic() + 20
    try:
        for index, payload in enumerate(payloads):
            source = scratch / f"race-{label}-{index}.bin"
            source.write_bytes(payload)
            artifact = ArtifactRef(
                path=key, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload)
            )
            references.append(artifact)
            ready_read, ready_write = os.pipe()
            go_read, go_write = os.pipe()
            try:
                process = subprocess.Popen(
                    _worker_command(
                        _Worker(
                            operation="race",
                            store_root=str(store.root),
                            source=str(source),
                            artifact=artifact,
                            ready_fd=ready_write,
                            go_fd=go_read,
                        )
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    pass_fds=(ready_write, go_read),
                )
            except BaseException:
                os.close(ready_read)
                os.close(go_write)
                raise
            finally:
                os.close(ready_write)
                os.close(go_read)
            processes.append(process)
            ready_descriptors.append(ready_read)
            go_descriptors.append(go_write)
        with selectors.DefaultSelector() as selector:
            for descriptor in ready_descriptors:
                selector.register(descriptor, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "concurrent publishers did not reach the publication barrier"
                    )
                for selected, _ in selector.select(timeout=remaining):
                    if os.read(selected.fd, 1) != b"R":
                        raise RuntimeError(
                            "concurrent publisher exited before its publication barrier"
                        )
                    selector.unregister(selected.fd)
        for descriptor in go_descriptors:
            os.write(descriptor, b"G")
        returncodes: list[int] = []
        for process in processes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("concurrent publishers exceeded their 20-second deadline")
            _, error = process.communicate(timeout=remaining)
            if process.returncode not in {0, 3}:
                raise RuntimeError(f"concurrent publisher failed: {error[-600:]}")
            returncodes.append(process.returncode)
        expected = [0, 0] if identical else [0, 3]
        if sorted(returncodes) != expected:
            raise RuntimeError("concurrent publication accepted the wrong number of writers")
        accepted = next(
            reference for reference, code in zip(references, returncodes, strict=True) if code == 0
        )
        value = store.read_bytes(accepted)
        if value not in payloads or store.list_keys().count(key) != 1:
            raise RuntimeError("concurrent publication lost or duplicated its immutable result")
        return QualificationCheck(
            name=f"concurrent-{label}-writers",
            status="pass",
            message="Both writers reached the verified-file barrier before competing for one immutable key.",
            counts=_counts(
                accepted_writers=returncodes.count(0),
                rejected_conflicts=returncodes.count(3),
                final_keys=1,
            ),
        )
    finally:
        for descriptor in (*ready_descriptors, *go_descriptors):
            os.close(descriptor)
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)


def _cache_case(store: FilesystemArtifactStore, scratch: Path) -> QualificationCheck:
    first = publish_bytes(store, b"cache111", media_type="application/octet-stream")
    second = publish_bytes(store, b"cache222", media_type="application/octet-stream")
    cache = BoundedArtifactCache(store, scratch / "bounded-cache", max_bytes=8)
    with cache.materialize(first) as old:
        if old.read_bytes() != b"cache111":
            raise RuntimeError("cache read differs from its artifact")
    with cache.materialize(second) as new:
        if old.exists() or new.read_bytes() != b"cache222":
            raise RuntimeError("cache did not evict the old object under its byte budget")
        total = sum(
            path.stat().st_size
            for path in cache.root.rglob("*")
            if path.is_file() and path.name != ".wv-cache.lock"
        )
        if total > cache.max_bytes:
            raise RuntimeError("cache payloads exceed the configured byte budget")
    store.verify(first)
    return QualificationCheck(
        name="bounded-cache",
        status="pass",
        message="Verified reads and eviction respected the SSD-cache payload budget; durable bytes remained intact.",
        counts=_counts(cache_max_bytes=8, cached_bytes=total),
    )


def qualify_storage(
    artifact_root: Path,
    cache_root: Path,
    *,
    require_network_mount: bool = True,
    examples_root: Path = Path("examples"),
) -> QualificationReport:
    """Run isolated mount and storage checks, retaining all interruption evidence."""
    qualification_id = uuid.uuid4().hex
    artifact_root = Path(os.path.abspath(artifact_root))
    cache_root = Path(os.path.abspath(cache_root))
    output = artifact_root / "phase3-qualification" / qualification_id
    scratch = cache_root / "phase3-qualification" / qualification_id
    store_root = output / "store"
    checks: list[QualificationCheck] = []
    target: FilesystemObservation | None = None
    cache_mount: FilesystemObservation | None = None
    oracle_reference: ArtifactRef | None = None

    def report() -> QualificationReport:
        versions: list[PackageVersion] = []
        for package in ("numpy", "pyarrow", "pydantic"):
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "not-installed"
            versions.append(PackageVersion(name=package, version=version))
        versions.append(PackageVersion(name="wikivector", version=__version__))
        successful = bool(checks) and all(check.status != "fail" for check in checks)
        return QualificationReport(
            qualification_id=qualification_id,
            recorded_at=datetime.now(UTC),
            status="pass" if successful else "fail",
            require_network_mount=require_network_mount,
            network_mount_qualified=bool(
                successful and target is not None and target.mount.filesystem in {"nfs", "nfs4"}
            ),
            artifact_root=str(artifact_root),
            cache_root=str(cache_root),
            output_root=str(output),
            store_root=str(store_root),
            scratch_root=str(scratch),
            target_filesystem=target,
            cache_filesystem=cache_mount,
            checks=tuple(checks),
            oracle_release=oracle_reference,
            python_version=platform.python_version(),
            platform=platform.platform(),
            versions=tuple(versions),
            image_id=os.environ.get("WV_IMAGE_ID") or None,
            image_digest=os.environ.get("WV_IMAGE_DIGEST") or None,
            source_revision=os.environ.get("WV_SOURCE_REVISION") or None,
            dependency_lock_sha256=os.environ.get("WV_LOCK_SHA256") or None,
        )

    def execute(name: str, operation: Callable[[], QualificationCheck]) -> None:
        try:
            checks.append(operation())
        except Exception as error:
            checks.append(
                QualificationCheck(
                    name=name, status="fail", message=f"{type(error).__name__}: {str(error)[:1000]}"
                )
            )

    try:
        if artifact_root.is_relative_to(cache_root) or cache_root.is_relative_to(artifact_root):
            raise ValueError("artifact and cache roots must not overlap")
        check_no_symlink_components(cache_root)
        store = FilesystemArtifactStore(store_root)
        scratch.mkdir(parents=True, exist_ok=False)
        target = observe_filesystem(store_root)
        cache_mount = observe_filesystem(scratch)
    except Exception as error:
        checks.append(
            QualificationCheck(
                name="filesystem-preflight",
                status="fail",
                message=f"{type(error).__name__}: {error}",
            )
        )
        return report()
    target_is_nfs = target.mount.filesystem in {"nfs", "nfs4"}
    checks.append(
        QualificationCheck(
            name="target-mount",
            status="pass" if target_is_nfs or not require_network_mount else "fail",
            message=(
                f"Observed {target.mount.filesystem} at {target.mount.mount_point}; "
                + (
                    "NFS mount selected."
                    if target_is_nfs
                    else "local-only qualification; this is not an NFS/Lambda Filesystem pass."
                )
            ),
        )
    )
    local_cache = (
        not cache_mount.is_network and cache_mount.mount.filesystem in _LOCAL_CACHE_FILESYSTEMS
    )
    distinct_mount = target.mount.mount_id != cache_mount.mount.mount_id
    if target_is_nfs:
        local_cache = local_cache and distinct_mount and target.st_dev != cache_mount.st_dev
    checks.append(
        QualificationCheck(
            name="cache-mount",
            status="pass" if local_cache else "fail",
            message=(
                f"Observed {cache_mount.mount.filesystem} at {cache_mount.mount.mount_point}. "
                + (
                    "Cache uses a recognized local filesystem; SSD hardware remains a host deployment assertion."
                    if local_cache
                    else "Cache must use a recognized non-network filesystem, separate from the NFS target mount."
                )
            ),
        )
    )
    if any(check.status == "fail" for check in checks):
        return report()
    try:
        input_reference = publish_bytes(
            store, b"WikiVector qualification input\n", media_type="application/octet-stream"
        )
    except Exception as error:
        checks.append(
            QualificationCheck(
                name="initial-publication",
                status="fail",
                message=f"{type(error).__name__}: {error}",
            )
        )
        return report()
    scopes: tuple[Literal["payload", "receipt"], ...] = ("payload", "receipt")
    for scope in scopes:
        for event in FAULT_EVENTS:
            execute(
                f"{scope}-{event}",
                partial(
                    _interruption_case, store, scratch, input_reference, scope=scope, event=event
                ),
            )
    for identical in (False, True):
        execute(
            "concurrent-writers",
            partial(_race_case, store, scratch, identical=identical),
        )

    def cross_device() -> QualificationCheck:
        source = scratch / "cross-filesystem.bin"
        data = b"Target-side publication keeps the scratch source intact.\n"
        source.write_bytes(data)
        reference = publish_file(store, source)
        if source.read_bytes() != data or store.read_bytes(reference) != data:
            raise RuntimeError("cross-filesystem copy changed source or destination bytes")
        distinct = source.stat().st_dev != store.root.stat().st_dev
        return QualificationCheck(
            name="cross-filesystem-copy",
            status="pass" if distinct else "fail" if target_is_nfs else "skip",
            message="Copied and verified from a different device; source retained."
            if distinct
            else "Scratch and target have the same st_dev; real cross-device copy was not exercised.",
            counts=_counts(distinct_devices=int(distinct)),
        )

    execute("cross-filesystem-copy", cross_device)
    execute("bounded-cache", lambda: _cache_case(store, scratch))

    def oracle() -> QualificationCheck:
        nonlocal oracle_reference
        import numpy as np

        from wikivector.config import load_record
        from wikivector.storage.demo import StorageOracle, prepare_oracle_inputs
        from wikivector.storage.importer import publish_passage_run
        from wikivector.storage.manifests import ReleaseReader

        manual = load_record(examples_root / "phase3/storage_oracle.json", StorageOracle)
        run, vectors, ids, embedding = prepare_oracle_inputs(
            examples_root, scratch / "oracle-inputs"
        )
        result = publish_passage_run(
            store,
            run_root=run,
            vectors_path=vectors,
            vector_ids_path=ids,
            embedding=embedding,
            partition_rows=2,
            scratch_root=scratch / "oracle-work",
        )
        oracle_reference = result.release
        reader = ReleaseReader(FilesystemArtifactStore(store.root))
        verified = reader.verify(result.release)
        rows = tuple(reader.iter_rows(result.release))
        if len(rows) != 6 or len(rows) != len(manual.rows):
            raise RuntimeError("oracle row count is not the reviewed six-row fixture")
        for index, (actual, expected) in enumerate(zip(rows, manual.rows, strict=True)):
            if (
                actual.global_row_index != index
                or actual.passage.passage_id != expected.passage_id
                or actual.source_revision.revision_id != actual.passage.revision_id
            ):
                raise RuntimeError(
                    "independent reader did not preserve passage/revision row alignment"
                )
            if not np.array_equal(actual.vector, np.asarray(expected.vector, dtype=np.float32)):
                raise RuntimeError("independent reader vector differs from the handwritten oracle")
        repeated = publish_passage_run(
            store,
            run_root=run,
            vectors_path=vectors,
            vector_ids_path=ids,
            embedding=embedding,
            partition_rows=2,
            scratch_root=scratch / "oracle-work",
        )
        if repeated != result:
            raise RuntimeError("repeated oracle publication changed the accepted release")
        return QualificationCheck(
            name="independent-oracle-reader",
            status="pass",
            message="Six handwritten vectors resolve to the reviewed passage and source revision across three partitions; repeat publication is identical.",
            counts=_counts(
                vector_rows=verified.vector_rows,
                source_revisions=verified.source_revisions,
                embedding_shards=verified.embedding_shards,
                accepted_stages=verified.accepted_stages,
            ),
        )

    execute("independent-oracle-reader", oracle)

    def inventory() -> QualificationCheck:
        from wikivector.storage.manifests import reconcile_inventory

        result = reconcile_inventory(store)
        if not result.ok or result.missing or result.corrupt:
            raise RuntimeError("final inventory contains missing or corrupt committed artifacts")
        return QualificationCheck(
            name="final-inventory",
            status="pass",
            message="Accepted manifests reconcile; interrupted temporary files and unreferenced objects remain separate and retained for inspection.",
            counts=_counts(
                accepted_stages=result.accepted_stages,
                releases=result.releases,
                files=result.total_files,
                reachable=len(result.reachable),
                unreferenced=len(result.unreferenced),
                temporary=len(result.temporary),
            ),
        )

    execute("final-inventory", inventory)
    return report()


def _main(argv: Sequence[str]) -> int:
    if len(argv) != 2 or argv[0] != "--worker":
        raise ValueError("qualification workers are internal; use wikivector storage qualify")
    return _execute_worker(_Worker.model_validate_json(argv[1]))


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
