from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import reconcile_inventory
from wikivector.storage.qualification import (
    FAULT_EVENTS,
    SCOPE,
    FilesystemObservation,
    MountRecord,
    QualificationReport,
    observe_filesystem,
    parse_mountinfo,
    qualify_storage,
)


def test_mountinfo_preserves_bind_root_and_decodes_kernel_escapes() -> None:
    mounts = parse_mountinfo(
        "24 1 8:1 / / rw,relatime - ext4 /dev/root rw\n"
        "51 24 0:47 /volume\\040name/subdir /data/artifacts rw,relatime shared:7 "
        "- nfs4 10.0.0.1:/export\\040name rw,vers=4.1\n"
        "52 24 8:1 /ssd/cache /data/cache rw,relatime - ext4 /dev/root rw\n"
    )
    assert len(mounts) == 3
    assert mounts[1].filesystem == "nfs4"
    assert mounts[1].root == "/volume name/subdir"
    assert mounts[1].mount_point == "/data/artifacts"
    assert mounts[1].source == "10.0.0.1:/export name"
    assert mounts[2].root == "/ssd/cache"
    assert mounts[2].mount_point == "/data/cache"


@pytest.mark.parametrize("text", ["", "not mountinfo", "1 2 0:1 / / rw - ext4"])
def test_invalid_mountinfo_is_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_mountinfo(text)


def test_observation_uses_longest_visible_mount_with_actual_device(tmp_path: Path) -> None:
    directory = tmp_path / "selected" / "child"
    directory.mkdir(parents=True)
    device = directory.stat().st_dev
    major_minor = f"{os.major(device)}:{os.minor(device)}"
    manifest = tmp_path / "mountinfo"
    manifest.write_text(
        f"1 0 {major_minor} / / rw - ext4 /dev/root rw\n"
        f"2 1 {major_minor} /archive/bound {tmp_path}/selected rw - nfs4 host:/export rw\n"
        f"3 1 999:999 /other {directory} rw - tmpfs none rw\n"
    )
    observed = observe_filesystem(directory, mountinfo_path=manifest)
    assert observed.mount.mount_id == 2
    assert observed.mount.root == "/archive/bound"
    assert observed.st_dev == device
    assert observed.is_network


def test_observation_does_not_guess_when_device_is_unmatched(tmp_path: Path) -> None:
    manifest = tmp_path / "mountinfo"
    manifest.write_text("1 0 999:999 / / rw - ext4 /dev/root rw\n")
    with pytest.raises(ValueError, match="device"):
        observe_filesystem(tmp_path, mountinfo_path=manifest)


def test_default_local_mount_attempt_returns_failed_report_before_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("a failed network precondition launched subprocess work")

    monkeypatch.setattr("wikivector.storage.qualification._run_worker", forbidden)
    result = qualify_storage(tmp_path / "artifacts", tmp_path / "cache")
    assert result.status == "fail"
    assert not result.network_mount_qualified
    assert result.require_network_mount
    assert result.scope == SCOPE
    assert any(check.status == "fail" for check in result.checks)
    assert result.oracle_release is None


def test_overlapping_roots_are_rejected_without_writing(tmp_path: Path) -> None:
    artifact = tmp_path / "archive"
    result = qualify_storage(artifact, artifact / "cache", require_network_mount=False)
    assert result.status == "fail"
    assert "overlap" in result.checks[0].message
    assert not artifact.exists()


def test_cache_root_symlink_is_rejected_before_creating_evidence(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    cache = tmp_path / "cache"
    cache.symlink_to(outside, target_is_directory=True)
    result = qualify_storage(tmp_path / "archive", cache, require_network_mount=False)
    assert result.status == "fail"
    assert "symlink" in result.checks[0].message
    assert list(outside.iterdir()) == []
    assert not (tmp_path / "archive").exists()


def test_network_cache_is_rejected_even_with_network_artifact_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def network_observation(path: Path) -> FilesystemObservation:
        return FilesystemObservation(
            path=str(path),
            st_dev=123,
            mount=MountRecord(
                mount_id=4,
                parent_id=1,
                major_minor="0:123",
                root="/",
                mount_point=str(tmp_path),
                filesystem="nfs4",
                source="fixture.invalid:/export",
                mount_options=("rw",),
            ),
            is_network=True,
        )

    monkeypatch.setattr("wikivector.storage.qualification.observe_filesystem", network_observation)
    result = qualify_storage(tmp_path / "archive", tmp_path / "cache")
    assert result.status == "fail"
    assert not result.network_mount_qualified
    checks = {check.name: check for check in result.checks}
    assert checks["target-mount"].status == "pass"
    assert checks["cache-mount"].status == "fail"


@pytest.mark.fault
def test_local_qualification_exercises_real_sigkill_races_and_oracle(tmp_path: Path) -> None:
    result = qualify_storage(
        tmp_path / "archive", tmp_path / "ssd-cache", require_network_mount=False
    )
    assert result.status == "pass", result.model_dump_json(indent=2)
    assert not result.network_mount_qualified
    assert result.scope == SCOPE
    checks = {check.name: check for check in result.checks}
    for scope in ("payload", "receipt"):
        for event in FAULT_EVENTS:
            check = checks[f"{scope}-{event}"]
            assert check.status == "pass"
            counts = {count.name: count.value for count in check.counts}
            expected = scope == "receipt" and event in {"after_link", "after_directory_fsync"}
            assert counts["accepted_before_retry"] == int(expected)
            assert counts["accepted_after_retry"] == 1
    for name in (
        "concurrent-conflicting-writers",
        "concurrent-identical-writers",
        "bounded-cache",
        "independent-oracle-reader",
        "final-inventory",
    ):
        assert checks[name].status == "pass"
    assert result.oracle_release is not None
    assert Path(result.output_root).is_dir()
    assert Path(result.scratch_root).is_dir()
    inventory = reconcile_inventory(FilesystemArtifactStore(Path(result.store_root)))
    assert inventory.ok
    assert inventory.accepted_stages == 11
    assert inventory.releases == 1
    assert inventory.temporary
    assert inventory.unreferenced
    assert not inventory.corrupt
    assert not inventory.missing
    assert QualificationReport.model_validate_json(result.model_dump_json()) == result
    payload = result.model_dump()
    payload["unsupported"] = True
    with pytest.raises(ValidationError):
        QualificationReport.model_validate(payload)
