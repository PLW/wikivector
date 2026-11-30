"""Exercise the storage/bootstrap contract without Docker, credentials or network."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def staged_checkout(tmp_path: Path) -> Path:
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    (checkout / "deploy").mkdir()
    for name in ("common.sh", "01_init_environment.sh"):
        shutil.copy2(REPO / "scripts" / name, checkout / "scripts" / name)
    return checkout


def run_init(
    checkout: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(checkout / "scripts" / "01_init_environment.sh"), *args],
        cwd=checkout.parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )


def test_ci_init_preserves_existing_credentials_and_uses_private_file(
    staged_checkout: Path, tmp_path: Path
) -> None:
    args = ("--target", "a10", "--scratch", str(tmp_path / "ci"))
    first = run_init(staged_checkout, *args)
    assert first.returncode == 0, first.stderr
    env_file = staged_checkout / "deploy" / "a10.env"
    original = env_file.read_bytes()
    values = dict(
        line.split("=", 1)
        for line in original.decode().splitlines()
        if line and not line.startswith("#")
    )
    assert env_file.stat().st_mode & 0o777 == 0o600
    assert values["WV_STORAGE_MODE"] == "scratch-ci"
    assert re.fullmatch(r"[a-f0-9]{64}", values["WV_POSTGRES_PASSWORD"])
    assert values["WV_POSTGRES_PASSWORD"] not in first.stdout + first.stderr
    for name in ("WV_ARTIFACT_HOST_PATH", "WV_CACHE_HOST_PATH", "WV_REPORT_HOST_PATH"):
        assert Path(values[name]).is_dir()
    second = run_init(staged_checkout, *args)
    assert second.returncode == 0, second.stderr
    assert env_file.read_bytes() == original


def test_persistent_init_rejects_an_ordinary_disk_without_creating_artifact_root(
    staged_checkout: Path, tmp_path: Path
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    findmnt = fake_bin / "findmnt"
    findmnt.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' \'{"filesystems":[{"target":"/","fstype":"ext4","source":"test"}]}\'\n'
    )
    findmnt.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    artifact = tmp_path / "missing" / "artifacts"
    result = run_init(
        staged_checkout,
        "--target",
        "a10",
        "--artifact-root",
        str(artifact),
        env=env,
    )
    assert result.returncode != 0
    assert "attached Lambda NFS Filesystem" in result.stderr
    assert not artifact.exists()
    assert not (staged_checkout / "deploy" / "a10.env").exists()


def test_production_cannot_use_ci_scratch_mode(staged_checkout: Path, tmp_path: Path) -> None:
    result = run_init(staged_checkout, "--target", "h100", "--scratch", str(tmp_path / "ci"))
    assert result.returncode != 0
    assert "production requires persistent storage" in result.stderr
    assert not (staged_checkout / "deploy" / "h100.env").exists()


def test_relative_scratch_path_is_rejected(staged_checkout: Path) -> None:
    result = run_init(staged_checkout, "--target", "a10", "--scratch", "relative-path")
    assert result.returncode != 0
    assert "Expected an absolute path" in result.stderr
    assert not (staged_checkout / "deploy" / "a10.env").exists()


@pytest.mark.parametrize("target", ["a10", "h100"])
def test_external_copy_allows_local_paths_without_probing_nfs(
    staged_checkout: Path, tmp_path: Path, target: str
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "findmnt-was-called"
    findmnt = fake_bin / "findmnt"
    findmnt.write_text(f'#!/bin/sh\ntouch "{marker}"\nexit 97\n')
    findmnt.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    artifact = tmp_path / "ordinary-disk" / "artifacts"
    args = ("--target", target, "--storage-mode", "external-copy", "--artifact-root", str(artifact))
    first = run_init(staged_checkout, *args, env=env)
    assert first.returncode == 0, first.stderr
    assert artifact.is_dir()
    assert not marker.exists()
    assert "External durability is unverified" in first.stdout
    env_file = staged_checkout / "deploy" / f"{target}.env"
    original = env_file.read_bytes()
    assert b"WV_STORAGE_MODE=external-copy\n" in original
    second = run_init(staged_checkout, *args, env=env)
    assert second.returncode == 0, second.stderr
    assert "saved storage mode: external-copy" in second.stdout
    assert env_file.read_bytes() == original
    assert not marker.exists()


def test_rerun_mode_conflict_preserves_existing_settings(
    staged_checkout: Path, tmp_path: Path
) -> None:
    artifact = tmp_path / "artifacts"
    initial = run_init(
        staged_checkout, "--storage-mode", "external-copy", "--artifact-root", str(artifact)
    )
    assert initial.returncode == 0, initial.stderr
    env_file = staged_checkout / "deploy" / "a10.env"
    original = env_file.read_bytes()
    conflict = run_init(staged_checkout, "--artifact-root", str(artifact))
    assert conflict.returncode != 0
    assert "conflicts with the requested storage mode/path" in conflict.stderr
    assert "WV_STORAGE_MODE" in conflict.stderr
    assert env_file.read_bytes() == original


@pytest.mark.parametrize("changed_option", ["--artifact-root", "--state-root"])
def test_rerun_path_conflict_preserves_existing_settings(
    staged_checkout: Path, tmp_path: Path, changed_option: str
) -> None:
    artifact = tmp_path / "artifacts"
    initial = run_init(
        staged_checkout, "--storage-mode", "external-copy", "--artifact-root", str(artifact)
    )
    assert initial.returncode == 0, initial.stderr
    env_file = staged_checkout / "deploy" / "a10.env"
    original = env_file.read_bytes()
    changed = tmp_path / "different"
    conflict = run_init(
        staged_checkout, "--storage-mode", "external-copy", changed_option, str(changed)
    )
    assert conflict.returncode != 0
    assert "conflicts with the requested storage mode/path" in conflict.stderr
    assert env_file.read_bytes() == original
    assert not changed.exists()


def test_plain_rerun_reports_saved_mode(staged_checkout: Path, tmp_path: Path) -> None:
    initial = run_init(
        staged_checkout,
        "--storage-mode",
        "external-copy",
        "--artifact-root",
        str(tmp_path / "artifacts"),
    )
    assert initial.returncode == 0, initial.stderr
    result = run_init(staged_checkout)
    assert result.returncode == 0, result.stderr
    assert "saved storage mode: external-copy" in result.stdout


@pytest.mark.parametrize("mode", ["s3", "unknown"])
def test_unknown_storage_mode_fails_without_creating_paths(
    staged_checkout: Path, tmp_path: Path, mode: str
) -> None:
    artifact = tmp_path / "artifacts"
    result = run_init(staged_checkout, "--storage-mode", mode, "--artifact-root", str(artifact))
    assert result.returncode != 0
    assert "--storage-mode must be" in result.stderr
    assert not artifact.exists()
    assert not (staged_checkout / "deploy" / "a10.env").exists()


def test_external_copy_cannot_be_combined_with_ci_scratch(
    staged_checkout: Path, tmp_path: Path
) -> None:
    result = run_init(
        staged_checkout, "--storage-mode", "external-copy", "--scratch", str(tmp_path / "scratch")
    )
    assert result.returncode != 0
    assert "cannot be combined" in result.stderr
    assert not (staged_checkout / "deploy" / "a10.env").exists()
