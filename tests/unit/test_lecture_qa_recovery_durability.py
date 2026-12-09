"""A failed attempt remains durable before explicit recovery releases its slot."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from experiments.lecture_qa import generate, recovery
from experiments.lecture_qa.common import read_json
from tests.unit.test_lecture_qa_build import full_config
from tests.unit.test_lecture_qa_generate import provider_response


def failed_attempt(tmp_path, monkeypatch):
    config, _ = full_config(tmp_path, count=1, batch=1)
    response = provider_response([], response_id="resp_failed", status="failed")
    response["error"] = {"code": "credit_balance_exhausted", "message": "Saved failure"}
    monkeypatch.setattr(generate, "_http_json", lambda *args, **kwargs: response)
    report = generate.generate_bank(config)
    assert report["errors"] and not report["complete"]
    generation = Path(report["output"])
    job = next((generation / "jobs").glob("*.json"))
    archive = (
        generation / "attempts" / job.stem / (read_json(job)["provider_response_sha256"] + ".json")
    )
    monkeypatch.setattr(generate, "_http_json", lambda *a, **kw: pytest.fail("Recovery made HTTP"))
    return config, generation, job, archive


def test_recovery_syncs_archive_and_ancestors_before_unlink_and_jobs_after(tmp_path, monkeypatch):
    config, generation, job, archive = failed_attempt(tmp_path, monkeypatch)
    payload = job.read_bytes()
    events = []
    directories = {
        "archive-directory": archive.parent,
        "attempts-directory": archive.parent.parent,
        "generation-directory": generation,
        "jobs-directory": job.parent,
    }
    original_fsync = os.fsync
    original_unlink = Path.unlink

    def fsync(descriptor):
        entry = os.fstat(descriptor)
        original_fsync(descriptor)
        if stat.S_ISDIR(entry.st_mode):
            name = next(
                name
                for name, path in directories.items()
                if (path.stat().st_dev, path.stat().st_ino) == (entry.st_dev, entry.st_ino)
            )
            events.append(name)
        else:
            events.append("archive-file")

    def unlink(path, *args, **kwargs):
        if path == job:
            assert archive.read_bytes() == payload
            events.append("release-job")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(Path, "unlink", unlink)
    report = recovery.archive_failed_jobs(
        config, generation, error_codes=["credit_balance_exhausted"]
    )
    assert report["released_count"] == 1 and not job.exists()
    assert events == [
        "archive-file",
        "archive-directory",
        "attempts-directory",
        "generation-directory",
        "release-job",
        "jobs-directory",
    ]


@pytest.mark.parametrize("failed_directory", ["archive", "attempts", "generation"])
def test_archive_directory_sync_failure_preserves_reservation_and_retry_succeeds(
    tmp_path, monkeypatch, failed_directory
):
    config, generation, job, archive = failed_attempt(tmp_path, monkeypatch)
    payload = job.read_bytes()
    failure_path = {
        "archive": archive.parent,
        "attempts": archive.parent.parent,
        "generation": generation,
    }[failed_directory]
    original_sync = recovery._sync_directory

    def fail_sync(path):
        if path == failure_path:
            raise OSError("Directory sync failed")
        original_sync(path)

    monkeypatch.setattr(recovery, "_sync_directory", fail_sync)
    with pytest.raises(OSError, match="Directory sync failed"):
        recovery.archive_failed_jobs(config, generation, error_codes=["credit_balance_exhausted"])
    assert job.read_bytes() == payload
    assert archive.read_bytes() == payload

    # The first command may have published identical archive bytes. A later
    # explicit retry must still sync their directory hierarchy before release.
    monkeypatch.setattr(recovery, "_sync_directory", original_sync)
    report = recovery.archive_failed_jobs(
        config, generation, error_codes=["credit_balance_exhausted"]
    )
    assert report["released_count"] == 1 and not job.exists()
    assert archive.read_bytes() == payload
