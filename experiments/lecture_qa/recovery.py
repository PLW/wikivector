"""Explicit offline release of acknowledged failed attempts for a later rebuild."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .common import file_sha256, fingerprint, read_json, read_jsonl, write_bytes
from .generate import _prepared_corpus, _saved_job, request_payload, teacher_settings


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def archive_failed_jobs(config: dict, generation_dir: Path, *, error_codes: list[str]) -> dict:
    """Preserve failed evidence before releasing only explicitly selected reservations.

    Run with no generator process active. No HTTP request or automatic retry occurs.
    Ambiguous, pending, incomplete and successful outcomes are never released.
    """
    codes = set(error_codes)
    if not codes or any(not isinstance(code, str) or not code.strip() for code in codes):
        raise ValueError("Supply explicit nonempty provider error codes to recover")
    generation = Path(generation_dir).resolve()
    saved = read_json(generation / "configuration.json")
    identity = saved.get("identity")
    if identity != fingerprint({key: value for key, value in saved.items() if key != "identity"}):
        raise ValueError("Generation configuration identity differs")
    if not saved.get("generation_policy", {}).get("single_submission_per_passage"):
        raise ValueError("This recovery command requires a full-build single-submission policy")
    corpus = _prepared_corpus(Path(config["output_dir"]))
    if file_sha256(corpus) != saved["corpus_sha256"] or config["qa"] != saved["qa"]:
        raise ValueError("Prepared corpus or QA policy differs from the generation")
    settings = teacher_settings({"teacher": saved["teacher"]})
    passages = {row["passage_id"]: row for row in read_jsonl(corpus)}
    selected = saved["selected_passage_ids"]
    if len(set(selected)) != len(selected) or not set(selected) <= passages.keys():
        raise ValueError("Generation selects duplicate or unavailable passages")
    candidates, retained = [], []
    for source_id in selected:
        name = fingerprint(source_id) + ".json"
        path = generation / "jobs" / name
        if not path.exists():
            continue
        job = _saved_job(
            path, source_id, fingerprint(request_payload(passages[source_id], settings))
        )
        response = job.get("provider_response")
        error = response.get("error") if isinstance(response, dict) else None
        response_id = job.get("response_id")
        if (
            isinstance(response, dict)
            and response.get("status") == "failed"
            and isinstance(error, dict)
            and error.get("code") in codes
            and isinstance(response_id, str)
            and re.fullmatch(r"[A-Za-z0-9_-]+", response_id)
            and not (generation / "responses" / name).exists()
        ):
            destination = (
                generation / "attempts" / path.stem / (job["provider_response_sha256"] + ".json")
            )
            candidates.append((path, destination, job, file_sha256(path), path.read_bytes()))
        else:
            retained.append(source_id)
    # Validate every selected artifact before releasing any reservations. An
    # identical archive may already exist after an interrupted earlier command.
    for _, destination, _, _, payload in candidates:
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError(f"Different archived attempt already exists: {destination}")
    released = []
    for path, destination, job, checksum, payload in candidates:
        if file_sha256(path) != checksum:
            raise ValueError("Job changed during recovery; stop the generator before recovery")
        write_bytes(destination, payload)
        # The file contents are synced by write_bytes. Persist its directory
        # entry and the newly created attempts hierarchy before removing the
        # active job, so a host crash cannot lose both copies of this attempt.
        for directory in (destination.parent, destination.parent.parent, generation):
            _sync_directory(directory)
        if file_sha256(path) != checksum:
            raise ValueError("Job changed during recovery; its reservation was retained")
        path.unlink()
        _sync_directory(path.parent)
        released.append(
            {
                "passage_id": job["passage_id"],
                "response_id": job["response_id"],
                "archive": str(destination),
            }
        )
    return {
        "operation": "release-failed-qa-attempts",
        "generation_identity": identity,
        "output": str(generation),
        "error_codes": sorted(codes),
        "released_attempts": released,
        "released_count": len(released),
        "retained_job_count": len(retained),
        "note": "No API calls made. Failed evidence is archived; the next explicit build may submit a new attempt for released sources. Successful and uncertain outcomes were retained.",
    }
