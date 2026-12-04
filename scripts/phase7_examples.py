#!/usr/bin/env python3
"""Check frozen catalog/job records and a controlled worker selection offline.

--write updates generated records and schemas after review. The handwritten
expectations and earlier phase fixture inputs are never regenerated here.
The fake queue establishes record/plumbing behavior only; real PostgreSQL
locking, lease fencing, commit recovery and SIGKILL gates run separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel

from wikivector.catalog.records import (
    ActiveRelease,
    CatalogRelease,
    CatalogSchemaStatus,
    RegisteredRelease,
)
from wikivector.config import load_record
from wikivector.contracts import SourceSnapshot
from wikivector.jobs.artifacts import load_job_input, verify_candidate
from wikivector.jobs.records import (
    CandidateOutput,
    JobClaim,
    JobCompletion,
    JobOptions,
    JobSnapshot,
    PreparedJobQuery,
    ReleaseSelector,
    SelectionJobRequest,
)
from wikivector.jobs.worker import SelectionWorker, WorkerOptions, WorkerOutcome
from wikivector.selection.reference import reference_select

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/phase7"
SCHEMAS = ROOT / "schemas/phase7"
MIGRATION = ROOT / "src/wikivector/catalog/migrations/0001_catalog.sql"
MODELS: tuple[type[BaseModel], ...] = (
    CatalogRelease,
    RegisteredRelease,
    ActiveRelease,
    CatalogSchemaStatus,
    PreparedJobQuery,
    ReleaseSelector,
    JobOptions,
    SelectionJobRequest,
    JobSnapshot,
    JobClaim,
    JobCompletion,
    CandidateOutput,
    WorkerOptions,
    WorkerOutcome,
)


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def input_paths() -> tuple[Path, ...]:
    snapshot = load_record(ROOT / "examples/phase2/source_snapshot.json", SourceSnapshot)
    return (
        EXAMPLES / "expected.json",
        MIGRATION,
        ROOT / "examples/phase2/attention.chunked.json",
        ROOT / "examples/phase2/harbor.chunked.json",
        ROOT / "examples/phase2/source_snapshot.json",
        ROOT / "examples/phase2" / snapshot.dump.path,
        ROOT / "examples/phase3/storage_oracle.json",
        ROOT / "examples/phase4/storage-query.json",
        ROOT / "examples/phase4/storage-query-vectors.npy",
    )


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def build_examples() -> dict[Path, bytes]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.job_fixtures import NOW, FakeQueue, job_artifacts

    expected = json.loads((EXAMPLES / "expected.json").read_bytes())
    generated = {
        SCHEMAS / f"{model.__name__}.schema.json": _json(model.model_json_schema())
        for model in MODELS
    }
    # Only historical reviewed fixture generation pins this version. Runtime
    # publication always records the actual executing package version.
    with (
        tempfile.TemporaryDirectory(prefix="wikivector-phase7-examples-") as temporary,
        patch("wikivector.storage.demo.__version__", "0.8.0"),
    ):
        artifacts = job_artifacts(Path(temporary), key="phase7-reviewed-selection")
        data = load_job_input(artifacts.source_store, artifacts.result_store, artifacts.job)
        reference = reference_select(data)
        observed = [
            {
                "passage_id": member.passage_id,
                "best_phrase_id": member.best_phrase_id,
                "best_score": member.best_score,
            }
            for member in reference.members
        ]
        if observed != expected["selected"]:
            raise ValueError("reviewed handwritten membership or qualifying evidence changed")
        if reference.coverage.total_rows != expected["passage_rows"]:
            raise ValueError("reviewed eligible corpus coverage changed")
        if list(artifacts.prepared.phrase_ids) != expected["phrase_ids"]:
            raise ValueError("reviewed phrase vector alignment changed")
        if [phrase.threshold for phrase in artifacts.prepared.query.phrases] != expected[
            "thresholds"
        ]:
            raise ValueError("reviewed phrase thresholds changed")

        queue = FakeQueue(artifacts.job)
        options = WorkerOptions(lease_seconds=60.0, heartbeat_seconds=10.0, maximum_rows=1000)
        worker = SelectionWorker(
            queue, artifacts.source_store, artifacts.result_store, options=options
        )
        claims: list[JobClaim] = []

        def capture(boundary: str, claim: JobClaim) -> None:
            if boundary == "before_output":
                claims.append(claim)

        outcome = worker.run_once("phase7-reviewed-worker", fault_hook=capture)
        if outcome.status != "completed" or outcome.job is None or outcome.job.output is None:
            raise ValueError("reviewed fake-queue worker did not complete")
        if len(claims) != 1 or queue.accepted_count != expected["accepted_completions"]:
            raise ValueError("reviewed worker claim/acceptance count changed")
        completed = outcome.job
        candidate = completed.output
        assert candidate is not None
        verified = verify_candidate(
            artifacts.result_store, completed, candidate, data, maximum_rows=1000
        )
        if verified.members != reference.members or verified.selection_id != reference.selection_id:
            raise ValueError("verified export differs from independent reference membership")
        before_replay = _files(artifacts.result_store.root)
        replay = worker.run_once("phase7-reviewed-replay-worker")
        if replay.status != expected["replay_status"] or queue.accepted_count != 1:
            raise ValueError("completed fake-queue work was accepted twice")
        if _files(artifacts.result_store.root) != before_replay:
            raise ValueError("idle replay changed committed output files")

        records: tuple[tuple[str, BaseModel], ...] = (
            ("release", artifacts.release),
            (
                "registered-release",
                RegisteredRelease(release=artifacts.release, artifact=artifacts.release_ref),
            ),
            (
                "active-release",
                ActiveRelease(
                    namespace="dev",
                    label="current",
                    release_id=artifacts.release.release_id,
                    generation=1,
                    updated_at=NOW,
                ),
            ),
            (
                "schema-status",
                CatalogSchemaStatus(
                    migration_sha256=hashlib.sha256(MIGRATION.read_bytes()).hexdigest(),
                    server_version=160014,
                    schema_name="wikivector",
                ),
            ),
            ("prepared-query", artifacts.prepared),
            ("active-selector", artifacts.request.release),
            ("immutable-selector", ReleaseSelector(release_id=artifacts.release.release_id)),
            ("job-options", artifacts.request.options),
            ("request", artifacts.request),
            ("queued-job", artifacts.job),
            ("running-job", claims[0].job),
            ("claim", claims[0]),
            ("completed-job", completed),
            ("completion", candidate.completion),
            ("candidate", candidate),
            ("worker-options", options),
            ("worker-outcome", outcome),
            ("idle-outcome", replay),
            ("reference-selection", reference),
            ("selection", verified),
            ("selection-manifest", candidate.completion.export.manifest),
        )
        for name, record in records:
            if type(record).model_validate_json(record.model_dump_json()) != record:
                raise ValueError(f"reviewed {name} record does not round-trip")
            generated[EXAMPLES / f"{name}.json"] = _json(record.model_dump(mode="json"))

    files = {**generated, **{path: path.read_bytes() for path in input_paths()}}
    generated[EXAMPLES / "catalog.json"] = _json(
        {
            "schema_version": 1,
            "schemas": len(MODELS),
            "passages": expected["passage_rows"],
            "phrases": len(expected["phrase_ids"]),
            "selected": len(expected["selected"]),
            "accepted_completions": 1,
            "queue": "tests.job_fixtures.FakeQueue",
            "postgresql_execution": False,
            "postgresql_concurrency_qualified": False,
            "model_execution": False,
            "network_downloads": False,
            "files": [
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for path, raw in sorted(files.items())
            ],
        }
    )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    for path, raw in build_examples().items():
        if arguments.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        elif not path.is_file() or path.read_bytes() != raw:
            raise SystemExit(f"Phase 7 derived example differs; review before regenerating: {path}")
    print(
        f"Phase 7: {len(MODELS)} schemas; 6 stored vectors; 2 exact selected passages; "
        "1 fake-queue acceptance; idle replay verified; no services/models/downloads."
    )


if __name__ == "__main__":
    main()
