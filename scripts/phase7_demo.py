#!/usr/bin/env python3
"""Run and replay one controlled-vector selection using real PostgreSQL.

Explicitly migrate the selected schema first. This demonstration checks it but
never applies migrations, clears a database, changes another run's active label,
downloads a model, or overwrites committed artifact bytes. Its handwritten
vectors establish durable job plumbing, not semantic retrieval quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from wikivector import __version__
from wikivector.catalog.errors import CatalogNotFound
from wikivector.cli import _write_report
from wikivector.config import ConfigError, load_record
from wikivector.contracts import QuerySpec
from wikivector.identity import config_hash
from wikivector.jobs.artifacts import (
    load_job_input,
    publish_catalog_release,
    publish_prepared_query,
    verify_candidate,
)
from wikivector.jobs.cli import catalog_from_arguments
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobOptions, ReleaseSelector, SelectionJobRequest
from wikivector.jobs.worker import SelectionWorker, WorkerOptions
from wikivector.selection.reference import reference_select
from wikivector.storage.base import StorageError
from wikivector.storage.demo import prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import publish_passage_run

ROOT = Path(__file__).resolve().parents[1]


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def run_demo(arguments: argparse.Namespace) -> dict[str, Any]:
    if arguments.schema == "wikivector":
        raise ValueError("demo requires a dedicated schema for its isolated source/results stores")
    output = arguments.output.resolve()
    source_root, result_root = output / "corpus", output / "results"
    if arguments.report is not None:
        report = arguments.report.resolve()
        if any(report.is_relative_to(path.resolve()) for path in (source_root, result_root)):
            raise ValueError("demo reports must be outside the canonical corpus and results stores")
        if arguments.config is not None and report == arguments.config.resolve():
            raise ValueError("demo report must not overwrite its configuration")
    catalog = catalog_from_arguments(arguments)
    schema_status = catalog.check_schema()  # Explicit migration is a separate operator command.
    queue = JobQueue(catalog)
    source = FilesystemArtifactStore(source_root)
    results = FilesystemArtifactStore(result_root)
    with tempfile.TemporaryDirectory(prefix="wikivector-phase7-demo-") as temporary:
        run, vectors, vector_ids, embedding = prepare_oracle_inputs(
            ROOT / "examples", Path(temporary) / "oracle"
        )
        publication = publish_passage_run(
            source,
            run_root=run,
            vectors_path=vectors,
            vector_ids_path=vector_ids,
            embedding=embedding,
            partition_rows=2,
        )
    release, release_ref = publish_catalog_release(source, [publication.release])
    catalog.register_release(release, release_ref)

    # Each output directory owns a separate demo pointer and idempotency key.
    # Reruns reuse this one pointer; a changed fixture requires a fresh run name.
    run_identity = config_hash({"output": str(output)})
    label = f"phase7-demo-{run_identity[:24]}"
    try:
        active = catalog.get_active("dev", label)
    except CatalogNotFound:
        active = catalog.activate("dev", label, release.release_id, expected_generation=0)
    if active.release_id != release.release_id:
        raise ValueError(
            "demo output already pins a different release; choose a fresh --output run directory"
        )

    query = load_record(ROOT / "examples/phase4/storage-query.json", QuerySpec)
    query_vectors = np.load(ROOT / "examples/phase4/storage-query-vectors.npy", allow_pickle=False)
    prepared, prepared_ref = publish_prepared_query(
        results, query, [phrase.phrase_id for phrase in query.phrases], query_vectors
    )
    request = SelectionJobRequest(
        namespace="dev",
        idempotency_key=f"phase7-demo:{output.name[:64]}:{run_identity}",
        release=ReleaseSelector(active_label=label),
        prepared_query=prepared,
        options=JobOptions(passage_block_size=2, phrase_batch_size=1, part_rows=2),
    )
    enqueued = queue.enqueue(request)
    already_completed = enqueued.state == "completed"
    options = WorkerOptions(lease_seconds=60.0, heartbeat_seconds=10.0, maximum_rows=1000)
    worker = SelectionWorker(queue, source, results, options=options)
    outcome = worker.run_once(f"phase7-demo-{run_identity[:24]}", job_id=enqueued.job_id)
    completed = queue.get(enqueued.job_id)
    if completed.state != "completed" or completed.output is None:
        raise ValueError(
            f"demo job is {completed.state}; inspect its status and explicit resume/lease recovery "
            "before rerunning, or choose a fresh --output run directory"
        )
    if outcome.status not in {"completed", "idle"}:
        raise ValueError("demo worker did not return a completed or already-completed outcome")

    data = load_job_input(source, results, completed, maximum_rows=1000)
    reference = reference_select(data)
    selected = verify_candidate(results, completed, completed.output, data, maximum_rows=1000)
    if selected.members != reference.members or selected.selection_id != reference.selection_id:
        raise ValueError("accepted export differs from the independent loop reference")
    expected = json.loads((ROOT / "examples/phase7/expected.json").read_bytes())
    observed = [
        {
            "passage_id": member.passage_id,
            "best_phrase_id": member.best_phrase_id,
            "best_score": member.best_score,
        }
        for member in selected.members
    ]
    if observed != expected["selected"] or selected.coverage.total_rows != expected["passage_rows"]:
        raise ValueError("accepted selection differs from the handwritten six-vector oracle")
    if queue.acceptance_count(completed.job_id) != expected["accepted_completions"]:
        raise ValueError("demo must have exactly one accepted completion")

    source_before, results_before = _files(source.root), _files(results.root)
    replayed = queue.enqueue(request)
    replay_outcome = worker.run_once("phase7-demo-replay", job_id=completed.job_id)
    after_replay = queue.get(completed.job_id)
    if replayed != completed or after_replay != completed or replay_outcome.status != "idle":
        raise ValueError("idempotent replay changed the accepted job or claimed completed work")
    if queue.acceptance_count(completed.job_id) != 1:
        raise ValueError("idempotent replay created duplicate catalog acceptance")
    if _files(source.root) != source_before or _files(results.root) != results_before:
        raise ValueError("idempotent replay changed the immutable artifact inventory")

    export = completed.output.completion.export
    return {
        "schema_version": 1,
        "record_type": "phase7_controlled_demo_report",
        "status": "pass",
        "scope": "handwritten vectors and real PostgreSQL; no semantic retrieval quality claim",
        "package_version": __version__,
        "schema": schema_status.model_dump(mode="json"),
        "source_store": str(source.root),
        "result_store": str(results.root),
        "namespace": "dev",
        "active_release": active.model_dump(mode="json"),
        "job_id": completed.job_id,
        "request_sha256": completed.request_sha256,
        "release": release_ref.model_dump(mode="json"),
        "prepared_query": prepared_ref.model_dump(mode="json"),
        "saved_query_vectors": prepared.vectors.model_dump(mode="json"),
        "completion": completed.output.artifact.model_dump(mode="json"),
        "export_manifest": export.artifact.model_dump(mode="json"),
        "selection_id": selected.selection_id,
        "members_sha256": export.manifest.members_sha256,
        "passage_rows": selected.coverage.total_rows,
        "eligible_rows": selected.coverage.eligible_rows,
        "phrase_count": selected.coverage.phrase_count,
        "selected": observed,
        "exact_revision_links": sorted(
            {
                occurrence.revision.source_url
                for member in selected.members
                for occurrence in member.occurrences
            }
        ),
        "accepted_completions": 1,
        "accepted_fencing_token": completed.accepted_fencing_token,
        "reused_completed_job": already_completed,
        "replay_status": replay_outcome.status,
        "artifact_inventory_unchanged_on_replay": True,
        "source_artifact_files": len(source_before),
        "result_artifact_files": len(results_before),
        "configuration": {
            "job_options": request.options.model_dump(mode="json"),
            "worker_options": options.model_dump(mode="json"),
        },
        "postgresql_execution": True,
        "model_execution": False,
        "network_downloads": False,
        "gpu_execution": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--schema", required=True, help="Explicitly migrated, dedicated demo schema"
    )
    arguments = parser.parse_args()
    try:
        result = run_demo(arguments)
    except (ValueError, ConfigError, OSError, StorageError) as error:
        # Catalog errors deliberately omit DSNs/credentials; no raw driver
        # diagnostics are interpolated into this user-facing message.
        raise SystemExit(f"Phase 7 controlled demo failed: {error}") from None
    raw = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    print(raw, flush=True)
    if arguments.report is not None:
        _write_report(arguments.report, raw)


if __name__ == "__main__":
    main()
