"""Catalog and worker commands; argument registration has no service side effects."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wikivector.catalog.repository import Catalog
    from wikivector.jobs.records import JobOptions


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path)
    parser.add_argument("--schema", default=os.environ.get("WV_CATALOG_SCHEMA", "wikivector"))
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--report", type=Path)


def _stores(parser: argparse.ArgumentParser, *, source: bool = True) -> None:
    if source:
        parser.add_argument("--source-store", type=Path, required=True)
    parser.add_argument("--result-store", type=Path, required=True)


def _submission(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--namespace", choices=("dev", "prod"), default="dev")
    parser.add_argument("--idempotency-key", required=True)
    parser.add_argument("--passage-block-size", type=int, default=256)
    parser.add_argument("--phrase-batch-size", type=int, default=32)
    parser.add_argument("--part-rows", type=int, default=1000)


def _vectors(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--query-vectors", type=Path, required=True)
    parser.add_argument("--query-vector-ids", type=Path, required=True)


def add_catalog_job_parsers(commands: Any) -> None:
    catalog = commands.add_parser(
        "catalog", help="Explicit migrations and immutable catalog metadata"
    )
    operations = catalog.add_subparsers(dest="catalog_command", required=True)
    for name in ("migrate", "check", "register-release", "release", "activate", "active", "policy"):
        command = operations.add_parser(name)
        _common(command)
        if name == "register-release":
            command.add_argument("--source-store", type=Path, required=True)
            command.add_argument("--release-key", action="append", required=True)
            command.add_argument("--maximum-rows", type=int)
        elif name in {"activate", "active"}:
            command.add_argument("--namespace", choices=("dev", "prod"), default="dev")
            command.add_argument("--label", required=True)
            if name == "activate":
                command.add_argument("--release-id", required=True)
                command.add_argument("--expected-generation", type=int)
        elif name == "release":
            command.add_argument("--release-id", required=True)
        elif name == "policy":
            command.add_argument("--policy", type=Path, required=True)

    jobs = commands.add_parser(
        "jobs", help="Submit pinned selections and run fenced durable workers"
    )
    actions = jobs.add_subparsers(dest="jobs_command", required=True)
    for name in (
        "prepare-query",
        "submit",
        "submit-vectors",
        "submit-workflow",
        "worker",
        "status",
        "cancel",
        "resume",
        "verify",
    ):
        command = actions.add_parser(name)
        _common(command)
        if name in {"prepare-query", "submit", "submit-vectors"}:
            _stores(command, source=False)
        if name in {"submit-workflow", "worker", "verify"}:
            _stores(command)
        if name in {"prepare-query", "submit-vectors"}:
            _vectors(command)
        if name == "submit":
            command.add_argument("--request", type=Path, required=True)
        if name in {"submit-vectors", "submit-workflow"}:
            _submission(command)
        if name == "submit-vectors":
            selector = command.add_mutually_exclusive_group(required=True)
            selector.add_argument("--release-id")
            selector.add_argument("--active-label")
        if name == "submit-workflow":
            command.add_argument("--workflow-root", type=Path, required=True)
            command.add_argument("--maximum-rows", type=int)
        if name in {"status", "cancel", "resume", "verify"}:
            command.add_argument("--job-id", required=True)
        if name == "verify":
            command.add_argument("--maximum-rows", type=int)
        if name == "worker":
            command.add_argument("--namespace", choices=("dev", "prod"), default="dev")
            command.add_argument("--worker-id")
            command.add_argument("--job-id")
            command.add_argument("--lease-seconds", type=float, default=60.0)
            command.add_argument("--heartbeat-seconds", type=float, default=10.0)
            command.add_argument("--maximum-rows", type=int)
            command.add_argument("--maximum-output-bytes", type=int)
            command.add_argument("--minimum-free-bytes", type=int, default=0)
            command.add_argument("--poll-seconds", type=float, default=1.0)
            command.add_argument("--once", action="store_true")


def catalog_from_arguments(arguments: argparse.Namespace) -> Catalog:
    from wikivector.catalog.repository import Catalog
    from wikivector.config import load_config

    config = load_config(arguments.config)
    return Catalog(config.services.postgres_dsn.get_secret_value(), schema=arguments.schema)


def _check_report(arguments: argparse.Namespace) -> None:
    if arguments.report is None:
        return
    report = arguments.report.resolve()
    for name in ("source_store", "result_store", "workflow_root"):
        root = getattr(arguments, name, None)
        if root is not None and report.is_relative_to(root.resolve()):
            raise ValueError("reports must be outside source, workflow and result stores")
    for name in ("config", "request", "query", "query_vectors", "query_vector_ids", "policy"):
        path = getattr(arguments, name, None)
        if path is not None and path.resolve() == report:
            raise ValueError("report must not overwrite an input or configuration file")


def _emit(arguments: argparse.Namespace, payload: dict[str, Any]) -> None:
    from wikivector.cli import _write_report

    raw = json.dumps(payload, indent=2 if arguments.as_json else None, allow_nan=False)
    print(raw, flush=True)
    if arguments.report is not None:
        _write_report(arguments.report, raw)


def _options(arguments: argparse.Namespace) -> JobOptions:
    from wikivector.jobs.records import JobOptions

    return JobOptions(
        passage_block_size=arguments.passage_block_size,
        phrase_batch_size=arguments.phrase_batch_size,
        part_rows=arguments.part_rows,
    )


def _catalog(arguments: argparse.Namespace, catalog: Catalog) -> dict[str, Any]:
    from wikivector.config import load_record
    from wikivector.contracts import Record, ThresholdPolicy
    from wikivector.jobs.application import manifest_reference
    from wikivector.jobs.artifacts import publish_catalog_release
    from wikivector.storage.fs import FilesystemArtifactStore

    operation = arguments.catalog_command
    result: Record
    if operation == "migrate":
        result = catalog.migrate()
    elif operation == "check":
        result = catalog.check_schema()
    elif operation == "register-release":
        catalog.check_schema()
        source_store = FilesystemArtifactStore(arguments.source_store)
        references = tuple(manifest_reference(source_store, key) for key in arguments.release_key)
        release, artifact = publish_catalog_release(
            source_store, references, maximum_rows=arguments.maximum_rows
        )
        result = catalog.register_release(release, artifact)
    elif operation == "release":
        result = catalog.get_release(arguments.release_id)
    elif operation == "activate":
        result = catalog.activate(
            arguments.namespace,
            arguments.label,
            arguments.release_id,
            expected_generation=arguments.expected_generation,
        )
    elif operation == "active":
        result = catalog.get_active(arguments.namespace, arguments.label)
    elif operation == "policy":
        result = catalog.register_policy(load_record(arguments.policy, ThresholdPolicy))
    else:
        raise ValueError("unknown catalog operation")
    return {"status": "pass", "operation": operation, "result": result.model_dump(mode="json")}


def _worker(arguments: argparse.Namespace, catalog: Catalog) -> int:
    import math

    from wikivector.jobs.queue import JobQueue
    from wikivector.jobs.worker import SelectionWorker, WorkerOptions
    from wikivector.storage.fs import FilesystemArtifactStore

    if not math.isfinite(arguments.poll_seconds) or not 0.05 <= arguments.poll_seconds <= 60:
        raise ValueError("poll_seconds must be finite and between 0.05 and 60")
    worker = SelectionWorker(
        JobQueue(catalog),
        FilesystemArtifactStore(arguments.source_store),
        FilesystemArtifactStore(arguments.result_store),
        options=WorkerOptions(
            lease_seconds=arguments.lease_seconds,
            heartbeat_seconds=arguments.heartbeat_seconds,
            maximum_rows=arguments.maximum_rows,
            maximum_output_bytes=arguments.maximum_output_bytes,
            minimum_free_bytes=arguments.minimum_free_bytes,
        ),
    )
    worker_id = arguments.worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
    stopped = threading.Event()
    previous: dict[int, Any] = {}
    if not arguments.once and threading.current_thread() is threading.main_thread():
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, lambda *_: stopped.set())
    try:
        while not stopped.is_set():
            result = worker.run_once(
                worker_id, namespace=arguments.namespace, job_id=arguments.job_id
            )
            if arguments.once or result.status != "idle":
                _emit(arguments, result.model_dump(mode="json"))
            if arguments.once:
                return 0 if result.status in {"completed", "idle"} else 1
            if result.status != "completed":
                stopped.wait(arguments.poll_seconds)
    finally:
        for saved_number, handler in previous.items():
            signal.signal(saved_number, handler)
    return 0


def _jobs(arguments: argparse.Namespace, catalog: Catalog) -> tuple[dict[str, Any], int]:
    from wikivector.config import load_record
    from wikivector.jobs.application import import_workflow, prepare_query_files
    from wikivector.jobs.artifacts import load_job_input, read_prepared_query, verify_candidate
    from wikivector.jobs.queue import JobQueue
    from wikivector.jobs.records import ReleaseSelector, SelectionJobRequest
    from wikivector.storage.fs import FilesystemArtifactStore

    operation = arguments.jobs_command
    if operation == "prepare-query":
        prepared, reference = prepare_query_files(
            FilesystemArtifactStore(arguments.result_store),
            query_path=arguments.query,
            vectors_path=arguments.query_vectors,
            vector_ids_path=arguments.query_vector_ids,
        )
        return {
            "status": "pass",
            "prepared_query": prepared.model_dump(mode="json"),
            "artifact": reference.model_dump(mode="json"),
        }, 0
    queue = JobQueue(catalog)
    if operation == "submit":
        request = load_record(arguments.request, SelectionJobRequest)
        read_prepared_query(FilesystemArtifactStore(arguments.result_store), request.prepared_query)
        job = queue.enqueue(request)
    elif operation == "submit-vectors":
        prepared, _ = prepare_query_files(
            FilesystemArtifactStore(arguments.result_store),
            query_path=arguments.query,
            vectors_path=arguments.query_vectors,
            vector_ids_path=arguments.query_vector_ids,
        )
        job = queue.enqueue(
            SelectionJobRequest(
                namespace=arguments.namespace,
                idempotency_key=arguments.idempotency_key,
                release=ReleaseSelector(
                    release_id=arguments.release_id, active_label=arguments.active_label
                ),
                prepared_query=prepared,
                options=_options(arguments),
            )
        )
    elif operation == "submit-workflow":
        imported = import_workflow(
            arguments.workflow_root,
            FilesystemArtifactStore(arguments.source_store),
            FilesystemArtifactStore(arguments.result_store),
            maximum_rows=arguments.maximum_rows,
        )
        registered = catalog.register_release(imported.release.release, imported.release.artifact)
        job = queue.enqueue(
            SelectionJobRequest(
                namespace=arguments.namespace,
                idempotency_key=arguments.idempotency_key,
                release=ReleaseSelector(release_id=registered.release.release_id),
                prepared_query=imported.prepared_query,
                options=_options(arguments),
            )
        )
    elif operation == "status":
        job = queue.get(arguments.job_id)
    elif operation == "cancel":
        job = queue.cancel(arguments.job_id)
    elif operation == "resume":
        job = queue.resume(arguments.job_id)
    elif operation == "verify":
        job = queue.get(arguments.job_id)
        if job.state != "completed" or job.output is None:
            return {
                "status": "incomplete",
                "complete": False,
                "job": job.model_dump(mode="json"),
            }, 1
        source_store = FilesystemArtifactStore(arguments.source_store)
        result_store = FilesystemArtifactStore(arguments.result_store)
        data = load_job_input(source_store, result_store, job, maximum_rows=arguments.maximum_rows)
        verified = verify_candidate(
            result_store, job, job.output, data, maximum_rows=arguments.maximum_rows
        )
        return {
            "status": "pass",
            "complete": True,
            "job": job.model_dump(mode="json"),
            "verification": {
                "selection_id": verified.selection_id,
                "members_sha256": verified.members_sha256,
                "member_count": len(verified.members),
                "input_sha256": verified.input_sha256,
                "coverage": verified.coverage.model_dump(mode="json"),
            },
        }, 0
    else:
        raise ValueError("unknown job operation")
    return {"status": "pass", "job": job.model_dump(mode="json")}, 0


def run_catalog_job_command(arguments: argparse.Namespace) -> int:
    from wikivector.catalog.errors import CatalogError
    from wikivector.config import ConfigError
    from wikivector.resources import runtime_limits

    try:
        _check_report(arguments)
        limits = runtime_limits()
        if hasattr(arguments, "maximum_rows") and arguments.maximum_rows is None:
            arguments.maximum_rows = limits.reader_rows
        if hasattr(arguments, "maximum_output_bytes") and arguments.maximum_output_bytes is None:
            arguments.maximum_output_bytes = limits.selection_result_bytes
        catalog = catalog_from_arguments(arguments)
        if arguments.command == "catalog":
            payload, code = _catalog(arguments, catalog), 0
        elif arguments.jobs_command == "worker":
            return _worker(arguments, catalog)
        else:
            payload, code = _jobs(arguments, catalog)
        _emit(arguments, payload)
        return code
    except (CatalogError, ConfigError, ValueError, OSError) as error:
        # CatalogError sanitizes psycopg messages at the repository boundary;
        # never interpolate the DSN or dump the application configuration here.
        print(f"Catalog/job operation failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 2
