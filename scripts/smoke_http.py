#!/usr/bin/env python3
"""Real HTTP → query encoding → durable worker → paginated/exported selection.

Start PostgreSQL/Qdrant and explicitly migrate first. A real run uses the pinned
cached E5 CPU query encoder and an existing source-to-vector workflow. The
--controlled variant requires a separate schema and only qualifies plumbing.
This script owns its loopback API server; it does not stop another service.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pyarrow.parquet as pq
import uvicorn

from wikivector import __version__
from wikivector.api.app import create_app
from wikivector.api.encoding import CachedQueryEncoder, controlled_query_profile, e5_query_profile
from wikivector.api.records import SearchRequest, SelectionCreateRequest
from wikivector.cli import _write_report
from wikivector.config import load_config, load_record
from wikivector.contracts import QuerySpec
from wikivector.embedding.input import InputPolicy
from wikivector.index.qdrant import QdrantIndex
from wikivector.jobs.application import import_workflow
from wikivector.jobs.artifacts import publish_catalog_release
from wikivector.jobs.cli import catalog_from_arguments
from wikivector.jobs.queue import JobQueue
from wikivector.jobs.records import JobOptions, ReleaseSelector
from wikivector.selection.records import SelectedPassage, members_sha256
from wikivector.service.application import ServiceApplication, publish_serving_release
from wikivector.storage.demo import prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import publish_passage_run
from wikivector.workflow import load_workflow_manifest

ROOT = Path(__file__).resolve().parents[1]


def smoke_candidate_limit(source_rows: int, phrase_count: int) -> int:
    """Keep the smoke's interactive candidate union within the HTTP budget."""
    if not 1 <= phrase_count <= 256:
        raise ValueError("HTTP smoke supports between 1 and 256 phrases")
    return min(1000, max(1, source_rows), 10_000 // phrase_count)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path)
    result.add_argument("--schema", default="wikivector")
    result.add_argument("--namespace", choices=("dev", "prod"), default="dev")
    result.add_argument("--label", default="default")
    result.add_argument("--workflow-root", type=Path)
    result.add_argument("--source-store", type=Path, required=True)
    result.add_argument("--result-store", type=Path, required=True)
    result.add_argument("--controlled", action="store_true")
    result.add_argument("--cpu-threads", type=int, default=4)
    result.add_argument("--query-batch-size", type=int, default=32)
    result.add_argument("--maximum-rows", type=int, default=100_000)
    result.add_argument("--run-id", default="phase8-review1")
    result.add_argument("--report", type=Path, required=True)
    return result


def run(arguments: argparse.Namespace) -> dict[str, Any]:
    if (
        not arguments.run_id
        or len(arguments.run_id) > 80
        or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for character in arguments.run_id
        )
    ):
        raise ValueError("run ID must be 1–80 letters, digits, underscores or dashes")
    if arguments.controlled and (arguments.schema == "wikivector" or arguments.namespace != "dev"):
        raise ValueError("controlled smoke requires a separate development catalog schema")
    if arguments.controlled == (arguments.workflow_root is not None):
        raise ValueError("specify a real --workflow-root or the explicit --controlled fixture")
    for name in ("source_store", "result_store", "workflow_root"):
        path = getattr(arguments, name)
        if path is not None and arguments.report.resolve().is_relative_to(path.resolve()):
            raise ValueError("smoke report must be outside canonical stores and workflow inputs")
    if arguments.config is not None and arguments.report.resolve() == arguments.config.resolve():
        raise ValueError("smoke report must not overwrite its configuration")
    config = load_config(arguments.config)
    catalog = catalog_from_arguments(arguments)
    schema = catalog.check_schema()  # Never implicitly migrate in an API/worker smoke.
    source = FilesystemArtifactStore(arguments.source_store)
    results = FilesystemArtifactStore(arguments.result_store)
    index = QdrantIndex(
        config.services.qdrant_url,
        api_key=config.services.qdrant_api_key.get_secret_value()
        if config.services.qdrant_api_key
        else None,
        timeout=config.services.timeout_seconds,
    )
    workflow_id: str | None = None
    if arguments.controlled:
        # Explicit test mode loads the checked-in fake from its required home.
        # Ordinary API startup and real-cache smoke never import the test suite.
        sys.path.insert(0, str(ROOT))
        from tests.fakes import SavedQueryEncoder

        with tempfile.TemporaryDirectory(prefix="wikivector-http-oracle-") as temporary:
            run_root, vectors, vector_ids, embedding = prepare_oracle_inputs(
                ROOT / "examples", Path(temporary) / "oracle"
            )
            publication = publish_passage_run(
                source,
                run_root=run_root,
                vectors_path=vectors,
                vector_ids_path=vector_ids,
                embedding=embedding,
                partition_rows=2,
            )
        release, reference = publish_catalog_release(source, [publication.release])
        catalog.register_release(release, reference)
        query = load_record(ROOT / "examples/phase4/storage-query.json", QuerySpec)
        vectors = np.load(ROOT / "examples/phase4/storage-query-vectors.npy", allow_pickle=False)
        profile = controlled_query_profile(
            embedding,
            InputPolicy(),
            cpu_threads=arguments.cpu_threads,
            batch_size=arguments.query_batch_size,
        )
        encoder = SavedQueryEncoder(
            profile,
            {
                phrase.text: tuple(float(value) for value in vector)
                for phrase, vector in zip(query.phrases, vectors, strict=True)
            },
        )
    else:
        manifest = load_workflow_manifest(arguments.workflow_root / "workflow.json")
        imported = import_workflow(
            arguments.workflow_root,
            source,
            results,
            maximum_rows=arguments.maximum_rows,
            require_real_encoder=True,
        )
        catalog.register_release(imported.release.release, imported.release.artifact)
        release = imported.release.release
        query = imported.prepared_query.query
        workflow_id = imported.workflow_id
        profile = e5_query_profile(
            input_policy=manifest.configuration.input_policy,
            cpu_threads=arguments.cpu_threads,
            batch_size=arguments.query_batch_size,
        )
        encoder = CachedQueryEncoder.from_cache(
            config.paths.cache_root / config.model.cache_subdir, profile
        )
    binding = publish_serving_release(
        catalog,
        source,
        index,
        release.release_id,
        profile,
        maximum_rows=arguments.maximum_rows,
    )
    repeated = publish_serving_release(
        catalog,
        source,
        index,
        release.release_id,
        profile,
        maximum_rows=arguments.maximum_rows,
    )
    if repeated != binding:
        raise ValueError("repeated index import changed its validated immutable binding")
    application = ServiceApplication(
        catalog,
        source,
        results,
        index,
        encoder,
        namespace=arguments.namespace,
        label=arguments.label,
        maximum_rows=arguments.maximum_rows,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(application),
            host="127.0.0.1",
            port=0,
            workers=1,
            access_log=False,
            log_level="warning",
            proxy_headers=False,
        )
    )
    commands: list[list[str]] = []
    common = ["--schema", arguments.schema, "--json"]
    if arguments.config:
        common += ["--config", str(arguments.config)]
    stores = [
        "--source-store",
        str(source.root),
        "--result-store",
        str(results.root),
        "--maximum-rows",
        str(arguments.maximum_rows),
    ]

    def cli(*args: str) -> dict[str, Any]:
        command = [sys.executable, "-m", "wikivector", *args, *common]
        commands.append(["wikivector", *args, *common])
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=180
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr.strip() or "CLI smoke command failed")
        return json.loads(completed.stdout)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        port = listener.getsockname()[1]
        thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        opener = build_opener(ProxyHandler({}))

        def request(
            method: str, path: str, payload: dict[str, Any] | None = None
        ) -> tuple[int, bytes]:
            data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
            operation = Request(
                base + path,
                data=data,
                method=method,
                headers={"Content-Type": "application/json"} if data is not None else {},
            )
            try:
                response = opener.open(operation, timeout=120)
            except HTTPError as error:
                response = error
            with response:
                return response.status, response.read()

        def json_request(
            method: str, path: str, payload: dict[str, Any] | None = None, expected: int = 200
        ):
            status, raw = request(method, path, payload)
            if status != expected:
                raise ValueError(
                    f"HTTP smoke expected {expected} at {path}, got {status}: {raw[:500]!r}"
                )
            return json.loads(raw)

        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    live = json_request("GET", "/health/live")
                    break
                except (URLError, OSError):
                    if time.monotonic() >= deadline or not thread.is_alive():
                        raise RuntimeError("owned API server did not become live") from None
                    time.sleep(0.05)
            before_status, _ = request("GET", "/health/ready")
            cli("index", "validate", *stores, "--release-id", release.release_id)
            activation = cli(
                "index",
                "activate",
                *stores,
                "--release-id",
                release.release_id,
                "--namespace",
                arguments.namespace,
                "--label",
                arguments.label,
            )
            ready = json_request("GET", "/health/ready")
            search_request = SearchRequest(
                query=query,
                release=ReleaseSelector(release_id=release.release_id),
                candidate_limit_per_phrase=smoke_candidate_limit(
                    release.vector_rows, len(query.phrases)
                ),
                result_limit=10,
            )
            search = json_request("POST", "/v1/search", search_request.model_dump(mode="json"))
            if search["mode"] != "bounded_ann" or not search["members"]:
                raise ValueError("smoke search must return bounded provenance-bearing matches")
            first = SelectedPassage.model_validate_json(json.dumps(search["members"][0]))
            hydrated = json_request(
                "GET",
                f"/v1/passages/{first.passage_id}?" + urlencode({"release_id": release.release_id}),
            )
            document = json_request(
                "GET",
                f"/v1/documents/{first.passage.canonical_document_id}?"
                + urlencode({"release_id": release.release_id}),
            )
            canonical = document["documents"][0]["document"]["document"]["text"]
            if canonical[first.passage.char_start : first.passage.char_end] != first.passage.text:
                raise ValueError("HTTP document slice does not reconstruct its passage")
            if hydrated["occurrences"] != search["members"][0]["occurrences"]:
                raise ValueError("HTTP source occurrences changed during hydration")
            if any("oldid=" not in item.revision.source_url for item in first.occurrences):
                raise ValueError("HTTP provenance is missing exact revision URLs")
            submission = SelectionCreateRequest(
                query=query,
                release=ReleaseSelector(active_label=arguments.label),
                idempotency_key="phase8-http:" + arguments.run_id,
                options=JobOptions(passage_block_size=31, phrase_batch_size=2, part_rows=7),
            )
            submitted = json_request(
                "POST", "/v1/selections", submission.model_dump(mode="json"), expected=202
            )
            retried = json_request(
                "POST", "/v1/selections", submission.model_dump(mode="json"), expected=202
            )
            if (
                submitted["job_id"] != retried["job_id"]
                or submitted["prepared_query_id"] != retried["prepared_query_id"]
            ):
                raise ValueError("HTTP retry did not retain saved query vectors and job ID")
            job_id = submitted["job_id"]
            cli(
                "jobs",
                "worker",
                *stores,
                "--namespace",
                arguments.namespace,
                "--job-id",
                job_id,
                "--worker-id",
                "phase8-http-smoke",
                "--once",
            )
            complete = json_request("GET", f"/v1/selections/{job_id}")
            if complete["state"] != "completed":
                raise ValueError("HTTP exhaustive selection has no accepted completion")
            cli_verification = cli("jobs", "verify", *stores, "--job-id", job_id)
            rows: list[SelectedPassage] = []
            cursor = None
            page_count = 0
            while True:
                parameters = {"limit": "3"}
                if cursor is not None:
                    parameters["cursor"] = cursor
                page = json_request(
                    "GET", f"/v1/selections/{job_id}/results?" + urlencode(parameters)
                )
                rows.extend(
                    SelectedPassage.model_validate_json(json.dumps(item))
                    for item in page["members"]
                )
                page_count += 1
                cursor = page["next_cursor"]
                if cursor is None:
                    break
                if page_count > arguments.maximum_rows + 1:
                    raise ValueError("selection cursor did not terminate")
            ordered = tuple(rows)
            if len({item.passage_id for item in ordered}) != len(ordered):
                raise ValueError("HTTP pagination repeated a passage")
            if [item.passage_id for item in ordered] != sorted(item.passage_id for item in ordered):
                raise ValueError("HTTP pagination order is unstable")
            expected = cli_verification["verification"]
            if (
                members_sha256(ordered) != expected["members_sha256"]
                or len(ordered) != expected["member_count"]
            ):
                raise ValueError("HTTP pages differ from authoritative CLI saved-vector replay")
            formats: dict[str, Any] = {}
            for format_name in ("jsonl", "parquet"):
                export = json_request("GET", f"/v1/selections/{job_id}/export?format={format_name}")
                recovered: list[SelectedPassage] = []
                for part in export["parts"]:
                    status, raw = request("GET", part["url"])
                    artifact = part["artifact"]
                    if (
                        status != 200
                        or len(raw) != artifact["size_bytes"]
                        or hashlib.sha256(raw).hexdigest() != artifact["sha256"]
                    ):
                        raise ValueError("HTTP export bytes differ from the committed manifest")
                    records = (
                        raw.splitlines()
                        if format_name == "jsonl"
                        else pq.read_table(io.BytesIO(raw))["record_json"].to_pylist()
                    )
                    recovered.extend(SelectedPassage.model_validate_json(item) for item in records)
                if tuple(recovered) != ordered:
                    raise ValueError("HTTP export and pagination reconstruct different rows")
                formats[format_name] = {
                    "parts": len(export["parts"]),
                    "rows": len(recovered),
                    "manifest": export["artifact"],
                }
            replayed = json_request(
                "POST", "/v1/selections", submission.model_dump(mode="json"), expected=202
            )
            if replayed["job"] != complete["job"]:
                raise ValueError("retry mutated an accepted selection")
            if JobQueue(catalog).acceptance_count(job_id) != 1:
                raise ValueError("selection must have exactly one accepted completion")
            return {
                "schema_version": 1,
                "status": "pass",
                "package_version": __version__,
                "run_id": arguments.run_id,
                "real_encoder": not arguments.controlled,
                "purpose": "actual E5 HTTP workflow"
                if not arguments.controlled
                else "controlled plumbing; no semantic retrieval claim",
                "workflow_id": workflow_id,
                "catalog_schema": schema.model_dump(mode="json"),
                "release_id": release.release_id,
                "source_rows": release.vector_rows,
                "serving": binding.model_dump(mode="json"),
                "activation": activation,
                "liveness": live,
                "readiness_before_activation_http_status": before_status,
                "readiness": ready,
                "search": search,
                "job_id": job_id,
                "saved_query_vectors": complete["job"]["request"]["prepared_query"]["vectors"],
                "query_profile": profile.model_dump(mode="json"),
                "member_count": len(ordered),
                "members_sha256": members_sha256(ordered),
                "pages": page_count,
                "exports": formats,
                "accepted_completions": 1,
                "cli_verification": expected,
                "commands": commands,
                "completion_manifest": complete["job"]["output"]["completion"],
            }
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("owned API server failed to stop after smoke execution")


def main() -> int:
    arguments = parser().parse_args()
    report = run(arguments)
    _write_report(arguments.report, json.dumps(report, indent=2, allow_nan=False))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "real_encoder",
                    "release_id",
                    "source_rows",
                    "job_id",
                    "member_count",
                    "pages",
                    "members_sha256",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
