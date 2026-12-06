"""Explicit index/bootstrap/HTTP entry points, independent of API readiness."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path)
    parser.add_argument("--schema", default=os.environ.get("WV_CATALOG_SCHEMA", "wikivector"))
    parser.add_argument("--source-store", type=Path, required=True)
    parser.add_argument("--result-store", type=Path, required=True)
    parser.add_argument("--maximum-rows", type=int)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--report", type=Path)


def _profile(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--input-policy", type=Path)


def add_service_parsers(commands: Any) -> None:
    index = commands.add_parser(
        "index", help="Import, validate and activate committed Qdrant releases"
    )
    operations = index.add_subparsers(dest="index_command", required=True)
    for name in ("import", "import-workflow", "validate", "activate"):
        command = operations.add_parser(name)
        _common(command)
        if name == "import-workflow":
            command.add_argument("--workflow-root", type=Path, required=True)
        else:
            command.add_argument("--release-id", required=True)
        if name in {"import", "import-workflow"}:
            _profile(command)
            command.add_argument("--index-spec", type=Path)
        if name == "activate":
            command.add_argument("--namespace", choices=("dev", "prod"), default="dev")
            command.add_argument("--label", default="default")
            command.add_argument("--expected-generation", type=int)

    api = commands.add_parser("api", help="Run one CPU query API process; no implicit migrations")
    actions = api.add_subparsers(dest="api_command", required=True)
    serve = actions.add_parser("serve")
    _common(serve)
    _profile(serve)
    serve.add_argument("--namespace", choices=("dev", "prod"), default="dev")
    serve.add_argument("--label", default="default")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--encoding-pending", type=int, default=8)
    serve.add_argument(
        "--http-workers",
        type=int,
        default=4,
        help="Bounded blocking-I/O threads, not API processes",
    )
    serve.add_argument("--pending-requests", type=int, default=8)


def run_service_command(arguments: argparse.Namespace) -> int:
    from wikivector.api.encoding import CachedQueryEncoder, e5_query_profile
    from wikivector.catalog.serving import ServingCatalog
    from wikivector.config import ConfigError, load_config, load_record
    from wikivector.embedding.input import InputPolicy
    from wikivector.index.corpus import CommittedCorpus
    from wikivector.index.qdrant import QdrantIndex
    from wikivector.index.records import IndexSpecification
    from wikivector.jobs.application import import_workflow
    from wikivector.jobs.artifacts import require_separate_stores
    from wikivector.jobs.cli import _check_report, _emit, catalog_from_arguments
    from wikivector.resources import runtime_limits
    from wikivector.service.application import ServiceApplication, publish_serving_release
    from wikivector.storage.base import StorageError
    from wikivector.storage.fs import FilesystemArtifactStore

    try:
        _check_report(arguments)
        if arguments.maximum_rows is None:
            arguments.maximum_rows = runtime_limits().reader_rows
        for name in ("input_policy", "index_spec"):
            path = getattr(arguments, name, None)
            if (
                path is not None
                and arguments.report is not None
                and path.resolve() == arguments.report.resolve()
            ):
                raise ValueError("report must not overwrite an input specification")
        config = load_config(arguments.config)
        catalog = catalog_from_arguments(arguments)
        catalog.check_schema()
        source = FilesystemArtifactStore(arguments.source_store)
        results = FilesystemArtifactStore(arguments.result_store)
        require_separate_stores(source, results)
        index = QdrantIndex(
            config.services.qdrant_url,
            api_key=config.services.qdrant_api_key.get_secret_value()
            if config.services.qdrant_api_key
            else None,
            timeout=config.services.timeout_seconds,
        )
        if arguments.command == "api":
            import uvicorn

            from wikivector.api.app import create_app

            if not 1 <= arguments.port <= 65535:
                raise ValueError("API port must be between 1 and 65535")
            policy = (
                load_record(arguments.input_policy, InputPolicy)
                if arguments.input_policy
                else InputPolicy()
            )
            profile = e5_query_profile(
                input_policy=policy,
                cpu_threads=arguments.cpu_threads,
                batch_size=arguments.query_batch_size,
            )
            encoder = CachedQueryEncoder.from_cache(
                config.paths.cache_root / config.model.cache_subdir,
                profile,
                pending=arguments.encoding_pending,
            )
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
            app = create_app(
                application,
                workers=arguments.http_workers,
                pending_requests=arguments.pending_requests,
            )
            # Exactly one API process. Torch is CPU-only with a declared thread
            # budget; the bulk CUDA encoder belongs to a separate worker.
            uvicorn.run(
                app,
                host=arguments.host,
                port=arguments.port,
                workers=1,
                proxy_headers=False,
                access_log=False,
                limit_concurrency=64,
            )
            return 0

        operation = arguments.index_command
        imported = None
        if operation in {"import", "import-workflow"}:
            if operation == "import-workflow":
                from wikivector.workflow import load_workflow_manifest

                manifest = load_workflow_manifest(arguments.workflow_root / "workflow.json")
                imported = import_workflow(
                    arguments.workflow_root,
                    source,
                    results,
                    maximum_rows=arguments.maximum_rows,
                    require_real_encoder=True,
                )
                catalog.register_release(imported.release.release, imported.release.artifact)
                release_id = imported.release.release.release_id
                policy = manifest.configuration.input_policy
                if (
                    arguments.input_policy is not None
                    and load_record(arguments.input_policy, InputPolicy) != policy
                ):
                    raise ValueError("input policy differs from the saved workflow")
            else:
                release_id = arguments.release_id
                policy = (
                    load_record(arguments.input_policy, InputPolicy)
                    if arguments.input_policy
                    else InputPolicy()
                )
            profile = e5_query_profile(
                input_policy=policy,
                cpu_threads=arguments.cpu_threads,
                batch_size=arguments.query_batch_size,
            )
            specification = (
                load_record(arguments.index_spec, IndexSpecification)
                if arguments.index_spec
                else None
            )
            registered = publish_serving_release(
                catalog,
                source,
                index,
                release_id,
                profile,
                index_spec=specification,
                maximum_rows=arguments.maximum_rows,
            )
            output: dict[str, Any] = {
                "status": "pass",
                "operation": operation,
                "release_id": release_id,
                "serving": registered.model_dump(mode="json"),
            }
            if imported is not None:
                output["workflow"] = imported.model_dump(mode="json")
        else:
            registered = ServingCatalog(catalog).get(arguments.release_id)
            binding = registered.binding
            source.verify(registered.artifact)
            source.verify(binding.validation_artifact)
            corpus = CommittedCorpus.load(
                source, binding.release, maximum_rows=arguments.maximum_rows
            )
            validation = index.validate(corpus, spec=binding.validation.index_spec)
            if validation != binding.validation:
                raise ValueError("live index validation differs from its immutable serving receipt")
            output = {
                "status": "pass",
                "operation": operation,
                "release_id": binding.release.release_id,
                "validation": validation.model_dump(mode="json"),
            }
            if operation == "activate":
                active = catalog.activate(
                    arguments.namespace,
                    arguments.label,
                    binding.release.release_id,
                    expected_generation=arguments.expected_generation,
                )
                output["active"] = active.model_dump(mode="json")
        _emit(arguments, output)
        return 0
    except (ConfigError, ValueError, OSError, StorageError) as error:
        print(f"Service operation failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 2
