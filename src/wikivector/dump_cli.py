"""Lazy commands for pinned dump inputs and resumable sequential ingestion."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def add_dump_parser(commands: Any) -> None:
    """Keep CLI help and CPU doctor independent of model/storage imports."""
    dump = commands.add_parser("dump", help="Inventory, ingest, resume and verify XML dumps")
    operations = dump.add_subparsers(dest="dump_command", required=True)
    inventory = operations.add_parser("inventory", help="Pin complete local XML source files")
    inventory.add_argument("--source-root", type=Path, required=True)
    inventory.add_argument("--file", action="append", required=True, dest="files")
    inventory.add_argument("--wiki", required=True)
    inventory.add_argument("--language", required=True)
    inventory.add_argument("--base-url", required=True)
    inventory.add_argument("--name", required=True)
    inventory.add_argument("--output", type=Path, required=True)
    inventory.add_argument("--expected-pages", action="append", default=[], metavar="FILE=COUNT")
    inventory.add_argument("--source-url", action="append", default=[], metavar="FILE=URL")
    inventory.add_argument("--json", action="store_true", dest="as_json")

    run = operations.add_parser("run", help="Ingest or resume using an explicitly cached encoder")
    run.add_argument("--source-root", type=Path, required=True)
    run.add_argument("--inventory", type=Path, required=True)
    for name in (
        "config",
        "cache-dir",
        "read-policy",
        "input-policy",
        "chunking-policy",
        "parser-spec",
    ):
        run.add_argument("--" + name, type=Path)
    run.add_argument("--passage-device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--cpu-threads", type=int, default=4)
    run.add_argument("--batch-records", type=int, default=64)
    run.add_argument("--batch-source-bytes", type=int, default=16 * 1024**2)
    run.add_argument("--batch-artifact-bytes", type=int, default=64 * 1024**2)
    run.add_argument("--batch-passages", type=int, default=8192)
    run.add_argument("--encode-batch-rows", type=int, default=64)
    run.add_argument("--partition-rows", type=int, default=4096)
    run.add_argument("--max-batches", type=int, help="Stop after this many newly accepted batches")

    verify = operations.add_parser(
        "verify", help="Reconcile receipts, source outcomes and vector rows"
    )
    for command in (run, verify):
        command.add_argument("--store-root", type=Path, required=True)
        command.add_argument("--state-root", type=Path, required=True)
        command.add_argument("--run-name", required=True)
        command.add_argument("--namespace", choices=("dev", "prod"), default="dev")
        command.add_argument("--report", type=Path)
        command.add_argument("--json", action="store_true", dest="as_json")


def _pairs(values: list[str], *, kind: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in values:
        key, separator, value = item.partition("=")
        if not separator or not key or not value or key in result:
            raise ValueError(f"{kind} requires unique FILE=VALUE entries")
        result[key] = value
    return result


def _paths(arguments: argparse.Namespace, cache: Path | None = None) -> None:
    roots = {
        name: getattr(arguments, name).resolve()
        for name in ("source_root", "store_root", "state_root")
        if getattr(arguments, name, None) is not None
    }
    if cache is not None:
        roots["cache_dir"] = cache.resolve()
    pairs = list(roots.items())
    for index, (name, root) in enumerate(pairs):
        for other_name, other in pairs[index + 1 :]:
            if root.is_relative_to(other) or other.is_relative_to(root):
                raise ValueError(f"{name} and {other_name} must be separate directories")
    report = getattr(arguments, "report", None)
    if report is None:
        return
    report = report.resolve()
    if any(report.is_relative_to(root) for root in roots.values()):
        raise ValueError("dump reports must be outside source, store, state and model cache roots")
    for name in (
        "inventory",
        "config",
        "read_policy",
        "input_policy",
        "chunking_policy",
        "parser_spec",
    ):
        item = getattr(arguments, name, None)
        if item is not None and report == item.resolve():
            raise ValueError("dump report must not replace an input or configuration file")
    configured = os.environ.get("WV_CONFIG")
    if configured and report == Path(configured).resolve():
        raise ValueError("dump report must not replace the resolved configuration file")


def _inventory(arguments: argparse.Namespace) -> dict[str, Any]:
    from wikivector.source.inventory import inventory_files
    from wikivector.storage.base import publish_bytes
    from wikivector.storage.fs import FilesystemArtifactStore

    expected = _pairs(arguments.expected_pages, kind="expected-pages")
    counts: dict[str, int] = {}
    for path, value in expected.items():
        if not value.isascii() or not value.isdecimal():
            raise ValueError("expected-pages counts must be nonnegative decimal integers")
        counts[path] = int(value)
    output = arguments.output.resolve()
    if output in {(arguments.source_root / path).resolve() for path in arguments.files}:
        raise ValueError("inventory output must not replace a source XML file")
    inventory = inventory_files(
        arguments.source_root,
        arguments.files,
        wiki=arguments.wiki,
        language=arguments.language,
        base_url=arguments.base_url,
        name=arguments.name,
        source_urls=_pairs(arguments.source_url, kind="source-url"),
        expected_page_counts=counts,
    )
    store = FilesystemArtifactStore(output.parent)
    ref = publish_bytes(
        store,
        (inventory.model_dump_json(indent=2) + "\n").encode(),
        path=output.name,
        media_type="application/json",
    )
    return {
        "operation": "inventory",
        "inventory_id": inventory.inventory_id,
        "inventory_path": str(output),
        "files": len(inventory.files),
        "source_bytes": sum(item.snapshot.dump.size_bytes for item in inventory.files),
        "artifact": ref.model_dump(mode="json"),
    }


def run_dump_command(arguments: argparse.Namespace) -> int:
    """Execution never downloads a tokenizer/model or starts an external service."""
    from wikivector.cli import _write_report
    from wikivector.config import ConfigError, load_config, load_record

    try:
        operation = arguments.dump_command
        if operation == "inventory":
            payload = _inventory(arguments)
            complete = True
            status = "pass"
        else:
            from wikivector.dump_pipeline import run_dump_pipeline, verify_dump_run
            from wikivector.pipeline_records import DumpPipelineOptions
            from wikivector.storage.fs import FilesystemArtifactStore

            _paths(arguments)
            if operation == "verify":
                if not arguments.store_root.is_dir():
                    raise ValueError("dump store does not exist; select an existing artifact store")
                verified = verify_dump_run(
                    FilesystemArtifactStore(arguments.store_root.resolve()),
                    run_name=arguments.run_name,
                    namespace=arguments.namespace,
                    state_root=arguments.state_root.resolve(),
                )
                payload = verified.model_dump(mode="json")
                complete = verified.complete and verified.counts.failed == 0
                status = (
                    "pass" if complete else "failed" if verified.counts.failed else "incomplete"
                )
            else:
                from wikivector.contracts import ParserSpec
                from wikivector.embedding.e5 import E5Encoder
                from wikivector.embedding.input import InputPolicy
                from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION
                from wikivector.source.chunk import ChunkingPolicy
                from wikivector.source.inventory import DumpInventory, verify_inventory
                from wikivector.source.xml_reader import XmlReadPolicy

                options = DumpPipelineOptions(
                    namespace=arguments.namespace,
                    batch_records=arguments.batch_records,
                    batch_source_bytes=arguments.batch_source_bytes,
                    batch_artifact_bytes=arguments.batch_artifact_bytes,
                    batch_passages=arguments.batch_passages,
                    encode_batch_rows=arguments.encode_batch_rows,
                    partition_rows=arguments.partition_rows,
                )
                if arguments.cpu_threads < 1:
                    raise ValueError("cpu-threads must be a positive integer")
                if arguments.max_batches is not None and arguments.max_batches < 1:
                    raise ValueError("max-batches must be a positive integer")
                config = (
                    load_config(arguments.config)
                    if arguments.config
                    or os.environ.get("WV_CONFIG")
                    or arguments.cache_dir is None
                    else None
                )
                if config is not None and (config.model.repository, config.model.revision) != (
                    E5_REPOSITORY,
                    E5_REVISION,
                ):
                    raise ValueError("dump execution requires the pinned E5 model/tokenizer")
                cache = arguments.cache_dir
                if cache is None:
                    assert config is not None
                    cache = config.paths.cache_root / config.model.cache_subdir
                _paths(arguments, cache)
                if (
                    arguments.report is not None
                    and arguments.report.resolve()
                    == Path(
                        arguments.config or os.environ.get("WV_CONFIG") or "configs/a10.yaml"
                    ).resolve()
                ):
                    raise ValueError("dump report must not replace the resolved configuration file")
                inventory = load_record(arguments.inventory, DumpInventory)
                # Fail missing/tampered inputs before loading the model or creating a run.
                verify_inventory(arguments.source_root, inventory)
                read_policy = (
                    load_record(arguments.read_policy, XmlReadPolicy)
                    if arguments.read_policy
                    else None
                )
                input_policy = (
                    load_record(arguments.input_policy, InputPolicy)
                    if arguments.input_policy
                    else None
                )
                chunking = (
                    load_record(arguments.chunking_policy, ChunkingPolicy)
                    if arguments.chunking_policy
                    else None
                )
                parser_spec = (
                    load_record(arguments.parser_spec, ParserSpec)
                    if arguments.parser_spec
                    else None
                )
                encoder = E5Encoder.from_cache(
                    cache,
                    input_policy=input_policy,
                    device=arguments.passage_device,
                    batch_size=options.encode_batch_rows,
                    cpu_threads=arguments.cpu_threads,
                )
                result = run_dump_pipeline(
                    store=FilesystemArtifactStore(arguments.store_root.resolve()),
                    source_root=arguments.source_root.resolve(),
                    inventory=inventory,
                    builder=encoder.builder,
                    encoder=encoder,
                    state_root=arguments.state_root.resolve(),
                    run_name=arguments.run_name,
                    options=options,
                    read_policy=read_policy,
                    parser_spec=parser_spec,
                    chunking_policy=chunking,
                    max_batches=arguments.max_batches,
                )
                payload = result.model_dump(mode="json")
                payload["encoder"] = encoder.execution_report()
                payload["model_cache"] = encoder.model_manifest.model_dump(mode="json")
                complete = result.counts.failed == 0 and (
                    result.complete or not result.source_exhausted
                )
                status = (
                    "failed"
                    if result.counts.failed
                    else "pass"
                    if result.complete
                    else "paused"
                    if not result.source_exhausted
                    else "incomplete"
                )
            payload.update(
                operation=operation,
                store_root=str(arguments.store_root.resolve()),
                state_root=str(arguments.state_root.resolve()),
                namespace=arguments.namespace,
            )
        payload["status"] = status
        rendered = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
        if getattr(arguments, "report", None) is not None:
            _write_report(arguments.report.resolve(), rendered)
        if arguments.as_json:
            print(rendered)
        else:
            print(f"Dump {operation}: {status.upper()}")
            print(rendered)
        # A deliberate max-batches pause succeeds but says complete=false. A
        # malformed/exhausted input or incomplete verification is not a pass.
        return 0 if complete else 1
    except (ConfigError, ValueError, OSError, RuntimeError, ArithmeticError) as error:
        print(f"Dump operation failed: {error}", file=sys.stderr)
        return 2
