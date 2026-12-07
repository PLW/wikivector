"""Explicit environment inspection and traceable passage construction."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from wikivector import __version__
from wikivector.config import ConfigError, load_config
from wikivector.doctor import CheckResult, Device, DoctorReport, make_report, run_doctor


def _write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".doctor-",
            suffix=".json",
            dir=path.parent,
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(content + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _print_report(report: DoctorReport, *, as_json: bool) -> None:
    if as_json:
        print(report.model_dump_json(indent=2))
        return
    print(
        f"WikiVector doctor: {report.status.upper()} (target={report.target}, device={report.device})"
    )
    for check in report.checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.message}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wikivector", description="Wikipedia passage infrastructure tools"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser(
        "doctor", help="Check the selected environment without downloading models"
    )
    doctor.add_argument(
        "--config", type=Path, help="Target YAML; defaults to WV_CONFIG or configs/a10.yaml"
    )
    doctor.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    doctor.add_argument(
        "--services", action="store_true", help="Also contact configured PostgreSQL and Qdrant"
    )
    doctor.add_argument(
        "--require-cache",
        action="store_true",
        help="Fail when pinned model cache files are missing",
    )
    doctor.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Write the complete JSON report to stdout",
    )
    doctor.add_argument(
        "--output", type=Path, help="Also atomically save the JSON report at this path"
    )
    passages = commands.add_parser(
        "passages",
        help="Build traceable passages from a pinned JSONL source using a cached tokenizer",
    )
    passages.add_argument("--source-root", type=Path, required=True)
    passages.add_argument("--snapshot", type=Path, required=True, help="SourceSnapshot JSON record")
    passages.add_argument(
        "--output", type=Path, required=True, help="New directory; never overwritten"
    )
    passages.add_argument("--config", type=Path)
    passages.add_argument("--cache-dir", type=Path, help="Override the configured tokenizer cache")
    passages.add_argument("--input-policy", type=Path)
    passages.add_argument("--chunking-policy", type=Path)
    passages.add_argument("--parser-spec", type=Path)
    passages.add_argument("--json", action="store_true", dest="as_json")
    storage = commands.add_parser("storage", help="Publish and verify immutable artifacts")
    operations = storage.add_subparsers(dest="storage_command", required=True)
    for name, help_text in (
        ("publish", "Publish a Phase 2 run plus explicitly aligned, precomputed vectors"),
        ("verify", "Independently verify every source, passage, mapping and vector row"),
        ("inventory", "Reconcile receipts, releases, orphan objects and interrupted attempts"),
        ("demo", "Publish the six-row handwritten storage oracle; no semantic vector claims"),
        ("qualify", "Exercise publication and process interruption on the actual mounted path"),
    ):
        command = operations.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path)
        command.add_argument("--store-root", type=Path, help="Override the configured store root")
        command.add_argument("--cache-root", type=Path, help="Override the disposable cache root")
        command.add_argument("--json", action="store_true", dest="as_json")
        command.add_argument("--output", type=Path, help="Save a readable report outside the store")
        if name in {"publish", "demo"}:
            command.add_argument("--partition-rows", type=int)
            if name == "publish":
                command.add_argument("--namespace", choices=("dev", "prod"))
                command.add_argument("--passage-run", type=Path, required=True)
                command.add_argument("--vectors", type=Path, required=True)
                command.add_argument("--vector-ids", type=Path, required=True)
                command.add_argument("--embedding-spec", type=Path, required=True)
            else:
                command.add_argument("--examples-dir", type=Path, default=Path("examples"))
        elif name == "verify":
            command.add_argument(
                "--release-key", required=True, help="Relative releases/...json key"
            )
        elif name == "qualify":
            command.add_argument("--examples-dir", type=Path, default=Path("examples"))
            command.add_argument(
                "--allow-local",
                action="store_true",
                help="Exercise a local filesystem; does not qualify a Lambda network mount",
            )
    selection = commands.add_parser(
        "selection", help="Select the exhaustive topical union from precomputed vectors"
    )
    selection_operations = selection.add_subparsers(dest="selection_command", required=True)
    for name, help_text in (
        ("run", "Select a bounded synthetic-vector dataset and publish both export formats"),
        ("demo", "Verify and export the hand-reviewed synthetic selection oracle"),
        ("release", "Select from verified Phase 3 releases with precomputed query vectors"),
        ("verify", "Verify a complete standalone selection export"),
        ("page", "Read an ordered page after verifying the complete selection export"),
    ):
        command = selection_operations.add_parser(name, help=help_text)
        command.add_argument(
            "--output", type=Path, required=True, help="Standalone selection export store directory"
        )
        command.add_argument("--json", action="store_true", dest="as_json")
        command.add_argument("--report", type=Path, help="Save a report outside immutable stores")
        if name in {"run", "demo", "release"}:
            command.add_argument("--passage-block-size", type=int, default=256)
            command.add_argument("--phrase-batch-size", type=int, default=32)
            command.add_argument("--part-rows", type=int, default=1000)
        if name in {"run", "release"}:
            command.add_argument(
                "--max-rows", type=int, help="Override reader_rows from the resource policy"
            )
        if name == "run":
            command.add_argument("--input", type=Path, required=True, help="SelectionDataset JSON")
            command.add_argument("--engine", choices=("reference", "blocked"), default="blocked")
        elif name == "demo":
            command.add_argument("--oracle", type=Path, default=Path("examples/phase4/oracle.json"))
        elif name == "release":
            command.add_argument("--store-root", type=Path, required=True)
            command.add_argument("--release-key", action="append", required=True)
            command.add_argument("--query", type=Path, required=True, help="QuerySpec JSON")
            command.add_argument("--query-vectors", type=Path, required=True, help="Float32 NPY")
            command.add_argument("--query-vector-ids", type=Path, required=True)
            command.add_argument("--threshold-policy", type=Path, action="append", default=[])
        else:
            command.add_argument("--manifest-key", required=True, help="manifests/<hash>.json key")
            if name == "page":
                command.add_argument("--cursor", type=Path, help="SelectionCursor JSON")
                command.add_argument("--limit", type=int, default=100)
                command.add_argument("--format", choices=("jsonl", "parquet"), default="jsonl")
    from wikivector.campaign_cli import add_campaign_parser
    from wikivector.dump_cli import add_dump_parser
    from wikivector.jobs.cli import add_catalog_job_parsers
    from wikivector.service.cli import add_service_parsers
    from wikivector.workflow_cli import add_workflow_parser

    add_workflow_parser(commands)
    add_dump_parser(commands)
    add_campaign_parser(commands)
    add_catalog_job_parsers(commands)
    add_service_parsers(commands)
    return parser


def _storage(arguments: argparse.Namespace) -> int:
    # Storage dependencies stay lazy: doctor never imports Arrow or reads releases.
    from wikivector.config import load_record
    from wikivector.contracts import EmbeddingSpec
    from wikivector.storage.base import ref_for_file
    from wikivector.storage.fs import BoundedArtifactCache, FilesystemArtifactStore
    from wikivector.storage.manifests import ReleaseReader, reconcile_inventory

    try:
        config = load_config(arguments.config)
        operation = arguments.storage_command
        root = arguments.store_root or (
            config.paths.artifact_root
            if operation == "qualify"
            else config.paths.artifact_root / config.storage.store_subdir
        )
        cache_root = (
            arguments.cache_root
            or config.paths.cache_root / config.storage.cache_subdir / config.storage.namespace
        )
        if not root.is_absolute() or not cache_root.is_absolute():
            raise ValueError("store and cache roots must be absolute filesystem paths")
        if arguments.output is not None and arguments.output.resolve().is_relative_to(
            root.resolve()
        ):
            raise ValueError("reports must be outside the immutable store root")
        if operation in {"verify", "inventory"} and not root.is_dir():
            raise ValueError("store root does not exist; select the existing artifact store")
        store = FilesystemArtifactStore(root)
        failed = False
        report: BaseModel
        if operation == "qualify":
            from wikivector.storage.qualification import qualify_storage

            report = qualify_storage(
                root,
                cache_root,
                require_network_mount=not arguments.allow_local,
                examples_root=arguments.examples_dir,
            )
            failed = report.status != "pass"
        elif operation == "inventory":
            report = reconcile_inventory(store)
            failed = not report.ok
        elif operation == "verify":
            # Resolve through the store's safe key policy before reading a root manifest.
            from wikivector.storage.base import validate_key

            key = validate_key(arguments.release_key)
            if not key.startswith("releases/") or not key.endswith(".json"):
                raise ValueError("select an immutable releases/<identity>.json key")
            reference = ref_for_file(root / key, key, "application/json")
            cache = BoundedArtifactCache(store, cache_root, config.storage.cache_max_bytes)
            report = ReleaseReader(store, cache=cache).verify(reference)
        else:
            from wikivector.storage.importer import publish_passage_run

            scratch = config.paths.cache_root / "phase3-work" / config.storage.namespace
            scratch.mkdir(parents=True, exist_ok=True)
            if operation == "demo":
                from wikivector.storage.demo import prepare_oracle_inputs

                with tempfile.TemporaryDirectory(prefix="oracle-", dir=scratch) as temporary:
                    run, vectors, ids, embedding = prepare_oracle_inputs(
                        arguments.examples_dir, Path(temporary) / "inputs"
                    )
                    report = publish_passage_run(
                        store,
                        run_root=run,
                        vectors_path=vectors,
                        vector_ids_path=ids,
                        embedding=embedding,
                        namespace="dev",
                        partition_rows=(
                            2 if arguments.partition_rows is None else arguments.partition_rows
                        ),
                        scratch_root=scratch,
                    )
            else:
                report = publish_passage_run(
                    store,
                    run_root=arguments.passage_run,
                    vectors_path=arguments.vectors,
                    vector_ids_path=arguments.vector_ids,
                    embedding=load_record(arguments.embedding_spec, EmbeddingSpec),
                    namespace=arguments.namespace or config.storage.namespace,
                    partition_rows=(
                        config.storage.shard_rows
                        if arguments.partition_rows is None
                        else arguments.partition_rows
                    ),
                    scratch_root=scratch,
                )
        rendered = report.model_dump_json(indent=2)
        if arguments.output is not None:
            _write_report(arguments.output, rendered)
        if arguments.as_json:
            print(rendered)
        else:
            print(f"Storage {operation}: {'FAIL' if failed else 'PASS'}")
            print(f"Store root (this environment): {root}")
            print(rendered)
        return 1 if failed else 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"Storage operation failed: {error}", file=sys.stderr)
        return 2


def _passages(arguments: argparse.Namespace) -> int:
    # Keep parser/tokenizer/pipeline imports independent of basic CPU/GPU doctor.
    from wikivector.config import load_record
    from wikivector.contracts import ParserSpec, SourceSnapshot
    from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
    from wikivector.embedding.tokenization import PinnedTokenizer
    from wikivector.pipeline import build_passages
    from wikivector.source.chunk import ChunkingPolicy

    try:
        config = load_config(arguments.config)
        if config.model.revision is None:
            raise ValueError("Pin model.revision before constructing passages")
        cache = arguments.cache_dir or config.paths.cache_root / config.model.cache_subdir
        tokenizer = PinnedTokenizer.from_cache(
            cache, repository=config.model.repository, revision=config.model.revision
        )
        snapshot = load_record(arguments.snapshot, SourceSnapshot)
        input_policy = (
            load_record(arguments.input_policy, InputPolicy) if arguments.input_policy else None
        )
        chunking_policy = (
            load_record(arguments.chunking_policy, ChunkingPolicy)
            if arguments.chunking_policy
            else None
        )
        parser_spec = (
            load_record(arguments.parser_spec, ParserSpec) if arguments.parser_spec else None
        )
        receipt = build_passages(
            source_root=arguments.source_root,
            snapshot=snapshot,
            builder=EmbeddingInputBuilder(tokenizer, input_policy),
            output=arguments.output,
            chunking_policy=chunking_policy,
            parser_spec=parser_spec,
        )
    except (ConfigError, ValueError, OSError) as error:
        print(f"Passage build failed: {error}", file=sys.stderr)
        return 2
    if arguments.as_json:
        print(receipt.model_dump_json(indent=2))
    else:
        print(
            f"Built {receipt.passages} passages from {receipt.documents} documents; "
            f"covered {receipt.covered_blocks}/{receipt.eligible_blocks} eligible blocks."
        )
        print(f"Receipt: {arguments.output / 'run.json'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "passages":
        return _passages(arguments)
    if arguments.command == "storage":
        return _storage(arguments)
    if arguments.command == "selection":
        from wikivector.selection.cli import run_selection

        return run_selection(arguments)
    if arguments.command == "workflow":
        from wikivector.workflow_cli import run_workflow_command

        return run_workflow_command(arguments)
    if arguments.command == "dump":
        from wikivector.dump_cli import run_dump_command

        return run_dump_command(arguments)
    if arguments.command == "campaign":
        from wikivector.campaign_cli import run_campaign_command

        return run_campaign_command(arguments)
    if arguments.command in {"catalog", "jobs"}:
        from wikivector.jobs.cli import run_catalog_job_command

        return run_catalog_job_command(arguments)
    if arguments.command in {"index", "api"}:
        from wikivector.service.cli import run_service_command

        return run_service_command(arguments)
    device = cast(Device, arguments.device)
    try:
        config = load_config(arguments.config)
    except ConfigError as error:
        report = make_report(
            target=None,
            device=device,
            checks=[CheckResult(name="configuration", status="fail", message=str(error))],
        )
        exit_code = 2
    else:
        report = run_doctor(
            config,
            device=device,
            services=arguments.services,
            require_cache=arguments.require_cache,
        )
        exit_code = report.exit_code
    _print_report(report, as_json=arguments.as_json)
    if arguments.output is not None:
        try:
            _write_report(arguments.output, report.model_dump_json(indent=2))
        except OSError as error:
            print(f"Unable to save environment report ({type(error).__name__})", file=sys.stderr)
            return 2
    return exit_code
