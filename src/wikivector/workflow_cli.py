"""Lazy CLI registration and orchestration for cached-model workflows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def add_workflow_parser(commands: Any) -> None:
    """Register arguments without importing NumPy, Arrow, Torch or model adapters."""
    workflow = commands.add_parser("workflow", help="Run or replay a complete encoder workflow")
    operations = workflow.add_subparsers(dest="workflow_command", required=True)
    run = operations.add_parser("run", help="Parse, encode, publish, select and verify offline")
    for name in ("source-root", "snapshot", "query", "output"):
        run.add_argument("--" + name, type=Path, required=True)
    for name in (
        "config",
        "cache-dir",
        "input-policy",
        "chunking-policy",
        "parser-spec",
        "validation-policy",
    ):
        run.add_argument("--" + name, type=Path)
    run.add_argument("--passage-device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--namespace", choices=("dev", "prod"))
    run.add_argument("--embedding-batch-size", type=int, default=32)
    run.add_argument("--query-batch-size", type=int, default=8)
    run.add_argument("--cpu-threads", type=int, default=4)
    run.add_argument("--minimum-documents", type=int, default=1)
    run.add_argument("--maximum-documents", type=int, default=1000)
    run.add_argument("--maximum-passages", type=int, default=100_000)
    run.add_argument("--shard-rows", type=int, default=65_536)
    run.add_argument("--passage-block-size", type=int, default=256)
    run.add_argument("--phrase-batch-size", type=int, default=32)
    run.add_argument("--part-rows", type=int, default=1000)
    replay = operations.add_parser("replay", help="Recheck exact membership using saved vectors")
    replay.add_argument("--manifest", type=Path, required=True)
    replay.add_argument("--output", type=Path, help="Optional separate replay export store")
    replay.add_argument("--passage-block-size", type=int, default=127)
    replay.add_argument("--phrase-batch-size", type=int, default=2)
    replay.add_argument("--part-rows", type=int, default=500)
    for command in (run, replay):
        command.add_argument("--report", type=Path, help="Report outside immutable/source stores")
        command.add_argument("--json", action="store_true", dest="as_json")


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _check_report(arguments: argparse.Namespace, *, resolved_cache: Path | None = None) -> None:
    if arguments.report is None:
        return
    report = _absolute(arguments.report).resolve()
    roots = [getattr(arguments, "output", None), getattr(arguments, "source_root", None)]
    manifest = getattr(arguments, "manifest", None)
    if manifest is not None:
        roots.append(manifest.parent)
    cache = resolved_cache or getattr(arguments, "cache_dir", None)
    if cache is not None:
        roots.append(cache)
    if any(report.is_relative_to(_absolute(root).resolve()) for root in roots if root is not None):
        raise ValueError(
            "workflow reports must be outside source, cache and immutable output roots"
        )
    for name in (
        "snapshot",
        "query",
        "input_policy",
        "chunking_policy",
        "parser_spec",
        "config",
        "validation_policy",
    ):
        item = getattr(arguments, name, None)
        if item is not None and report == _absolute(item).resolve():
            raise ValueError("workflow report must not replace an input/configuration file")


def run_workflow_command(arguments: argparse.Namespace) -> int:
    """Download-free execution; a missing model cache is an actionable error."""
    from wikivector.cli import _write_report
    from wikivector.config import ConfigError, load_config, load_record
    from wikivector.contracts import ParserSpec, SourceSnapshot
    from wikivector.embedding.input import InputPolicy
    from wikivector.progress import ProgressReporter
    from wikivector.selection.records import NUMERICAL_POLICY
    from wikivector.source.chunk import ChunkingPolicy
    from wikivector.validation import WorkflowValidationPolicy
    from wikivector.workflow import replay_workflow, run_workflow
    from wikivector.workflow_records import WorkflowOptions, WorkflowQueryPlan

    try:
        _check_report(arguments)
        operation = arguments.workflow_command
        if operation == "run":
            from wikivector.embedding.e5 import E5Encoder
            from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION

            # A saved regeneration command supplies its exact cache/options and
            # can run outside a checkout. Target configuration remains explicit
            # through --config/WV_CONFIG, or required when resolving a default cache.
            config = (
                load_config(arguments.config)
                if arguments.config is not None
                or os.environ.get("WV_CONFIG")
                or arguments.cache_dir is None
                else None
            )
            if config is not None and (config.model.repository, config.model.revision) != (
                E5_REPOSITORY,
                E5_REVISION,
            ):
                raise ValueError("Phase 5 requires its pinned intfloat/e5-base-v2 model/tokenizer")
            validation = (
                load_record(arguments.validation_policy, WorkflowValidationPolicy)
                if arguments.validation_policy is not None
                else config.validation
                if config is not None
                else WorkflowValidationPolicy()
            )
            progress = ProgressReporter(enabled=validation.progress)
            cache = arguments.cache_dir
            if cache is None:
                assert config is not None
                cache = config.paths.cache_root / config.model.cache_subdir
            _check_report(arguments, resolved_cache=cache)
            actual_config = (
                arguments.config or os.environ.get("WV_CONFIG") or Path("configs/a10.yaml")
            )
            if arguments.report is not None and _absolute(arguments.report).resolve() == (
                _absolute(Path(actual_config)).resolve()
            ):
                raise ValueError("workflow report must not replace the resolved configuration file")
            output_path, cache_path = (
                _absolute(arguments.output).resolve(),
                _absolute(cache).resolve(),
            )
            if output_path.is_relative_to(cache_path) or cache_path.is_relative_to(output_path):
                raise ValueError("workflow output and model cache must be separate directories")
            source_path = _absolute(arguments.source_root).resolve()
            if output_path.is_relative_to(source_path) or source_path.is_relative_to(output_path):
                raise ValueError("source root and workflow output must be separate directories")
            options = WorkflowOptions(
                namespace=arguments.namespace or (config.storage.namespace if config else "dev"),
                passage_device=arguments.passage_device,
                embedding_batch_size=arguments.embedding_batch_size,
                query_batch_size=arguments.query_batch_size,
                cpu_threads=arguments.cpu_threads,
                minimum_documents=arguments.minimum_documents,
                maximum_documents=arguments.maximum_documents,
                maximum_passages=arguments.maximum_passages,
                shard_rows=arguments.shard_rows,
                passage_block_size=arguments.passage_block_size,
                phrase_batch_size=arguments.phrase_batch_size,
                part_rows=arguments.part_rows,
            )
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
            snapshot = load_record(arguments.snapshot, SourceSnapshot)
            plan = load_record(arguments.query, WorkflowQueryPlan)
            with progress.stage("load_query_encoder", device="cpu"):
                query_encoder = E5Encoder.from_cache(
                    cache,
                    input_policy=input_policy,
                    device="cpu",
                    batch_size=options.query_batch_size,
                    cpu_threads=options.cpu_threads,
                )
            # Reject query overflow before loading/allocating the passage CUDA model.
            for phrase in plan.phrases:
                query_encoder.builder.render_query(phrase.text)
            with progress.stage("load_passage_encoder", device=arguments.passage_device):
                passage_encoder = E5Encoder.from_cache(
                    cache,
                    input_policy=input_policy,
                    device=arguments.passage_device,
                    batch_size=options.embedding_batch_size,
                    cpu_threads=options.cpu_threads,
                )
            if passage_encoder.model_manifest != query_encoder.model_manifest:
                raise ValueError("query and passage encoders loaded different pinned cache bytes")
            outcome = run_workflow(
                source_root=arguments.source_root,
                snapshot=snapshot,
                query_plan=plan,
                output=arguments.output,
                builder=passage_encoder.builder,
                passage_encoder=passage_encoder,
                query_encoder=query_encoder,
                options=options,
                chunking_policy=chunking_policy,
                parser_spec=parser_spec,
                model_manifest=passage_encoder.model_manifest,
                validation=validation,
                progress=progress,
            )
            manifest = outcome.manifest
            root = outcome.root
            details: dict[str, Any] = {"reused": outcome.reused, "progress": progress.as_dict()}
        elif operation == "replay":
            progress = ProgressReporter()
            replayed = replay_workflow(
                arguments.manifest,
                output=arguments.output,
                passage_block_size=arguments.passage_block_size,
                phrase_batch_size=arguments.phrase_batch_size,
                part_rows=arguments.part_rows,
                progress=progress,
            )
            manifest = replayed.manifest
            root = replayed.root
            details = {
                "replay": replayed.replay.model_dump(mode="json"),
                "replay_export": (
                    replayed.publication.model_dump(mode="json") if replayed.publication else None
                ),
                "replay_output": str(_absolute(arguments.output)) if arguments.output else None,
                "progress": progress.as_dict(),
            }
        else:
            raise ValueError(f"unknown workflow operation: {operation}")
        payload = {
            "operation": operation,
            "output": str(root),
            "manifest_path": str(root / "workflow.json"),
            "workflow_id": manifest.workflow_id,
            "configuration_sha256": manifest.configuration_sha256,
            "embedding_space_id": manifest.configuration.embedding.embedding_space_id,
            "documents": manifest.publication.verification.source_revisions,
            "passages": manifest.publication.verification.vector_rows,
            "selected_passages": manifest.selection.manifest.member_count,
            "source_occurrences": manifest.selection.manifest.occurrence_count,
            "selection_id": manifest.selection.manifest.selection_id,
            "members_sha256": manifest.selection.manifest.members_sha256,
            "source_release": manifest.publication.release.model_dump(mode="json"),
            "selection_manifest": manifest.selection.artifact.model_dump(mode="json"),
            "numerical_policy": NUMERICAL_POLICY,
            "passage_device": manifest.configuration.options.passage_device,
            "query_device": manifest.configuration.options.query_device,
            "completion": manifest.completion,
            "creation_validation": (
                manifest.validation.model_dump(mode="json") if manifest.validation else None
            ),
            "saved_vector_replay": (
                "verified" if operation == "replay" or manifest.replay is not None else "skipped"
            ),
            **details,
        }
        rendered = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
        if arguments.report is not None:
            _write_report(_absolute(arguments.report), rendered)
        if arguments.as_json:
            print(rendered)
        else:
            print(f"Workflow {operation}: PASS")
            print(
                f"Documents: {payload['documents']}; passages: {payload['passages']}; "
                f"selected: {payload['selected_passages']}"
            )
            print(f"Workflow manifest (this environment): {root / 'workflow.json'}")
            print(
                f"Saved-vector replay: {payload['saved_vector_replay']}; "
                f"selection ID: {payload['selection_id']}"
            )
        return 0
    except (ConfigError, ValueError, OSError, RuntimeError, ArithmeticError) as error:
        print(f"Workflow operation failed: {error}", file=sys.stderr)
        return 2
