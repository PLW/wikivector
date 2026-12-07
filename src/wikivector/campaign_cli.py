"""Lazy campaign CLI: pin sources, prepare queries, score, ingest and select."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def add_campaign_parser(commands: Any) -> None:
    campaign = commands.add_parser(
        "campaign", help="Run resumable multi-shard extraction campaigns"
    )
    operations = campaign.add_subparsers(dest="campaign_command", required=True)
    for name, help_text in (
        ("inventory", "Verify official checksums and pin one inventory per shard"),
        ("prepare-query", "Encode independent CSV queries once; no thresholds are implied"),
        ("screen", "Screen titles and leads into a reduced article corpus without embedding"),
        ("screen-diagnostics", "Explain a bounded prefix of saved screening decisions"),
        ("score", "Score a bounded saved-vector pilot and export review examples"),
        ("run", "Ingest/resume an archive, optionally selecting each committed batch"),
        ("run-stream", "Select after encoding and retain only accepted passages and vectors"),
        ("select", "Apply explicit calibrated thresholds to completed shard stores"),
        ("select-committed", "Select a frozen committed prefix, including unfinished shards"),
        ("failures", "Read failed source outcomes without replaying passage/vector artifacts"),
        ("status", "Inspect shard completion and checkpoint counts without a full audit"),
        ("verify", "Independently verify source stores and cross-shard identities"),
    ):
        operation = operations.add_parser(name, help=help_text)
        operation.add_argument("--plan", type=Path, required=True)
        operation.add_argument("--json", action="store_true", dest="as_json")
        if name in {
            "run",
            "run-stream",
            "select",
            "select-committed",
            "score",
            "verify",
            "failures",
            "screen",
            "screen-diagnostics",
        }:
            operation.add_argument(
                "--shard",
                required=name == "select-committed",
                default="first" if name in {"failures", "screen-diagnostics"} else None,
                help="Pinned shard ID, or 'first'; selection preview requires one shard",
            )
        if name in {"run", "run-stream", "select", "select-committed"}:
            thresholds = operation.add_mutually_exclusive_group(required=name != "run")
            thresholds.add_argument("--threshold", type=float, help="Explicit common cosine cutoff")
            thresholds.add_argument(
                "--thresholds", type=Path, help="JSON default/group/phrase cutoffs"
            )
        if name in {"run", "run-stream", "screen"}:
            operation.add_argument(
                "--max-batches", type=int, help="Pause after N new batches in a shard"
            )
            operation.add_argument(
                "--max-shards", type=int, help="Visit at most N shards this invocation"
            )
            operation.add_argument(
                "--cpu-workers",
                default="auto" if name == "screen" else "1",
                metavar="auto|N",
                help=(
                    "Concurrent shard readers; auto uses available CPUs minus two"
                    if name == "screen"
                    else "CPU parse/chunk processes; auto leaves two available CPUs for coordination"
                ),
            )
        if name in {"run", "run-stream"}:
            operation.add_argument(
                "--cpu-prefetch",
                type=int,
                help="Maximum outstanding preparation tasks (default twice the CPU workers)",
            )
        if name == "screen":
            operation.add_argument("--screening-policy", type=Path, required=True)
        if name == "screen-diagnostics":
            operation.add_argument("--screened-corpus", type=Path, required=True)
            operation.add_argument(
                "--max-batches",
                type=int,
                default=16,
                help="Inspect at most N saved batches from the start of the shard (default 16)",
            )
            operation.add_argument("--examples-per-reason", type=int, default=3)
        if name == "run-stream":
            operation.add_argument(
                "--screened-corpus",
                type=Path,
                help="Completed title/lead candidate corpus; reads admitted articles instead of XML",
            )
            operation.add_argument(
                "--after-committed",
                action="store_true",
                help="Continue after an archived checkpoint; export that earlier prefix separately",
            )
        if name == "select-committed":
            operation.add_argument(
                "--max-releases",
                type=int,
                help="Preview at most N nonempty committed releases; omit to select the frozen prefix",
            )
        if name == "failures":
            operation.add_argument("--limit", type=int, default=100)
        if name == "score":
            operation.add_argument(
                "--workflow-root", type=Path, help="Existing bounded workflow directory"
            )
            operation.add_argument("--max-releases", type=int, default=16)
            operation.add_argument("--max-rows", type=int, default=200000)
            operation.add_argument("--output", type=Path)
            operation.add_argument("--review-per-query", type=int, default=10)
            operation.add_argument("--random-review-rows", type=int, default=200)


def run_campaign_command(arguments: argparse.Namespace) -> int:
    from wikivector.campaign import (
        CampaignPlan,
        DiskReserveError,
        campaign_lock,
        check_disk,
        create_inventory,
        query_directory,
        run_campaign,
        select_campaign,
        status,
        verify_campaign,
    )
    from wikivector.campaign_queries import bind_query, load_prepared_bank, prepare_query_bank
    from wikivector.config import load_record
    from wikivector.dump_pipeline import DumpEncoder
    from wikivector.embedding.input import EmbeddingInputBuilder

    try:
        plan = load_record(arguments.plan, CampaignPlan)
        operation = arguments.campaign_command
        if operation == "status":
            payload = status(plan)
        elif operation == "failures":
            from wikivector.campaign_prefix import inspect_failures

            payload = inspect_failures(plan, shard_id=arguments.shard, limit=arguments.limit)
        elif operation == "screen-diagnostics":
            from wikivector.campaign_screen_diagnostics import inspect_screening

            payload = inspect_screening(
                plan,
                arguments.screened_corpus,
                shard_id=arguments.shard,
                max_batches=arguments.max_batches,
                examples_per_reason=arguments.examples_per_reason,
            )
        else:
            with campaign_lock(plan):
                check_disk(plan)
                if operation == "inventory":
                    payload = create_inventory(plan).model_dump(mode="json")
                elif operation == "screen":
                    from wikivector.campaign_screen import screen_campaign
                    from wikivector.source.article_screen import ScreeningPolicy

                    policy = load_record(arguments.screening_policy, ScreeningPolicy)
                    payload = screen_campaign(
                        plan,
                        policy,
                        shard_id=arguments.shard,
                        cpu_workers=arguments.cpu_workers,
                        max_shards=arguments.max_shards,
                        max_batches=arguments.max_batches,
                    )
                elif operation == "prepare-query":
                    from wikivector.embedding.e5 import E5Encoder

                    output = query_directory(plan)
                    if (output / "manifest.json").is_file():
                        prepared, _ = load_prepared_bank(output)
                    else:
                        encoder = E5Encoder.from_cache(
                            plan.cache_dir,
                            input_policy=plan.input_policy,
                            device="cpu",
                            batch_size=8,
                            cpu_threads=plan.cpu_threads,
                        )
                        prepared = prepare_query_bank(plan.query_bank, output, encoder=encoder)
                    if prepared.input_policy != plan.input_policy:
                        raise ValueError("prepared query policy differs from the campaign plan")
                    payload = {
                        "prepared_id": prepared.prepared_id,
                        "bank_id": prepared.bank_id,
                        "queries": len(prepared.phrases),
                        "output": str(output),
                    }
                elif operation == "score":
                    from wikivector.campaign_diagnostics import score_campaign

                    payload = score_campaign(
                        plan,
                        workflow_root=arguments.workflow_root,
                        shard_id=arguments.shard,
                        max_releases=arguments.max_releases,
                        max_rows=arguments.max_rows,
                        output=arguments.output,
                        review_per_query=arguments.review_per_query,
                        random_review_rows=arguments.random_review_rows,
                    )
                elif operation == "verify":
                    payload = verify_campaign(plan, shard_id=arguments.shard)
                else:
                    selection = None
                    if arguments.threshold is not None or arguments.thresholds is not None:
                        prepared, vectors = load_prepared_bank(query_directory(plan))
                        if prepared.input_policy != plan.input_policy:
                            raise ValueError(
                                "prepared queries differ from the campaign input policy"
                            )
                        query = bind_query(
                            prepared, threshold=arguments.threshold, thresholds=arguments.thresholds
                        )
                        selection = (prepared, vectors, query)
                    if operation == "select":
                        assert selection is not None
                        payload = select_campaign(plan, *selection, shard_id=arguments.shard)
                    elif operation == "select-committed":
                        from wikivector.campaign_prefix import select_committed_campaign

                        assert selection is not None
                        payload = select_committed_campaign(
                            plan,
                            *selection,
                            shard_id=arguments.shard,
                            max_releases=arguments.max_releases,
                        )
                    elif operation in {"run", "run-stream"}:

                        def encoder_factory() -> tuple[EmbeddingInputBuilder, DumpEncoder]:
                            from wikivector.embedding.e5 import E5Encoder

                            encoder = E5Encoder.from_cache(
                                plan.cache_dir,
                                input_policy=plan.input_policy,
                                device=plan.passage_device,
                                batch_size=plan.encode_batch_rows,
                                cpu_threads=plan.cpu_threads,
                            )
                            return encoder.builder, encoder

                        if operation == "run-stream":
                            from wikivector.campaign_stream import run_stream_campaign

                            assert selection is not None
                            payload = run_stream_campaign(
                                plan,
                                *selection,
                                encoder_factory=encoder_factory,
                                shard_id=arguments.shard,
                                max_batches=arguments.max_batches,
                                max_shards=arguments.max_shards,
                                cpu_workers=arguments.cpu_workers,
                                cpu_prefetch=arguments.cpu_prefetch,
                                after_committed=arguments.after_committed,
                                screened_corpus=arguments.screened_corpus,
                            )
                        else:
                            payload = run_campaign(
                                plan,
                                encoder_factory=encoder_factory,
                                shard_id=arguments.shard,
                                max_batches=arguments.max_batches,
                                max_shards=arguments.max_shards,
                                selection=selection,
                                cpu_workers=arguments.cpu_workers,
                                cpu_prefetch=arguments.cpu_prefetch,
                            )
                    else:
                        raise ValueError(f"unsupported campaign operation: {operation}")
        print(json.dumps({"operation": operation, **payload}, indent=2, allow_nan=False))
        return 0
    except DiskReserveError as error:
        print(
            json.dumps({"state": "paused", "reason": "disk_reserve", "error": str(error)}),
            file=sys.stderr,
        )
        return 75
    except (ValueError, OSError, RuntimeError) as error:
        print(f"campaign: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("campaign: interrupted; committed checkpoints are retained", file=sys.stderr)
        return 130
