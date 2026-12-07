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
        ("score", "Score a bounded saved-vector pilot and export review examples"),
        ("run", "Ingest/resume shards, optionally selecting each completed shard"),
        ("select", "Apply explicit calibrated thresholds to completed shard stores"),
        ("status", "Inspect shard completion and checkpoint counts without a full audit"),
        ("verify", "Independently verify source stores and cross-shard identities"),
    ):
        operation = operations.add_parser(name, help=help_text)
        operation.add_argument("--plan", type=Path, required=True)
        operation.add_argument("--json", action="store_true", dest="as_json")
        if name in {"run", "select", "score", "verify"}:
            operation.add_argument("--shard", help="Pinned shard ID, or 'first'; omit for all")
        if name in {"run", "select"}:
            thresholds = operation.add_mutually_exclusive_group(required=name == "select")
            thresholds.add_argument("--threshold", type=float, help="Explicit common cosine cutoff")
            thresholds.add_argument(
                "--thresholds", type=Path, help="JSON default/group/phrase cutoffs"
            )
        if name == "run":
            operation.add_argument(
                "--max-batches", type=int, help="Pause after N new batches in a shard"
            )
            operation.add_argument(
                "--max-shards", type=int, help="Visit at most N shards this invocation"
            )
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
        else:
            with campaign_lock(plan):
                check_disk(plan)
                if operation == "inventory":
                    payload = create_inventory(plan).model_dump(mode="json")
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
                    elif operation == "run":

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

                        payload = run_campaign(
                            plan,
                            encoder_factory=encoder_factory,
                            shard_id=arguments.shard,
                            max_batches=arguments.max_batches,
                            max_shards=arguments.max_shards,
                            selection=selection,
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
