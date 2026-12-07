"""Bounded, saved-vector score reports; no thresholds are silently deployed."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from wikivector.campaign import (
    CampaignPlan,
    check_disk,
    choose_shards,
    load_inventory,
    progress,
    query_directory,
    save_json,
    shard_store,
)
from wikivector.campaign_queries import bind_query, load_prepared_bank
from wikivector.config import load_record, resolve_query
from wikivector.contracts import ArtifactRef
from wikivector.dump_pipeline import iter_dump_releases, verify_dump_run
from wikivector.identity import config_hash
from wikivector.selection.inputs import SelectionInput
from wikivector.selection.numerics import score_matrix
from wikivector.selection.source import from_storage_releases
from wikivector.storage.base import IntegrityError, publish_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.workflow_records import WorkflowManifest


def score_campaign(
    plan: CampaignPlan,
    *,
    workflow_root: Path | None = None,
    shard_id: str | None = None,
    max_releases: int = 16,
    output: Path | None = None,
    max_rows: int = 200000,
    review_per_query: int = 10,
    random_review_rows: int = 200,
    cutoffs: tuple[float, ...] = (0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.85),
) -> dict[str, Any]:
    if max_releases < 1 or not 1 <= max_rows <= 1_000_000:
        raise ValueError("score limits must be positive and max_rows must not exceed 1000000")
    if not 0 <= review_per_query <= 100 or not 0 <= random_review_rows <= 1000:
        raise ValueError("review sample sizes exceed their bounded limits")
    if workflow_root is not None and shard_id is not None:
        raise ValueError("choose either a saved workflow or a campaign shard")
    if not 1 <= len(cutoffs) <= 256 or any(
        type(cut) not in (int, float) or not math.isfinite(cut) or not -1 <= cut <= 1
        for cut in cutoffs
    ):
        raise ValueError("cutoffs must contain 1-256 finite cosine values in [-1, 1]")
    prepared, vectors = load_prepared_bank(query_directory(plan))
    # This threshold serves the read adapter only; no match-all selection/export occurs.
    query = bind_query(prepared, threshold=-1.0)
    resolved = resolve_query(
        query, corpus_embedding=prepared.embedding, encoder_embedding=prepared.embedding
    )
    if workflow_root is not None:
        manifest = load_record(workflow_root / "workflow.json", WorkflowManifest)
        source = FilesystemArtifactStore(workflow_root / manifest.source_store)
        references = [manifest.publication.release]
        source_identity = manifest.workflow_id
    else:
        inventory = load_inventory(plan)
        shard = choose_shards(inventory, shard_id or "first")[0]
        source = shard_store(plan, shard)
        verified = verify_dump_run(
            source,
            run_name=shard.run_name,
            namespace=plan.namespace,
            state_root=plan.state_root / "shards" / shard.shard_id,
        )
        if verified.counts.failed:
            raise ValueError("diagnostic source has failed outcomes; inspect ingestion report")
        references = []
        for ref in iter_dump_releases(source, run_name=shard.run_name, namespace=plan.namespace):
            references.append(ref)
            if len(references) >= max_releases:
                break
        source_identity = shard.run_name
    if not references:
        raise ValueError("no accepted vector releases are available for scoring")
    descriptor = {
        "prepared_id": prepared.prepared_id,
        "source": source_identity,
        "source_store": str(source.root),
        "source_releases": [ref.model_dump(mode="json") for ref in references],
        "cutoffs": list(cutoffs),
        "max_rows": max_rows,
        "review_per_query": review_per_query,
        "random_review_rows": random_review_rows,
        "seed": 61206,
        "implementation": "wikivector.campaign-score.v1",
    }
    digest = config_hash(descriptor)
    output = output or plan.report_root / "scores" / digest
    output = output.resolve()
    for protected in (plan.source_root, plan.artifact_root, plan.state_root, plan.cache_dir):
        if output.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(output):
            raise ValueError(
                "diagnostic output must be separate from source, artifacts, state and cache"
            )
    if workflow_root and (
        output.is_relative_to(workflow_root.resolve())
        or workflow_root.resolve().is_relative_to(output)
    ):
        raise ValueError("diagnostic output must be separate from the saved workflow")
    target = FilesystemArtifactStore(output)
    save_json(target, "request.json", descriptor)
    if (output / "completion.json").is_file():
        completion = json.loads(target.read_key("completion.json"))
        summary = json.loads(target.read_bytes(ArtifactRef.model_validate(completion["summary"])))
        if summary["request_sha256"] != digest or summary["request"] != descriptor:
            raise IntegrityError("diagnostic summary belongs to another request")
        for record in summary["artifacts"]:
            target.verified_path(ArtifactRef.model_validate(record))
        return {**summary, "output": str(output), "reused": True}
    check_disk(plan)
    plan.state_root.mkdir(parents=True, exist_ok=True)
    best: list[list[dict[str, Any]]] = [[] for _ in prepared.phrases]
    reservoir: list[dict[str, Any]] = []
    rng = np.random.default_rng(61206)
    scores_parts = []
    artifacts = []
    row_count = 0
    passage_ids: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="campaign-scores-", dir=plan.state_root) as temporary:
        for part, reference in enumerate(references):
            check_disk(plan)
            data = from_storage_releases(
                source,
                [reference],
                query=resolved,
                phrase_ids=prepared.phrase_ids,
                phrase_vectors=vectors,
                max_rows=max_rows,
                repeat_verification=False,
            )
            if row_count + len(data.rows) > max_rows:
                raise ValueError(
                    "diagnostic releases exceed max_rows; use fewer releases or raise the explicit bound"
                )
            scores = np.empty((len(data.rows), len(vectors)), dtype=np.float64)
            for begin in range(0, len(data.rows), 256):
                batch = np.stack([row.vector for row in data.rows[begin : begin + 256]])
                scores[begin : begin + len(batch)] = score_matrix(batch, vectors)
            prefix = f"part-{part:04d}"
            score_path = Path(temporary) / f"{prefix}.npy"
            np.save(score_path, scores, allow_pickle=False)
            artifacts.append(
                publish_file(
                    target, score_path, path=score_path.name, media_type="application/x-npy"
                )
            )
            ids_path = Path(temporary) / f"{prefix}.rows.jsonl"

            def review_row(
                index: int,
                *,
                data: SelectionInput = data,
                reference: ArtifactRef = reference,
                scores: npt.NDArray[np.float64] = scores,
            ) -> dict[str, Any]:
                row = data.rows[index]
                return {
                    "passage": row.passage.model_dump(mode="json"),
                    "occurrence": row.occurrence.model_dump(mode="json"),
                    "source_store": str(source.root),
                    "source_release": reference.model_dump(mode="json"),
                    "scores": dict(
                        zip(prepared.phrase_ids, map(float, scores[index]), strict=True)
                    ),
                }

            with ids_path.open("w", encoding="utf-8") as handle:
                for index, row in enumerate(data.rows):
                    passage_ids.add(row.passage.passage_id)
                    handle.write(
                        json.dumps(
                            {
                                "row": index,
                                "passage_id": row.passage.passage_id,
                                "source_id": row.occurrence.source_id,
                                "row_index": row.occurrence.row_index,
                            }
                        )
                        + "\n"
                    )
                    seen = row_count + index + 1
                    if len(reservoir) < random_review_rows:
                        reservoir.append(review_row(index))
                    elif random_review_rows:
                        choice = int(rng.integers(seen))
                        if choice < random_review_rows:
                            reservoir[choice] = review_row(index)
            artifacts.append(
                publish_file(
                    target, ids_path, path=ids_path.name, media_type="application/x-ndjson"
                )
            )
            for column, phrase_id in enumerate(prepared.phrase_ids):
                if review_per_query:
                    indices = np.argsort(-scores[:, column], kind="stable")[:review_per_query]
                    best[column].extend(review_row(int(index)) for index in indices)
                    best[column].sort(
                        key=lambda row: (-row["scores"][phrase_id], row["passage"]["passage_id"])
                    )
                    del best[column][review_per_query:]
            scores_parts.append(scores)
            row_count += len(data.rows)
            progress("scores_saved", part=part, rows=row_count, phrases=len(vectors))
        all_scores = np.concatenate(scores_parts, axis=0)
        if not row_count:
            raise ValueError("diagnostic source contains no passage rows")
        quantiles = np.quantile(all_scores, (0.50, 0.95, 0.99), axis=0)
        review_path = Path(temporary) / "review.jsonl"
        with review_path.open("w", encoding="utf-8") as handle:
            for phrase, rows in zip(prepared.phrases, best, strict=True):
                for rank, review_item in enumerate(rows, start=1):
                    handle.write(
                        json.dumps(
                            {
                                "sample_kind": "per_query_top",
                                "phrase_id": phrase.phrase_id,
                                "group_id": phrase.group_id,
                                "rank": rank,
                                **review_item,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            for random_item in reservoir:
                handle.write(
                    json.dumps({"sample_kind": "uniform_random", **random_item}, ensure_ascii=False)
                    + "\n"
                )
        artifacts.append(
            publish_file(
                target, review_path, path="review.jsonl", media_type="application/x-ndjson"
            )
        )
        summary = {
            "request_sha256": digest,
            "request": descriptor,
            "rows": row_count,
            "unique_passages": len(passage_ids),
            "phrase_ids": list(prepared.phrase_ids),
            "queries": [
                {
                    "phrase_id": phrase.phrase_id,
                    "group_id": phrase.group_id,
                    "median": float(quantiles[0, i]),
                    "p95": float(quantiles[1, i]),
                    "p99": float(quantiles[2, i]),
                    "max": float(all_scores[:, i].max()),
                    "matches": {
                        str(cut): int(np.count_nonzero(all_scores[:, i] >= cut)) for cut in cutoffs
                    },
                }
                for i, phrase in enumerate(prepared.phrases)
            ],
            "union_counts": {
                str(cut): int(np.count_nonzero(np.max(all_scores, axis=1) >= cut))
                for cut in cutoffs
            },
            "artifacts": [ref.model_dump(mode="json") for ref in artifacts],
            "scope": "bounded source rows; counts are not relevance judgments or Wikipedia-wide recall",
            "review_note": "top-query examples overlap and are biased; uniform sample is over these source rows only",
        }
        summary_ref = save_json(target, "summary.json", summary)
        save_json(
            target,
            "completion.json",
            {"request_sha256": digest, "summary": summary_ref.model_dump(mode="json")},
        )
    return {**summary, "output": str(output), "reused": False}
