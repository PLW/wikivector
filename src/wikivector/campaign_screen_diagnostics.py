"""Bounded, read-only diagnostics for committed title/lead screening batches."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wikivector.campaign import CampaignPlan, choose_shards, load_inventory
from wikivector.campaign_screen import (
    RejectedArticleSample,
    ScreenedCandidate,
    ScreeningBatchReceipt,
    ScreeningConfiguration,
    ScreeningCounts,
    _check_receipt,
    _sum,
)
from wikivector.contracts import ArtifactRef
from wikivector.dump_pipeline import _lines, _optional
from wikivector.pipeline_records import DumpCursor
from wikivector.source.inventory import DumpInventory
from wikivector.storage.base import IntegrityError
from wikivector.storage.fs import FilesystemArtifactStore


def _example(row: ScreenedCandidate | RejectedArticleSample) -> dict[str, Any]:
    outcome, decision = row.outcome, row.decision
    result: dict[str, Any] = {
        "title": outcome.title,
        "page_id": outcome.page_id,
        "source_ordinal": outcome.ordinal,
        "decision_reason": decision.reason,
        "lead_status": decision.lead.status,
        "lead_reason": decision.lead.reason,
        "lead_excerpt": decision.lead.text[:600],
        "matched_rule_ids": list(decision.matched_rule_ids),
        "matches": [item.model_dump(mode="json") for item in decision.matches],
    }
    if outcome.record is not None:
        result["source_prefix"] = outcome.record.text[:1024]
    quality = getattr(decision, "quality", None)
    if quality is not None:
        result["quality"] = quality.model_dump(mode="json")
    return result


def inspect_screening(
    plan: CampaignPlan,
    screened_corpus: str | Path,
    *,
    shard_id: str = "first",
    max_batches: int = 16,
    examples_per_reason: int = 3,
) -> dict[str, Any]:
    """Inspect a bounded committed prefix, without requiring a completed manifest.

    Candidate reason counts cover every candidate in the inspected batches.
    Rejected example details come only from the stored deterministic audit sample.
    Payload hashes and receipt/candidate counts are checked; this is not a full
    source audit or a rerun of screening decisions.
    """
    if type(max_batches) is not int or max_batches < 1:
        raise ValueError("max_batches must be a positive integer")
    if type(examples_per_reason) is not int or not 0 <= examples_per_reason <= 100:
        raise ValueError("examples_per_reason must be an integer between 0 and 100")
    root = Path(screened_corpus)
    if not root.is_dir() or not plan.artifact_root.is_dir():
        raise ValueError("screened corpus and campaign artifact directories must already exist")
    shard = choose_shards(load_inventory(plan), shard_id)[0]
    store = FilesystemArtifactStore(root)
    prefix = f"shards/{shard.shard_id}"
    found = _optional(store, f"{prefix}/configuration.json", ScreeningConfiguration)
    if found is None:
        raise ValueError(f"screened shard {shard.shard_id} has no saved configuration")
    config = found[1]
    pinned_inventory = DumpInventory.model_validate_json(
        FilesystemArtifactStore(plan.artifact_root).read_bytes(shard.inventory)
    )
    if (
        config.plan_sha256 != plan.plan_sha256
        or config.shard_id != shard.shard_id
        or config.source_inventory != pinned_inventory
    ):
        raise IntegrityError("screening configuration differs from the requested campaign/shard")

    counts = ScreeningCounts()
    cursor = DumpCursor()
    previous: ArtifactRef | None = None
    checked_batches = 0
    decisions: Counter[str] = Counter()
    exact_decisions_available = True
    candidate_decisions: Counter[str] = Counter()
    unknown_only_reasons: Counter[str] = Counter()
    candidate_unknown_reasons: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    excluded_reasons: Counter[str] = Counter()
    rejected_sample_reasons: Counter[str] = Counter()
    unknown_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejection_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    match_examples: list[dict[str, Any]] = []

    for sequence in range(max_batches):
        saved = _optional(store, f"{prefix}/receipts/{sequence:012d}.json", ScreeningBatchReceipt)
        if saved is None:
            break
        reference, receipt = saved
        if receipt.sequence != sequence or receipt.previous_receipt != previous:
            raise IntegrityError("screening diagnostic receipt chain is discontinuous")
        _check_receipt(config, receipt, cursor)
        receipt_decisions = getattr(receipt, "decision_counts", None)
        if receipt_decisions is None:
            if config.policy.implementation == "wikivector.article-screen.v1":
                receipt_decisions = {
                    "matched_rule": receipt.counts.candidate_articles
                    - receipt.counts.unknown_leads,
                    "unknown_lead": receipt.counts.unknown_leads,
                    "no_match": receipt.counts.rejected_articles,
                }
            else:
                exact_decisions_available = False
        if receipt_decisions is not None:
            decisions.update(receipt_decisions)

        part_decisions: Counter[str] = Counter()
        part_rules: Counter[str] = Counter()
        if receipt.candidates is not None:
            for candidate in _lines(
                store.verified_path(receipt.candidates),
                ScreenedCandidate,
                max_rows=receipt.counts.candidate_articles,
                max_line_bytes=config.candidate_line_bytes,
            ):
                decision = candidate.decision
                part_decisions[decision.reason] += 1
                part_rules.update(decision.matched_rule_ids)
                if decision.lead.status == "unknown":
                    reason = decision.lead.reason or "unspecified"
                    candidate_unknown_reasons[reason] += 1
                    if len(unknown_examples[reason]) < examples_per_reason:
                        unknown_examples[reason].append(_example(candidate))
                if decision.reason == "unknown_lead":
                    unknown_only_reasons[decision.lead.reason or "unspecified"] += 1
                if decision.reason == "matched_rule" and len(match_examples) < examples_per_reason:
                    match_examples.append(_example(candidate))
        if (
            sum(part_decisions.values()) != receipt.counts.candidate_articles
            or part_decisions["unknown_lead"] != receipt.counts.unknown_leads
            or part_decisions["matched_rule"]
            != receipt.counts.candidate_articles - receipt.counts.unknown_leads
            or dict(part_rules) != receipt.rule_counts
        ):
            raise IntegrityError("screening diagnostic candidate counts differ from the receipt")
        candidate_decisions.update(part_decisions)

        if receipt.rejected_sample is not None:
            rejected_rows = 0
            for rejected in _lines(
                store.verified_path(receipt.rejected_sample),
                RejectedArticleSample,
                max_rows=config.options.audit_sample_size,
                max_line_bytes=config.candidate_line_bytes,
            ):
                if rejected.decision.admitted:
                    raise IntegrityError("screening rejection audit contains an admitted article")
                rejected_rows += 1
                reason = rejected.decision.reason
                rejected_sample_reasons[reason] += 1
                if len(rejection_examples[reason]) < examples_per_reason:
                    rejection_examples[reason].append(_example(rejected))
            if rejected_rows != min(
                receipt.counts.rejected_articles, config.options.audit_sample_size
            ):
                raise IntegrityError("screening rejection audit count differs from the receipt")
        if receipt.failures is not None:
            store.verify(receipt.failures)
        rule_counts.update(receipt.rule_counts)
        excluded_reasons.update(receipt.excluded_reasons)
        counts = _sum(counts, receipt.counts)
        cursor, previous = receipt.after, reference
        checked_batches += 1

    more_committed = (
        _optional(store, f"{prefix}/receipts/{checked_batches:012d}.json", ScreeningBatchReceipt)
        is not None
    )
    matched = counts.candidate_articles - counts.unknown_leads
    return {
        "mode": "screen-diagnostics",
        "screened_corpus": str(root),
        "shard_id": shard.shard_id,
        "policy_sha256": config.policy.policy_sha256,
        "checked_batches": checked_batches,
        "max_batches": max_batches,
        "more_committed_batches": more_committed,
        "covers_all_committed_batches_at_check": not more_committed,
        "source_exhausted_in_inspected_prefix": cursor.file_index
        == len(config.source_inventory.files),
        "full_source_audit_performed": False,
        "diagnostic_scope": "contiguous committed prefix; a writer may append more batches",
        "counts": counts.model_dump(mode="json"),
        "regex_admitted_articles": matched,
        "quality_checked_articles": (
            counts.eligible_records
            - decisions.get("no_match", 0)
            - decisions.get("unknown_lead_rejected", 0)
            if config.policy.implementation == "wikivector.article-screen.v2"
            and exact_decisions_available
            else 0
        ),
        "unknown_only_admissions": counts.unknown_leads,
        "admission_fraction_of_eligible": counts.candidate_articles / counts.eligible_records
        if counts.eligible_records
        else None,
        "admission_fraction_of_source_pages": counts.candidate_articles / counts.pages
        if counts.pages
        else None,
        "regex_admission_fraction_of_eligible": matched / counts.eligible_records
        if counts.eligible_records
        else None,
        "unknown_fraction_of_admissions": counts.unknown_leads / counts.candidate_articles
        if counts.candidate_articles
        else None,
        "decision_counts": dict(sorted(decisions.items())) if exact_decisions_available else None,
        "candidate_decision_counts": dict(sorted(candidate_decisions.items())),
        "unknown_only_lead_reason_counts": dict(sorted(unknown_only_reasons.items())),
        "candidate_unknown_lead_reason_counts": dict(sorted(candidate_unknown_reasons.items())),
        "rule_counts": dict(sorted(rule_counts.items())),
        "excluded_reasons": dict(sorted(excluded_reasons.items())),
        "unknown_lead_examples": dict(sorted(unknown_examples.items())),
        "regex_admission_examples": match_examples,
        "rejected_audit_sample_reason_counts": dict(sorted(rejected_sample_reasons.items())),
        "rejected_audit_examples": dict(sorted(rejection_examples.items())),
        "rejected_example_scope": "stored per-batch audit samples; examples are not population counts",
    }
