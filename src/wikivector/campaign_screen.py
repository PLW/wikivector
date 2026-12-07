"""A resumable, CPU-only article screen before canonical parsing or embedding.

The candidate corpus stores admitted articles' original decoded wikitext and
XML provenance. Rejected articles contribute counts and a deterministic audit
sample. Each shard is independent, so separate processes can scan compressed
files concurrently without sharing an XML decoder or a mutable journal.
"""

from __future__ import annotations

import hashlib
import signal
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import Field, model_validator

from wikivector.campaign import (
    CampaignPlan,
    CampaignShard,
    check_disk,
    choose_shards,
    load_inventory,
    progress,
    save_record,
)
from wikivector.contracts import ArtifactRef, Record, Sha256
from wikivector.dump_pipeline import _ledger, _lines, _optional, _read
from wikivector.identity import config_hash
from wikivector.parallel import resolve_cpu_workers, spawn_cpu_pool, wait_for_pool_task
from wikivector.pipeline_records import DumpCursor
from wikivector.source.article_screen import ArticleScreenDecision, ArticleScreener, ScreeningPolicy
from wikivector.source.inventory import DumpInventory
from wikivector.source.xml_reader import XmlSource, XmlSourceOutcome
from wikivector.storage.base import IntegrityError, publish_file
from wikivector.storage.fs import FilesystemArtifactStore


class ScreeningOptions(Record):
    batch_records: int = Field(default=4096, ge=1, le=100000)
    candidate_bytes: int = Field(default=16 * 1024**2, ge=1024, le=256 * 1024**2)
    audit_sample_size: int = Field(default=64, ge=1, le=10000)
    audit_seed: str = "modern-ai-rejected-audit-v1"


class ScreeningCounts(Record):
    outcomes: int = Field(default=0, ge=0)
    pages: int = Field(default=0, ge=0)
    eligible_records: int = Field(default=0, ge=0)
    candidate_articles: int = Field(default=0, ge=0)
    rejected_articles: int = Field(default=0, ge=0)
    unknown_leads: int = Field(default=0, ge=0)
    excluded_outcomes: int = Field(default=0, ge=0)
    failed_outcomes: int = Field(default=0, ge=0)
    completed_files: int = Field(default=0, ge=0)
    incomplete_files: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def reconcile(self) -> ScreeningCounts:
        if self.eligible_records != self.candidate_articles + self.rejected_articles:
            raise ValueError("screened article dispositions do not reconcile")
        if self.outcomes != self.eligible_records + self.excluded_outcomes + self.failed_outcomes:
            raise ValueError("screened source outcomes do not reconcile")
        if self.unknown_leads > self.candidate_articles or self.pages > self.outcomes:
            raise ValueError("screened source counters are inconsistent")
        return self


class ScreeningConfiguration(Record):
    implementation: Literal["wikivector.campaign-screen.v1"] = "wikivector.campaign-screen.v1"
    plan_sha256: Sha256
    policy: ScreeningPolicy
    options: ScreeningOptions
    shard_id: str
    source_inventory: DumpInventory
    read_policy_sha256: Sha256
    candidate_line_bytes: int = Field(ge=1024, le=1024**3)

    @property
    def configuration_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class ScreenedCandidate(Record):
    outcome: XmlSourceOutcome
    decision: ArticleScreenDecision

    @model_validator(mode="after")
    def admitted_record(self) -> ScreenedCandidate:
        if self.outcome.status != "record" or not self.decision.admitted:
            raise ValueError("candidate corpus may contain only admitted source records")
        return self


class RejectedArticleSample(Record):
    priority: Sha256
    outcome: XmlSourceOutcome
    decision: ArticleScreenDecision


class ScreeningBatchReceipt(Record):
    configuration_sha256: Sha256
    sequence: int = Field(ge=0)
    previous_receipt: ArtifactRef | None
    before: DumpCursor
    after: DumpCursor
    file_done: Literal["complete", "incomplete"] | None
    counts: ScreeningCounts
    candidates: ArtifactRef | None
    failures: ArtifactRef | None
    rejected_sample: ArtifactRef | None
    rule_counts: dict[str, int]
    excluded_reasons: dict[str, int]
    # Absent on historical v1 receipts. Omit rather than adding a null field so
    # those immutable records can still be replayed and republished identically.
    decision_counts: dict[str, int] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ScreeningCheckpoint(Record):
    configuration_sha256: Sha256
    receipt: ArtifactRef
    batches: int = Field(ge=1)
    cursor: DumpCursor
    counts: ScreeningCounts


class ScreenedShardManifest(Record):
    implementation: Literal["wikivector.campaign-screen.v1"] = "wikivector.campaign-screen.v1"
    configuration: ArtifactRef
    configuration_sha256: Sha256
    plan_sha256: Sha256
    policy_sha256: Sha256
    shard_id: str
    source_inventory: DumpInventory
    source_exhausted: bool
    source_complete: bool
    counts: ScreeningCounts
    candidate_count: int = Field(ge=0)
    candidate_parts: tuple[ArtifactRef, ...]
    failure_parts: tuple[ArtifactRef, ...]
    rejected_sample: ArtifactRef
    rule_counts: dict[str, int]
    excluded_reasons: dict[str, int]
    batches: int = Field(ge=1)
    last_receipt: ArtifactRef
    decision_counts: dict[str, int] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def complete_snapshot(self) -> ScreenedShardManifest:
        if not self.source_exhausted or self.candidate_count != self.counts.candidate_articles:
            raise ValueError("screened manifests require a complete pass and reconciled candidates")
        if self.source_complete != (
            not self.counts.failed_outcomes and not self.counts.incomplete_files
        ):
            raise ValueError("screening completion must disclose source failures")
        return self


def screening_directory(
    plan: CampaignPlan, policy: ScreeningPolicy, options: ScreeningOptions | None = None
) -> Path:
    return (
        plan.artifact_root
        / "screened"
        / config_hash(
            {
                "implementation": "wikivector.campaign-screen.v1",
                "plan_sha256": plan.plan_sha256,
                "policy": policy.model_dump(mode="json"),
                "options": (options or ScreeningOptions()).model_dump(mode="json"),
            }
        )
    )


def _sum(left: ScreeningCounts, right: ScreeningCounts) -> ScreeningCounts:
    return ScreeningCounts.model_validate(
        {
            key: value + getattr(right, key)
            for key, value in left.model_dump(exclude={"schema_version"}).items()
        }
    )


def _decision_counts(receipt: ScreeningBatchReceipt) -> dict[str, int]:
    """Historical v1 has exactly three dispositions, recoverable from counts."""
    if receipt.decision_counts is not None:
        return receipt.decision_counts
    return {
        key: value
        for key, value in {
            "matched_rule": receipt.counts.candidate_articles - receipt.counts.unknown_leads,
            "unknown_lead": receipt.counts.unknown_leads,
            "no_match": receipt.counts.rejected_articles,
        }.items()
        if value
    }


def _admission_metrics(counts: ScreeningCounts) -> dict[str, Any]:
    matched = counts.candidate_articles - counts.unknown_leads
    return {
        "admission_fraction_denominator": "eligible_records",
        "regex_admitted_articles": matched,
        "regex_admission_fraction": matched / counts.eligible_records
        if counts.eligible_records
        else None,
        "unknown_lead_admissions": counts.unknown_leads,
        "unknown_lead_admission_fraction": counts.unknown_leads / counts.eligible_records
        if counts.eligible_records
        else None,
        "admitted_fraction_of_source_pages": counts.candidate_articles / counts.pages
        if counts.pages
        else None,
    }


def _quality_checked(
    policy: ScreeningPolicy, counts: ScreeningCounts, decisions: dict[str, int]
) -> int:
    # V2 evaluates quality for every provisional candidate, including an empty
    # lead rejection. Ordinary topical rejections need no article-body scan.
    if policy.implementation == "wikivector.article-screen.v1":
        return 0
    return (
        counts.eligible_records
        - decisions.get("no_match", 0)
        - decisions.get("unknown_lead_rejected", 0)
    )


def _after(before: DumpCursor, counts: ScreeningCounts, done: str | None) -> DumpCursor:
    if done is not None:
        return DumpCursor(file_index=before.file_index + 1)
    return DumpCursor(
        file_index=before.file_index, next_ordinal=before.next_ordinal + counts.outcomes
    )


def _sample_merge(
    current: dict[str, RejectedArticleSample], rows: Iterator[RejectedArticleSample], size: int
) -> None:
    for row in rows:
        key = row.priority + row.outcome.occurrence_id
        current[key] = row
        if len(current) > size:
            del current[max(current)]


def _write_jsonl(
    store: FilesystemArtifactStore, root: Path, name: str, rows: list[Any]
) -> ArtifactRef:
    path = root / name
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(row.model_dump_json() + "\n")
    return publish_file(store, path, media_type="application/x-ndjson")


def _check_receipt(
    config: ScreeningConfiguration, receipt: ScreeningBatchReceipt, before: DumpCursor
) -> None:
    decisions = _decision_counts(receipt)
    allowed_decisions = (
        {"matched_rule", "unknown_lead", "no_match"}
        if config.policy.implementation == "wikivector.article-screen.v1"
        else set(get_args(ArticleScreenDecision.model_fields["reason"].annotation))
    )
    if (
        receipt.configuration_sha256 != config.configuration_sha256
        or receipt.before != before
        or receipt.after != _after(before, receipt.counts, receipt.file_done)
        or receipt.counts.outcomes > config.options.batch_records
        or before.file_index >= len(config.source_inventory.files)
        or (receipt.candidates is None) != (receipt.counts.candidate_articles == 0)
        or (
            receipt.candidates is not None
            and receipt.candidates.size_bytes
            > max(config.options.candidate_bytes, config.candidate_line_bytes)
        )
        or (receipt.failures is None) != (receipt.counts.failed_outcomes == 0)
        or (receipt.rejected_sample is None) != (receipt.counts.rejected_articles == 0)
        or (receipt.counts.outcomes == 0 and receipt.file_done is None)
        or receipt.counts.completed_files != int(receipt.file_done == "complete")
        or receipt.counts.incomplete_files != int(receipt.file_done == "incomplete")
        or (receipt.file_done == "incomplete" and receipt.counts.failed_outcomes == 0)
        or any(
            value < 0 or value > receipt.counts.candidate_articles
            for value in receipt.rule_counts.values()
        )
        or any(value < 0 for value in receipt.excluded_reasons.values())
        or sum(receipt.excluded_reasons.values()) != receipt.counts.excluded_outcomes
        or (
            config.policy.implementation != "wikivector.article-screen.v1"
            and receipt.decision_counts is None
        )
        or any(value < 0 for value in decisions.values())
        or not decisions.keys() <= allowed_decisions
        or sum(decisions.values()) != receipt.counts.eligible_records
        or decisions.get("matched_rule", 0) + decisions.get("unknown_lead", 0)
        != receipt.counts.candidate_articles
        or decisions.get("unknown_lead", 0) != receipt.counts.unknown_leads
    ):
        raise IntegrityError("screening receipt cursor, counters or configuration differs")
    expected = config.source_inventory.files[before.file_index].expected_page_count
    if (
        receipt.file_done == "complete"
        and expected is not None
        and (before.next_ordinal - 1 + receipt.counts.pages != expected)
    ):
        raise IntegrityError("screened source count differs from its pinned expected page count")


def _screen_shard(
    plan: CampaignPlan,
    shard: CampaignShard,
    policy: ScreeningPolicy,
    options: ScreeningOptions,
    *,
    max_batches: int | None = None,
    fault_hook: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    root = screening_directory(plan, policy, options)
    store = FilesystemArtifactStore(root)
    prefix = f"shards/{shard.shard_id}"
    inventory = DumpInventory.model_validate_json(
        FilesystemArtifactStore(plan.artifact_root).read_bytes(shard.inventory)
    )
    config = ScreeningConfiguration(
        plan_sha256=plan.plan_sha256,
        policy=policy,
        options=options,
        shard_id=shard.shard_id,
        source_inventory=inventory,
        read_policy_sha256=config_hash(plan.read_policy.model_dump(mode="json")),
        candidate_line_bytes=(
            6 * plan.read_policy.max_text_bytes
            + 8 * plan.read_policy.max_metadata_bytes
            + 8 * policy.max_lead_chars
            + 8192 * len(policy.rules)
            + 6 * len(plan.read_policy.model_dump_json().encode("utf-8"))
            + 1024**2
        ),
    )
    config_ref = save_record(store, f"{prefix}/configuration.json", config)
    state_root = plan.state_root / "screening"
    state_root.mkdir(parents=True, exist_ok=True)
    cursor, counts = DumpCursor(), ScreeningCounts()
    sequence = 0
    last: ArtifactRef | None = None
    candidate_parts: list[ArtifactRef] = []
    failure_parts: list[ArtifactRef] = []
    audit: dict[str, RejectedArticleSample] = {}
    rule_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    complete_decision_counts = True
    excluded: Counter[str] = Counter()
    with _ledger(state_root, str(root / prefix)):

        def accept(reference: ArtifactRef, receipt: ScreeningBatchReceipt) -> None:
            nonlocal cursor, counts, sequence, last, complete_decision_counts
            if receipt.sequence != sequence or receipt.previous_receipt != last:
                raise IntegrityError("screening receipt chain is discontinuous")
            _check_receipt(config, receipt, cursor)
            for ref in (receipt.candidates, receipt.failures, receipt.rejected_sample):
                if ref is not None:
                    store.verify(ref)
            if receipt.candidates is not None:
                candidate_parts.append(receipt.candidates)
            if receipt.failures is not None:
                failure_parts.append(receipt.failures)
            if receipt.rejected_sample is not None:
                _sample_merge(
                    audit,
                    _lines(
                        store.verified_path(receipt.rejected_sample),
                        RejectedArticleSample,
                        max_rows=options.audit_sample_size,
                    ),
                    options.audit_sample_size,
                )
            rule_counts.update(receipt.rule_counts)
            decision_counts.update(_decision_counts(receipt))
            complete_decision_counts &= receipt.decision_counts is not None
            excluded.update(receipt.excluded_reasons)
            # Reading alone cannot acknowledge an earlier uncertain link/fsync.
            save_record(store, reference.path, receipt)
            cursor, counts = receipt.after, _sum(counts, receipt.counts)
            sequence += 1
            last = reference
            save_record(
                store,
                f"{prefix}/checkpoints/{sequence - 1:012d}.json",
                ScreeningCheckpoint(
                    configuration_sha256=config.configuration_sha256,
                    receipt=reference,
                    batches=sequence,
                    cursor=cursor,
                    counts=counts,
                ),
            )

        while (
            saved := _optional(
                store, f"{prefix}/receipts/{sequence:012d}.json", ScreeningBatchReceipt
            )
        ) is not None:
            accept(*saved)
        if (
            _optional(store, f"{prefix}/checkpoints/{sequence:012d}.json", ScreeningCheckpoint)
            is not None
        ):
            raise IntegrityError("screening checkpoint has no preceding committed receipt")
        initial_sequence = sequence
        initial_pages = counts.pages
        initial_candidates = counts.candidate_articles
        progress(
            "screen_recovered",
            shard=shard.shard_id,
            batches=sequence,
            pages=counts.pages,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        screener = ArticleScreener(policy)
        reader = XmlSource(
            plan.source_root,
            wiki=plan.wiki,
            language=plan.language,
            base_url=plan.base_url,
            policy=plan.read_policy,
        )
        while cursor.file_index < len(inventory.files) and (
            max_batches is None or sequence - initial_sequence < max_batches
        ):
            file_index = cursor.file_index
            stream = reader.iter_outcomes(inventory.files[file_index])
            pending: tuple[XmlSourceOutcome, ArticleScreenDecision | None] | None = None
            try:
                for _ in range(cursor.next_ordinal - 1):
                    try:
                        next(stream)
                    except StopIteration as error:
                        raise IntegrityError("source ended before the screening cursor") from error
                while cursor.file_index == file_index and (
                    max_batches is None or sequence - initial_sequence < max_batches
                ):
                    check_disk(plan)
                    counters: Counter[str] = Counter()
                    candidates: list[ScreenedCandidate] = []
                    candidate_bytes = 0
                    failures: list[XmlSourceOutcome] = []
                    rejected_sample: dict[str, RejectedArticleSample] = {}
                    matches: Counter[str] = Counter()
                    decisions: Counter[str] = Counter()
                    exclusions: Counter[str] = Counter()
                    done: Literal["complete", "incomplete"] | None = None
                    while counters["outcomes"] < options.batch_records:
                        if pending is not None:
                            row, decision = pending
                            pending = None
                        else:
                            try:
                                row = next(stream)
                            except StopIteration:
                                done = "complete"
                                break
                            decision = (
                                screener.screen(row.title or "", row.record.text)
                                if row.record is not None
                                else None
                            )
                        if row.ordinal != cursor.next_ordinal + counters["outcomes"]:
                            raise IntegrityError("screening source ordinals are discontinuous")
                        candidate = (
                            ScreenedCandidate(outcome=row, decision=decision)
                            if decision is not None and decision.admitted
                            else None
                        )
                        size = (
                            len(candidate.model_dump_json().encode("utf-8")) + 1
                            if candidate is not None
                            else 0
                        )
                        if size > config.candidate_line_bytes:
                            raise ValueError(
                                "admitted source exceeds the pinned candidate JSONL line bound; "
                                "the uncommitted screening batch has not been accepted"
                            )
                        if (
                            candidate is not None
                            and counters["outcomes"]
                            and candidate_bytes + size > options.candidate_bytes
                        ):
                            pending = (row, decision)
                            break
                        # One reader-bounded source record can exceed the target
                        # partition size; preserve it as a one-record partition.
                        counters["outcomes"] += 1
                        counters["pages"] += int(row.scope == "page")
                        if row.status == "record":
                            assert decision is not None
                            counters["eligible_records"] += 1
                            decisions[decision.reason] += 1
                            if candidate is not None:
                                candidates.append(candidate)
                                candidate_bytes += size
                                counters["candidate_articles"] += 1
                                counters["unknown_leads"] += int(decision.reason == "unknown_lead")
                                matches.update(decision.matched_rule_ids)
                            else:
                                counters["rejected_articles"] += 1
                                # Retain source identity and the inspected lead,
                                # without copying rejected article bodies.
                                sampled_outcome = row.model_copy(
                                    update={
                                        "status": "excluded",
                                        "record": None,
                                        "reason": f"article_screen_{decision.reason}",
                                    }
                                )
                                priority = hashlib.sha256(
                                    (options.audit_seed + ":" + row.occurrence_id).encode()
                                ).hexdigest()
                                sample = RejectedArticleSample(
                                    priority=priority, outcome=sampled_outcome, decision=decision
                                )
                                _sample_merge(
                                    rejected_sample, iter((sample,)), options.audit_sample_size
                                )
                        elif row.status == "excluded":
                            counters["excluded_outcomes"] += 1
                            exclusions[str(row.reason)] += 1
                        else:
                            counters["failed_outcomes"] += 1
                            failures.append(row)
                        if row.terminal:
                            done = "incomplete"
                            break
                    counters["completed_files"] = int(done == "complete")
                    counters["incomplete_files"] = int(done == "incomplete")
                    delta = ScreeningCounts.model_validate(dict(counters))
                    with tempfile.TemporaryDirectory(
                        prefix="screen-batch-", dir=state_root
                    ) as temporary:
                        scratch = Path(temporary)
                        candidate_ref = (
                            _write_jsonl(store, scratch, "candidates.jsonl", candidates)
                            if candidates
                            else None
                        )
                        failures_ref = (
                            _write_jsonl(store, scratch, "failures.jsonl", failures)
                            if failures
                            else None
                        )
                        sample_ref = (
                            _write_jsonl(
                                store,
                                scratch,
                                "rejected-sample.jsonl",
                                [rejected_sample[key] for key in sorted(rejected_sample)],
                            )
                            if rejected_sample
                            else None
                        )
                    if fault_hook is not None:
                        fault_hook("after_screening_payloads", sequence)
                    receipt = ScreeningBatchReceipt(
                        configuration_sha256=config.configuration_sha256,
                        sequence=sequence,
                        previous_receipt=last,
                        before=cursor,
                        after=_after(cursor, delta, done),
                        file_done=done,
                        counts=delta,
                        candidates=candidate_ref,
                        failures=failures_ref,
                        rejected_sample=sample_ref,
                        rule_counts=dict(sorted(matches.items())),
                        excluded_reasons=dict(sorted(exclusions.items())),
                        decision_counts=dict(sorted(decisions.items())),
                    )
                    reference = save_record(
                        store, f"{prefix}/receipts/{sequence:012d}.json", receipt
                    )
                    if fault_hook is not None:
                        fault_hook("after_screening_receipt", sequence)
                    accept(reference, receipt)
                    progress(
                        "screen_batch_committed",
                        shard=shard.shard_id,
                        sequence=sequence - 1,
                        pages=counts.pages,
                        eligible=counts.eligible_records,
                        admitted=counts.candidate_articles,
                        rejected=counts.rejected_articles,
                        unknown_leads=counts.unknown_leads,
                        regex_admitted=counts.candidate_articles - counts.unknown_leads,
                        decision_counts=dict(sorted(decision_counts.items())),
                        failed=counts.failed_outcomes,
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        new_pages=counts.pages - initial_pages,
                    )
            finally:
                if isinstance(stream, Generator):
                    stream.close()
        exhausted = cursor.file_index == len(inventory.files)
        manifest_ref = None
        if exhausted:
            assert last is not None
            with tempfile.TemporaryDirectory(prefix="screen-audit-", dir=state_root) as temporary:
                sample_ref = _write_jsonl(
                    store,
                    Path(temporary),
                    "rejected-sample.jsonl",
                    [audit[key] for key in sorted(audit)],
                )
            manifest = ScreenedShardManifest(
                configuration=config_ref,
                configuration_sha256=config.configuration_sha256,
                plan_sha256=plan.plan_sha256,
                policy_sha256=config_hash(policy.model_dump(mode="json")),
                shard_id=shard.shard_id,
                source_inventory=inventory,
                source_exhausted=True,
                source_complete=not counts.failed_outcomes and not counts.incomplete_files,
                counts=counts,
                candidate_count=counts.candidate_articles,
                candidate_parts=tuple(candidate_parts),
                failure_parts=tuple(failure_parts),
                rejected_sample=sample_ref,
                rule_counts=dict(sorted(rule_counts.items())),
                excluded_reasons=dict(sorted(excluded.items())),
                batches=sequence,
                last_receipt=last,
                decision_counts=dict(sorted(decision_counts.items()))
                if complete_decision_counts
                else None,
            )
            manifest_ref = save_record(store, f"{prefix}/manifest.json", manifest)
        return {
            "shard_id": shard.shard_id,
            "output": str(root),
            "source_exhausted": exhausted,
            "counts": counts.model_dump(mode="json"),
            "new_batches": sequence - initial_sequence,
            "new_pages": counts.pages - initial_pages,
            "new_candidates": counts.candidate_articles - initial_candidates,
            "elapsed_seconds": time.monotonic() - started,
            "candidate_count": counts.candidate_articles,
            "decision_counts": dict(sorted(decision_counts.items())),
            "quality_checked_articles": _quality_checked(policy, counts, dict(decision_counts)),
            **_admission_metrics(counts),
            "manifest": manifest_ref.model_dump(mode="json") if manifest_ref else None,
        }


def get_screened_shard(
    root: str | Path, shard_id: str
) -> tuple[ArtifactRef, ScreenedShardManifest]:
    store = FilesystemArtifactStore(Path(root))
    found = _optional(store, f"shards/{shard_id}/manifest.json", ScreenedShardManifest)
    if found is None:
        raise ValueError(f"screened shard {shard_id} has no completed screening manifest")
    reference, manifest = found
    configuration = _read(store, manifest.configuration, ScreeningConfiguration)
    if (
        configuration.shard_id != shard_id
        or manifest.shard_id != shard_id
        or configuration.configuration_sha256 != manifest.configuration_sha256
        or configuration.plan_sha256 != manifest.plan_sha256
        or configuration.source_inventory != manifest.source_inventory
        or config_hash(configuration.policy.model_dump(mode="json")) != manifest.policy_sha256
    ):
        raise IntegrityError("screened manifest differs from its pinned configuration")
    cursor, counts = DumpCursor(), ScreeningCounts()
    previous: ArtifactRef | None = None
    parts: list[ArtifactRef] = []
    failures: list[ArtifactRef] = []
    rule_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    for index in range(manifest.batches):
        saved = _optional(
            store, f"shards/{shard_id}/receipts/{index:012d}.json", ScreeningBatchReceipt
        )
        if saved is None:
            raise IntegrityError("screened manifest is missing a committed batch")
        ref, receipt = saved
        if receipt.sequence != index or receipt.previous_receipt != previous:
            raise IntegrityError("screened receipt chain is discontinuous")
        _check_receipt(configuration, receipt, cursor)
        cursor, counts, previous = receipt.after, _sum(counts, receipt.counts), ref
        if receipt.candidates is not None:
            parts.append(receipt.candidates)
        if receipt.failures is not None:
            failures.append(receipt.failures)
        rule_counts.update(receipt.rule_counts)
        decision_counts.update(_decision_counts(receipt))
        excluded.update(receipt.excluded_reasons)
    if (
        previous != manifest.last_receipt
        or counts != manifest.counts
        or tuple(parts) != manifest.candidate_parts
        or tuple(failures) != manifest.failure_parts
        or dict(rule_counts) != manifest.rule_counts
        or dict(excluded) != manifest.excluded_reasons
        or (
            manifest.decision_counts is not None
            and dict(decision_counts) != manifest.decision_counts
        )
        or (
            configuration.policy.implementation != "wikivector.article-screen.v1"
            and manifest.decision_counts is None
        )
        or cursor.file_index != len(configuration.source_inventory.files)
    ):
        raise IntegrityError("screened manifest coverage differs from its committed receipts")
    return reference, manifest


def iter_screened_outcomes(root: str | Path, shard_id: str) -> Iterator[XmlSourceOutcome]:
    """Read only admitted full articles, preserving their original XML identities."""
    _, manifest = get_screened_shard(root, shard_id)
    store = FilesystemArtifactStore(Path(root))
    config = _read(store, manifest.configuration, ScreeningConfiguration)
    screener = ArticleScreener(config.policy)
    previous = (-1, 0)
    rows = 0
    part_index = 0
    for sequence in range(manifest.batches):
        saved = _optional(
            store, f"shards/{shard_id}/receipts/{sequence:012d}.json", ScreeningBatchReceipt
        )
        if saved is None:
            raise IntegrityError("screened candidate receipt disappeared")
        receipt = saved[1]
        part = receipt.candidates
        if part is None:
            continue
        if (
            part_index >= len(manifest.candidate_parts)
            or part != manifest.candidate_parts[part_index]
        ):
            raise IntegrityError("screened candidate part differs from the frozen manifest")
        part_index += 1
        candidates = tuple(
            _lines(
                store.verified_path(part),
                ScreenedCandidate,
                max_rows=config.options.batch_records,
                max_line_bytes=config.candidate_line_bytes,
            )
        )
        if len(candidates) != receipt.counts.candidate_articles:
            raise IntegrityError(
                "screened candidate part row count differs from its committed receipt"
            )
        index = receipt.before.file_index
        source = manifest.source_inventory.files[index]
        for candidate in candidates:
            row = candidate.outcome
            position = (index, row.ordinal)
            assert row.record is not None
            if (
                position <= previous
                or row.source_ref.snapshot_id != source.snapshot.snapshot_id
                or not receipt.before.next_ordinal
                <= row.ordinal
                < receipt.before.next_ordinal + receipt.counts.outcomes
                or row.source_ref.path != source.snapshot.dump.path
                or row.source_ref.file_sha256 != source.snapshot.dump.sha256
                or row.record.revision.wiki != manifest.source_inventory.wiki
                or row.record.revision.language != manifest.source_inventory.language
                or screener.screen(row.title or "", row.record.text) != candidate.decision
            ):
                raise IntegrityError(
                    "screened candidate differs from source order/provenance or rule decision"
                )
            previous = position
            rows += 1
            if rows > manifest.candidate_count:
                raise IntegrityError("screened corpus exceeds its declared candidate count")
        # Validate one bounded part completely before exposing any of its rows
        # to a parser/encoder. This avoids accepting a short/misbound part as a
        # legitimate prefix simply because the caller pauses before its EOF.
        yield from (candidate.outcome for candidate in candidates)
    if rows != manifest.candidate_count:
        raise IntegrityError("screened corpus is shorter than its declared candidate count")


def _screen_worker_init() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _screen_worker(
    args: tuple[CampaignPlan, CampaignShard, ScreeningPolicy, ScreeningOptions, int | None],
) -> dict[str, Any]:
    plan, shard, policy, options, max_batches = args
    return _screen_shard(plan, shard, policy, options, max_batches=max_batches)


def screen_campaign(
    plan: CampaignPlan,
    policy: ScreeningPolicy,
    *,
    shard_id: str | None = None,
    cpu_workers: int | str = "auto",
    max_shards: int | None = None,
    max_batches: int | None = None,
    options: ScreeningOptions | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    for name, value in (("max-shards", max_shards), ("max-batches", max_batches)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    actual_options = options or ScreeningOptions()
    inventory = load_inventory(plan)
    shards = choose_shards(inventory, shard_id)
    if max_shards is not None:
        shards = shards[:max_shards]
    workers = min(resolve_cpu_workers(cpu_workers), len(shards))
    root = screening_directory(plan, policy, actual_options)
    store = FilesystemArtifactStore(root)
    save_record(store, "screening-policy.json", policy)
    save_record(store, "screening-options.json", actual_options)
    check_disk(plan)
    progress("screen_started", shards=len(shards), cpu_workers=workers, output=str(root))
    jobs = [(plan, shard, policy, actual_options, max_batches) for shard in shards]
    results = []
    if workers <= 1:
        results = [_screen_worker(job) for job in jobs]
    else:
        with spawn_cpu_pool(workers, initializer=_screen_worker_init) as pool:
            pending = [pool.apply_async(_screen_worker, (job,)) for job in jobs]
            for task in pending:
                wait_for_pool_task(task, pool)
                results.append(task.get())
    counts = ScreeningCounts()
    decisions: Counter[str] = Counter()
    for result in results:
        counts = _sum(counts, ScreeningCounts.model_validate(result["counts"]))
        decisions.update(result["decision_counts"])
    return {
        "mode": "title-and-lead-screen",
        "output": str(root),
        "cpu_workers": workers,
        "elapsed_seconds": time.monotonic() - started,
        "new_pages": sum(row["new_pages"] for row in results),
        "new_candidates": sum(row["new_candidates"] for row in results),
        "policy_sha256": config_hash(policy.model_dump(mode="json")),
        "counts": counts.model_dump(mode="json"),
        "decision_counts": dict(sorted(decisions.items())),
        "quality_checked_articles": _quality_checked(policy, counts, dict(decisions)),
        **_admission_metrics(counts),
        "admission_fraction": counts.candidate_articles / counts.eligible_records
        if counts.eligible_records
        else None,
        "screening_complete_for_requested_shards": all(row["source_exhausted"] for row in results),
        "requested_shards": [shard.shard_id for shard in shards],
        "shards": results,
    }
