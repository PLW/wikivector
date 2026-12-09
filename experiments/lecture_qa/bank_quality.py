"""Mechanical QA-bank checks and a bounded development-only human review packet.

No API calls or model inference occur here. A mechanically accepted example is
not labeled as human-reviewed or semantically verified.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from . import generation_review as review
from .common import (
    canonical,
    file_sha256,
    fingerprint,
    read_json,
    read_jsonl,
    write_bytes,
    write_json,
)
from .data import validate_qa

QUALITY_VERSION = "lecture-qa-bank-quality.v1"
REVIEW_VERSION = "lecture-qa-bank-review.v1"


def quality_policy(config: dict[str, Any]) -> dict[str, Any] | None:
    """Opt in without altering legacy bank identities or record bytes."""
    policy = config.get("bank_quality")
    if policy is None:
        return None
    if not isinstance(policy, dict) or set(policy) - {"max_answer_words", "require_category"}:
        raise ValueError("bank_quality must contain only max_answer_words and require_category")
    maximum = policy.get("max_answer_words", 150)
    required = policy.get("require_category", True)
    if type(maximum) is not int or maximum < 1 or type(required) is not bool:
        raise ValueError("bank_quality needs a positive word limit and boolean require_category")
    return {
        "version": QUALITY_VERSION,
        "max_answer_words": maximum,
        "require_category": required,
    }


def apply_quality(raw: dict, record: dict, policy: dict | None) -> dict:
    """Apply the optional bank policy after structural/source-quote validation."""
    if policy is None:
        return record
    if len(record["answer"].split()) > policy["max_answer_words"]:
        raise ValueError("answer exceeds the configured bank word limit")
    category = raw.get("category")
    if not isinstance(category, str) or not category.strip():
        if policy["require_category"]:
            raise ValueError("proposal has no nonempty category")
        return record
    return {**record, "category": category.strip()}


def _word_lengths(rows: list[dict], field: str) -> dict:
    values = sorted(len(row[field].split()) for row in rows)
    if not values:
        return {"count": 0, "minimum": None, "median": None, "p95": None, "maximum": None}
    return {
        "count": len(values),
        "minimum": values[0],
        "median": median(values),
        "p95": values[max(0, (95 * len(values) + 99) // 100 - 1)],
        "maximum": values[-1],
    }


def quality_summary(
    rows: list[dict],
    rejected: list[dict],
    *,
    passages: dict[str, dict],
    selected_passage_ids: list[str],
    responded_passage_ids: list[str],
    policy: dict,
) -> dict:
    """Count retained data and mechanical rejections without inferring answer quality."""
    retained_sources = {source for row in rows for source in row["source_ids"]}
    selected, responded = set(selected_passage_ids), set(responded_passage_ids)
    if not retained_sources <= responded <= selected <= passages.keys():
        raise ValueError("QA quality summary has inconsistent source coverage")
    document_partitions = {}
    for passage in passages.values():
        document = passage["document_id"]
        partition = passage["source_partition"]
        if document_partitions.setdefault(document, partition) != partition:
            raise ValueError("An article occurs in multiple prepared source partitions")
    for row in rows:
        if document_partitions.get(row["document_id"]) != row["source_partition"]:
            raise ValueError("QA article partition differs from the prepared corpus")
        if any(
            passages[source]["document_id"] != row["document_id"]
            or passages[source]["source_partition"] != row["source_partition"]
            for source in row["source_ids"]
        ):
            raise ValueError("QA source passage differs from its claimed article partition")
        if row["qa_split"] == "train" and row["source_partition"] != "train":
            raise ValueError("Training QA contains a held-out article")
        if (
            row["source_partition"] in {"dev", "test"}
            and row["qa_split"] != row["source_partition"]
        ):
            raise ValueError("Held-out article QA occurs in a different split")
    if len({row["question_sha256"] for row in rows}) != len(rows):
        raise ValueError("Normalized question duplicates remain in the frozen QA rows")
    splits = ("train", "dev", "test")
    return {
        "version": QUALITY_VERSION,
        "policy": policy,
        "retained_examples": len(rows),
        "rejected_examples": len(rejected),
        "rejection_reasons": dict(sorted(Counter(row["reason"] for row in rejected).items())),
        "generation_selected_passages": len(selected),
        "responded_passages": len(responded),
        "passages_with_retained_qa": len(retained_sources),
        "responded_passages_without_retained_qa": len(responded - retained_sources),
        "selected_passages_without_response": len(selected - responded),
        "distinct_articles": len({row["document_id"] for row in rows}),
        "training_articles_disjoint_from_heldout_articles": True,
        "exact_question_duplicates_remaining": 0,
        "near_duplicate_detection": "not performed; semantic paraphrases may remain",
        "splits": {
            split: {
                "examples": sum(row["qa_split"] == split for row in rows),
                "articles": len({row["document_id"] for row in rows if row["qa_split"] == split}),
                "passages": len(
                    {
                        source
                        for row in rows
                        if row["qa_split"] == split
                        for source in row["source_ids"]
                    }
                ),
            }
            for split in splits
        },
        "teacher_category_counts": dict(
            sorted(Counter(row.get("category", "unspecified") for row in rows).items())
        ),
        "question_words": _word_lengths(rows, "question"),
        "answer_words": _word_lengths(rows, "answer"),
        "human_reviewed": False,
        "note": (
            "Mechanical acceptance checks structure, source-quote membership, normalized-question "
            "deduplication, and the configured bank policy. It does not establish semantic "
            "correctness or entailment. Categories are teacher-supplied task labels, not verified "
            "topic coverage. Word counts are not model-token counts. Known-source dev/test may "
            "share articles and source facts with training; held-out-article evaluation is separate."
        ),
    }


def _sample(rows: list[dict], maximum: int, per_document: int, seed: str) -> list[dict]:
    groups = {
        split: sorted(
            (row for row in rows if row["qa_split"] == split),
            key=lambda row: (fingerprint([seed, row["qa_id"]]), row["qa_id"]),
        )
        for split in ("train", "dev")
    }
    offsets = {split: 0 for split in groups}
    documents: Counter[str] = Counter()
    selected = []
    while len(selected) < maximum:
        advanced = False
        for split, candidates in groups.items():
            while offsets[split] < len(candidates):
                row = candidates[offsets[split]]
                offsets[split] += 1
                if documents[row["document_id"]] >= per_document:
                    continue
                selected.append(row)
                documents[row["document_id"]] += 1
                advanced = True
                break
            if len(selected) == maximum:
                break
        if not advanced:
            break
    return selected


def build_bank_review(
    config: dict,
    bank_dir: Path,
    *,
    output: Path | None = None,
    max_examples: int | None = None,
    max_per_document: int | None = None,
    seed: str | None = None,
    selected_qa_ids: list[str] | None = None,
    sampling_metadata: dict | None = None,
    rubric_path: Path | None = None,
) -> dict:
    """Review frozen train/dev QA, optionally using a verified explicit audit sample.

    Explicit IDs are checked against the same frozen inputs and review limits as
    the default sample. Audit provenance is nested in the sampling record; it
    cannot replace bank counts, source text, or human judgments.
    """
    from .generate import _prepared_corpus

    settings = config.get("data_review", {})
    maximum = max_examples if max_examples is not None else settings.get("max_examples", 50)
    per_document = (
        max_per_document if max_per_document is not None else settings.get("max_per_document", 2)
    )
    sample_seed = seed if seed is not None else settings.get("seed", "lecture-qa-data-review-v1")
    if any(type(value) is not int or value < 1 for value in (maximum, per_document)):
        raise ValueError("Data review limits must be positive integers")
    if not isinstance(sample_seed, str) or not sample_seed:
        raise ValueError("Data review seed must be nonempty text")
    metadata = None
    if selected_qa_ids is None:
        if sampling_metadata is not None:
            raise ValueError("Sampling metadata requires an explicit QA selection")
    else:
        if (
            not isinstance(selected_qa_ids, list)
            or not selected_qa_ids
            or any(not isinstance(value, str) or not value.strip() for value in selected_qa_ids)
            or len(set(selected_qa_ids)) != len(selected_qa_ids)
        ):
            raise ValueError("Explicit QA selection must be a nonempty list of unique IDs")
        if len(selected_qa_ids) > maximum:
            raise ValueError("Explicit QA selection exceeds the review example limit")
        if sampling_metadata is not None:
            if not isinstance(sampling_metadata, dict):
                raise ValueError("Sampling metadata must be a JSON object")
            try:
                metadata = json.loads(canonical(sampling_metadata))
            except (TypeError, ValueError) as error:
                raise ValueError("Sampling metadata must contain finite JSON values") from error
    bank = Path(bank_dir).expanduser().resolve()
    manifest_path = bank / "manifest.json"
    manifest = read_json(manifest_path)
    corpus = _prepared_corpus(Path(config["output_dir"]))
    if file_sha256(corpus) != manifest.get("corpus_sha256"):
        raise ValueError("QA bank and prepared source corpus differ")
    corpus_manifest = read_json(corpus.parent / "manifest.json")
    passages = {row["passage_id"]: row for row in read_jsonl(corpus)}
    inputs = {
        "bank_manifest_sha256": file_sha256(manifest_path),
        "corpus_sha256": file_sha256(corpus),
        "corpus_manifest_sha256": file_sha256(corpus.parent / "manifest.json"),
    }
    rows = []
    seen_ids = set()
    for split in ("train", "dev"):
        path = bank / f"{split}.jsonl"
        digest = file_sha256(path)
        if digest != manifest.get("files", {}).get(split):
            raise ValueError(f"Frozen QA bank {split} checksum differs")
        inputs[f"{split}_sha256"] = digest
        for row in read_jsonl(path):
            if row.get("qa_split") != split or row.get("source_partition") not in {"train", "dev"}:
                raise ValueError("Data review accepts only matching train/dev rows, never test QA")
            source_ids = row.get("source_ids")
            if (
                not isinstance(source_ids, list)
                or len(source_ids) != 1
                or source_ids[0] not in passages
            ):
                raise ValueError("QA review row has no unique prepared source passage")
            source = passages[source_ids[0]]
            checked = validate_qa(row, source, **config["qa"])
            if any(
                row.get(key) != checked[key]
                for key in (
                    "qa_id",
                    "question_sha256",
                    "document_id",
                    "source_partition",
                    "qa_split",
                )
            ):
                raise ValueError("QA row identity or partition differs from its prepared source")
            if row["qa_id"] in seen_ids:
                raise ValueError("Duplicate QA identity in development review inputs")
            seen_ids.add(row["qa_id"])
            rows.append(row)
    if selected_qa_ids is None:
        chosen = _sample(rows, maximum, per_document, sample_seed)
    else:
        by_id = {row["qa_id"]: row for row in rows}
        if not set(selected_qa_ids) <= by_id.keys():
            raise ValueError("Explicit QA selection must contain only frozen train/dev IDs")
        chosen = [by_id[identifier] for identifier in selected_qa_ids]
        if max(Counter(row["document_id"] for row in chosen).values()) > per_document:
            raise ValueError("Explicit QA selection exceeds the per-article review cap")
    if not chosen:
        raise ValueError("No train/dev QA examples are available for data review")
    rubric = review._load_rubric(Path(rubric_path or review.RUBRIC))
    custom_purpose = ""
    title = "Training QA review sample"
    if rubric_path is not None:
        custom_purpose = rubric.get("purpose")
        title = rubric.get("title", title)
        if any(
            not isinstance(value, str) or not value.strip() for value in (custom_purpose, title)
        ):
            raise ValueError("Custom review rubric needs a nonempty purpose and title")
        inputs["review_rubric_canonical_sha256"] = fingerprint(rubric)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in chosen:
        grouped[row["source_ids"][0]].append(row)
    sources, proposals = [], []
    for source_id, examples in grouped.items():
        source = {
            **passages[source_id],
            "source_id": source_id,
            "status": "completed",
            "proposal_count": len(examples),
            "proposal_ids": [row["qa_id"] for row in examples],
            "automatic_errors": [],
            "raw_output_text": "",
            "provider_response_id": None,
            "usage": {},
            "latency_seconds": None,
        }
        sources.append(source)
        for ordinal, row in enumerate(examples, 1):
            errors = []
            if len(row["answer"].split()) > rubric["max_answer_words"]:
                errors.append("Answer exceeds the review rubric word limit")
            if not isinstance(row.get("category"), str) or not row["category"].strip():
                errors.append("Proposal has no nonempty category")
            proposals.append(
                {
                    "proposal_id": row["qa_id"],
                    "source_id": source_id,
                    "ordinal": ordinal,
                    "raw": row,
                    "question": row["question"],
                    "answer": row["answer"],
                    "category": row.get("category", "unspecified"),
                    "evidence_quotes": row["evidence_quotes"],
                    "automatic_valid": not errors,
                    "automatic_errors": errors,
                }
            )
    rubric["purpose"] = (custom_purpose + " " if custom_purpose else "") + (
        "Bounded train/dev QA review for dataset development; test questions are excluded. "
        "Known-source test questions may concern facts in these training passages; "
        "held-out test articles are excluded entirely. "
        "This sample is not full-bank human approval or a population accuracy estimate."
    )
    packet = {
        "version": REVIEW_VERSION,
        "title": title,
        "generation_identity": manifest["generation_identity"],
        "generation_complete": manifest.get("generation_complete", False),
        "bank_identity": manifest["identity"],
        "input_files": inputs,
        "source_scope": corpus_manifest.get("source_scope", "Frozen prepared source corpus"),
        "rubric": rubric,
        "scope": rubric["purpose"],
        "sources": sources,
        "proposals": proposals,
        "counts": {
            "eligible_train_dev_examples": len(rows),
            "sources_total": len(sources),
            "proposals_total": len(proposals),
            "automatic_valid": sum(row["automatic_valid"] for row in proposals),
            "automatic_rejected": sum(not row["automatic_valid"] for row in proposals),
            "distinct_articles": len({row["document_id"] for row in chosen}),
            "selected_splits": dict(Counter(row["qa_split"] for row in chosen)),
            "test_examples_in_packet": 0,
        },
        "sampling": {
            "method": "round-robin train/dev, seeded QA hash, per-article cap",
            "max_examples": maximum,
            "max_per_document": per_document,
            "seed": sample_seed,
        },
        "usage": review._usage(sources),
        "latency": review._latency(sources),
    }
    if selected_qa_ids is not None:
        packet["sampling"].update(
            method="explicit audit sample; verified train/dev IDs and per-article cap",
            selected_qa_ids=list(selected_qa_ids),
        )
        if metadata is not None:
            packet["sampling"]["audit"] = metadata
    identity = fingerprint(packet)
    packet["identity"] = identity
    destination = Path(output or bank / "reviews" / identity).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        if review._verified_packet(destination)["identity"] != identity:
            raise ValueError("Review output contains another snapshot; choose a new output")
    else:
        write_json(destination / "packet.json", packet)
        write_json(destination / "rubric.json", rubric)
        write_bytes(destination / "index.html", review._html(packet).encode())
        write_bytes(
            destination / "sources.csv",
            review._csv_bytes(sources, review.SOURCE_FIXED, review.SOURCE_EDITABLE),
        )
        write_bytes(
            destination / "qa.csv",
            review._csv_bytes(proposals, review.QA_FIXED, review.QA_EDITABLE),
        )
        write_json(
            destination / "manifest.json",
            {
                "identity": identity,
                "files": {
                    name: file_sha256(destination / name)
                    for name in ("packet.json", "rubric.json", "index.html")
                },
            },
        )
    return {
        "operation": "review-qa-training-data",
        "identity": identity,
        "bank_identity": manifest["identity"],
        "output": str(destination),
        "index": str(destination / "index.html"),
        "source_csv": str(destination / "sources.csv"),
        "qa_csv": str(destination / "qa.csv"),
        "counts": packet["counts"],
        "sampling": packet["sampling"],
        "scope": packet["scope"],
    }
