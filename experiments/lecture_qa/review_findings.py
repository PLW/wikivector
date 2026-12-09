"""Verified, development-only findings from an imported human QA review.

This module reads the bounded review packet and its imported judgments. It does
not open a QA bank or test file, change judgments, or infer population accuracy.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import generation_review as review
from .bank_quality import REVIEW_VERSION
from .common import canonical, fingerprint, write_bytes
from .review_import import IMPORT_VERSION, _judged_csv, _read_judgments, _unique_object

VERSION = "lecture-qa-review-findings.v1"
IMPORT_FILES = ("judgments.json", "sources.csv", "qa.csv", "assessment.json")


def _bank_review_rows(packet: dict) -> tuple[dict[str, dict], dict[str, dict]]:
    """Reject smoke packets, inconsistent rows, and any held-out test content."""
    if packet.get("version") != REVIEW_VERSION or not packet.get("bank_identity"):
        raise ValueError("Review findings require a frozen-bank train/dev data-review packet")
    sources, proposals = packet.get("sources"), packet.get("proposals")
    if not isinstance(sources, list) or not isinstance(proposals, list) or not proposals:
        raise ValueError("Bank review packet must contain source and proposal rows")
    by_source: dict[str, dict] = {}
    by_proposal: dict[str, dict] = {}
    for source in sources:
        identifier = source.get("source_id") if isinstance(source, dict) else None
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in by_source
            or source.get("source_partition") not in {"train", "dev"}
            or source.get("passage_id") != identifier
        ):
            raise ValueError("Bank review source must be a unique train/dev passage, never test")
        by_source[identifier] = source
    for proposal in proposals:
        if not isinstance(proposal, dict) or not isinstance(proposal.get("raw"), dict):
            raise ValueError("Bank review proposal must retain its original frozen QA row")
        identifier, source_id = proposal.get("proposal_id"), proposal.get("source_id")
        raw = proposal["raw"]
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in by_proposal
            or not isinstance(source_id, str)
            or source_id not in by_source
            or raw.get("qa_id") != identifier
            or raw.get("source_ids") != [source_id]
            or raw.get("qa_split") not in {"train", "dev"}
            or raw.get("source_partition") not in {"train", "dev"}
        ):
            raise ValueError("Bank review QA must be a unique train/dev row, never test")
        source = by_source[source_id]
        if (
            raw.get("source_partition") != source["source_partition"]
            or raw.get("document_id") != source.get("document_id")
            or (raw["source_partition"] == "dev" and raw["qa_split"] != "dev")
            or any(
                proposal.get(field) != raw.get(field)
                for field in ("question", "answer", "evidence_quotes")
            )
            or proposal.get("category") != raw.get("category", "unspecified")
        ):
            raise ValueError("Bank review proposal content or partition differs from its source")
        by_proposal[identifier] = proposal
    if set(by_source) != {row["source_id"] for row in proposals}:
        raise ValueError("Bank review must not contain sources outside its selected QA rows")
    if packet.get("counts", {}).get("test_examples_in_packet") != 0:
        raise ValueError("Bank review findings must contain no test examples")
    return by_source, by_proposal


def verify_import(
    packet_dir: Path, review_import_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return packet, normalized judgments, recomputed assessment, and manifest.

    Read files from the supplied directory rather than the absolute paths in its
    report, so copying the audit between hosts does not change its identity.
    Partial reviews are valid here; callers publishing a revised bank must
    explicitly require ``assessment["review_complete"]``.
    """
    directory = Path(packet_dir).expanduser().resolve()
    imported = Path(review_import_dir).expanduser().resolve()
    packet = review._verified_packet(directory)
    _bank_review_rows(packet)
    manifest = json.loads(
        (imported / "manifest.json").read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
    )
    if (
        not isinstance(manifest, dict)
        or manifest.get("operation") != "import-qa-browser-review"
        or manifest.get("version") != IMPORT_VERSION
        or manifest.get("packet_identity") != packet["identity"]
        or not isinstance(manifest.get("files"), dict)
        or set(manifest["files"]) != set(IMPORT_FILES)
    ):
        raise ValueError("Review import manifest differs from the selected bank review packet")
    payloads = {}
    for name in IMPORT_FILES:
        data = (imported / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Imported review artifact checksum differs: {name}")
        payloads[name] = data

    # Work from checked byte snapshots. Rebuilding the CSVs also verifies their
    # fixed content against the packet and every editable field against JSON.
    with tempfile.TemporaryDirectory(prefix="qa-review-findings-") as temporary:
        staging = Path(temporary)
        judgments_path = staging / "judgments.json"
        write_bytes(judgments_path, payloads["judgments.json"])
        judgments = _read_judgments(judgments_path, packet)
        identity = fingerprint({"version": IMPORT_VERSION, "judgments": judgments})
        if identity != manifest.get("identity"):
            raise ValueError("Review import identity differs from its normalized judgments")
        if canonical(judgments) != payloads["judgments.json"]:
            raise ValueError("Imported judgments differ from their canonical publication")
        for name, originals, reviewed, fixed, editable in (
            (
                "sources.csv",
                packet["sources"],
                judgments["sources"],
                review.SOURCE_FIXED,
                review.SOURCE_EDITABLE,
            ),
            (
                "qa.csv",
                packet["proposals"],
                judgments["qa"],
                review.QA_FIXED,
                review.QA_EDITABLE,
            ),
        ):
            data = _judged_csv(originals, reviewed, fixed, editable)
            if data != payloads[name]:
                raise ValueError(f"Imported {name} differs from the packet and review judgments")
            write_bytes(staging / name, data)
        assessment = review.summarize_review(
            directory,
            source_csv=staging / "sources.csv",
            qa_csv=staging / "qa.csv",
            output=staging / "recomputed-assessment.json",
        )
    if canonical(assessment) != payloads["assessment.json"]:
        raise ValueError("Imported assessment differs from the recomputed review decisions")
    for field in ("counts", "review_complete", "generation_complete"):
        if canonical(manifest.get(field)) != canonical(assessment[field]):
            raise ValueError(f"Review import manifest {field} differs from its assessment")
    return packet, judgments, assessment, manifest


def summarize_findings(packet_dir: Path, review_import_dir: Path) -> dict[str, Any]:
    """Summarize explicit review findings without reading held-out test answers."""
    packet, _, assessment, manifest = verify_import(packet_dir, review_import_dir)
    sources, proposals = _bank_review_rows(packet)
    source_reviews = {row["source_id"]: row for row in assessment["sources"]}
    decisions = assessment["decisions"]
    per_split = {}
    for split in ("train", "dev"):
        rows = [
            row for row in decisions if proposals[row["proposal_id"]]["raw"]["qa_split"] == split
        ]
        counts = Counter(row["disposition"] for row in rows)
        per_split[split] = {
            "proposals_total": len(rows),
            "accepted": counts["accept"],
            "edit": counts["edit"],
            "rejected": counts["reject"],
            "pending": counts["pending"],
        }
    flagged = []
    for decision in decisions:
        if decision["disposition"] not in {"edit", "reject"}:
            continue
        proposal = proposals[decision["proposal_id"]]
        source = sources[decision["source_id"]]
        source_review = source_reviews[decision["source_id"]]
        raw = proposal["raw"]
        flagged.append(
            {
                **decision,
                "qa_split": raw["qa_split"],
                "source_partition": raw["source_partition"],
                "eval_track": raw["eval_track"],
                "document_id": raw["document_id"],
                "title": source.get("title", ""),
                "question": proposal["question"],
                "answer": proposal["answer"],
                "evidence_quotes": proposal["evidence_quotes"],
                "automatic_valid": proposal["automatic_valid"],
                "automatic_errors": proposal["automatic_errors"],
                "source_suitability": source_review["suitability"],
                "source_notes": source_review["notes"],
            }
        )
    source_findings = []
    for source_id, source_review in source_reviews.items():
        issue_ids = [
            row["proposal_id"]
            for row in decisions
            if row["source_id"] == source_id and row["flags"]["source_issue"] == "yes"
        ]
        if source_review["suitability"] in {"", "suitable"} and not issue_ids:
            continue
        source_findings.append(
            {
                "source_id": source_id,
                "title": sources[source_id].get("title", ""),
                "document_id": sources[source_id]["document_id"],
                "suitability": source_review["suitability"],
                "notes": source_review["notes"],
                "review_complete": source_review["review_complete"],
                "source_issue_proposal_ids": issue_ids,
            }
        )
    return {
        "operation": "summarize-qa-review-findings",
        "version": VERSION,
        "packet_identity": packet["identity"],
        "bank_identity": packet["bank_identity"],
        "review_import_identity": manifest["identity"],
        "review_complete": assessment["review_complete"],
        "generation_complete": assessment["generation_complete"],
        "counts": assessment["counts"],
        "counts_by_split": per_split,
        "score_distributions": assessment["score_distributions"],
        "score_missing": assessment["score_missing"],
        "issue_flag_yes_counts": {
            flag: sum(row["flags"][flag] == "yes" for row in decisions) for flag in review.FLAGS
        },
        "issue_flag_missing_counts": {
            flag: sum(row["flags"][flag] == "" for row in decisions) for flag in review.FLAGS
        },
        "examples_needing_attention": flagged,
        "sources_needing_attention": source_findings,
        "sampling": packet["sampling"],
        "scope": packet["scope"],
        "training_exported": False,
        "note": (
            "These are judgments of the bounded train/dev review sample, not a population "
            "accuracy estimate or approval of the unreviewed bank. Edit and reject entries "
            "remain in the frozen bank until a separate revision is published. This report "
            "reads no bank test file, changes no examples, and makes no API calls."
        ),
    }
