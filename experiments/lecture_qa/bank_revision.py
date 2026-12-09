"""Publish an immutable QA-bank revision from explicit train/dev review decisions.

No answers are rewritten, no unreviewed QA is silently approved, and no model or
teacher is called. Known-source coverage is checked using identifiers only.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .common import canonical, fingerprint
from .generate import _prepared_corpus
from .review_findings import verify_import
from .review_import import _publish_import

VERSION = "lecture-qa-bank-revision.v1"
BANK_FILES = ("all", "train", "dev", "test", "validation", "rejected")
SPLITS = ("train", "dev", "test")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rows(data: bytes, name: str) -> list[dict]:
    try:
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Malformed frozen bank {name} JSONL") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Frozen bank {name} requires JSON objects")
    return rows


def _filter(data: bytes, excluded: set[str]) -> bytes:
    """Retain original record bytes, including the unchanged test file when possible."""
    return b"".join(
        line
        for line in data.splitlines(keepends=True)
        if not line.strip() or json.loads(line)["qa_id"] not in excluded
    )


def _known_source_orphans(rows: list[dict]) -> dict[str, list[str]]:
    trained = {source for row in rows if row["qa_split"] == "train" for source in row["source_ids"]}
    return {
        split: sorted(
            row["qa_id"]
            for row in rows
            if row["qa_split"] == split
            and row["eval_track"] == "known_source"
            and not trained.intersection(row["source_ids"])
        )
        for split in ("dev", "test")
    }


def _verify_bank(
    manifest: dict, contents: dict[str, bytes], passages: dict[str, dict]
) -> list[dict]:
    all_rows = _rows(contents["all"], "all")
    identifiers, question_hashes = set(), set()
    for row in all_rows:
        identifier, question_hash = row.get("qa_id"), row.get("question_sha256")
        source_ids = row.get("source_ids")
        split, partition = row.get("qa_split"), row.get("source_partition")
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in identifiers
            or not isinstance(question_hash, str)
            or not question_hash
            or question_hash in question_hashes
            or not isinstance(source_ids, list)
            or len(source_ids) != 1
            or not isinstance(source_ids[0], str)
            or source_ids[0] not in passages
            or split not in SPLITS
            or partition not in SPLITS
            or (partition != "train" and split != partition)
        ):
            raise ValueError("Frozen bank has invalid or duplicate QA identifiers or partitions")
        source = passages[source_ids[0]]
        expected_track = "known_source" if partition == "train" else "heldout_article"
        if (
            row.get("document_id") != source["document_id"]
            or partition != source["source_partition"]
            or row.get("eval_track") != expected_track
        ):
            raise ValueError("Frozen bank metadata differs from its prepared source")
        identifiers.add(identifier)
        question_hashes.add(question_hash)
    for split in SPLITS:
        expected = [row for row in all_rows if row["qa_split"] == split]
        if _rows(contents[split], split) != expected:
            raise ValueError(f"Frozen bank {split} differs from all.jsonl")
    validation = [
        row for row in all_rows if row["qa_split"] == "dev" and row["source_partition"] == "dev"
    ]
    if _rows(contents["validation"], "validation") != validation:
        raise ValueError("Frozen bank validation is not its article-dev subset")
    if (
        manifest.get("rows") != len(all_rows)
        or manifest.get("splits") != dict(Counter(row["qa_split"] for row in all_rows))
        or manifest.get("validation_rows") != len(validation)
    ):
        raise ValueError("Frozen bank manifest counts differ from its rows")
    if any(_known_source_orphans(all_rows).values()):
        raise ValueError("Parent bank already has unsupported known-source evaluation rows")
    return all_rows


def revise_bank(
    config: dict[str, Any],
    bank_dir: Path,
    packet_dir: Path,
    review_import_dir: Path,
    *,
    output: Path | None = None,
    dry_run: bool = False,
    orphan_policy: str = "error",
) -> dict[str, Any]:
    """Exclude reviewed edit/reject QA; optionally exclude mechanical coverage orphans."""
    if orphan_policy not in {"error", "exclude"}:
        raise ValueError("orphan_policy must be error or exclude")
    root = Path(config["output_dir"]).expanduser().resolve()
    bank = Path(bank_dir).expanduser().resolve()
    packet_dir, review_import_dir = Path(packet_dir).resolve(), Path(review_import_dir).resolve()
    packet, judgments, assessment, imported = verify_import(packet_dir, review_import_dir)
    if not assessment["review_complete"]:
        raise ValueError("Complete the sampled human review before publishing a revised bank")
    if any(
        row["disposition"] not in {"accept", "edit", "reject"} for row in assessment["decisions"]
    ):
        raise ValueError(
            "Bank revision supports only explicit accept, edit, and reject dispositions"
        )

    snapshots: dict[Path, bytes] = {}

    def snapshot(path: Path) -> bytes:
        data = path.read_bytes()
        snapshots[path] = data
        return data

    manifest_data = snapshot(bank / "manifest.json")
    parent = json.loads(manifest_data)
    inputs = packet["input_files"]
    if (
        parent.get("identity") != packet["bank_identity"]
        or _digest(manifest_data) != inputs.get("bank_manifest_sha256")
        or parent.get("generation_identity") != packet["generation_identity"]
    ):
        raise ValueError("Review packet does not match this parent bank manifest and identity")
    contents = {name: snapshot(bank / f"{name}.jsonl") for name in BANK_FILES}
    for name, data in contents.items():
        if _digest(data) != parent.get("files", {}).get(name):
            raise ValueError(f"Frozen parent bank {name} checksum differs")
    for split in ("train", "dev"):
        if inputs.get(f"{split}_sha256") != _digest(contents[split]):
            raise ValueError("Reviewed train/dev inputs differ from the parent bank")
    corpus = _prepared_corpus(root)
    corpus_data = snapshot(corpus)
    corpus_manifest_data = snapshot(corpus.parent / "manifest.json")
    if (
        _digest(corpus_data) != parent.get("corpus_sha256")
        or _digest(corpus_data) != inputs.get("corpus_sha256")
        or _digest(corpus_manifest_data) != inputs.get("corpus_manifest_sha256")
    ):
        raise ValueError("Parent bank, review, and prepared corpus differ")
    passages = {row["passage_id"]: row for row in _rows(corpus_data, "corpus")}
    rows = _verify_bank(parent, contents, passages)
    by_id = {row["qa_id"]: row for row in rows}
    reviewed_ids = {proposal["proposal_id"] for proposal in packet["proposals"]}
    for proposal in packet["proposals"]:
        if proposal["raw"] != by_id.get(proposal["proposal_id"]):
            raise ValueError("Reviewed QA content differs from the frozen bank")
    for source in packet["sources"]:
        original = passages.get(source["source_id"])
        if original is None or any(source.get(key) != value for key, value in original.items()):
            raise ValueError("Reviewed source content differs from the prepared corpus")

    decisions = {row["proposal_id"]: row for row in assessment["decisions"]}
    explicit_ids = {
        key for key, row in decisions.items() if row["disposition"] in {"edit", "reject"}
    }
    retained = [row for row in rows if row["qa_id"] not in explicit_ids]
    orphans = _known_source_orphans(retained)
    orphan_ids = set(orphans["dev"]) | set(orphans["test"])
    excluded = explicit_ids | (orphan_ids if orphan_policy == "exclude" else set())
    retained = [row for row in rows if row["qa_id"] not in excluded]
    counts = dict(Counter(row["qa_split"] for row in retained))
    validation_count = sum(
        row["qa_split"] == "dev" and row["source_partition"] == "dev" for row in retained
    )
    blockers = []
    if orphan_ids and orphan_policy == "error":
        blockers.append(
            "Removing these training examples leaves known-source evaluation without a training "
            "passage. Inspect the ID/count diagnostics. Explicit --orphan-policy exclude would "
            "publish a revised evaluation cohort; all comparison arms must use that same bank."
        )
    if not counts.get("train") or not validation_count:
        blockers.append("Revision must retain nonempty training and article-dev validation data.")
    if not counts.get("dev") or not counts.get("test"):
        blockers.append("Revision must retain nonempty development and final test cohorts.")

    flagged_sources = {
        row["source_id"] for row in assessment["sources"] if row["suitability"] != "suitable"
    } | {
        row["source_id"] for row in assessment["decisions"] if row["flags"]["source_issue"] == "yes"
    }
    retained_siblings = sorted(
        row["qa_id"]
        for row in retained
        if row["qa_split"] in {"train", "dev"}
        and row["qa_id"] not in reviewed_ids
        and flagged_sources.intersection(row["source_ids"])
    )
    policy = {
        "exclude_dispositions": ["edit", "reject"],
        "scope": "reviewed_qa_only",
        "orphan_policy": orphan_policy,
    }
    specification = {
        "version": VERSION,
        "parent_bank_identity": parent["identity"],
        "parent_manifest_sha256": _digest(manifest_data),
        "review_packet_identity": packet["identity"],
        "review_import_identity": imported["identity"],
        "review_assessment_sha256": imported["files"]["assessment.json"],
        "policy": policy,
    }
    identity = fingerprint(specification)
    destination = Path(output or root / "qa-banks" / identity).expanduser().resolve()
    if any(
        destination == path or path in destination.parents
        for path in (bank, packet_dir, review_import_dir, corpus.parent)
    ):
        raise ValueError(
            "Revision output must be separate from the parent bank, corpus, and review"
        )
    review_exclusions = [
        {
            "qa_id": key,
            "passage_id": by_id[key]["source_ids"][0],
            "qa_split": by_id[key]["qa_split"],
            "reason": f"manual review disposition: {decisions[key]['disposition']}",
            "disposition": decisions[key]["disposition"],
            "notes": decisions[key]["notes"],
        }
        for key in sorted(explicit_ids)
    ]
    if orphan_policy == "exclude":
        review_exclusions.extend(
            {
                "qa_id": key,
                "passage_id": by_id[key]["source_ids"][0],
                "qa_split": by_id[key]["qa_split"],
                "reason": "known-source evaluation lost its retained training passage",
            }
            for key in sorted(orphan_ids)
        )
    report = {
        "operation": "revise-qa-bank",
        **specification,
        "identity": identity,
        "output": str(destination),
        "dry_run": dry_run,
        "ready": not blockers,
        "blockers": blockers,
        "published": False,
        "rows": len(retained),
        "splits": counts,
        "validation_rows": validation_count,
        "review_counts": assessment["counts"],
        "review_complete": True,
        "generation_complete": parent.get("generation_complete", False),
        "exclusions": {
            "reviewed": len(explicit_ids),
            "reviewed_by_disposition": dict(
                Counter(decisions[key]["disposition"] for key in explicit_ids)
            ),
            "reviewed_by_split": dict(Counter(by_id[key]["qa_split"] for key in explicit_ids)),
            "orphaned_known_source": {split: len(ids) for split, ids in orphans.items()},
            "total_applied": len(excluded),
        },
        "excluded_qa_ids": sorted(explicit_ids),
        "orphaned_known_source_ids": orphans,
        "test_cohort_unchanged": not bool(orphan_policy == "exclude" and orphans["test"]),
        "retained_unreviewed_examples": sum(row["qa_id"] not in reviewed_ids for row in retained),
        "retained_unreviewed_train_dev_examples": sum(
            row["qa_id"] not in reviewed_ids and row["qa_split"] in {"train", "dev"}
            for row in retained
        ),
        "source_filtering_applied": False,
        "flagged_source_unreviewed_siblings": retained_siblings,
        "fresh_audit_recommended": bool(explicit_ids or flagged_sources),
        "note": (
            "This revision applies exact sampled judgments, not a whole-bank approval. Original "
            "audit counts remain the quality observation. Edit entries are excluded, not repaired. "
            "Unreviewed examples remain; inspect source-level findings and audit a fresh sample "
            "before full training. No teacher calls or training occurred."
        ),
    }
    if dry_run:
        return report
    if blockers:
        raise ValueError("Cannot publish revised bank: " + " ".join(blockers))

    files = {
        f"{name}.jsonl": _filter(contents[name], excluded)
        for name in BANK_FILES
        if name != "rejected"
    }
    rejections = _rows(contents["rejected"], "rejected") + review_exclusions
    files["rejected.jsonl"] = b"".join(canonical(row) for row in rejections)
    files["review-exclusions.jsonl"] = b"".join(canonical(row) for row in review_exclusions)
    files["parent-manifest.json"] = manifest_data
    files["review-packet.json"] = snapshot(packet_dir / "packet.json")
    files["review-assessment.json"] = snapshot(review_import_dir / "assessment.json")
    files["review-judgments.json"] = canonical(judgments)
    files["review-import-manifest.json"] = snapshot(review_import_dir / "manifest.json")
    quality = {
        "version": VERSION,
        "retained_examples": len(retained),
        "splits": {
            split: {
                "examples": counts.get(split, 0),
                "articles": len(
                    {row["document_id"] for row in retained if row["qa_split"] == split}
                ),
            }
            for split in SPLITS
        },
        "review_sample_counts": assessment["counts"],
        "retained_reviewed_accepted_examples": sum(
            row["qa_id"] in decisions and decisions[row["qa_id"]]["disposition"] == "accept"
            for row in retained
        ),
        "retained_unreviewed_examples": report["retained_unreviewed_examples"],
        "exclusions": report["exclusions"],
        "human_reviewed": False,
        "known_source_coverage_valid": not any(_known_source_orphans(retained).values()),
        "note": report["note"],
    }
    files["quality.json"] = canonical(quality)
    report["published"] = True
    files["revision.json"] = canonical(report)
    manifest = {
        "identity": identity,
        "output": str(destination),
        "generation_identity": parent["generation_identity"],
        "generation_complete": parent.get("generation_complete", False),
        "corpus_sha256": parent["corpus_sha256"],
        "rows": len(retained),
        "splits": counts,
        "eval_tracks": dict(
            Counter(row["eval_track"] for row in retained if row["qa_split"] == "test")
        ),
        "eval_tracks_by_split": {
            split: dict(Counter(row["eval_track"] for row in retained if row["qa_split"] == split))
            for split in ("dev", "test")
        },
        "validation_rows": validation_count,
        "rejected_examples": len(rejections),
        "files": {name: _digest(files[f"{name}.jsonl"]) for name in BANK_FILES},
        "grounding_check": parent.get("grounding_check"),
        "evaluation_scope": parent.get("evaluation_scope"),
        "revision": {
            **specification,
            "report": "revision.json",
            "report_sha256": _digest(files["revision.json"]),
        },
        "provenance_files": {
            name: _digest(data)
            for name, data in files.items()
            if name not in {f"{key}.jsonl" for key in BANK_FILES}
        },
        "quality_report": {"path": "quality.json", "sha256": _digest(files["quality.json"])},
    }
    if "bank_quality" in parent:
        manifest["bank_quality"] = parent["bank_quality"]
    files["manifest.json"] = canonical(manifest)
    # Re-verify the imported judgments and all frozen bytes before publication.
    checked = verify_import(packet_dir, review_import_dir)
    if checked[0] != packet or checked[1] != judgments or checked[2] != assessment:
        raise ValueError("Review changed while preparing the revision")
    if any(path.read_bytes() != data for path, data in snapshots.items()):
        raise ValueError("Frozen input changed while preparing the revision")
    _publish_import(destination, files)
    return report
