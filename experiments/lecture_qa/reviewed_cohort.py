"""Freeze explicitly accepted, article-held-out development QA without GPU work."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any

from .bank_revision import _object, _rows, verified_review_history
from .common import fingerprint

VERSION = "lecture-qa-reviewed-cohort.v1"


def _question_key(row: dict[str, Any]) -> str:
    return " ".join(
        re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", row["question"]).casefold()).split()
    )


def _unique_rows(rows: list[dict], label: str, key: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        identifier = row.get(key)
        if not isinstance(identifier, str) or not identifier or identifier in result:
            raise ValueError(f"Duplicate or invalid {key} in {label}")
        result[identifier] = row
    return result


def build_reviewed_cohort(
    bank: Path,
    training: dict,
    corpus_path: Path,
    original_root: Path,
    *,
    max_questions: int = 20,
    seed: int = 3407,
) -> dict[str, Any]:
    """Select only verified human accepts, before observing new model answers.

    The saved bank supplies portable review ancestry. A surviving, unreviewed
    example is never inferred to be accepted. Validation membership is allowed:
    this is a development comparison, not a previously untouched final test.
    """
    if type(max_questions) is not int or max_questions < 1:
        raise ValueError("max_questions must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    bank = Path(bank).expanduser().resolve()
    corpus_path = Path(corpus_path).expanduser().resolve()
    original_root = Path(original_root).expanduser().resolve()
    snapshots: dict[Path, bytes] = {}

    def snapshot(path: Path) -> bytes:
        path = Path(path).resolve()
        data = path.read_bytes()
        if path in snapshots and snapshots[path] != data:
            raise ValueError(f"Reviewed-cohort input changed during preparation: {path}")
        snapshots[path] = data
        return data

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    manifest_data = snapshot(bank / "manifest.json")
    manifest = _object(manifest_data)
    corpus_data = snapshot(corpus_path)
    if digest(corpus_data) != manifest.get("corpus_sha256"):
        raise ValueError("Original passage corpus checksum differs from the frozen QA bank")
    passages = _unique_rows(_rows(corpus_data, "original corpus"), "corpus", "passage_id")
    contents = {}
    source_hashes = {
        "bank_manifest_sha256": digest(manifest_data),
        "corpus_sha256": digest(corpus_data),
    }
    for split in ("train", "dev", "validation"):
        contents[split] = snapshot(bank / f"{split}.jsonl")
        actual = digest(contents[split])
        if actual != manifest.get("files", {}).get(split):
            raise ValueError(f"Frozen bank {split} checksum differs from its manifest")
        source_hashes[f"bank_{split}_sha256"] = actual

    training_sources = {}
    for split in ("train", "validation"):
        path = Path(training["data"][f"{split}_jsonl"]).expanduser().resolve()
        actual = digest(snapshot(path))
        if actual != source_hashes[f"bank_{split}_sha256"]:
            raise ValueError(f"Training {split} file differs from the selected frozen QA bank")
        training_sources[f"{split}_jsonl"] = str(path)
        source_hashes[f"training_{split}_sha256"] = actual

    train_rows = _rows(contents["train"], "training QA")
    dev_rows = _rows(contents["dev"], "development QA")
    current = _unique_rows([*train_rows, *dev_rows], "train/dev QA", "qa_id")
    for rows, split in ((train_rows, "train"), (dev_rows, "dev")):
        for row in rows:
            sources = row.get("source_ids")
            expected_partition = "train" if row.get("eval_track") == "known_source" else "dev"
            if (
                row.get("qa_split") != split
                or row.get("eval_track") not in {"known_source", "heldout_article"}
                or row.get("source_partition") != expected_partition
                or (split == "train" and expected_partition != "train")
                or not isinstance(sources, list)
                or len(sources) != 1
                or sources[0] not in passages
                or not isinstance(row.get("question"), str)
                or not row["question"].strip()
            ):
                raise ValueError("Frozen train/dev QA has inconsistent split or source metadata")
            passage = passages[sources[0]]
            if row.get("document_id") != passage.get("document_id") or row.get(
                "source_partition"
            ) != passage.get("source_partition"):
                raise ValueError("Frozen QA metadata differs from its original passage")
    if _rows(contents["validation"], "validation QA") != [
        row for row in dev_rows if row["source_partition"] == "dev"
    ]:
        raise ValueError("Frozen validation QA is not the held-out article development subset")

    records, _ = verified_review_history(
        bank, manifest_data, root=original_root, passages=passages, snapshot=snapshot
    )
    decisions = {}
    source_decisions = {}
    unusable_sources = set()
    evidence = []
    for record in records:  # The verified ancestry is newest first.
        packet, assessment, imported = record["packet"], record["assessment"], record["imported"]
        provenance = {
            "bank_identity": record["bank_identity"],
            "review_packet_identity": packet["identity"],
            "review_import_identity": imported["identity"],
            "review_evidence_sha256": record["evidence_sha256"],
        }
        evidence.append(provenance)
        proposals = {row["proposal_id"]: row for row in packet["proposals"]}
        for source in assessment["sources"]:
            source_decisions.setdefault(source["source_id"], source["suitability"])
            if source["suitability"] == "unusable":
                unusable_sources.add(source["source_id"])
        for decision in assessment["decisions"]:
            identifier = decision["proposal_id"]
            if identifier in decisions:
                continue
            proposal = proposals[identifier]
            if identifier in current and proposal["raw"] != current[identifier]:
                raise ValueError(
                    f"Reviewed QA content differs from current frozen row: {identifier}"
                )
            decisions[identifier] = (decision, provenance)

    trained_ids = {row["qa_id"] for row in train_rows}
    trained_questions = {_question_key(row) for row in train_rows}
    trained_articles = {row["document_id"] for row in train_rows}
    trained_sources = {source for row in train_rows for source in row["source_ids"]}
    candidates = []
    for row in dev_rows:
        decision, provenance = decisions.get(row["qa_id"], ({}, {}))
        if decision.get("disposition") != "accept" or row["eval_track"] != "heldout_article":
            continue
        if any(
            source in unusable_sources or source_decisions.get(source) != "suitable"
            for source in row["source_ids"]
        ):
            continue
        if (
            row["qa_id"] in trained_ids
            or _question_key(row) in trained_questions
            or row["document_id"] in trained_articles
            or set(row["source_ids"]) & trained_sources
        ):
            raise ValueError(f"Reviewed held-out QA overlaps training inputs: {row['qa_id']}")
        candidates.append(
            {
                "qa_id": row["qa_id"],
                "row_sha256": fingerprint(row),
                "document_id": row["document_id"],
                "source_ids": row["source_ids"],
                **{key: value for key, value in provenance.items() if key != "bank_identity"},
            }
        )
    if not candidates:
        raise ValueError(
            "No explicitly accepted, article-held-out development QA remains in this bank. "
            "Import a manual review accepting eligible dev examples and retain its verified "
            "review evidence; unreviewed examples are not substituted."
        )
    candidates.sort(key=lambda row: (fingerprint([seed, row["qa_id"]]), row["qa_id"]))
    selected = candidates[:max_questions]
    specification = {
        "version": VERSION,
        "qa_split": "dev",
        "tracks": ["heldout_article"],
        "bank_identity": manifest["identity"],
        "bank_path": str(bank),
        "corpus_path": str(corpus_path),
        "original_root": str(original_root),
        "training_sources": training_sources,
        "source_hashes": source_hashes,
        "max_questions": max_questions,
        "seed": seed,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "review_evidence": evidence,
        "questions": selected,
    }
    for path, before in snapshots.items():
        if path.read_bytes() != before:
            raise ValueError(f"Reviewed-cohort input changed during preparation: {path}")
    return {"identity": fingerprint(specification), **specification}


def validate_reviewed_cohort(
    path: Path,
    *,
    bank: Path,
    training: dict,
    evaluation_rows: list[dict],
) -> dict[str, Any]:
    """Recompute acceptance from its original evidence before using a saved cohort."""
    saved = _object(Path(path).read_bytes())
    specification = {key: value for key, value in saved.items() if key != "identity"}
    if saved.get("version") != VERSION or saved.get("identity") != fingerprint(specification):
        raise ValueError("Reviewed cohort identity or version is invalid")
    expected = build_reviewed_cohort(
        bank,
        training,
        Path(saved["corpus_path"]),
        Path(saved["original_root"]),
        max_questions=saved["max_questions"],
        seed=saved["seed"],
    )
    if saved != expected:
        raise ValueError(
            "Reviewed cohort differs from recomputed human acceptance and frozen inputs"
        )
    by_id = _unique_rows(evaluation_rows, "evaluation QA", "qa_id")
    for question in saved["questions"]:
        row = by_id.get(question["qa_id"])
        if row is None or fingerprint(row) != question["row_sha256"]:
            raise ValueError("Reviewed cohort question differs from the current evaluation row")
    return saved
