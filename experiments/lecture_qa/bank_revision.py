"""Publish an immutable QA-bank revision from explicit train/dev review decisions.

No answers are rewritten, no unreviewed QA is silently approved, and no model or
teacher is called. Known-source coverage is checked using identifiers only.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import generation_review as review
from .common import canonical, fingerprint, write_bytes
from .generate import _prepared_corpus
from .review_findings import verify_import
from .review_import import _judged_csv, _publish_import, _unique_object

VERSION = "lecture-qa-bank-revision.v1"
BANK_FILES = ("all", "train", "dev", "test", "validation", "rejected")
SPLITS = ("train", "dev", "test")
SOURCE_HISTORY_VERSION = "lecture-qa-source-review-history.v1"
SOURCE_HISTORY_FILE = "source-review-history.json"
EMBEDDED_REVIEW_FILES = (
    "review-packet.json",
    "review-assessment.json",
    "review-judgments.json",
    "review-import-manifest.json",
    "parent-manifest.json",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _object(data: bytes) -> dict:
    value = json.loads(data, object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError("Review provenance must contain JSON objects")
    return value


def _verify_embedded_review(
    manifest_data: bytes, payloads: dict[str, bytes], passages: dict[str, dict]
) -> tuple[dict, dict, dict]:
    """Recompute an archived review without trusting its summary or old host paths."""
    manifest = _object(manifest_data)
    revision = manifest.get("revision")
    if not isinstance(revision, dict) or revision.get("version") != VERSION:
        raise ValueError("Unsupported reviewed-bank ancestor; source decisions cannot be verified")
    specification = {
        key: value for key, value in revision.items() if key not in {"report", "report_sha256"}
    }
    if manifest.get("identity") != fingerprint(specification):
        raise ValueError("Reviewed-bank ancestor identity differs from its revision policy")
    if any(
        _digest(payloads[name]) != manifest.get("provenance_files", {}).get(name)
        for name in EMBEDDED_REVIEW_FILES
    ):
        raise ValueError("Inherited review provenance checksum differs")
    packet = _object(payloads["review-packet.json"])
    parent = _object(payloads["parent-manifest.json"])
    imported = _object(payloads["review-import-manifest.json"])
    judgments = _object(payloads["review-judgments.json"])
    inputs = packet.get("input_files", {})
    if (
        packet.get("identity") != revision.get("review_packet_identity")
        or packet.get("bank_identity") != revision.get("parent_bank_identity")
        or parent.get("identity") != packet.get("bank_identity")
        or _digest(payloads["parent-manifest.json"]) != revision.get("parent_manifest_sha256")
        or inputs.get("bank_manifest_sha256") != revision.get("parent_manifest_sha256")
        or imported.get("identity") != revision.get("review_import_identity")
        or _digest(payloads["review-assessment.json"]) != revision.get("review_assessment_sha256")
        or inputs.get("corpus_sha256") != manifest.get("corpus_sha256")
        or parent.get("corpus_sha256") != manifest.get("corpus_sha256")
        or any(
            inputs.get(f"{split}_sha256") != parent.get("files", {}).get(split)
            for split in ("train", "dev")
        )
        or packet.get("generation_identity") != parent.get("generation_identity")
        or manifest.get("generation_identity") != parent.get("generation_identity")
    ):
        raise ValueError("Inherited review does not match its anchored parent manifest")

    # Archived banks retain the original packet and judgments, but not their
    # rendered HTML/CSV files. Rebuild those deterministic presentation files,
    # then let the existing verifier validate the actual decisions and gates.
    with tempfile.TemporaryDirectory(prefix="qa-inherited-review-") as temporary:
        staging = Path(temporary)
        packet_dir, import_dir = staging / "packet", staging / "import"
        packet_files = {
            "packet.json": payloads["review-packet.json"],
            "rubric.json": canonical(packet["rubric"]),
            "index.html": b"",
        }
        for name, data in packet_files.items():
            write_bytes(packet_dir / name, data)
        write_bytes(
            packet_dir / "manifest.json",
            canonical(
                {
                    "identity": packet["identity"],
                    "files": {name: _digest(data) for name, data in packet_files.items()},
                }
            ),
        )
        import_files = {
            "judgments.json": payloads["review-judgments.json"],
            "assessment.json": payloads["review-assessment.json"],
            "manifest.json": payloads["review-import-manifest.json"],
            "sources.csv": _judged_csv(
                packet["sources"], judgments["sources"], review.SOURCE_FIXED, review.SOURCE_EDITABLE
            ),
            "qa.csv": _judged_csv(
                packet["proposals"], judgments["qa"], review.QA_FIXED, review.QA_EDITABLE
            ),
        }
        for name, data in import_files.items():
            write_bytes(import_dir / name, data)
        packet, _, assessment, imported = verify_import(packet_dir, import_dir)
    if not assessment["review_complete"]:
        raise ValueError("Inherited bank review is incomplete")
    for source in packet["sources"]:
        original = passages.get(source["source_id"])
        if original is None or any(source.get(key) != value for key, value in original.items()):
            raise ValueError("Inherited reviewed source differs from the prepared corpus")
    return packet, assessment, imported


def verified_review_history(
    bank: Path,
    manifest_data: bytes,
    *,
    root: Path,
    passages: dict[str, dict],
    snapshot,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify newest-to-oldest reviews, including removed QA, without reading test files.

    New source-cleanup revisions carry portable prior evidence. For older
    revisions, only a canonical sibling bank with an exactly matching anchored
    manifest is consulted; arbitrary recorded ``output`` paths are never used.
    """
    records, entries, available, seen = [], [], {}, set()
    directory: Path | None = bank
    current_data = manifest_data
    while (manifest := _object(current_data)).get("revision") is not None:
        identity = manifest.get("identity")
        if not isinstance(identity, str) or identity in seen:
            raise ValueError("Invalid or cyclic reviewed-bank ancestry")
        seen.add(identity)
        if directory is not None:
            try:
                payloads = {name: snapshot(directory / name) for name in EMBEDDED_REVIEW_FILES}
                if SOURCE_HISTORY_FILE in manifest.get("provenance_files", {}):
                    history_data = snapshot(directory / SOURCE_HISTORY_FILE)
                    if _digest(history_data) != manifest["provenance_files"][
                        SOURCE_HISTORY_FILE
                    ] or _digest(history_data) != manifest["revision"].get(
                        "source_review_history_sha256"
                    ):
                        raise ValueError("Inherited source-review history checksum differs")
                    history = _object(history_data)
                    if history.get("version") != SOURCE_HISTORY_VERSION or not isinstance(
                        history.get("ancestors"), list
                    ):
                        raise ValueError("Unsupported inherited source-review history")
                    for entry in history["ancestors"]:
                        if (
                            not isinstance(entry, dict)
                            or set(entry) != {"manifest", "files"}
                            or not isinstance(entry["manifest"], str)
                            or not isinstance(entry["files"], dict)
                            or set(entry["files"]) != set(EMBEDDED_REVIEW_FILES)
                            or any(not isinstance(value, str) for value in entry["files"].values())
                        ):
                            raise ValueError("Malformed inherited source-review entry")
                        ancestor_data = entry["manifest"].encode("utf-8")
                        ancestor_id = _object(ancestor_data).get("identity")
                        if not isinstance(ancestor_id, str) or not ancestor_id:
                            raise ValueError("Inherited source-review entry has no bank identity")
                        if ancestor_id in available and available[ancestor_id] != entry:
                            raise ValueError("Conflicting inherited source-review evidence")
                        available[ancestor_id] = entry
            except OSError as error:
                raise ValueError(
                    f"Missing inherited review evidence in {directory}; restore its embedded "
                    "review-packet, review-assessment, review-judgments, review-import-manifest, "
                    "and parent-manifest files before source cleanup"
                ) from error
        else:
            entry = available[identity]
            if entry["manifest"].encode("utf-8") != current_data or set(entry["files"]) != set(
                EMBEDDED_REVIEW_FILES
            ):
                raise ValueError("Portable inherited review differs from its anchored manifest")
            payloads = {
                name: entry["files"][name].encode("utf-8") for name in EMBEDDED_REVIEW_FILES
            }
        packet, assessment, imported = _verify_embedded_review(current_data, payloads, passages)
        evidence = {
            "manifest": current_data.decode("utf-8"),
            "files": {name: payloads[name].decode("utf-8") for name in EMBEDDED_REVIEW_FILES},
        }
        entries.append(evidence)
        records.append(
            {
                "bank_identity": identity,
                "bank_manifest_sha256": _digest(current_data),
                "packet": packet,
                "assessment": assessment,
                "imported": imported,
                "evidence_sha256": fingerprint(evidence),
            }
        )
        current_data = payloads["parent-manifest.json"]
        ancestor = _object(current_data)
        if ancestor.get("revision") is None:
            break
        ancestor_id = ancestor.get("identity")
        if ancestor_id in available:
            directory = None
            continue
        if (
            not isinstance(ancestor_id, str)
            or len(ancestor_id) != 64
            or any(char not in "0123456789abcdef" for char in ancestor_id)
        ):
            raise ValueError("Inherited reviewed bank must have a canonical SHA-256 identity")
        directory = root / "qa-banks" / ancestor_id
        try:
            recorded = snapshot(directory / "manifest.json")
        except OSError as error:
            raise ValueError(
                f"Missing inherited reviewed bank {ancestor_id}; restore {directory} with its "
                "manifest and embedded review evidence before source cleanup"
            ) from error
        if recorded != current_data:
            raise ValueError(
                f"Inherited bank {ancestor_id} manifest differs from the anchored copy"
            )
    for index, entry in enumerate(entries):
        ancestor = _object(entry["manifest"].encode("utf-8"))
        recorded_history = ancestor.get("provenance_files", {}).get(SOURCE_HISTORY_FILE)
        if recorded_history is not None:
            expected_history = fingerprint(
                {
                    "version": SOURCE_HISTORY_VERSION,
                    "ancestors": entries[index + 1 :],
                }
            )
            if expected_history != recorded_history or expected_history != ancestor["revision"].get(
                "source_review_history_sha256"
            ):
                raise ValueError(
                    "Inherited source-review history is incomplete or differs from its revision"
                )
    return records, {"version": SOURCE_HISTORY_VERSION, "ancestors": entries}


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
    exclude_unusable_sources: bool = False,
    semantic_audit_dir: Path | None = None,
    semantic_threshold: float | None = None,
    semantic_policy: str = "both",
) -> dict[str, Any]:
    """Publish reviewed exclusions and optional saved-score trial selection."""
    if orphan_policy not in {"error", "exclude"}:
        raise ValueError("orphan_policy must be error or exclude")
    if type(exclude_unusable_sources) is not bool:
        raise ValueError("exclude_unusable_sources must be boolean")
    semantic_enabled = semantic_audit_dir is not None or semantic_threshold is not None
    if semantic_enabled and (semantic_audit_dir is None or semantic_threshold is None):
        raise ValueError("Semantic selection requires both an audit directory and a threshold")
    if not isinstance(semantic_policy, str) or semantic_policy not in {"both", "qa", "passage"}:
        raise ValueError("semantic_policy must be both, qa, or passage")
    if not semantic_enabled and semantic_policy != "both":
        raise ValueError("A semantic policy requires an audit directory and threshold")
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
    blockers = []
    history_records: list[dict[str, Any]] = []
    history = {"version": SOURCE_HISTORY_VERSION, "ancestors": []}
    history_verified = False
    source_reviews: dict[str, list[dict[str, str]]] = {}
    inherited_flagged_sources: set[str] = set()
    inherited_unusable_sources: set[str] = set()
    current_unusable_sources: set[str] = set()
    source_excluded_ids: set[str] = set()
    acceptance_conflicts = []
    accepted: dict[str, list[str]] = {}
    if exclude_unusable_sources or semantic_enabled:
        try:
            history_records, history = verified_review_history(
                bank, manifest_data, root=root, passages=passages, snapshot=snapshot
            )
            history_verified = True
        except (ValueError, KeyError, TypeError, UnicodeError) as error:
            blockers.append(f"Cannot verify inherited human source decisions: {error}")
        reviews = [
            *history_records,
            {"packet": packet, "assessment": assessment, "imported": imported},
        ]
        for reviewed in reviews:
            for decision in reviewed["assessment"]["decisions"]:
                if decision["disposition"] == "accept":
                    accepted.setdefault(decision["proposal_id"], []).append(
                        reviewed["imported"]["identity"]
                    )
    if exclude_unusable_sources:
        for earlier in history_records:
            inherited_flagged_sources.update(
                row["source_id"]
                for row in earlier["assessment"]["sources"]
                if row["suitability"] != "suitable"
            )
            inherited_flagged_sources.update(
                row["source_id"]
                for row in earlier["assessment"]["decisions"]
                if row["flags"]["source_issue"] == "yes"
            )
        for reviewed in reviews:
            review_identity = reviewed["imported"]["identity"]
            source_ids = {
                row["source_id"]
                for row in reviewed["assessment"]["sources"]
                if row["suitability"] == "unusable"
            }
            target = (
                current_unusable_sources
                if reviewed["packet"] == packet
                else inherited_unusable_sources
            )
            target.update(source_ids)
            for source_id in source_ids:
                source_reviews.setdefault(source_id, []).append(
                    {
                        "review_packet_identity": reviewed["packet"]["identity"],
                        "review_import_identity": review_identity,
                    }
                )
        source_excluded_ids = {
            row["qa_id"] for row in rows if set(row["source_ids"]).intersection(source_reviews)
        }
        acceptance_conflicts = [
            {
                "qa_id": identifier,
                "passage_id": by_id[identifier]["source_ids"][0],
                "accepted_review_import_identities": sorted(set(accepted[identifier])),
                "unusable_source_reviews": source_reviews[by_id[identifier]["source_ids"][0]],
            }
            for identifier in sorted(source_excluded_ids.intersection(accepted))
        ]
        if acceptance_conflicts:
            blockers.append(
                "Unusable-source exclusions conflict with explicitly accepted human QA. "
                "Resolve the reported source/QA judgments before publishing; accepted examples "
                "are not silently overridden."
            )
    source_sibling_ids = source_excluded_ids - explicit_ids
    human_excluded_ids = explicit_ids | source_excluded_ids
    retained = [row for row in rows if row["qa_id"] not in human_excluded_ids]
    semantic = None
    semantic_specification = None
    semantic_excluded_ids: set[str] = set()
    semantic_raw_excluded_ids: set[str] = set()
    accepted_below_threshold = []
    if semantic_enabled:
        from .semantic_selection import verify_semantic_selection

        semantic_audit_dir = Path(semantic_audit_dir).expanduser().resolve()
        semantic = verify_semantic_selection(
            semantic_audit_dir,
            bank_manifest_data=manifest_data,
            corpus_data=corpus_data,
            corpus_manifest_data=corpus_manifest_data,
            train_dev_contents={split: contents[split] for split in ("train", "dev")},
            rows=rows,
            threshold=semantic_threshold,
            policy=semantic_policy,
            snapshot=snapshot,
            review_packet_identity=packet["identity"],
            review_import_identity=imported["identity"],
        )
        semantic_raw_excluded_ids = set(semantic["raw_excluded_qa_ids"])
        semantic_excluded_ids = semantic_raw_excluded_ids - human_excluded_ids
        semantic_specification = {
            "audit_identity": semantic["audit_identity"],
            "audit_manifest_sha256": semantic["audit_manifest_sha256"],
            "threshold": semantic["threshold"],
            "channels": semantic["policy"],
            "comparison": ">=",
            "scope": "retained_train_dev_qa",
        }
        accepted_below_threshold = [
            {
                "qa_id": key,
                "passage_id": semantic["scores"][key]["source_id"],
                "qa_split": by_id[key]["qa_split"],
                "qa_max_score": semantic["scores"][key]["qa_max"],
                "passage_max_score": semantic["scores"][key]["passage_max"],
                "accepted_review_import_identities": sorted(set(accepted[key])),
                "excluded_by_semantic_policy": key in semantic_excluded_ids,
                "primary_exclusion": (
                    "reviewed_qa"
                    if key in explicit_ids
                    else "unusable_source"
                    if key in source_excluded_ids
                    else "semantic_trial"
                ),
            }
            for key in sorted(semantic_raw_excluded_ids.intersection(accepted))
        ]
        retained = [row for row in retained if row["qa_id"] not in semantic_excluded_ids]
    orphans = _known_source_orphans(retained)
    orphan_ids = set(orphans["dev"]) | set(orphans["test"])
    excluded = (
        human_excluded_ids
        | semantic_excluded_ids
        | (orphan_ids if orphan_policy == "exclude" else set())
    )
    retained = [row for row in rows if row["qa_id"] not in excluded]
    counts = dict(Counter(row["qa_split"] for row in retained))
    validation_count = sum(
        row["qa_split"] == "dev" and row["source_partition"] == "dev" for row in retained
    )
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

    flagged_sources = (
        {row["source_id"] for row in assessment["sources"] if row["suitability"] != "suitable"}
        | {
            row["source_id"]
            for row in assessment["decisions"]
            if row["flags"]["source_issue"] == "yes"
        }
        | inherited_flagged_sources
    )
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
    if exclude_unusable_sources:
        policy.update(
            scope="reviewed_qa_and_explicitly_unusable_passages",
            exclude_unusable_sources=True,
            unusable_source_suitability="unusable",
            source_scope="exact_passage_id",
        )
    if semantic_enabled:
        policy.update(
            scope=(
                "reviewed_qa_unusable_passages_and_semantic_train_dev"
                if exclude_unusable_sources
                else "reviewed_qa_and_semantic_train_dev"
            ),
            semantic_selection=semantic_specification,
        )
    specification = {
        "version": VERSION,
        "parent_bank_identity": parent["identity"],
        "parent_manifest_sha256": _digest(manifest_data),
        "review_packet_identity": packet["identity"],
        "review_import_identity": imported["identity"],
        "review_assessment_sha256": imported["files"]["assessment.json"],
        "policy": policy,
    }
    if exclude_unusable_sources:
        specification["source_review_history_sha256"] = fingerprint(history)
    identity = fingerprint(specification)
    destination = Path(output or root / "qa-banks" / identity).expanduser().resolve()
    protected = (bank, packet_dir, review_import_dir, corpus.parent)
    if semantic_enabled:
        protected = (*protected, semantic_audit_dir)
    if any(destination == path or path in destination.parents for path in protected):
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
    if exclude_unusable_sources:
        for row in review_exclusions:
            source_id = row["passage_id"]
            if source_id in source_reviews:
                row["unusable_source_reviews"] = source_reviews[source_id]
        review_exclusions.extend(
            {
                "qa_id": key,
                "passage_id": by_id[key]["source_ids"][0],
                "qa_split": by_id[key]["qa_split"],
                "reason": "explicit human source suitability: unusable",
                "unusable_source_reviews": source_reviews[by_id[key]["source_ids"][0]],
            }
            for key in sorted(source_sibling_ids)
        )
    if semantic_enabled:
        review_exclusions.extend(
            {
                "qa_id": key,
                "passage_id": semantic["scores"][key]["source_id"],
                "qa_split": by_id[key]["qa_split"],
                "reason": "semantic trial selection below acceptance threshold",
                "semantic_selection": semantic_specification,
                "qa_max_score": semantic["scores"][key]["qa_max"],
                "passage_max_score": semantic["scores"][key]["passage_max"],
                "human_accepted_review_import_identities": sorted(set(accepted.get(key, []))),
            }
            for key in sorted(semantic_excluded_ids)
        )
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
    if exclude_unusable_sources:
        report["exclusions"].update(
            source_siblings=len(source_sibling_ids),
            source_siblings_by_split=dict(
                Counter(by_id[key]["qa_split"] for key in source_sibling_ids)
            ),
            source_siblings_from_inherited_unusable_passages=sum(
                by_id[key]["source_ids"][0] in inherited_unusable_sources
                for key in source_sibling_ids
            ),
        )
    if semantic_enabled:
        report["exclusions"].update(
            semantic=len(semantic_excluded_ids),
            semantic_by_split=dict(
                Counter(by_id[key]["qa_split"] for key in semantic_excluded_ids)
            ),
        )
        report.update(
            semantic_filtering_applied=True,
            semantic_excluded_qa_ids=sorted(semantic_excluded_ids),
            test_cohort_unchanged=not any(by_id[key]["qa_split"] == "test" for key in excluded),
            semantic_selection={
                **semantic_specification,
                "source_artifact_map": semantic["source_artifact_map"],
                "raw_parent_train_dev_examples": len(semantic["scores"]),
                "raw_eligible_train_dev": len(semantic["scores"]) - len(semantic_raw_excluded_ids),
                "raw_below_threshold_train_dev": len(semantic_raw_excluded_ids),
                "below_threshold_already_excluded_by_human": len(
                    semantic_raw_excluded_ids.intersection(human_excluded_ids)
                ),
                "eligible_after_human_exclusions": sum(
                    score["eligible"]
                    for key, score in semantic["scores"].items()
                    if key not in human_excluded_ids
                ),
                "additional_semantic_exclusions": len(semantic_excluded_ids),
                "retained_train_dev_after_all_exclusions": sum(
                    row["qa_split"] in {"train", "dev"} for row in retained
                ),
                "accepted_below_threshold": len(accepted_below_threshold),
                "accepted_additionally_excluded": sum(
                    row["excluded_by_semantic_policy"] for row in accepted_below_threshold
                ),
                "accepted_below_threshold_examples": accepted_below_threshold,
                "note": (
                    "Raw counts use the unchanged parent bank. Direct human QA exclusions and "
                    "explicitly unusable source exclusions take precedence, then this trial "
                    "threshold applies to retained train/dev QA, followed by known-source "
                    "coverage exclusions. Human acceptance judgments are preserved even when "
                    "an accepted example falls below the trial cutoff. Held-out test content "
                    "is not semantically scored or filtered."
                ),
            },
        )
    if exclude_unusable_sources:
        report.update(
            source_filtering_applied=True,
            source_review_history_verified=history_verified,
            inherited_review_count=len(history_records),
            unusable_source_ids=sorted(source_reviews),
            current_unusable_source_ids=sorted(current_unusable_sources),
            inherited_unusable_source_ids=sorted(inherited_unusable_sources),
            inherited_flagged_source_ids=sorted(inherited_flagged_sources),
            inherited_flagged_source_retained_qa_ids=sorted(
                row["qa_id"]
                for row in retained
                if row["qa_split"] in {"train", "dev"}
                and inherited_flagged_sources.intersection(row["source_ids"])
            ),
            source_excluded_qa_ids=sorted(source_excluded_ids),
            source_sibling_qa_ids=sorted(source_sibling_ids),
            source_acceptance_conflicts=acceptance_conflicts,
            test_cohort_unchanged=not any(by_id[key]["qa_split"] == "test" for key in excluded),
            note=(
                "This revision applies exact sampled QA decisions and all dependent QA of passages "
                "explicitly marked unusable in verified current/ancestor human reviews. It does not "
                "exclude other passages in the same article, needs-context sources, or lexical flags. "
                "Human acceptance conflicts block publication. Source-based known-source cohort "
                "changes use IDs, not test answers; all comparison arms must use this bank. "
                "Other unreviewed examples remain unapproved. No teacher calls or training occurred."
            ),
        )
    if semantic_enabled:
        report["note"] += (
            " A separately identified semantic trial threshold filters train/dev QA using saved "
            "verified scores. Accepted examples below the cutoff are reported, not relabeled. "
            "All comparison arms must use this revised bank and its declared evaluation cohort."
        )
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
    if exclude_unusable_sources:
        files[SOURCE_HISTORY_FILE] = canonical(history)
        files["source-exclusions.jsonl"] = b"".join(
            canonical(
                {
                    "passage_id": source_id,
                    "suitability": "unusable",
                    "reviews": source_reviews[source_id],
                    "excluded_qa_ids": sorted(
                        key
                        for key in source_excluded_ids
                        if by_id[key]["source_ids"][0] == source_id
                    ),
                }
            )
            for source_id in sorted(source_reviews)
        )
    if semantic_enabled:
        for name, data in semantic["provenance"].items():
            if Path(name).name != name or name in files:
                raise ValueError("Semantic provenance must use distinct local artifact filenames")
            files[name] = data
        files["semantic-selection.json"] = canonical(report["semantic_selection"])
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
