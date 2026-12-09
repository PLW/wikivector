"""Offline topical triage of frozen development passages and their saved QA.

Lexical evidence prioritizes human review; it never approves or removes data.
Held-out test articles and test questions are not scored or published here.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .bank_quality import build_bank_review
from .common import canonical, fingerprint
from .data import _json, canonical_json, normalize_passage, validate_qa
from .relevance_policy import assess_example, assess_passage, parse_policy
from .review_findings import _bank_review_rows
from .review_import import _publish_import, render_review_ui

VERSION = "lecture-qa-relevance-audit.v1"
REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = REPOSITORY / "configs/lecture-qa-relevance-v1.json"
RUBRIC = REPOSITORY / "configs/lecture-qa-relevance-review-v1.json"
SCOPE = (
    "Offline lexical triage of all prepared train/dev passages and retained train/dev QA. "
    "Test questions and held-out test articles are excluded from scoring and output. "
    "Evidence bands and priorities guide review; they are not relevance probabilities, "
    "human decisions, or estimates of precision or recall. No bank filtering is performed."
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _progress(event: str, **fields: Any) -> None:
    print("[lecture-qa] " + json.dumps({"event": event, **fields}), file=sys.stderr, flush=True)


def _rows(data: bytes, name: str) -> list[dict]:
    rows = [_json(line) for line in data.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{name} requires JSON objects")
    return rows


def _settings(config: dict, maximum: int | None, seed: str | None) -> dict:
    settings = {
        "max_examples": 150,
        "max_per_document": 2,
        "seed": "lecture-qa-relevance-review-v1",
        "exclude_previous_articles": True,
        "max_candidate_row_bytes": 64 * 1024 * 1024,
        **config.get("relevance_audit", {}),
    }
    if set(settings) != {
        "max_examples",
        "max_per_document",
        "seed",
        "exclude_previous_articles",
        "max_candidate_row_bytes",
    }:
        raise ValueError("Unknown relevance_audit setting")
    if maximum is not None:
        settings["max_examples"] = maximum
    if seed is not None:
        settings["seed"] = seed
    for name, upper in (
        ("max_examples", 10000),
        ("max_per_document", 100),
        ("max_candidate_row_bytes", 256 * 1024 * 1024),
    ):
        if type(settings[name]) is not int or not 1 <= settings[name] <= upper:
            raise ValueError(f"relevance_audit.{name} must be an integer from 1 to {upper}")
    if not isinstance(settings["seed"], str) or not settings["seed"].strip():
        raise ValueError("relevance_audit.seed must be nonempty text")
    if type(settings["exclude_previous_articles"]) is not bool:
        raise ValueError("relevance_audit.exclude_previous_articles must be boolean")
    return settings


def _previous_review(bank: Path, manifest: dict, snapshot, passages: dict) -> tuple[dict, dict]:
    """Use portable verified copies from the immediate reviewed-bank parent."""
    revision = manifest.get("revision")
    if revision is None:
        return {}, {}
    names = (
        "review-packet.json",
        "review-assessment.json",
        "review-import-manifest.json",
        "parent-manifest.json",
    )
    payloads = {name: snapshot(bank / name) for name in names}
    if any(
        _digest(data) != manifest.get("provenance_files", {}).get(name)
        for name, data in payloads.items()
    ):
        raise ValueError("Revised bank prior-review provenance checksum differs")
    packet, assessment, imported, parent = (_json(payloads[name]) for name in names)
    _bank_review_rows(packet)
    if (
        fingerprint({key: value for key, value in packet.items() if key != "identity"})
        != packet.get("identity")
        or packet["identity"] != revision.get("review_packet_identity")
        or packet["bank_identity"] != revision.get("parent_bank_identity")
        or parent.get("identity") != packet["bank_identity"]
        or _digest(payloads["parent-manifest.json"]) != revision.get("parent_manifest_sha256")
        or imported.get("identity") != revision.get("review_import_identity")
        or imported.get("packet_identity") != packet["identity"]
        or _digest(payloads["review-assessment.json"]) != revision.get("review_assessment_sha256")
        or packet["input_files"].get("corpus_sha256") != manifest.get("corpus_sha256")
    ):
        raise ValueError("Revised bank prior-review identity differs")
    for source in packet["sources"]:
        original = passages.get(source["source_id"])
        if original is None or any(source.get(key) != value for key, value in original.items()):
            raise ValueError("Prior review source differs from the prepared corpus")
    return packet, assessment


class _ArchiveEvidence:
    def __init__(self, root: Path | None, metadata: dict, snapshot, limit: int):
        self.root = root
        self.limit = limit
        self.cache: dict[tuple, dict] = {}
        self.checks: dict[tuple, str] = {}
        if root is not None:
            policy = _json(snapshot(root / "screening-policy.json"))
            digest = _digest(
                json.dumps(
                    policy, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                ).encode()
            )
            if digest != metadata.get("screening_policy_sha256"):
                raise ValueError("Screened archive policy differs from the prepared corpus")

    def get(self, source: dict, trace: dict | None) -> dict:
        if trace is None:
            return {"status": "not_recorded", "matched_rule_ids": []}
        if trace.get("revision_id") != source["revision_id"]:
            raise ValueError("Screened passage provenance revision differs")
        result = {
            "status": "recorded_rule_ids_only",
            "matched_rule_ids": trace.get("screening_rule_ids", []),
            "screening_policy_sha256": trace.get("screening_policy_sha256"),
        }
        reference = trace.get("candidate_artifact")
        if self.root is None or reference is None:
            return result
        relative = Path(reference["path"])
        path = (self.root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self.root):
            raise ValueError("Candidate artifact escapes the screened archive")
        offset = trace.get("candidate_row_offset")
        if type(offset) is not int or offset < 0:
            raise ValueError("Candidate row offset must be a nonnegative integer")
        if path.stat().st_size != reference.get("size_bytes") or offset >= path.stat().st_size:
            raise ValueError("Candidate artifact size or row offset differs")
        key = (path, offset, trace.get("candidate_row_sha256"))
        if key not in self.cache:
            with path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.readline(self.limit + 1)
            if len(raw) > self.limit or _digest(raw) != key[2]:
                raise ValueError("Candidate row exceeds its bound or checksum differs")
            candidate = _json(raw)
            record, decision = candidate["outcome"]["record"], candidate["decision"]
            revision = record["revision"]
            content_hash = _digest(record["text"].encode())
            if (
                candidate["outcome"].get("status") != "record"
                or decision.get("admitted") is not True
                or content_hash != revision.get("content_sha256")
            ):
                raise ValueError("Candidate is not an intact admitted article")
            self.cache[key] = {
                "document_id": revision["document_id"],
                "revision_id": revision["revision_id"],
                "source_content_sha256": content_hash,
                "status": "selected_candidate_row_verified",
                "title": revision["title"],
                "reason": decision.get("reason"),
                "matched_rule_ids": decision.get("matched_rule_ids", []),
                "matches": decision.get("matches", []),
                "candidate_row_sha256": key[2],
            }
            self.checks[(path, offset)] = key[2]
        saved = self.cache[key]
        if (
            saved["document_id"] != source["document_id"]
            or saved["revision_id"] != source["revision_id"]
            or saved["title"] != source["title"]
            or saved["source_content_sha256"] != trace.get("source_content_sha256")
            or sorted(saved["matched_rule_ids"]) != sorted(result["matched_rule_ids"])
        ):
            raise ValueError("Candidate article differs from prepared passage provenance")
        return {**result, **saved}

    def recheck(self) -> None:
        for (path, offset), digest in self.checks.items():
            with path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.readline(self.limit + 1)
            if _digest(raw) != digest:
                raise ValueError("Candidate row changed while preparing the relevance audit")


def _sample(rows: list[dict], previous: dict, settings: dict) -> tuple[list[str], dict]:
    previous_ids = {row["proposal_id"] for row in previous.get("proposals", [])}
    previous_documents = {row["document_id"] for row in previous.get("sources", [])}
    eligible = [
        row
        for row in rows
        if row["qa_id"] not in previous_ids
        and not (settings["exclude_previous_articles"] and row["document_id"] in previous_documents)
    ]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in eligible:
        groups[(row["triage"]["stratum"], row["qa_split"])].append(row)
    for group in groups.values():
        group.sort(key=lambda row: (fingerprint([settings["seed"], row["qa_id"]]), row["qa_id"]))
    offsets, documents = Counter(), Counter()
    selected = []
    while len(selected) < settings["max_examples"]:
        advanced = False
        for key in sorted(groups):
            group = groups[key]
            while offsets[key] < len(group):
                row = group[offsets[key]]
                offsets[key] += 1
                if documents[row["document_id"]] >= settings["max_per_document"]:
                    continue
                selected.append(row)
                documents[row["document_id"]] += 1
                advanced = True
                break
            if len(selected) == settings["max_examples"]:
                break
        if not advanced:
            break
    return [row["qa_id"] for row in selected], {
        "method": "round-robin lexical stratum and train/dev split, seeded QA hash, article cap",
        "eligible_examples_after_prior_review_exclusions": len(eligible),
        "population_by_stratum": dict(Counter(row["triage"]["stratum"] for row in rows)),
        "eligible_by_stratum": dict(Counter(row["triage"]["stratum"] for row in eligible)),
        "selected_by_stratum": dict(Counter(row["triage"]["stratum"] for row in selected)),
        "selected_by_split": dict(Counter(row["qa_split"] for row in selected)),
        "previous_review_qa_overlap": len({row["qa_id"] for row in selected} & previous_ids),
        "previous_review_document_overlap": len(set(documents) & previous_documents),
        "previous_review_articles_excluded": settings["exclude_previous_articles"],
        "requested_examples": settings["max_examples"],
        "selected_examples": len(selected),
        "sample_shortfall": settings["max_examples"] - len(selected),
        "note": "Strata are deliberately represented; raw review fractions are not population estimates.",
    }


def _csv(rows: list[dict], keys: tuple[str, ...]) -> bytes:
    from .generation_review import _safe_csv

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _safe_csv(row.get(key, "")) for key in keys})
    return buffer.getvalue().encode()


def _html(report: dict, rules: list[dict], qas: list[dict], has_review: bool) -> bytes:
    def escape(value):
        return html.escape(str(value), quote=True)

    link = (
        '<p><a href="review/review.html">Open the fresh interactive review</a></p>'
        if has_review
        else "<p>No fresh review examples remain under these sampling limits.</p>"
    )
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{escape(row[key])}</td>"
            for key in ("rule_id", "articles", "passages", "qa_examples", "high_priority_qa")
        )
        + "</tr>"
        for row in rules
    )
    flagged = sorted(
        (row for row in qas if row["triage"]["priority"] == "high"), key=lambda row: row["qa_id"]
    )[:50]
    examples = "".join(
        f"<li><strong>{escape(row['title'])}</strong>: {escape(row['question'])} "
        f"<small>({escape(', '.join(row['triage']['flags']))})</small></li>"
        for row in flagged
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>QA relevance audit</title>
<style>body{{font:17px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:.4rem;border-bottom:1px solid #ccc}}
pre{{white-space:pre-wrap;background:#f4f5f7;padding:1rem}}li{{margin:.6rem 0}}small{{color:#555}}</style>
</head><body><h1>Modern-AI QA relevance audit</h1><p>{escape(SCOPE)}</p>{link}
<p>For independent human judgments, review the packet before reading individual machine flags.
Mathematical foundations can be useful without naming AI. Judge the actual excerpt and QA;
an article's title alone is insufficient. Formula notation is not itself a reason to reject.</p>
<h2>Coverage and priorities</h2><pre>{escape(json.dumps(report["counts"], indent=2))}</pre>
<p><a href="qa-triage.csv">All development QA triage (CSV)</a> ·
<a href="passage-triage.csv">All development passage triage (CSV)</a> ·
<a href="audit.json">Audit report</a> · <a href="previous-review.json">Prior review diagnostics</a></p>
<h2>Original screening rules</h2><p>Rule counts overlap; a rule match is admission evidence,
not proof of topical relevance. High priority means review is needed.</p>
<table><thead><tr><th>Rule</th><th>Articles</th><th>Passages</th><th>QA</th>
<th>High-priority QA</th></tr></thead><tbody>{rows}</tbody></table>
<details><summary>First 50 high-priority QA, ordered by ID</summary><ul>{examples}</ul></details>
</body></html>""".encode()


def audit_relevance(
    config: dict[str, Any],
    bank_dir: Path,
    *,
    policy_path: Path = DEFAULT_POLICY,
    output: Path | None = None,
    screened_root: Path | None = None,
    max_examples: int | None = None,
    seed: str | None = None,
) -> dict[str, Any]:
    """Publish a reproducible development audit and a fresh human-review packet."""
    settings = _settings(config, max_examples, seed)
    root, bank = Path(config["output_dir"]).resolve(), Path(bank_dir).expanduser().resolve()
    archive_root = Path(screened_root).expanduser().resolve() if screened_root else None
    snapshots: dict[Path, bytes] = {}

    def snapshot(path: Path) -> bytes:
        data = path.read_bytes()
        snapshots[path] = data
        return data

    policy_path = Path(policy_path).expanduser().resolve()
    policy_bytes = snapshot(policy_path)
    policy = parse_policy(_json(policy_bytes))
    rubric_bytes = snapshot(RUBRIC)
    manifest_data = snapshot(bank / "manifest.json")
    manifest = _json(manifest_data)
    corpus_data = snapshot(root / "corpus/corpus.jsonl")
    corpus_manifest_data = snapshot(root / "corpus/manifest.json")
    corpus_manifest = _json(corpus_manifest_data)
    reference = corpus_manifest.get("corpus", {})
    if (
        corpus_manifest.get("schema_version") != 1
        or corpus_manifest.get("operation") != "prepare-lecture-qa-corpus"
        or reference.get("path") != "corpus.jsonl"
        or reference.get("sha256") != _digest(corpus_data)
        or reference.get("size_bytes") != len(corpus_data)
        or manifest.get("corpus_sha256") != _digest(corpus_data)
        or corpus_manifest.get("corpus_id")
        != _digest(
            canonical_json(
                {key: value for key, value in corpus_manifest.items() if key != "corpus_id"}
            )
        )
    ):
        raise ValueError("Prepared corpus or its manifest identity differs from the frozen bank")
    corpus_rows = _rows(corpus_data, "corpus")
    if reference.get("rows") != len(corpus_rows):
        raise ValueError("Prepared corpus row count differs")
    passages, documents = {}, {}
    for row in corpus_rows:
        checked = normalize_passage(row)
        identifier, partition = row["passage_id"], row.get("source_partition")
        if (
            identifier in passages
            or partition not in {"train", "dev", "test"}
            or any(row.get(key) != value for key, value in checked.items())
            or documents.setdefault(row["document_id"], partition) != partition
        ):
            raise ValueError("Prepared corpus has inconsistent passages or article partitions")
        passages[identifier] = row
    inputs = {
        "bank_manifest_sha256": _digest(manifest_data),
        "corpus_sha256": _digest(corpus_data),
        "corpus_manifest_sha256": _digest(corpus_manifest_data),
        "policy_sha256": _digest(policy_bytes),
        "rubric_sha256": _digest(rubric_bytes),
    }
    qa_rows, seen, questions = [], set(), set()
    for split in ("train", "dev"):
        data = snapshot(bank / f"{split}.jsonl")
        digest = _digest(data)
        if digest != manifest.get("files", {}).get(split):
            raise ValueError(f"Frozen bank {split} checksum differs")
        inputs[f"{split}_sha256"] = digest
        for row in _rows(data, split):
            ids = row.get("source_ids")
            if (
                row.get("qa_split") != split
                or row.get("source_partition") not in {"train", "dev"}
                or not isinstance(ids, list)
                or len(ids) != 1
                or ids[0] not in passages
            ):
                raise ValueError("Relevance audit requires train/dev QA with a unique source")
            checked = validate_qa(row, passages[ids[0]], **config["qa"])
            if (
                any(row.get(key) != value for key, value in checked.items())
                or row["qa_id"] in seen
                or row["question_sha256"] in questions
            ):
                raise ValueError("QA identity, partition, or content differs from its source")
            seen.add(row["qa_id"])
            questions.add(row["question_sha256"])
            qa_rows.append(row)
    if not qa_rows:
        raise ValueError("No train/dev QA is available for relevance audit")
    previous, assessment = _previous_review(bank, manifest, snapshot, passages)
    metadata = corpus_manifest.get("source_metadata", {})
    eligible_sources = {
        key: value
        for key, value in passages.items()
        if value["source_partition"] in {"train", "dev"}
    }
    traces = {}
    for trace in metadata.get("excerpt_provenance", []):
        identifier = trace.get("passage_id")
        if identifier not in eligible_sources:
            continue
        if identifier in traces or trace.get("screening_policy_sha256") != metadata.get(
            "screening_policy_sha256"
        ):
            raise ValueError("Duplicate or inconsistent screened-source provenance")
        traces[identifier] = trace
    evidence = _ArchiveEvidence(
        archive_root, metadata, snapshot, settings["max_candidate_row_bytes"]
    )
    by_source = Counter(row["source_ids"][0] for row in qa_rows)
    source_rows = []
    _progress("relevance_audit_started", passages=len(eligible_sources), qa_examples=len(qa_rows))
    for identifier, source in sorted(eligible_sources.items()):
        source_rows.append(
            {
                **source,
                "retained_train_dev_qa": by_source[identifier],
                "triage": assess_passage(policy, title=source["title"], text=source["text"]),
                "original_screening": evidence.get(source, traces.get(identifier)),
            }
        )
        if len(source_rows) % 250 == 0:
            _progress(
                "relevance_passages_audited", passages=len(source_rows), total=len(eligible_sources)
            )
    audited_sources = {row["passage_id"]: row for row in source_rows}
    audited_qa = []
    for row in sorted(qa_rows, key=lambda item: item["qa_id"]):
        source = passages[row["source_ids"][0]]
        audited_qa.append(
            {
                "qa_id": row["qa_id"],
                "qa_split": row["qa_split"],
                "source_ids": row["source_ids"],
                "document_id": row["document_id"],
                "title": source["title"],
                "question": row["question"],
                "answer": row["answer"],
                "triage": assess_example(
                    policy,
                    title=source["title"],
                    text=source["text"],
                    question=row["question"],
                    answer=row["answer"],
                ),
            }
        )
        if len(audited_qa) % 500 == 0:
            _progress("relevance_qa_audited", qa_examples=len(audited_qa), total=len(qa_rows))
    selected, sampling = _sample(audited_qa, previous, settings)
    specification = {
        "version": VERSION,
        "bank_identity": manifest["identity"],
        "inputs": inputs,
        "policy_identity": policy.identity,
        "settings": settings,
        "prior_review_identity": previous.get("identity"),
        "archive_match_lookup": archive_root is not None,
    }
    identity = fingerprint(specification)
    destination = Path(output or root / "relevance-audits" / identity).expanduser().resolve()
    protected = [bank, root / "corpus"] + ([archive_root] if archive_root is not None else [])
    if any(
        destination == path or path in destination.parents or destination in path.parents
        for path in protected
    ):
        raise ValueError(
            "Audit output must be separate from the bank, corpus, and screened archive"
        )
    old_proposals = {row["proposal_id"]: row for row in previous.get("proposals", [])}
    previous_rows = []
    for decision in assessment.get("decisions", []):
        proposal = old_proposals[decision["proposal_id"]]
        source = audited_sources[decision["source_id"]]
        previous_rows.append(
            {
                "qa_id": decision["proposal_id"],
                "decision": decision["disposition"],
                "notes": decision["notes"],
                "title": source["title"],
                "retained_in_current_train_dev": decision["proposal_id"] in seen,
                "remaining_train_dev_qa_from_passage": source["retained_train_dev_qa"],
                "original_screening": source["original_screening"],
                "triage": assess_example(
                    policy,
                    title=source["title"],
                    text=source["text"],
                    question=proposal["question"],
                    answer=proposal["answer"],
                ),
            }
        )
    rule_sources: dict[str, list[dict]] = defaultdict(list)
    for row in source_rows:
        for rule in row["original_screening"]["matched_rule_ids"]:
            rule_sources[rule].append(row)
    rule_qa, rule_high = Counter(), Counter()
    for row in audited_qa:
        for rule in audited_sources[row["source_ids"][0]]["original_screening"]["matched_rule_ids"]:
            rule_qa[rule] += 1
            rule_high[rule] += row["triage"]["priority"] == "high"
    rule_rows = [
        {
            "rule_id": rule,
            "articles": len({row["document_id"] for row in sources}),
            "passages": len(sources),
            "qa_examples": rule_qa[rule],
            "high_priority_qa": rule_high[rule],
        }
        for rule, sources in sorted(rule_sources.items())
    ]
    report = {
        "operation": "audit-qa-relevance",
        **specification,
        "identity": identity,
        "output": str(destination),
        "index": str(destination / "index.html"),
        "review_packet": str(destination / "review") if selected else None,
        "review_index": str(destination / "review/review.html") if selected else None,
        "scope": SCOPE,
        "human_reviewed": False,
        "bank_filtering_applied": False,
        "counts": {
            "prepared_passages_total": len(passages),
            "audited_train_dev_passages": len(source_rows),
            "heldout_test_passages_excluded": len(passages) - len(source_rows),
            "audited_train_dev_qa": len(audited_qa),
            "train_dev_passages_without_retained_train_dev_qa": sum(
                not row["retained_train_dev_qa"] for row in source_rows
            ),
            "passage_evidence_bands": dict(
                Counter(row["triage"]["evidence_band"] for row in source_rows)
            ),
            "qa_priorities": dict(Counter(row["triage"]["priority"] for row in audited_qa)),
            "qa_strata": dict(Counter(row["triage"]["stratum"] for row in audited_qa)),
            "qa_flags": dict(
                Counter(flag for row in audited_qa for flag in row["triage"]["flags"])
            ),
            "original_screening_evidence": dict(
                Counter(row["original_screening"]["status"] for row in source_rows)
            ),
            "test_questions_audited": 0,
        },
        "sampling": sampling,
        "prior_review_counts": assessment.get("counts"),
        "screening_policy_sha256": metadata.get("screening_policy_sha256"),
        "embedding_selection_applied": metadata.get("embedding_selection_applied"),
        "archive_verification": (
            "Selected candidate rows and policy only; whole candidate parts are not rehashed."
            if archive_root is not None
            else "Not requested; recorded provenance only, no candidate rows read."
        ),
        "next_step": "Review the fresh packet and inspect original screening evidence before deciding on broader filtering.",
    }
    files = {
        "audit.json": canonical(report),
        "policy.json": canonical(policy.spec),
        "passages.jsonl": b"".join(canonical(row) for row in source_rows),
        "qas.jsonl": b"".join(canonical(row) for row in audited_qa),
        "previous-review.json": canonical(
            {"counts": assessment.get("counts"), "examples": previous_rows}
        ),
        "screening-rules.json": canonical(rule_rows),
        "index.html": _html(report, rule_rows, audited_qa, bool(selected)),
        "passage-triage.csv": _csv(
            [
                {
                    **row,
                    "evidence_band": row["triage"]["evidence_band"],
                    "flags": row["triage"]["flags"],
                    "original_rules": row["original_screening"]["matched_rule_ids"],
                }
                for row in source_rows
            ],
            (
                "passage_id",
                "document_id",
                "source_partition",
                "title",
                "retained_train_dev_qa",
                "evidence_band",
                "flags",
                "original_rules",
            ),
        ),
        "qa-triage.csv": _csv(
            [
                {
                    **row,
                    "priority": row["triage"]["priority"],
                    "stratum": row["triage"]["stratum"],
                    "flags": row["triage"]["flags"],
                }
                for row in audited_qa
            ],
            (
                "qa_id",
                "qa_split",
                "document_id",
                "title",
                "priority",
                "stratum",
                "flags",
                "question",
                "answer",
            ),
        ),
    }
    if selected:
        with tempfile.TemporaryDirectory(prefix="qa-relevance-review-") as temporary:
            review_dir = Path(temporary) / "review"
            build_bank_review(
                config,
                bank,
                output=review_dir,
                max_examples=settings["max_examples"],
                max_per_document=settings["max_per_document"],
                seed=settings["seed"],
                selected_qa_ids=selected,
                sampling_metadata={"audit_identity": identity, **sampling},
                rubric_path=RUBRIC,
            )
            render_review_ui(review_dir)
            for path in sorted(review_dir.iterdir()):
                files[f"review/{path.name}"] = path.read_bytes()
    files["manifest.json"] = canonical(
        {
            "operation": report["operation"],
            "identity": identity,
            "files": {name: _digest(data) for name, data in files.items()},
        }
    )
    if any(path.read_bytes() != data for path, data in snapshots.items()):
        raise ValueError("Frozen input changed while preparing the relevance audit")
    evidence.recheck()
    _publish_import(destination, files)
    _progress(
        "relevance_audit_completed",
        passages=len(source_rows),
        qa_examples=len(audited_qa),
        review_examples=len(selected),
        output=str(destination),
    )
    return report
