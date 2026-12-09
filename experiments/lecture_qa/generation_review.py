"""Offline source-and-proposal review for bounded synthetic QA generation.

Raw proposals survive automatic rejection. Human judgments are kept separate from
the immutable packet, and no accepted-training export is produced by this module.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .common import file_sha256, fingerprint, read_json, read_jsonl, write_bytes, write_json
from .data import validate_qa
from .generate import (
    _check_cached,
    _prepared_corpus,
    provider_diagnostic,
    request_payload,
    teacher_settings,
)

VERSION = "lecture-qa-generation-review.v1"
RUBRIC = Path(__file__).resolve().parents[2] / "configs/lecture-qa-generation-review-v1.json"
METRICS = ("correctness_0_2", "support_0_2", "clarity_0_2", "usefulness_0_2")
FLAGS = ("source_issue", "question_leakage", "semantic_duplicate")
SOURCE_EDITABLE = ("suitability", "zero_output_judgment", "notes")
QA_EDITABLE = (*METRICS, *FLAGS, "duplicate_of", "disposition", "notes")
SOURCE_FIXED = ("source_id", "title", "status", "proposal_count")
QA_FIXED = ("proposal_id", "source_id", "question", "answer", "category", "automatic_errors")


def _text(value: Any) -> str:
    return (
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )


def _safe_csv(value: Any) -> str:
    text = _text(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _csv_bytes(rows: list[dict], fixed: tuple[str, ...], editable: tuple[str, ...]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=(*fixed, *editable))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _safe_csv(row.get(key, "")) for key in fixed})
    return buffer.getvalue().encode("utf-8")


def _load_rubric(path: Path) -> dict:
    rubric = read_json(path)
    if rubric.get("schema_version") != 1 or set(rubric.get("score_anchors", {})) != set(METRICS):
        raise ValueError("Review rubric needs schema_version=1 and the four supported metrics")
    minimums = rubric.get("acceptance_minimums", {})
    if set(minimums) != set(METRICS) or any(
        type(value) is not int or not 0 <= value <= 2 for value in minimums.values()
    ):
        raise ValueError("Review acceptance minimums must be integers from 0 to 2")
    if tuple(rubric.get("hard_flags", [])) != FLAGS:
        raise ValueError("Review rubric must retain the supported hard flags")
    if type(rubric.get("max_answer_words")) is not int or rubric["max_answer_words"] < 1:
        raise ValueError("max_answer_words must be a positive integer")
    return rubric


def _snapshot(path: Path, references: list[dict]) -> Any:
    data = path.read_bytes()
    references.append(
        {"path": str(path), "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    )
    return json.loads(data)


def _provider_text(provider: dict, api_style: str) -> str:
    if api_style == "chat_completions":
        choices = provider.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        return content if isinstance(content, str) else ""
    pieces = []
    output = provider.get("output")
    for item in output if isinstance(output, list) else []:
        if isinstance(item, dict) and item.get("type") == "message":
            content = item.get("content")
            for part in content if isinstance(content, list) else []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    pieces.append(part.get("text", ""))
    return "".join(piece for piece in pieces if isinstance(piece, str))


def _observed_source(
    passage: dict, generation: Path, settings: dict, references: list[dict]
) -> tuple[dict, list[Any] | None]:
    source_id = passage["passage_id"]
    name = fingerprint(source_id) + ".json"
    request_hash = fingerprint(request_payload(passage, settings))
    source = {
        **passage,
        "source_id": source_id,
        "status": "not_started",
        "provider_response_id": None,
        "usage": {},
        "latency_seconds": None,
        "raw_output_text": "",
        "automatic_errors": [],
    }
    job_path = generation / "jobs" / name
    cache_path = generation / "responses" / name
    job = _snapshot(job_path, references) if job_path.exists() else {}
    cache = _snapshot(cache_path, references) if cache_path.exists() else None
    for payload in (job, cache):
        if payload and (
            payload.get("passage_id") != source_id or payload.get("request_sha256") != request_hash
        ):
            raise ValueError(f"Saved request identity differs for {source_id}")
    provider = job.get("provider_response")
    if provider is not None and (
        not isinstance(provider, dict)
        or fingerprint(provider) != job.get("provider_response_sha256")
        or provider.get("id") != job.get("response_id")
    ):
        raise ValueError(f"Saved provider response checksum or identity differs for {source_id}")
    source["latency_seconds"] = job.get("latency_seconds", job.get("elapsed_seconds"))
    source["provider_response_id"] = job.get("response_id")
    source["usage"] = (provider or {}).get("usage", job.get("usage", {}))
    diagnostic = provider_diagnostic(provider or {}, settings)
    if diagnostic:
        source["provider_diagnostic"] = diagnostic
    if cache is not None:
        try:
            checked = _check_cached(cache_path, passage, settings)
            if checked != cache:
                raise ValueError("Cached response changed while constructing review; retry")
        except ValueError as error:
            source["automatic_errors"].append(str(error))
        source["provider_response_id"] = cache.get("provider_response_id")
        source["usage"] = cache.get("usage", {})
        source["status"] = "completed"
        examples = cache.get("examples")
    elif provider is not None:
        status = provider.get("status", job.get("status"))
        if settings["api_style"] == "chat_completions":
            choices = provider.get("choices", [])
            status = (
                "completed"
                if choices and choices[0].get("finish_reason") == "stop"
                else "incomplete"
            )
        if status in {"queued", "in_progress"}:
            source["status"] = "pending"
        elif status in {"failed", "cancelled"}:
            source["status"] = "error"
        else:
            source["status"] = "invalid"
        text = _provider_text(provider, settings["api_style"])
        source["raw_output_text"] = text
        parse_text = text.strip()
        if parse_text.startswith("```") and parse_text.endswith("```"):
            parse_text = "\n".join(parse_text.splitlines()[1:-1])
        try:
            decoded = json.loads(parse_text)
            examples = decoded.get("examples") if isinstance(decoded, dict) else None
        except (ValueError, TypeError):
            examples = None
        if status != "completed":
            source["automatic_errors"].append(f"Provider response status: {status}")
        elif isinstance(examples, list):
            source["status"] = "completed"
    else:
        examples = None
        if job.get("submission_reserved"):
            source["status"] = "ambiguous"
            source["automatic_errors"].append("Submission reserved without a usable saved response")
        elif job:
            source["status"] = "error"
            source["automatic_errors"].append("Saved request has no usable provider response")
    if examples is not None and not isinstance(examples, list):
        examples = None
    if source["status"] in {"completed", "invalid"} and examples is None:
        source["status"] = "invalid"
        source["automatic_errors"].append("No parseable examples array; proposal count is unknown")
    if isinstance(examples, list):
        if len(examples) > settings["examples_per_passage"]:
            source["status"] = "invalid"
            source["automatic_errors"].append("Teacher returned more examples than requested")
        elif not examples and source["status"] == "completed":
            source["status"] = "zero_output"
    source["proposal_count"] = len(examples) if examples is not None else None
    return source, examples


def _usage(sources: list[dict]) -> dict:
    totals: Counter[str] = Counter()
    seen = set()
    available = 0

    def add(value: dict, prefix: str = "") -> None:
        for key, item in value.items():
            name = prefix + key
            if type(item) is int and item >= 0:
                totals[name] += item
            elif isinstance(item, dict):
                add(item, name + ".")

    for source in sources:
        usage = source.get("usage")
        if not isinstance(usage, dict) or not usage:
            continue
        available += 1
        identity = source.get("provider_response_id") or source["source_id"]
        if identity not in seen:
            add(usage)
            seen.add(identity)
    return {
        "sources_with_usage": available,
        "sources_without_usage": len(sources) - available,
        "unique_responses_with_usage": len(seen),
        "fieldwise_totals": dict(totals),
        "note": "Latest saved usage, including failed/incomplete responses when available. Nested details are components, not additional tokens. Missing usage is unknown, not zero cost. No dollar estimate.",
    }


def _latency(sources: list[dict]) -> dict:
    measured = {
        source["source_id"]: source["latency_seconds"]
        for source in sources
        if type(source.get("latency_seconds")) in {int, float} and source["latency_seconds"] >= 0
    }
    return {
        "sources_with_measurement": len(measured),
        "sources_without_measurement": len(sources) - len(measured),
        "per_source_seconds": measured,
        "note": "Only persisted measurements; parallel request durations are not wall-clock time.",
    }


def _html(packet: dict) -> str:
    def escape(value: Any) -> str:
        return html.escape(_text(value), quote=True)

    chunks = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{escape(packet.get('title', 'Generation smoke review'))}</title><style>",
        "body{max-width:75rem;margin:2rem auto;padding:0 1rem;font:17px/1.55 system-ui;color:#223;}"
        "pre,.source{white-space:pre-wrap;overflow-wrap:anywhere;}article{border-top:2px solid #bbc;"
        "margin-top:2rem;padding-top:1rem;}section{background:#f4f7fa;padding:1rem;margin:1rem 0;}"
        "a{color:#075f92}table{border-collapse:collapse}td,th{padding:.5rem;border:1px solid #ccd;}",
        f"</style></head><body><h1>{escape(packet.get('title', 'Generation smoke review'))}</h1>",
        "<p>Review every source and proposal, including automatic rejections. "
        "Fill sources.csv and qa.csv; this static page does not save form input.</p>",
        '<p><a href="sources.csv">Source review CSV</a> · <a href="qa.csv">QA review CSV</a> · '
        '<a href="packet.json">Immutable packet</a> · <a href="rubric.json">Rubric</a></p>',
        f"<p><strong>Source scope:</strong> {escape(packet['source_scope'])}</p>",
        f"<pre>{escape(packet['counts'])}</pre><h2>Review rubric</h2>",
        f"<pre>{escape(packet['rubric'])}</pre>",
    ]
    for number, source in enumerate(packet["sources"], 1):
        chunks.append(
            f'<article id="source-{number}"><h2>{number}. {escape(source["title"])}</h2>'
            f"<p>Status: <strong>{escape(source['status'])}</strong> · "
            f"Proposals: {escape(source['proposal_count'])}</p>"
        )
        url = source.get("source_url", "")
        try:
            parsed = urlsplit(url)
            if parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username:
                chunks.append(f'<p><a href="{escape(url)}">Wikipedia source</a></p>')
        except ValueError:
            pass
        chunks.append(
            f"<p>Source ID: <code>{escape(source['source_id'])}</code></p>"
            f'<div class="source">{escape(source["text"])}</div>'
            f"<pre>{escape(source['automatic_errors'])}</pre>"
        )
        if source.get("provider_diagnostic"):
            chunks.append(
                "<h3>Provider diagnostic</h3><pre>"
                + escape(source["provider_diagnostic"])
                + "</pre>"
            )
        for proposal in packet["proposals"]:
            if proposal["source_id"] != source["source_id"]:
                continue
            chunks.append(
                f"<section><h3>Proposal {proposal['ordinal']}</h3>"
                f"<p><code>{escape(proposal['proposal_id'])}</code></p>"
                f"<p><strong>Question:</strong> {escape(proposal['question'])}</p>"
                f"<p><strong>Answer:</strong> {escape(proposal['answer'])}</p>"
                f"<p><strong>Category:</strong> {escape(proposal['category'])}</p>"
                f"<h4>Supplied evidence quotes</h4><pre>{escape(proposal['evidence_quotes'])}</pre>"
                f"<h4>Automatic checks</h4><pre>{escape(proposal['automatic_errors'])}</pre>"
                f"<details><summary>Original proposal</summary><pre>{escape(proposal['raw'])}</pre>"
                "</details></section>"
            )
        if source["raw_output_text"]:
            chunks.append(
                "<details><summary>Saved provider text</summary><pre>"
                + escape(source["raw_output_text"])
                + "</pre></details>"
            )
        chunks.append("</article>")
    return "".join(chunks) + "</body></html>\n"


def build_review(
    config: dict,
    generation_dir: Path,
    *,
    output: Path | None = None,
    rubric_path: Path | None = None,
) -> dict:
    generation = Path(generation_dir).resolve()
    references: list[dict] = []
    saved = _snapshot(generation / "configuration.json", references)
    specification = {key: value for key, value in saved.items() if key != "identity"}
    if saved.get("identity") != fingerprint(specification):
        raise ValueError("Generation configuration identity differs")
    corpus = _prepared_corpus(Path(config["output_dir"]))
    corpus_manifest = _snapshot(corpus.parent / "manifest.json", references)
    corpus_hash = file_sha256(corpus)
    if corpus_hash != saved["corpus_sha256"] or config["qa"] != saved["qa"]:
        raise ValueError("Prepared corpus or QA policy differs from the generation configuration")
    references.append(
        {"path": str(corpus), "size_bytes": corpus.stat().st_size, "sha256": corpus_hash}
    )
    passages = {row["passage_id"]: row for row in read_jsonl(corpus)}
    selected = saved["selected_passage_ids"]
    if len(selected) != len(set(selected)) or not set(selected) <= passages.keys():
        raise ValueError("Generation selects duplicate or unavailable source passages")
    settings = teacher_settings({"teacher": saved["teacher"]})
    # Credential names are deliberately absent from the saved semantic settings.
    # Use the active configuration only to redact displayed diagnostics.
    settings["api_key_env"] = config.get("teacher", {}).get("api_key_env", "OPENAI_API_KEY")
    rubric = _load_rubric(Path(rubric_path or RUBRIC))
    sources, proposals = [], []
    seen_questions = set()
    for source_id in selected:
        passage = passages[source_id]
        source, raw_examples = _observed_source(passage, generation, settings, references)
        source["proposal_ids"] = []
        sources.append(source)
        for ordinal, raw in enumerate(raw_examples or [], 1):
            errors = list(source["automatic_errors"])
            values = raw if isinstance(raw, dict) else {}
            try:
                if not isinstance(raw, dict):
                    raise ValueError("Proposal is not a JSON object")
                if not isinstance(raw.get("category"), str) or not raw["category"].strip():
                    raise ValueError("Proposal has no nonempty category")
                checked = validate_qa(raw, passage, **saved["qa"])
                if checked["question_sha256"] in seen_questions:
                    raise ValueError("Duplicate normalized question")
                seen_questions.add(checked["question_sha256"])
                if len(raw["answer"].split()) > rubric["max_answer_words"]:
                    raise ValueError("Answer exceeds the configured word limit")
            except (ValueError, KeyError, TypeError) as error:
                errors.append(str(error))
            proposal_id = fingerprint([source_id, ordinal, raw])
            source["proposal_ids"].append(proposal_id)
            proposals.append(
                {
                    "proposal_id": proposal_id,
                    "source_id": source_id,
                    "ordinal": ordinal,
                    "raw": raw,
                    "question": _text(values.get("question", "")),
                    "answer": _text(values.get("answer", "")),
                    "category": _text(values.get("category", "")),
                    "evidence_quotes": values.get("evidence_quotes", []),
                    "automatic_valid": not errors,
                    "automatic_errors": errors,
                }
            )
    packet = {
        "version": VERSION,
        "generation_identity": saved["identity"],
        "input_files": references,
        "teacher": saved["teacher"],
        "source_scope": corpus_manifest.get(
            "source_scope",
            "Prepared selected-passage corpus; see its source manifest for coverage.",
        ),
        "rubric": rubric,
        "sources": sources,
        "proposals": proposals,
        "counts": {
            "sources_total": len(sources),
            "proposals_total": len(proposals),
            "automatic_valid": sum(p["automatic_valid"] for p in proposals),
            "automatic_rejected": sum(not p["automatic_valid"] for p in proposals),
            "source_status_counts": dict(Counter(s["status"] for s in sources)),
            "maximum_requested_proposals": len(sources) * settings["examples_per_passage"],
        },
        "usage": _usage(sources),
        "latency": _latency(sources),
        "scope": rubric["purpose"],
    }
    identity = fingerprint(packet)
    packet["identity"] = identity
    destination = Path(output or generation / "reviews" / identity).resolve()
    if destination.exists() and any(destination.iterdir()):
        manifest = read_json(destination / "manifest.json")
        if manifest.get("identity") != identity:
            raise ValueError("Review output contains another snapshot; choose a new output")
        _verified_packet(destination)
    else:
        write_json(destination / "packet.json", packet)
        write_json(destination / "rubric.json", rubric)
        write_bytes(destination / "index.html", _html(packet).encode())
        write_bytes(destination / "sources.csv", _csv_bytes(sources, SOURCE_FIXED, SOURCE_EDITABLE))
        write_bytes(destination / "qa.csv", _csv_bytes(proposals, QA_FIXED, QA_EDITABLE))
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
        "operation": "review-qa-generation",
        "identity": identity,
        "output": str(destination),
        "index": str(destination / "index.html"),
        "source_csv": str(destination / "sources.csv"),
        "qa_csv": str(destination / "qa.csv"),
        "counts": packet["counts"],
        "usage": packet["usage"],
        "latency": packet["latency"],
    }


def _verified_packet(directory: Path) -> dict:
    manifest = read_json(directory / "manifest.json")
    for name in ("packet.json", "rubric.json", "index.html"):
        if manifest["files"].get(name) != file_sha256(directory / name):
            raise ValueError(f"Immutable review artifact changed: {name}")
    packet = read_json(directory / "packet.json")
    if packet["identity"] != fingerprint({k: v for k, v in packet.items() if k != "identity"}):
        raise ValueError("Review packet identity differs")
    if packet["identity"] != manifest["identity"]:
        raise ValueError("Review manifest identity differs")
    return packet


def _judgments(
    path: Path, originals: list[dict], fixed: tuple[str, ...], editable: tuple[str, ...]
) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or set(fields) != set((*fixed, *editable)):
            raise ValueError(f"Review CSV columns differ from the template: {path}")
        rows = list(reader)
    expected = {row[fixed[0]]: row for row in originals}
    judgments = {}
    for row in rows:
        identifier = row.get(fixed[0])
        if (
            identifier not in expected
            or identifier in judgments
            or None in row
            or None in row.values()
        ):
            raise ValueError(f"Missing, duplicate, or unknown review row: {path}")
        if any(row[key] != _safe_csv(expected[identifier].get(key, "")) for key in fixed):
            raise ValueError(f"Immutable review content changed: {identifier}")
        judgments[identifier] = {key: row[key].strip() for key in editable}
    if set(judgments) != set(expected):
        raise ValueError(f"Review CSV must retain every row, including unreviewed rows: {path}")
    return judgments


def summarize_review(packet_dir: Path, *, source_csv: Path, qa_csv: Path, output: Path) -> dict:
    packet = _verified_packet(Path(packet_dir))
    rubric = packet["rubric"]
    sources = _judgments(Path(source_csv), packet["sources"], SOURCE_FIXED, SOURCE_EDITABLE)
    proposals = _judgments(Path(qa_csv), packet["proposals"], QA_FIXED, QA_EDITABLE)
    source_complete = {}
    for source in packet["sources"]:
        review = sources[source["source_id"]]
        if review["suitability"] not in ("", *rubric["source_suitability"]):
            raise ValueError("Unknown source suitability")
        zero = review["zero_output_judgment"]
        if zero not in ("", *rubric["zero_output_judgments"]):
            raise ValueError("Unknown zero-output judgment")
        needs_zero = source["status"] == "zero_output"
        if needs_zero and zero == "not_applicable":
            raise ValueError("A zero-example response needs an explicit zero-output judgment")
        if not needs_zero and zero not in {"", "not_applicable"}:
            raise ValueError(
                "Zero-output judgments apply only to a completed zero-example response"
            )
        source_complete[source["source_id"]] = bool(review["suitability"]) and (
            not needs_zero or bool(zero)
        )
    decisions = []
    for proposal in packet["proposals"]:
        identifier = proposal["proposal_id"]
        review = proposals[identifier]
        disposition = review["disposition"]
        if disposition not in ("", *rubric["dispositions"]):
            raise ValueError(f"Unknown disposition for {identifier}")
        scores = {}
        for metric in METRICS:
            value = review[metric]
            if value and value not in {"0", "1", "2"}:
                raise ValueError(f"{metric} must be 0, 1, 2, or blank")
            if value:
                scores[metric] = int(value)
        if any(review[flag] not in {"", "yes", "no"} for flag in FLAGS):
            raise ValueError("Hard flags must be yes, no, or blank")
        duplicate = review["duplicate_of"]
        if duplicate and (duplicate not in proposals or duplicate == identifier):
            raise ValueError("duplicate_of must identify a different proposal in this packet")
        if disposition == "accept":
            if (
                not proposal["automatic_valid"]
                or sources[proposal["source_id"]]["suitability"] != "suitable"
                or any(
                    scores.get(key, -1) < value
                    for key, value in rubric["acceptance_minimums"].items()
                )
                or any(review[flag] != "no" for flag in FLAGS)
                or duplicate
            ):
                raise ValueError(f"Acceptance gates are not satisfied: {identifier}")
        if disposition in {"edit", "reject"} and not review["notes"]:
            raise ValueError(f"Explain the edit/rejection in notes: {identifier}")
        decisions.append(
            {
                "proposal_id": identifier,
                "source_id": proposal["source_id"],
                "disposition": disposition or "pending",
                "scores": scores,
                "flags": {flag: review[flag] for flag in FLAGS},
                "duplicate_of": duplicate,
                "notes": review["notes"],
            }
        )
    counts = Counter(row["disposition"] for row in decisions)
    accepted = [row["proposal_id"] for row in decisions if row["disposition"] == "accept"]
    summary = {
        "operation": "summarize-qa-generation-review",
        "packet_identity": packet["identity"],
        "source_csv_sha256": file_sha256(source_csv),
        "qa_csv_sha256": file_sha256(qa_csv),
        "counts": {
            "sources_total": len(sources),
            "sources_reviewed": sum(source_complete.values()),
            "sources_pending_review": len(sources) - sum(source_complete.values()),
            "proposals_total": len(decisions),
            "proposals_reviewed": len(decisions) - counts["pending"],
            "proposals_pending_review": counts["pending"],
            "accepted": counts["accept"],
            "edit": counts["edit"],
            "rejected": counts["reject"],
        },
        "generation_counts": packet["counts"],
        "generation_complete": packet.get(
            "generation_complete",
            all(source["status"] in {"completed", "zero_output"} for source in packet["sources"]),
        ),
        "review_complete": all(source_complete.values()) and not counts["pending"],
        "sources": [
            {"source_id": key, **value, "review_complete": source_complete[key]}
            for key, value in sources.items()
        ],
        "decisions": decisions,
        "accepted_proposal_ids": accepted,
        "accepted_source_count": len(
            {row["source_id"] for row in decisions if row["disposition"] == "accept"}
        ),
        "score_distributions": {
            metric: dict(
                Counter(str(row["scores"][metric]) for row in decisions if metric in row["scores"])
            )
            for metric in METRICS
        },
        "score_missing": {
            metric: sum(metric not in row["scores"] for row in decisions) for metric in METRICS
        },
        "usage": packet["usage"],
        "latency": packet["latency"],
        "scope": packet["scope"],
        "source_scope": packet["source_scope"],
        "training_exported": False,
        "note": "Accept/edit/reject are human dispositions. Edit requires a new validated and reviewed revision before training. This report creates no training examples and makes no population precision, recall, or accuracy claim.",
    }
    write_json(output, summary)
    return summary
