"""Freeze selected Wikipedia passages and validate source-grounded QA records.

Only the Python standard library is needed. Quotes are checked for membership
in the source text; this does not establish that an answer is entailed by them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MAX_JSONL_LINE_BYTES = 16 * 1024 * 1024
PARTITIONS = ("train", "dev", "test")
DEFAULT_SYSTEM_PROMPT = (
    "You are a technical lecture assistant. Answer the question clearly and accurately. "
    "Explain relevant concepts and state uncertainty when the answer is not known."
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(raw: bytes | str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError(f"nonfinite JSON value: {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    value.encode("utf-8")
    return value


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def _labels(value: Any, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be an array")
    return sorted({_text(item, name) for item in value})


def normalize_passage(row: Mapping[str, Any]) -> dict[str, Any]:
    """Accept a selected-stream row, an archived-selection row, or a flat row."""
    if not isinstance(row, Mapping):
        raise ValueError("selected passage row must be an object")
    selected = row.get("selected_passage", row)
    if not isinstance(selected, Mapping):
        raise ValueError("selected_passage must be an object")
    trace = selected.get("traceable_passage")
    revision: Mapping[str, Any] = {}
    if trace is not None:
        if not isinstance(trace, Mapping):
            raise ValueError("traceable_passage must be an object")
        passage = trace.get("passage")
        revision = selected.get("source_revision", {})
        if not isinstance(revision, Mapping):
            raise ValueError("source_revision must be an object")
        url = trace.get("source_url") or revision.get("source_url")
        matches = selected.get("matching_phrase_ids", [])
    elif "passage" in selected:
        passage = selected["passage"]
        occurrences = selected.get("occurrences", [])
        if not isinstance(occurrences, list):
            raise ValueError("occurrences must be an array")
        if occurrences:
            if not isinstance(occurrences[0], Mapping):
                raise ValueError("source occurrence must be an object")
            revision = occurrences[0].get("revision", {})
        if not isinstance(revision, Mapping):
            raise ValueError("source_revision must be an object")
        url = revision.get("source_url")
        matches = [item["phrase_id"] for item in selected.get("matches", [])]
    else:
        passage = selected
        url = passage.get("source_url")
        matches = passage.get("matching_phrase_ids", [])
    if not isinstance(passage, Mapping) or not isinstance(revision, Mapping):
        raise ValueError("passage and source_revision must be objects")
    text = _text(passage.get("text"), "text")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if passage.get("text_sha256") not in (None, digest):
        raise ValueError("passage text_sha256 differs from its text")
    source_url = _text(url, "source_url")
    parsed = urlsplit(source_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
        raise ValueError("source_url must be an absolute HTTP(S) URL without credentials")
    sections = passage.get("section_path", [])
    if not isinstance(sections, (list, tuple)):
        raise ValueError("section_path must be an array")
    return {
        "passage_id": _text(passage.get("passage_id"), "passage_id"),
        "document_id": _text(passage.get("document_id"), "document_id"),
        "revision_id": _text(passage.get("revision_id"), "revision_id"),
        "title": _text(passage.get("title"), "title"),
        "text": text,
        "text_sha256": digest,
        "source_url": source_url,
        "section_path": [_text(item, "section_path") for item in sections],
        "matching_phrase_ids": _labels(matches, "matching_phrase_ids"),
    }


def _checked_ref(root: Path, reference: Mapping[str, Any]) -> Path:
    if not isinstance(reference, Mapping):
        raise ValueError("artifact reference must be an object")
    relative = _text(reference.get("path"), "artifact path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("artifact reference must stay within its store")
    path = (root / candidate).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("artifact reference escapes its store")
    size, digest = reference.get("size_bytes"), reference.get("sha256")
    if type(size) is not int or size < 0 or not isinstance(digest, str):
        raise ValueError("artifact reference needs a nonnegative size and SHA-256")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid artifact SHA-256")
    if path.stat().st_size != size or file_sha256(path) != digest:
        raise ValueError(f"artifact checksum or size differs: {relative}")
    return path


def resolve_stream_manifest(stream_root: Path, run_manifest_path: Path) -> list[Path]:
    """Follow exactly one frozen run index; never glob historical snapshots.

    A run may deliberately cover only a committed prefix. This function checks
    referenced bytes and scope consistency, not full-Wikipedia completion.
    """
    root = stream_root.resolve()
    path = run_manifest_path if run_manifest_path.is_absolute() else root / run_manifest_path
    path = path.resolve()
    if not path.is_relative_to(root) or path.stat().st_size > MAX_JSONL_LINE_BYTES:
        raise ValueError("run manifest must be a bounded file inside the stream store")
    run = _json(path.read_bytes())
    if not isinstance(run, Mapping):
        raise ValueError("run manifest must be an object")
    if run.get("mode") not in {"selected-only-stream", "screened-selected-only-stream"}:
        raise ValueError("expected a selected-stream run manifest")
    shards = run.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("run manifest has no shard snapshots")
    seen: set[str] = set()
    paths: list[Path] = []
    for shard in shards:
        if not isinstance(shard, Mapping):
            raise ValueError("shard snapshot entry must be an object")
        shard_id = _text(shard.get("shard_id"), "shard_id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", shard_id) or shard_id in seen:
            raise ValueError("duplicate or invalid shard_id")
        seen.add(shard_id)
        store = root / "shards" / shard_id
        manifest_path = _checked_ref(store, shard["manifest"])
        if manifest_path.stat().st_size > MAX_JSONL_LINE_BYTES:
            raise ValueError("shard manifest exceeds its read bound")
        manifest = _json(manifest_path.read_bytes())
        if manifest.get("shard_id") != shard_id or any(
            manifest.get(key) != run.get(key) for key in ("query_spec_id", "prepared_id")
        ):
            raise ValueError("shard snapshot differs from its selected-stream run")
        paths.append(_checked_ref(store, manifest["corpus"]))
    return paths


def _fractions(values: Sequence[float] | Mapping[str, float]) -> tuple[float, float, float]:
    ordered = (
        tuple(values[key] for key in PARTITIONS) if isinstance(values, Mapping) else tuple(values)
    )
    if (
        len(ordered) != 3
        or any(
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in ordered
        )
        or not math.isclose(sum(ordered), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError(
            "partition fractions must be three finite nonnegative values summing to one"
        )
    return float(ordered[0]), float(ordered[1]), float(ordered[2])


def _unit_hash(seed: str, key: str) -> float:
    return int.from_bytes(hashlib.sha256(f"{seed}\0{key}".encode()).digest()[:8], "big") / 2**64


def _partition(document_id: str, seed: str, fractions: tuple[float, float, float]) -> str:
    number = _unit_hash(seed, document_id)
    return "train" if number < fractions[0] else "dev" if number < sum(fractions[:2]) else "test"


def _publish(source: Path, destination: Path) -> None:
    if destination.exists():
        if source.stat().st_size != destination.stat().st_size or file_sha256(
            source
        ) != file_sha256(destination):
            raise ValueError(f"refusing to overwrite different frozen artifact: {destination}")
        return
    os.link(source, destination)


def prepare_corpus(
    inputs: list[Path],
    output_dir: Path,
    *,
    seed: str = "lecture-qa-v1",
    partition_fractions: Sequence[float] | Mapping[str, float] = (0.8, 0.1, 0.1),
    max_passages: int = 20_000,
    max_per_document: int = 8,
    expected_sha256: Mapping[str, str] | None = None,
    source_scope: str | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze a deterministic, deduplicated, article-grouped passage sample.

    SQLite bounds Python memory while scanning every explicitly supplied export.
    Passage selection is by seeded hash, not the first pages of the first shard.
    All revisions and overlapping passages of an article share one partition.
    """
    if (
        not inputs
        or not seed
        or any(type(value) is not int or value < 1 for value in (max_passages, max_per_document))
    ):
        raise ValueError("inputs, a nonempty seed, and positive sample limits are required")
    fractions = _fractions(partition_fractions)
    if source_scope is not None:
        _text(source_scope, "source_scope")
    if source_metadata is not None:
        if not isinstance(source_metadata, dict):
            raise ValueError("source_metadata must be an object")
        canonical_json(source_metadata)
    input_paths = sorted({Path(path).resolve() for path in inputs})
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    configuration = {
        "seed": seed,
        "partition_fractions": dict(zip(PARTITIONS, fractions, strict=True)),
        "max_passages": max_passages,
        "max_per_document": max_per_document,
        "article_group_key": "document_id",
        "exact_text_normalization": "NFC and collapsed whitespace, case preserved",
    }
    source_files: list[dict[str, Any]] = []
    input_rows = duplicate_ids = 0
    with tempfile.TemporaryDirectory(prefix="lecture-qa-data-", dir=output_dir.parent) as temporary:
        scratch = Path(temporary)
        database = sqlite3.connect(scratch / "sample.sqlite3")
        try:
            database.execute(
                "CREATE TABLE passages (id TEXT PRIMARY KEY, doc TEXT, text_key TEXT, priority TEXT, payload TEXT)"
            )
            for source_path in input_paths:
                digest = hashlib.sha256()
                size = rows = 0
                with source_path.open("rb") as source:
                    while raw := source.readline(MAX_JSONL_LINE_BYTES + 1):
                        if len(raw) > MAX_JSONL_LINE_BYTES or not raw.strip():
                            raise ValueError("oversized or blank selected JSONL row")
                        digest.update(raw)
                        size += len(raw)
                        row = normalize_passage(_json(raw))
                        row["source_partition"] = _partition(row["document_id"], seed, fractions)
                        input_rows += 1
                        rows += 1
                        prior = database.execute(
                            "SELECT payload FROM passages WHERE id=?", (row["passage_id"],)
                        ).fetchone()
                        if prior is not None:
                            old = json.loads(prior[0])
                            labels = sorted(
                                set(old.pop("matching_phrase_ids"))
                                | set(row["matching_phrase_ids"])
                            )
                            current = {
                                key: value
                                for key, value in row.items()
                                if key != "matching_phrase_ids"
                            }
                            if old != current:
                                raise ValueError(
                                    "the same passage_id has conflicting content or provenance"
                                )
                            row["matching_phrase_ids"] = labels
                            database.execute(
                                "UPDATE passages SET payload=? WHERE id=?",
                                (canonical_json(row).decode(), row["passage_id"]),
                            )
                            duplicate_ids += 1
                            continue
                        text_key = hashlib.sha256(
                            _normalized_text(row["text"]).encode()
                        ).hexdigest()
                        priority = hashlib.sha256(
                            f"{seed}\0{row['passage_id']}".encode()
                        ).hexdigest()
                        database.execute(
                            "INSERT INTO passages VALUES (?,?,?,?,?)",
                            (
                                row["passage_id"],
                                row["document_id"],
                                text_key,
                                priority,
                                canonical_json(row).decode(),
                            ),
                        )
                actual = digest.hexdigest()
                if expected_sha256 is not None and expected_sha256.get(str(source_path)) != actual:
                    raise ValueError(f"input SHA-256 missing or different: {source_path}")
                source_files.append(
                    {"path": str(source_path), "sha256": actual, "size_bytes": size, "rows": rows}
                )
            database.commit()
            unique_ids = database.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
            unique_texts = database.execute(
                "SELECT COUNT(DISTINCT text_key) FROM passages"
            ).fetchone()[0]
            selected = database.execute(
                "WITH texts AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY text_key ORDER BY doc,id) AS text_rank FROM passages), "
                "articles AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY doc ORDER BY priority,id) AS article_rank FROM texts WHERE text_rank=1) "
                "SELECT payload FROM articles WHERE article_rank<=? ORDER BY priority,id LIMIT ?",
                (max_per_document, max_passages),
            )
            counts: Counter[str] = Counter()
            documents: dict[str, set[str]] = {name: set() for name in PARTITIONS}
            corpus_path = scratch / "corpus.jsonl"
            with corpus_path.open("wb") as corpus:
                for (payload,) in selected:
                    row = json.loads(payload)
                    counts[row["source_partition"]] += 1
                    documents[row["source_partition"]].add(row["document_id"])
                    corpus.write(canonical_json(row) + b"\n")
                corpus.flush()
                os.fsync(corpus.fileno())
        finally:
            database.close()
        if not sum(counts.values()):
            raise ValueError("no nonduplicate passages were available to freeze")
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "operation": "prepare-lecture-qa-corpus",
            "configuration": configuration,
            "source_files": source_files,
            "source_scope": source_scope
            or "explicit frozen selected exports; may represent a partial campaign",
            "input_rows": input_rows,
            "duplicate_passage_ids": duplicate_ids,
            "exact_text_duplicates_removed": unique_ids - unique_texts,
            "corpus": {
                "path": "corpus.jsonl",
                "sha256": file_sha256(corpus_path),
                "size_bytes": corpus_path.stat().st_size,
                "rows": sum(counts.values()),
            },
            "partition_passages": {name: counts[name] for name in PARTITIONS},
            "partition_documents": {name: len(documents[name]) for name in PARTITIONS},
        }
        if source_metadata is not None:
            manifest["source_metadata"] = source_metadata
        manifest["corpus_id"] = hashlib.sha256(canonical_json(manifest)).hexdigest()
        manifest_path = scratch / "manifest.json"
        manifest_path.write_bytes(canonical_json(manifest) + b"\n")
        existing = output_dir / "manifest.json"
        if existing.exists() and _json(existing.read_bytes()) != manifest:
            raise ValueError("output already holds a different frozen corpus; use a new directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        _publish(corpus_path, output_dir / "corpus.jsonl")
        _publish(manifest_path, existing)
    return manifest


def validate_qa(
    raw: Mapping[str, Any],
    passage: Mapping[str, Any],
    *,
    seed: str = "lecture-qa-v1",
    known_source_holdout_fraction: float = 0.2,
    known_source_dev_fraction: float = 0.1,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Validate structure/quotes and build question-only assistant-loss SFT data.

    Known-source question holdout is not article-independent generalization.
    QA derived from dev/test articles is labeled as a separate held-out-article
    track. Bank-level deduplication and semantic/human review remain necessary.
    """
    for name, value in (
        ("known_source_holdout_fraction", known_source_holdout_fraction),
        ("known_source_dev_fraction", known_source_dev_fraction),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or not 0 <= value < 1
        ):
            raise ValueError(f"{name} must be in [0,1)")
    if known_source_holdout_fraction + known_source_dev_fraction >= 1:
        raise ValueError("known-source dev and test fractions must sum to less than one")
    question = _text(raw.get("question"), "question").strip()
    answer = _text(raw.get("answer"), "answer").strip()
    if not 8 <= len(question) <= 4096 or len(question.split()) < 2:
        raise ValueError("question is too short or exceeds its bound")
    if not 12 <= len(answer) <= 20000 or len(answer.split()) < 3:
        raise ValueError("answer is too short or exceeds its bound")
    quotes = raw.get("evidence_quotes")
    if not isinstance(quotes, list) or not 1 <= len(quotes) <= 8:
        raise ValueError("evidence_quotes must contain one to eight source quotes")
    source_text = _normalized_text(_text(passage.get("text"), "source text"))
    checked_quotes: list[str] = []
    for quote in quotes:
        normalized = _normalized_text(_text(quote, "evidence quote"))
        if len(normalized) < 12 or normalized not in source_text:
            raise ValueError("evidence quote is too short or absent from the source passage")
        if normalized not in checked_quotes:
            checked_quotes.append(normalized)
    passage_id = _text(passage.get("passage_id"), "passage_id")
    document_id = _text(passage.get("document_id"), "document_id")
    if (
        raw.get("source_ids", [passage_id]) != [passage_id]
        or raw.get("passage_id", passage_id) != passage_id
        or raw.get("document_id", document_id) != document_id
    ):
        raise ValueError("generated QA invents or changes its source identifiers")
    partition = passage.get("source_partition")
    if partition not in PARTITIONS:
        raise ValueError("source passage has no valid article partition")
    question_key = " ".join(
        re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", question).casefold()).split()
    )
    question_hash = hashlib.sha256(question_key.encode()).hexdigest()
    qa_id = hashlib.sha256(
        canonical_json({"passage_id": passage_id, "question_sha256": question_hash})
    ).hexdigest()
    question_bucket = _unit_hash(seed + ":question", question_hash)
    qa_split = (
        (
            "test"
            if question_bucket < known_source_holdout_fraction
            else "dev"
            if question_bucket < known_source_holdout_fraction + known_source_dev_fraction
            else "train"
        )
        if partition == "train"
        else partition
    )
    return {
        "schema_version": 1,
        "qa_id": qa_id,
        "question_sha256": question_hash,
        "question": question,
        "answer": answer,
        "evidence_quotes": checked_quotes,
        "source_ids": [passage_id],
        "document_id": document_id,
        "source_url": passage.get("source_url", ""),
        "source_title": passage.get("title", ""),
        "source_partition": partition,
        "qa_split": qa_split,
        "eval_track": "known_source" if partition == "train" else "heldout_article",
        "grounding_check": "quote_membership_only; answer entailment requires review",
        "messages": [
            {"role": "system", "content": _text(system_prompt, "system_prompt")},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }
