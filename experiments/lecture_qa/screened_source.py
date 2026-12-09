"""Prepare auditable QA excerpts directly from screened article archives.

Only final manifest references are scanned. A bounded article pool is selected
before invoking the local parser; no tokenizer, embedding model, or API is used.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.export_screened_html import archive_inventory, verified_path

from .common import file_sha256, fingerprint, read_json, write_jsonl
from .data import prepare_corpus

SOURCE_SCOPE = (
    "regex-screened Wikipedia articles; locally parsed complete-block excerpts; "
    "no embedding-based passage selection"
)
_UNSUPPORTED = {
    "nesting-limit",
    "unparsed-markup",
    "unsupported-template",
    "unexpanded-argument",
    "media-not-rendered",
    "unsupported-tag",
    "unsupported-node",
    "complex-table",
}
_KINDS = {"paragraph", "math", "list-item", "definition", "table-row"}


@dataclass
class _Candidate:
    priority: tuple[str, str]
    document_id: str
    row: dict[str, Any]
    shard_id: str

    def __lt__(self, other: _Candidate) -> bool:
        # Keep the worst retained priority at heap[0].
        return self.priority > other.priority


def _text_key(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _pool(root: Path, manifests: list[dict], seed: str, maximum: int) -> tuple[list, dict]:
    heap: list[_Candidate] = []
    retained: dict[str, _Candidate] = {}
    seen_documents: set[str] = set()
    text_priorities: dict[str, tuple[str, str]] = {}
    counts: Counter[str] = Counter()
    for manifest in manifests:
        observed = 0
        for reference in manifest["candidate_parts"]:
            path = verified_path(root, reference)
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    row = json.loads(line)
                    outcome, decision = row["outcome"], row["decision"]
                    if outcome["status"] != "record" or decision["admitted"] is not True:
                        raise ValueError(f"Non-admitted article: {path}:{line_number}")
                    record = outcome["record"]
                    revision, text = record["revision"], record["text"]
                    if (
                        not isinstance(text, str)
                        or hashlib.sha256(text.encode()).hexdigest() != (revision["content_sha256"])
                    ):
                        raise ValueError(f"Source text checksum mismatch: {path}:{line_number}")
                    document_id = revision["document_id"]
                    if not isinstance(document_id, str) or not document_id:
                        raise ValueError(f"Missing source document identity: {path}:{line_number}")
                    observed += 1
                    counts["candidate_rows_scanned"] += 1
                    if document_id in seen_documents:
                        counts["duplicate_document_rows"] += 1
                        continue
                    seen_documents.add(document_id)
                    priority = (fingerprint([seed, document_id]), document_id)
                    text_key = _text_key(text)
                    previous = text_priorities.get(text_key)
                    if previous is not None:
                        counts["exact_raw_text_duplicates"] += 1
                        if previous <= priority:
                            continue
                        # Prefer the same content's lower seeded article priority,
                        # independent of the order in which distinct articles appear.
                        if previous[1] in retained:
                            retained.pop(previous[1])
                            heap = list(retained.values())
                            heapq.heapify(heap)
                    text_priorities[text_key] = priority
                    candidate = _Candidate(priority, document_id, row, manifest["shard_id"])
                    if len(heap) < maximum:
                        heapq.heappush(heap, candidate)
                        retained[document_id] = candidate
                    elif priority < heap[0].priority:
                        removed = heapq.heapreplace(heap, candidate)
                        retained.pop(removed.document_id)
                        retained[document_id] = candidate
        if observed != manifest["candidate_count"]:
            raise ValueError(
                f"Candidate count mismatch in {manifest['shard_id']}: "
                f"manifest={manifest['candidate_count']}, observed={observed}"
            )
    return sorted(heap, key=lambda item: item.priority), {
        **dict(counts),
        "unique_documents_scanned": len(seen_documents),
        "pool_articles": len(heap),
        "max_candidate_articles": maximum,
    }


def _block_group(parsed: Any, minimum: int, maximum: int) -> tuple[list[Any], dict[str, int]]:
    unsupported = [
        span
        for flag in parsed.quality_flags
        if flag.code in _UNSUPPORTED
        for span in flag.source_spans
    ]
    reasons: Counter[str] = Counter()
    allowed = []
    for block in parsed.blocks:
        reason = None
        if not block.eligible or block.kind not in _KINDS:
            reason = "ineligible_or_raw_block"
        elif any(
            span.start < bad.end and bad.start < span.end
            for span in block.source_spans
            for bad in unsupported
        ):
            reason = "unsupported_markup_block"
        elif len(block.span.text.split()) > maximum:
            reason = "overlong_block"
        allowed.append(reason is None)
        if reason is not None:
            reasons[reason] += 1
    for start, first in enumerate(parsed.blocks):
        if first.kind != "paragraph" or not allowed[start]:
            continue
        chosen = []
        words = 0
        for index in range(start, len(parsed.blocks)):
            block = parsed.blocks[index]
            size = len(block.span.text.split())
            if block.section_id != first.section_id or not allowed[index] or words + size > maximum:
                break
            chosen.append(block)
            words += size
        if words >= minimum:
            return chosen, dict(reasons)
    return [], dict(reasons)


def prepare_screened(config: dict[str, Any], screened_root: Path) -> dict[str, Any]:
    """Freeze screened excerpts; retain the original five-source smoke contract."""
    if "smoke_test" not in config and "max_passages" in config.get("source", {}):
        return _prepare_full_screened(config, screened_root)
    settings = {
        "max_candidate_articles": 50,
        "min_passage_words": 60,
        "max_passage_words": 320,
        **config.get("screened_source", {}),
    }
    if any(type(value) is not int or value < 1 for value in settings.values()):
        raise ValueError("screened_source limits must be positive integers")
    if not 5 <= settings["max_candidate_articles"] <= 1000:
        raise ValueError("max_candidate_articles must be between 5 and 1000")
    if settings["min_passage_words"] > settings["max_passage_words"]:
        raise ValueError("min_passage_words must not exceed max_passage_words")
    root = Path(screened_root).expanduser().resolve()
    summary, manifests = archive_inventory(root, None)
    if not manifests:
        raise ValueError("No final screened shard manifests are available")
    source = config.get("source", {})
    seed = source.get("seed", "lecture-qa-v1")
    if not isinstance(seed, str) or not seed:
        raise ValueError("source.seed must be nonempty text")
    candidates, statistics = _pool(root, manifests, seed, settings["max_candidate_articles"])
    # Import after the archive scan. These CPU parser dependencies are available
    # in the extraction tool image; no embedding or tokenizer initialization occurs.
    try:
        from wikivector.source.fixtures import JsonlSourceRecord
        from wikivector.source.parse import parse_source
    except ImportError as error:
        raise ValueError(
            "Screened-source preparation needs the installed WikiVector CPU parser"
        ) from error
    rows = []
    provenance = []
    rejections: Counter[str] = Counter()
    skipped_blocks: Counter[str] = Counter()
    excerpt_texts: set[str] = set()
    parsed_articles = 0
    for candidate in candidates:
        record = JsonlSourceRecord.model_validate_json(
            json.dumps(candidate.row["outcome"]["record"])
        )
        parsed_articles += 1
        try:
            parsed = parse_source(record.to_source_item())
        except (ValueError, TypeError):
            rejections["parser_error"] += 1
            continue
        blocks, skipped = _block_group(
            parsed, settings["min_passage_words"], settings["max_passage_words"]
        )
        skipped_blocks.update(skipped)
        if not blocks:
            rejections["no_eligible_bounded_passage"] += 1
            continue
        text = "\n\n".join(block.span.text for block in blocks)
        text_key = _text_key(text)
        if text_key in excerpt_texts:
            rejections["duplicate_excerpt_text"] += 1
            continue
        excerpt_texts.add(text_key)
        parser_spec = parsed.parser_spec.model_dump(mode="json")
        block_ids = [block.block_id for block in blocks]
        passage_id = "screened-excerpt:v1:" + fingerprint(
            {
                "revision_id": record.revision.revision_id,
                "parser_spec": parser_spec,
                "block_ids": block_ids,
            }
        )
        evidence = {
            "passage_id": passage_id,
            "screening_id": summary["screening_id"],
            "screening_policy_sha256": summary["policy_sha256"],
            "shard_id": candidate.shard_id,
            "source_occurrence_id": candidate.row["outcome"]["occurrence_id"],
            "source_xml_ref": candidate.row["outcome"]["source_ref"],
            "source_content_sha256": record.revision.content_sha256,
            "revision_id": record.revision.revision_id,
            "source_revision_id": record.revision.source_revision_id,
            "source_url": record.revision.source_url,
            "section_path": list(blocks[0].section_path),
            "source_attribution": record.attribution.model_dump(mode="json")
            if record.attribution is not None
            else None,
            "parser_spec": parser_spec,
            "block_ids": block_ids,
            "block_kinds": [block.kind for block in blocks],
            "canonical_spans": [
                {"start": block.span.start, "end": block.span.end} for block in blocks
            ],
            "word_count": len(text.split()),
            "selection_method": "earliest eligible complete-block group in one section",
            "embedding_selection_applied": False,
        }
        row = {
            "passage_id": passage_id,
            "document_id": record.revision.document_id,
            "revision_id": record.revision.revision_id,
            "title": record.revision.title,
            "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "source_url": record.revision.source_url,
            "section_path": list(blocks[0].section_path),
            "matching_phrase_ids": [],
            "screened_provenance": evidence,
        }
        rows.append(row)
        provenance.append(evidence)
        if len(rows) == 5:
            break
    statistics.update(
        parsed_articles=parsed_articles,
        selected_passages=len(rows),
        rejection_counts=dict(rejections),
        skipped_block_counts=dict(skipped_blocks),
    )
    if len(rows) != 5:
        raise ValueError(
            f"Insufficient screened sources for the five-source smoke: selected={len(rows)}, "
            f"missing={5 - len(rows)}, statistics={json.dumps(statistics, sort_keys=True)}"
        )
    output = Path(config["output_dir"]).expanduser().resolve()
    input_path = output / "screened-input" / "sources.jsonl"
    write_jsonl(input_path, rows)
    metadata = {
        "screened_root": str(root),
        "screening_id": summary["screening_id"],
        "screening_policy_sha256": summary["policy_sha256"],
        "settings": settings,
        "seed": seed,
        "statistics": statistics,
        "shards": summary["shards"],
        "shards_without_manifest": summary["shards_without_manifest"],
        "source_incomplete_shards": summary["source_incomplete_shards"],
        "excerpt_provenance": provenance,
        "embedding_selection_applied": False,
    }
    manifest = prepare_corpus(
        [input_path],
        output / "corpus",
        seed=seed,
        partition_fractions=source.get("partition_fractions", (0.8, 0.1, 0.1)),
        max_passages=5,
        max_per_document=1,
        source_scope=SOURCE_SCOPE,
        source_metadata=metadata,
    )
    return {
        "operation": "prepare-lecture-qa-screened-smoke",
        "output": str(output),
        "corpus": str(output / "corpus" / "corpus.jsonl"),
        "manifest": str(output / "corpus" / "manifest.json"),
        "screened_input": str(input_path),
        "source_scope": SOURCE_SCOPE,
        "screening_id": summary["screening_id"],
        "screening_policy_sha256": summary["policy_sha256"],
        "shards_without_manifest": summary["shards_without_manifest"],
        "source_incomplete_shards": summary["source_incomplete_shards"],
        "corpus_id": manifest["corpus_id"],
        "selected": [
            {key: row[key] for key in ("passage_id", "document_id", "title", "source_url")}
            for row in rows
        ],
        "settings": settings,
        **statistics,
    }


@dataclass
class _CandidateLocation:
    priority: tuple[str, str]
    document_id: str
    path: Path
    offset: int
    size_bytes: int
    row_sha256: str
    shard_id: str
    artifact: dict[str, Any]

    def __lt__(self, other: _CandidateLocation) -> bool:
        return self.priority > other.priority


def _full_progress(event: str, **fields: Any) -> None:
    print(
        "[lecture-qa-source] " + json.dumps({"event": event, **fields}, ensure_ascii=False),
        file=sys.stderr,
        flush=True,
    )


def _matched_rules(row: dict[str, Any]) -> list[str]:
    rules = row["decision"].get("matched_rule_ids", [])
    if not isinstance(rules, list) or any(not isinstance(rule, str) or not rule for rule in rules):
        raise ValueError("Screened article matched_rule_ids must be an array of nonempty strings")
    return sorted(set(rules))


def _excluded_sources(paths: list[str | Path]) -> tuple[set[str], set[str], list[dict]]:
    documents: set[str] = set()
    texts: set[str] = set()
    references = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Excluded prepared corpus is missing: {path}")
        manifest_path = path.parent / "manifest.json"
        manifest = read_json(manifest_path)
        reference = manifest.get("corpus", {})
        digest = file_sha256(path)
        if (
            manifest.get("schema_version") != 1
            or manifest.get("operation") != "prepare-lecture-qa-corpus"
            or reference.get("path") != path.name
            or reference.get("size_bytes") != path.stat().st_size
            or reference.get("sha256") != digest
        ):
            raise ValueError(f"Excluded prepared corpus differs from its manifest: {path}")
        count = 0
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                document_id, text = row.get("document_id"), row.get("text")
                if not isinstance(document_id, str) or not document_id or not isinstance(text, str):
                    raise ValueError(f"Excluded corpus has an invalid document/text row: {path}")
                documents.add(document_id)
                texts.add(_text_key(text))
                count += 1
        if count != reference.get("rows"):
            raise ValueError(f"Excluded prepared corpus row count differs: {path}")
        references.append(
            {
                "path": str(path),
                "sha256": digest,
                "size_bytes": path.stat().st_size,
                "rows": count,
                "manifest_sha256": file_sha256(manifest_path),
            }
        )
    return documents, texts, references


def _locator_pool(
    root: Path, manifests: list[dict], seed: str, maximum: int, excluded_documents: set[str]
) -> tuple[list[_CandidateLocation], dict]:
    """Retain only byte offsets and checksums, never a heap of complete articles."""
    heap: list[_CandidateLocation] = []
    retained: dict[str, _CandidateLocation] = {}
    seen: dict[str, tuple[str, str]] = {}
    text_priorities: dict[str, tuple[str, str]] = {}
    counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    _full_progress("screen_scan_started", shards=len(manifests), max_candidate_articles=maximum)
    for manifest in manifests:
        observed = 0
        for reference in manifest["candidate_parts"]:
            path = verified_path(root, reference)
            with path.open("rb") as source:
                while True:
                    offset = source.tell()
                    raw = source.readline()
                    if not raw:
                        break
                    row = json.loads(raw)
                    outcome, decision = row["outcome"], row["decision"]
                    if outcome["status"] != "record" or decision["admitted"] is not True:
                        raise ValueError(f"Non-admitted article in {path} at byte {offset}")
                    record = outcome["record"]
                    revision, text = record["revision"], record["text"]
                    if (
                        not isinstance(text, str)
                        or hashlib.sha256(text.encode()).hexdigest() != (revision["content_sha256"])
                    ):
                        raise ValueError(
                            f"Source text checksum mismatch in {path} at byte {offset}"
                        )
                    document_id = revision["document_id"]
                    if not isinstance(document_id, str) or not document_id:
                        raise ValueError(f"Missing source document identity in {path}")
                    rules = _matched_rules(row)
                    observed += 1
                    counts["candidate_rows_scanned"] += 1
                    if document_id in excluded_documents:
                        counts["excluded_document_rows"] += 1
                        continue
                    content_identity = (revision["revision_id"], revision["content_sha256"])
                    previous_document = seen.get(document_id)
                    if previous_document is not None:
                        if previous_document != content_identity:
                            raise ValueError(f"Conflicting screened revisions for {document_id}")
                        counts["duplicate_document_rows"] += 1
                        continue
                    seen[document_id] = content_identity
                    rule_counts.update(rules)
                    priority = (fingerprint([seed, document_id]), document_id)
                    text_key = _text_key(text)
                    previous_text = text_priorities.get(text_key)
                    if previous_text is not None:
                        counts["exact_raw_text_duplicates"] += 1
                        if previous_text <= priority:
                            continue
                        if previous_text[1] in retained:
                            retained.pop(previous_text[1])
                            heap = list(retained.values())
                            heapq.heapify(heap)
                    text_priorities[text_key] = priority
                    candidate = _CandidateLocation(
                        priority=priority,
                        document_id=document_id,
                        path=path,
                        offset=offset,
                        size_bytes=len(raw),
                        row_sha256=hashlib.sha256(raw).hexdigest(),
                        shard_id=manifest["shard_id"],
                        artifact=dict(reference),
                    )
                    if len(heap) < maximum:
                        heapq.heappush(heap, candidate)
                        retained[document_id] = candidate
                    elif priority < heap[0].priority:
                        removed = heapq.heapreplace(heap, candidate)
                        retained.pop(removed.document_id)
                        retained[document_id] = candidate
        if observed != manifest["candidate_count"]:
            raise ValueError(f"Candidate count mismatch in {manifest['shard_id']}")
        _full_progress(
            "screen_shard_scanned",
            shard=manifest["shard_id"],
            candidate_rows=observed,
            total_rows_scanned=counts["candidate_rows_scanned"],
            pool_articles=len(heap),
        )
    return sorted(heap, key=lambda item: item.priority), {
        **dict(counts),
        "unique_nonexcluded_documents_scanned": len(seen),
        "pool_articles": len(heap),
        "max_candidate_articles": maximum,
        "screening_rule_article_counts": dict(sorted(rule_counts.items())),
        "candidate_storage": "byte-offset locators; article text loaded on demand",
    }


def _load_candidate(location: _CandidateLocation) -> dict:
    with location.path.open("rb") as source:
        source.seek(location.offset)
        raw = source.read(location.size_bytes)
    if len(raw) != location.size_bytes or hashlib.sha256(raw).hexdigest() != location.row_sha256:
        raise ValueError(f"Screened candidate changed after inventory: {location.path}")
    return json.loads(raw)


def _full_block_groups(parsed: Any, minimum: int, maximum: int) -> tuple[list[list[Any]], dict]:
    """Form complete, nonoverlapping groups; prefer distinct sections in selection."""
    unsupported = [
        span
        for flag in parsed.quality_flags
        if flag.code in _UNSUPPORTED
        for span in flag.source_spans
    ]
    reasons: Counter[str] = Counter()
    allowed = []
    sizes = []
    for block in parsed.blocks:
        size = len(block.span.text.split())
        sizes.append(size)
        reason = None
        if not block.eligible or block.kind not in _KINDS:
            reason = "ineligible_or_raw_block"
        elif any(
            span.start < bad.end and bad.start < span.end
            for span in block.source_spans
            for bad in unsupported
        ):
            reason = "unsupported_markup_block"
        elif size > maximum:
            reason = "overlong_block"
        allowed.append(reason is None)
        if reason is not None:
            reasons[reason] += 1
    groups = []
    start = 0
    while start < len(parsed.blocks):
        first = parsed.blocks[start]
        if first.kind != "paragraph" or not allowed[start]:
            start += 1
            continue
        end, words = start, 0
        while (
            end < len(parsed.blocks)
            and parsed.blocks[end].section_id == first.section_id
            and allowed[end]
            and words + sizes[end] <= maximum
        ):
            words += sizes[end]
            end += 1
        if words >= minimum:
            groups.append(list(parsed.blocks[start:end]))
            start = end
        else:
            start += 1
    first_sections, others = [], []
    seen_sections = set()
    for group in groups:
        section = group[0].section_id
        if section in seen_sections:
            others.append(group)
        else:
            first_sections.append(group)
            seen_sections.add(section)
    return first_sections + others, dict(reasons)


def _full_excerpt(row: dict, record: Any, parsed: Any, blocks: list, location: Any, summary: dict):
    text = "\n\n".join(block.span.text for block in blocks)
    parser_spec = parsed.parser_spec.model_dump(mode="json")
    block_ids = [block.block_id for block in blocks]
    passage_id = "screened-excerpt:v1:" + fingerprint(
        {
            "revision_id": record.revision.revision_id,
            "parser_spec": parser_spec,
            "block_ids": block_ids,
        }
    )
    evidence = {
        "passage_id": passage_id,
        "screening_id": summary["screening_id"],
        "screening_policy_sha256": summary["policy_sha256"],
        "shard_id": location.shard_id,
        "candidate_artifact": location.artifact,
        "candidate_row_offset": location.offset,
        "candidate_row_sha256": location.row_sha256,
        "source_occurrence_id": row["outcome"]["occurrence_id"],
        "source_xml_ref": row["outcome"]["source_ref"],
        "source_content_sha256": record.revision.content_sha256,
        "revision_id": record.revision.revision_id,
        "source_revision_id": record.revision.source_revision_id,
        "source_url": record.revision.source_url,
        "section_path": list(blocks[0].section_path),
        "source_attribution": record.attribution.model_dump(mode="json")
        if record.attribution is not None
        else None,
        "parser_spec": parser_spec,
        "block_ids": block_ids,
        "block_kinds": [block.kind for block in blocks],
        "canonical_spans": [{"start": block.span.start, "end": block.span.end} for block in blocks],
        "word_count": len(text.split()),
        "screening_rule_ids": _matched_rules(row),
        "selection_method": "nonoverlapping complete-block groups; first group per section preferred",
        "embedding_selection_applied": False,
    }
    return {
        "passage_id": passage_id,
        "document_id": record.revision.document_id,
        "revision_id": record.revision.revision_id,
        "title": record.revision.title,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "source_url": record.revision.source_url,
        "section_path": list(blocks[0].section_path),
        "matching_phrase_ids": [],
        "screened_provenance": evidence,
    }


def _prepare_full_screened(config: dict[str, Any], screened_root: Path) -> dict[str, Any]:
    source = config["source"]
    maximum = source["max_passages"]
    per_document = source.get("max_per_document", 2)
    minimum_documents = source.get("min_documents", 1)
    for name, value, bound in (
        ("source.max_passages", maximum, 100000),
        ("source.max_per_document", per_document, 32),
        ("source.min_documents", minimum_documents, 100000),
    ):
        if type(value) is not int or not 1 <= value <= bound:
            raise ValueError(f"{name} must be an integer from 1 to {bound}")
    settings = {
        "max_candidate_articles": max(50, maximum * 2),
        "min_passage_words": 60,
        "max_passage_words": 320,
        **config.get("screened_source", {}),
    }
    if set(settings) != {"max_candidate_articles", "min_passage_words", "max_passage_words"}:
        raise ValueError("Unknown screened_source setting")
    if any(type(value) is not int or value < 1 for value in settings.values()):
        raise ValueError("screened_source limits must be positive integers")
    if (
        settings["max_candidate_articles"] > 1000000
        or minimum_documents > min(maximum, settings["max_candidate_articles"])
        or settings["min_passage_words"] > settings["max_passage_words"]
    ):
        raise ValueError("Screened-source passage, document, or candidate limits are inconsistent")
    seed = source.get("seed", "lecture-qa-v1")
    if not isinstance(seed, str) or not seed:
        raise ValueError("source.seed must be nonempty text")
    exclusions = source.get("exclude_corpora", [])
    if not isinstance(exclusions, list) or any(
        not isinstance(value, (str, Path)) or not str(value).strip() for value in exclusions
    ):
        raise ValueError("source.exclude_corpora must be an array of prepared corpus paths")
    excluded_documents, excluded_texts, excluded_refs = _excluded_sources(exclusions)
    root = Path(screened_root).expanduser().resolve()
    _full_progress(
        "screen_inventory_started",
        screened_root=str(root),
        requested_passages=maximum,
        minimum_documents=minimum_documents,
        excluded_documents=len(excluded_documents),
    )
    summary, manifests = archive_inventory(root, None)
    if not manifests:
        raise ValueError("No final screened shard manifests are available")
    candidates, statistics = _locator_pool(
        root, manifests, seed, settings["max_candidate_articles"], excluded_documents
    )
    try:
        from wikivector.source.fixtures import JsonlSourceRecord
        from wikivector.source.parse import parse_source
    except ImportError as error:
        raise ValueError(
            "Screened-source preparation needs the installed WikiVector CPU parser"
        ) from error
    rows = []
    documents = set()
    seen_texts = set()
    rejected: Counter[str] = Counter()
    skipped_blocks: Counter[str] = Counter()
    article_rules: Counter[str] = Counter()
    passage_rules: Counter[str] = Counter()
    parsed_count = 0
    last_parse_progress = 0
    last_passage_progress = 0
    _full_progress("screen_parse_started", pool_articles=len(candidates))
    for location in candidates:
        if parsed_count - last_parse_progress >= 100:
            _full_progress(
                "screen_parse_progress",
                parsed_articles=parsed_count,
                selected_passages=len(rows),
                selected_documents=len(documents),
            )
            last_parse_progress = parsed_count
            last_passage_progress = len(rows)
        candidate = _load_candidate(location)
        record = JsonlSourceRecord.model_validate_json(json.dumps(candidate["outcome"]["record"]))
        parsed_count += 1
        try:
            parsed = parse_source(record.to_source_item())
        except (ValueError, TypeError):
            rejected["parser_error"] += 1
            continue
        groups, skipped = _full_block_groups(
            parsed, settings["min_passage_words"], settings["max_passage_words"]
        )
        skipped_blocks.update(skipped)
        # Reserve at least one remaining passage slot for each required new article.
        reserve = max(0, minimum_documents - len(documents) - 1)
        allowance = min(per_document, maximum - len(rows) - reserve)
        selected_from_document = 0
        for blocks in groups:
            row = _full_excerpt(candidate, record, parsed, blocks, location, summary)
            text_key = _text_key(row["text"])
            if text_key in excluded_texts:
                rejected["excluded_excerpt_text"] += 1
                continue
            if text_key in seen_texts:
                rejected["duplicate_excerpt_text"] += 1
                continue
            seen_texts.add(text_key)
            rows.append(row)
            selected_from_document += 1
            passage_rules.update(_matched_rules(candidate))
            if selected_from_document == allowance:
                break
        if selected_from_document:
            documents.add(location.document_id)
            article_rules.update(_matched_rules(candidate))
        else:
            rejected["no_unique_eligible_passage"] += 1
        if len(rows) - last_passage_progress >= 250:
            _full_progress(
                "screen_parse_progress",
                parsed_articles=parsed_count,
                selected_passages=len(rows),
                selected_documents=len(documents),
            )
            last_parse_progress = parsed_count
            last_passage_progress = len(rows)
        if len(rows) == maximum:
            break
    statistics.update(
        parsed_articles=parsed_count,
        selected_passages=len(rows),
        requested_passages=maximum,
        passage_shortfall=maximum - len(rows),
        selected_documents=len(documents),
        minimum_documents=minimum_documents,
        excluded_documents=len(excluded_documents),
        rejection_counts=dict(rejected),
        skipped_block_counts=dict(skipped_blocks),
        selected_rule_article_counts=dict(sorted(article_rules.items())),
        selected_rule_passage_counts=dict(sorted(passage_rules.items())),
    )
    if len(documents) < minimum_documents:
        raise ValueError(
            f"Insufficient screened documents: selected={len(documents)}, "
            f"required={minimum_documents}, statistics={json.dumps(statistics, sort_keys=True)}"
        )
    output = Path(config["output_dir"]).expanduser().resolve()
    input_path = output / "screened-input" / "sources.jsonl"
    write_jsonl(input_path, rows)
    metadata = {
        "screened_root": str(root),
        "screening_id": summary["screening_id"],
        "screening_policy_sha256": summary["policy_sha256"],
        "settings": settings,
        "seed": seed,
        "max_passages_per_document": per_document,
        "excluded_corpora": excluded_refs,
        "statistics": statistics,
        "shards": summary["shards"],
        "shards_without_manifest": summary["shards_without_manifest"],
        "source_incomplete_shards": summary["source_incomplete_shards"],
        "coverage": summary["coverage"],
        "excerpt_provenance": [row["screened_provenance"] for row in rows],
        "embedding_selection_applied": False,
    }
    manifest = prepare_corpus(
        [input_path],
        output / "corpus",
        seed=seed,
        partition_fractions=source.get("partition_fractions", (0.8, 0.1, 0.1)),
        max_passages=maximum,
        max_per_document=per_document,
        source_scope=SOURCE_SCOPE,
        source_metadata=metadata,
    )
    _full_progress(
        "screened_corpus_prepared",
        corpus=str(output / "corpus" / "corpus.jsonl"),
        selected_passages=len(rows),
        selected_documents=len(documents),
        passage_shortfall=maximum - len(rows),
    )
    return {
        "operation": "prepare-lecture-qa-screened-corpus",
        "output": str(output),
        "corpus": str(output / "corpus" / "corpus.jsonl"),
        "manifest": str(output / "corpus" / "manifest.json"),
        "screened_input": str(input_path),
        "source_scope": SOURCE_SCOPE,
        "screening_id": summary["screening_id"],
        "screening_policy_sha256": summary["policy_sha256"],
        "shards_without_manifest": summary["shards_without_manifest"],
        "source_incomplete_shards": summary["source_incomplete_shards"],
        "coverage": summary["coverage"],
        "corpus_id": manifest["corpus_id"],
        "partition_passages": manifest["partition_passages"],
        "partition_documents": manifest["partition_documents"],
        "settings": settings,
        **statistics,
    }
