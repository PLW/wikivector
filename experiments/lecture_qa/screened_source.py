"""Prepare five auditable QA-smoke excerpts directly from screened article archives.

Only final manifest references are scanned. A bounded article pool is selected
before invoking the local parser; no tokenizer, embedding model, or API is used.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.export_screened_html import archive_inventory, verified_path

from .common import fingerprint, write_jsonl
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
    """Freeze five distinct-article excerpts, disclosing their screening-only origin."""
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
