"""Additive Phase 2 records with separate raw and canonical coordinates.

Offsets are half-open Python Unicode-codepoint offsets, never UTF-8 byte
positions. Keeping the original source in the parsed record makes the provenance
checks executable without a network request or an implicit template expansion.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from wikivector.contracts import (
    CanonicalDocument,
    NonBlank,
    ParserSpec,
    Record,
    SourceRevision,
    validate_document_source,
)
from wikivector.identity import canonical_document_id, sha256_text, stable_id

BlockKind = Literal["heading", "paragraph", "math", "list-item", "definition", "table-row", "raw"]


class SourceSpan(Record):
    """An exact slice of the unmodified decoded wikitext source."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def check_length(self) -> Self:
        if self.end < self.start or self.end - self.start != len(self.text):
            raise ValueError("source span must equal its text length in Unicode codepoints")
        self.text.encode("utf-8", errors="strict")
        return self


class CanonicalSpan(Record):
    """An exact slice of the canonical document, not a raw-source span."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def check_length(self) -> Self:
        if self.end < self.start or self.end - self.start != len(self.text):
            raise ValueError("canonical span must equal its text length in Unicode codepoints")
        self.text.encode("utf-8", errors="strict")
        return self


class QualityFlag(Record):
    code: NonBlank
    message: NonBlank
    source_spans: tuple[SourceSpan, ...] = ()


class Exclusion(Record):
    reason: NonBlank
    source_span: SourceSpan
    canonical_span: CanonicalSpan | None = None


class Section(Record):
    section_id: NonBlank
    ordinal: int = Field(ge=0)
    level: int = Field(ge=0, le=6)
    title: str
    path: tuple[NonBlank, ...] = ()
    heading_source_span: SourceSpan | None = None
    parent_section_id: str | None = None
    block_ids: tuple[NonBlank, ...] = ()


class CanonicalBlock(Record):
    block_id: NonBlank
    ordinal: int = Field(ge=0)
    kind: BlockKind
    section_id: NonBlank
    section_path: tuple[NonBlank, ...] = ()
    span: CanonicalSpan
    source_spans: tuple[SourceSpan, ...] = Field(min_length=1)
    eligible: bool = True
    exclusion_reason: NonBlank | None = None
    table_headers: tuple[str, ...] = ()
    table_cells: tuple[str, ...] = ()
    list_marker: str | None = None
    math_tex: str | None = None

    @model_validator(mode="after")
    def check_block(self) -> Self:
        if not self.span.text.strip():
            raise ValueError("canonical blocks must contain non-whitespace text")
        if self.eligible == (self.exclusion_reason is not None):
            raise ValueError("only ineligible blocks must have an exclusion reason")
        if self.kind == "heading" and self.eligible:
            raise ValueError("heading blocks are structural metadata, not eligible body text")
        if self.kind == "table-row":
            if not self.table_headers or len(self.table_headers) != len(self.table_cells):
                raise ValueError("table rows need a label for every column")
        elif self.table_headers or self.table_cells:
            raise ValueError("table data is only valid on table-row blocks")
        return self


def section_identity(canonical_id: str, ordinal: int, level: int, path: tuple[str, ...]) -> str:
    return stable_id(
        "section",
        {
            "canonical_document_id": canonical_id,
            "ordinal": ordinal,
            "level": level,
            "path": list(path),
        },
    )


def block_identity(canonical_id: str, ordinal: int, kind: BlockKind, span: CanonicalSpan) -> str:
    return stable_id(
        "canonical-block",
        {
            "canonical_document_id": canonical_id,
            "ordinal": ordinal,
            "kind": kind,
            "start": span.start,
            "end": span.end,
            "text_sha256": sha256_text(span.text),
        },
    )


class ParsedDocument(Record):
    """Canonical content, its structure, and the complete provenance audit."""

    record_type: Literal["parsed_document"] = "parsed_document"
    source: SourceRevision
    raw_text: str
    parser_spec: ParserSpec
    document: CanonicalDocument | None
    sections: tuple[Section, ...]
    blocks: tuple[CanonicalBlock, ...]
    quality_flags: tuple[QualityFlag, ...] = ()
    exclusions: tuple[Exclusion, ...] = ()

    @model_validator(mode="after")
    def check_traceability(self) -> Self:
        validate_traceability(self)
        return self


def validate_traceability(parsed: ParsedDocument) -> None:
    """Reconstruct every stored span and check identities and section membership."""
    if sha256_text(parsed.raw_text) != parsed.source.content_sha256:
        raise ValueError("raw source text does not match source revision hash")
    canonical_id = canonical_document_id(
        parsed.source.revision_id, parsed.parser_spec.parser_spec_id
    )
    if parsed.document is None:
        if parsed.blocks:
            raise ValueError("an empty canonical document cannot have canonical blocks")
        canonical_text = ""
    else:
        validate_document_source(parsed.document, parsed.source)
        if parsed.document.parser_spec_id != parsed.parser_spec.parser_spec_id:
            raise ValueError("canonical document parser specification mismatch")
        canonical_text = parsed.document.text
        if canonical_text != "\n\n".join(block.span.text for block in parsed.blocks):
            raise ValueError(
                "canonical text must be the ordered block texts joined by LF separators"
            )

    source_spans: list[SourceSpan] = []
    sections = {section.section_id: section for section in parsed.sections}
    if len(sections) != len(parsed.sections):
        raise ValueError("duplicate section identity")
    # Repeated full block/exclusion scans made validation quadratic on articles
    # with many headings. These indexes preserve the original ordered membership
    # and exact span equality checks; they are local to this one validation.
    blocks_by_section: dict[str, list[str]] = {}
    for block in parsed.blocks:
        blocks_by_section.setdefault(block.section_id, []).append(block.block_id)
    excluded_spans = {
        (exclusion.reason, exclusion.canonical_span)
        for exclusion in parsed.exclusions
        if exclusion.canonical_span is not None
    }
    for index, section in enumerate(parsed.sections):
        if section.ordinal != index or section.section_id != section_identity(
            canonical_id, index, section.level, section.path
        ):
            raise ValueError("section identity or order mismatch")
        if section.parent_section_id is not None and section.parent_section_id not in sections:
            raise ValueError("section parent does not exist")
        if section.heading_source_span is not None:
            source_spans.append(section.heading_source_span)
        expected_ids = tuple(blocks_by_section.get(section.section_id, []))
        if section.block_ids != expected_ids:
            raise ValueError("section block membership mismatch")

    seen_blocks: set[str] = set()
    next_start = 0
    for index, block in enumerate(parsed.blocks):
        if block.ordinal != index or block.block_id != block_identity(
            canonical_id, index, block.kind, block.span
        ):
            raise ValueError("canonical block identity or order mismatch")
        if block.block_id in seen_blocks:
            raise ValueError("duplicate canonical block identity")
        seen_blocks.add(block.block_id)
        if block.span.start != next_start:
            raise ValueError("canonical block offsets do not account for document separators")
        next_start = block.span.end + 2
        if (
            block.span.end > len(canonical_text)
            or canonical_text[block.span.start : block.span.end] != block.span.text
        ):
            raise ValueError("canonical block span does not reconstruct its text")
        block_section = sections.get(block.section_id)
        if block_section is None or block_section.path != block.section_path:
            raise ValueError("canonical block section metadata mismatch")
        source_spans.extend(block.source_spans)
        if not block.eligible and (block.exclusion_reason, block.span) not in excluded_spans:
            raise ValueError("ineligible canonical block needs an explicit exclusion")
    for flag in parsed.quality_flags:
        source_spans.extend(flag.source_spans)
    for exclusion in parsed.exclusions:
        source_spans.append(exclusion.source_span)
        span = exclusion.canonical_span
        if span is not None and (
            span.end > len(canonical_text) or canonical_text[span.start : span.end] != span.text
        ):
            raise ValueError("excluded canonical span does not reconstruct its text")
    for raw_span in source_spans:
        if (
            raw_span.end > len(parsed.raw_text)
            or parsed.raw_text[raw_span.start : raw_span.end] != raw_span.text
        ):
            raise ValueError("raw source span does not reconstruct its text")
    covered_until = 0
    for raw_span in sorted(source_spans, key=lambda value: (value.start, value.end)):
        if raw_span.start > covered_until:
            raise ValueError("raw source has unaccounted-for text between provenance spans")
        covered_until = max(covered_until, raw_span.end)
    if covered_until != len(parsed.raw_text):
        raise ValueError("raw source has unaccounted-for trailing text")
