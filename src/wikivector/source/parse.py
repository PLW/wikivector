"""Conservative wikitext parsing with executable, Unicode-safe provenance.

This is a local parser, not MediaWiki's rendering service. Unknown templates and
complex tables survive literally with diagnostics. No API, database, tokenizer,
model, or network request is involved in parsing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import mwparserfromhell
from mwparserfromhell.nodes import (
    Argument,
    Comment,
    ExternalLink,
    Heading,
    HTMLEntity,
    Node,
    Tag,
    Template,
    Text,
    Wikilink,
)
from mwparserfromhell.wikicode import Wikicode

from wikivector.contracts import CanonicalDocument, ParserSpec
from wikivector.identity import canonical_document_id, sha256_text
from wikivector.protocols import SourceItem
from wikivector.source.records import (
    BlockKind,
    CanonicalBlock,
    CanonicalSpan,
    Exclusion,
    ParsedDocument,
    QualityFlag,
    Section,
    SourceSpan,
    block_identity,
    section_identity,
)

PARSER_IMPLEMENTATION = "wikivector-mwparserfromhell"
PARSER_VERSION = "phase2.v1"
PARSER_LIBRARY_VERSION = "0.7.2"
_NEWLINE = r"(?:\r\n|\r(?!\n)|(?<!\r)\n)"
_BLANK_LINE = re.compile(_NEWLINE + r"[ \t]*" + _NEWLINE + r"(?:[ \t]*" + _NEWLINE + r")*")
_LIST_START = re.compile(r"(?:^|(?<=[\r\n]))[ \t]*([*#;:]+)")
_UNPARSED_MARKUP = re.compile(r"\{\{|\{\||</?[A-Za-z][A-Za-z0-9:-]*(?:\s|>)")
_REFERENCE_TEMPLATES = frozenset({"reflist", "references", "notelist", "refbegin", "refend"})
_INLINE_TAGS = frozenset(
    {"b", "i", "strong", "em", "u", "s", "strike", "del", "ins", "small", "big", "span", "abbr"}
)
_BLOCK_TAGS = frozenset({"div", "p", "center", "blockquote", "poem"})
_LITERAL_TAGS = frozenset({"nowiki", "pre", "code", "tt", "syntaxhighlight", "source"})


def default_parser_spec() -> ParserSpec:
    """The versioned Phase 2 policy; Phase 1's abstract defaults stay unchanged."""
    return ParserSpec(
        implementation=PARSER_IMPLEMENTATION,
        implementation_version=PARSER_VERSION,
        preserve_math=True,
        strip_templates=False,
        text_normalization="unicode-nfc-lf",
    )


def _check_spec(spec: ParserSpec) -> None:
    if (
        spec.implementation != PARSER_IMPLEMENTATION
        or spec.implementation_version != PARSER_VERSION
        or not spec.preserve_math
        or spec.strip_templates
    ):
        raise ValueError(
            "unsupported parser specification; use default_parser_spec(), with "
            "preserve_math=True and strip_templates=False"
        )
    if mwparserfromhell.__version__ != PARSER_LIBRARY_VERSION:
        raise ValueError(
            f"parser policy {PARSER_VERSION} requires mwparserfromhell=={PARSER_LIBRARY_VERSION}"
        )


def _nodes(code: Wikicode, start: int) -> list[tuple[Node, int, int]]:
    result: list[tuple[Node, int, int]] = []
    cursor = start
    for node in code.nodes:
        end = cursor + len(str(node))
        result.append((node, cursor, end))
        cursor = end
    return result


def _content_start(tag: Tag, start: int) -> int:
    """Locate contents by the parser's public serialization fields, not find()."""
    attributes = "".join(str(attribute) for attribute in tag.attributes)
    if tag.wiki_markup:
        prefix = (
            tag.wiki_markup + attributes + (tag.padding or "") + (tag.wiki_style_separator or "")
        )
    else:
        prefix = ("</" if tag.invalid else "<") + str(tag.tag) + attributes + tag.padding + ">"
    return start + len(prefix)


@dataclass(frozen=True)
class _Cell:
    node: Tag
    start: int
    end: int


class _Parser:
    def __init__(self, item: SourceItem, spec: ParserSpec) -> None:
        self.item = item
        self.raw = item.text
        self.spec = spec
        self.canonical_id = canonical_document_id(item.revision.revision_id, spec.parser_spec_id)
        self.blocks: list[CanonicalBlock] = []
        self.flags: list[QualityFlag] = []
        self.exclusions: list[Exclusion] = []
        self.categories: list[str] = []
        self.sections: list[Section] = [
            Section(
                section_id=section_identity(self.canonical_id, 0, 0, ()),
                ordinal=0,
                level=0,
                title="",
            )
        ]
        self.section_stack: list[Section] = [self.sections[0]]
        self.current_section = self.sections[0]
        self.canonical_cursor = 0

    def normalized(self, text: str) -> str:
        if self.spec.text_normalization == "verbatim":
            return text
        return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))

    def raw_span(self, start: int, end: int) -> SourceSpan:
        return SourceSpan(start=start, end=end, text=self.raw[start:end])

    def exclude(self, reason: str, start: int, end: int) -> None:
        if start < end:
            self.exclusions.append(Exclusion(reason=reason, source_span=self.raw_span(start, end)))

    def flag(self, code: str, message: str, start: int, end: int) -> None:
        self.flags.append(
            QualityFlag(code=code, message=message, source_spans=(self.raw_span(start, end),))
        )

    def add_block(
        self,
        text: str,
        kind: BlockKind,
        spans: tuple[SourceSpan, ...],
        *,
        table_headers: tuple[str, ...] = (),
        table_cells: tuple[str, ...] = (),
        list_marker: str | None = None,
        math_tex: str | None = None,
    ) -> None:
        text = self.normalized(text).strip()
        if not text:
            for span in spans:
                self.exclude("empty-rendered-material", span.start, span.end)
            return
        canonical = CanonicalSpan(
            start=self.canonical_cursor,
            end=self.canonical_cursor + len(text),
            text=text,
        )
        block = CanonicalBlock(
            block_id=block_identity(self.canonical_id, len(self.blocks), kind, canonical),
            ordinal=len(self.blocks),
            kind=kind,
            section_id=self.current_section.section_id,
            section_path=self.current_section.path,
            span=canonical,
            source_spans=spans,
            eligible=kind != "heading",
            exclusion_reason="structural-heading" if kind == "heading" else None,
            table_headers=table_headers,
            table_cells=table_cells,
            list_marker=list_marker,
            math_tex=math_tex,
        )
        self.blocks.append(block)
        self.canonical_cursor = canonical.end + 2
        if kind == "heading":
            self.exclusions.append(
                Exclusion(
                    reason="structural-heading", source_span=spans[0], canonical_span=canonical
                )
            )

    def render(self, code: Wikicode, start: int, depth: int = 0) -> str:
        if depth > 64:
            end = start + len(str(code))
            self.flag("nesting-limit", "Deeply nested markup retained literally", start, end)
            return str(code)
        pieces: list[str] = []
        for node, begin, end in _nodes(code, start):
            if self.raw[begin:end] != str(node):
                raise ValueError("parser node does not reconstruct the original source")
            pieces.append(self.render_node(node, begin, end, depth))
        return "".join(pieces)

    def render_node(self, node: Node, start: int, end: int, depth: int) -> str:
        if isinstance(node, Text):
            if _UNPARSED_MARKUP.search(str(node)):
                self.flag(
                    "unparsed-markup",
                    "Markup-like text was not parsed and is retained literally",
                    start,
                    end,
                )
            return str(node)
        if isinstance(node, HTMLEntity):
            return node.normalize()
        if isinstance(node, Comment):
            self.exclude("comment", start, end)
            return ""
        if isinstance(node, Template):
            name = str(node.name).strip().replace("_", " ").casefold()
            if name in _REFERENCE_TEMPLATES:
                self.exclude("reference-template", start, end)
                return ""
            self.flag(
                "unsupported-template",
                "Template was not expanded; its complete literal source is retained",
                start,
                end,
            )
            return str(node)
        if isinstance(node, Argument):
            self.flag("unexpanded-argument", "Template argument retained literally", start, end)
            return str(node)
        if isinstance(node, Wikilink):
            target = str(node.title)
            prefix, separator, remainder = target.strip().partition(":")
            if separator and prefix.casefold() == "category":
                category = self.normalized(remainder.replace("_", " ").strip())
                if category and category not in self.categories:
                    self.categories.append(category)
                self.exclude("category-assignment", start, end)
                return ""
            if separator and prefix.casefold() in {"file", "image"}:
                self.flag(
                    "media-not-rendered",
                    "Media link and caption options retained literally",
                    start,
                    end,
                )
                return str(node)
            if node.text is not None:
                return self.render(node.text, start + 2 + len(target) + 1, depth + 1)
            # Leading ':' distinguishes a visible namespace link from an assignment.
            return target.lstrip(":").replace("_", " ")
        if isinstance(node, ExternalLink):
            if node.title is None:
                return str(node.url)
            title_start = end - len(str(node.title)) - (1 if node.brackets else 0)
            return self.render(node.title, title_start, depth + 1)
        if isinstance(node, Heading):
            return self.render(node.title, start + node.level, depth + 1).strip()
        if isinstance(node, Tag):
            tag = str(node.tag).strip().casefold()
            content_start = _content_start(node, start)
            if tag in {"ref", "references"}:
                self.exclude("reference", start, end)
                return ""
            if tag == "math":
                return "\\(" + self.normalized(str(node.contents)).strip() + "\\)"
            if tag in _LITERAL_TAGS:
                return str(node.contents)
            if tag == "br":
                return "\n"
            if node.wiki_markup and node.self_closing and tag in {"li", "dt", "dd"}:
                return str(node)
            if tag in _INLINE_TAGS:
                return self.render(node.contents, content_start, depth + 1)
            if tag in _BLOCK_TAGS:
                return "\n" + self.render(node.contents, content_start, depth + 1) + "\n"
            if tag in {"sup", "sub"}:
                marker = "^" if tag == "sup" else "_"
                return marker + "{" + self.render(node.contents, content_start, depth + 1) + "}"
            # HTML lists are supported conservatively inside their enclosing block.
            if tag in {"ul", "ol", "dl"}:
                return "\n" + self.render(node.contents, content_start, depth + 1) + "\n"
            if tag in {"li", "dt", "dd"}:
                marker = "* " if tag == "li" else "; " if tag == "dt" else ": "
                return "\n" + marker + self.render(node.contents, content_start, depth + 1) + "\n"
            self.flag(
                "unsupported-tag", f"Unsupported <{tag}> markup retained literally", start, end
            )
            return str(node)
        self.flag("unsupported-node", "Unrecognized syntax retained literally", start, end)
        return str(node)

    def heading(self, node: Heading, start: int, end: int) -> None:
        title = self.normalized(self.render(node.title, start + node.level)).strip()
        if not title:
            self.flag("empty-heading", "An empty heading does not create a section", start, end)
            self.exclude("empty-heading", start, end)
            return
        while self.section_stack[-1].level >= node.level:
            self.section_stack.pop()
        parent = self.section_stack[-1]
        path = parent.path + (title,)
        section = Section(
            section_id=section_identity(self.canonical_id, len(self.sections), node.level, path),
            ordinal=len(self.sections),
            level=node.level,
            title=title,
            path=path,
            parent_section_id=parent.section_id,
            heading_source_span=self.raw_span(start, end),
        )
        self.sections.append(section)
        self.section_stack.append(section)
        self.current_section = section
        self.add_block(title, "heading", (self.raw_span(start, end),))

    def standalone(self, start: int, end: int) -> bool:
        line_start = max(self.raw.rfind("\n", 0, start), self.raw.rfind("\r", 0, start)) + 1
        endings = [
            index for index in (self.raw.find("\n", end), self.raw.find("\r", end)) if index >= 0
        ]
        line_end = min(endings) if endings else len(self.raw)
        return not self.raw[line_start:start].strip() and not self.raw[end:line_end].strip()

    def prose(self, start: int, end: int) -> None:
        if start >= end:
            return
        code = mwparserfromhell.parse(self.raw[start:end])
        protected = [
            (begin, finish)
            for node, begin, finish in _nodes(code, start)
            if not isinstance(node, Text)
            and not (
                isinstance(node, Tag)
                and node.self_closing
                and node.wiki_markup in {"*", "#", ";", ":"}
            )
        ]

        def overlaps(begin: int, finish: int) -> bool:
            return any(begin < right and finish > left for left, right in protected)

        cuts: list[tuple[int, int]] = []
        cursor = start
        for match in _BLANK_LINE.finditer(self.raw, start, end):
            if not overlaps(match.start(), match.end()):
                cuts.append((cursor, match.start()))
                self.exclude("whitespace-separator", match.start(), match.end())
                cursor = match.end()
        cuts.append((cursor, end))
        for begin, finish in cuts:
            cursor = begin
            for match in _LIST_START.finditer(self.raw, begin, finish):
                if match.start() < cursor or overlaps(match.start(), match.end()):
                    continue
                if cursor < match.start():
                    self.prose_block(cursor, match.start(), "paragraph")
                line_end = match.end()
                while line_end < finish:
                    newline = re.search(r"\r\n|\r|\n", self.raw[line_end:finish])
                    if newline is None:
                        line_end = finish
                        break
                    position = line_end + newline.start()
                    if not overlaps(position, position + len(newline.group())):
                        line_end = position
                        break
                    line_end += newline.end()
                marker = match.group(1)
                kind: BlockKind = "definition" if marker[0] in ";:" else "list-item"
                self.prose_block(match.start(), line_end, kind, marker)
                cursor = line_end
            if cursor < finish:
                self.prose_block(cursor, finish, "paragraph")

    def prose_block(self, start: int, end: int, kind: BlockKind, marker: str | None = None) -> None:
        if not self.raw[start:end].strip():
            self.exclude("whitespace-separator", start, end)
            return
        code = mwparserfromhell.parse(self.raw[start:end])
        rendered = self.render(code, start)
        # Keep exact local references for inline math, links, and templates in
        # addition to the enclosing raw block. Nested syntax remains auditable
        # through its enclosing source slice rather than invented coordinates.
        references = tuple(
            self.raw_span(begin, finish)
            for node, begin, finish in _nodes(code, start)
            if not isinstance(node, Text)
        )
        self.add_block(rendered, kind, (self.raw_span(start, end), *references), list_marker=marker)

    def table(self, node: Tag, start: int, end: int) -> None:
        """Linearize rectangular tables; retain complicated layouts verbatim."""
        rows: list[list[_Cell]] = []
        captions: list[_Cell] = []
        layout: list[tuple[int, int]] = []
        unsupported = False

        def inspect(container: Tag, begin: int, finish: int) -> None:
            nonlocal unsupported
            content_start = _content_start(container, begin)
            content_end = content_start + len(str(container.contents))
            layout.extend(((begin, content_start), (content_end, finish)))
            implicit: list[_Cell] = []
            for child, child_start, child_end in _nodes(container.contents, content_start):
                if isinstance(child, Text) and not str(child).strip():
                    layout.append((child_start, child_end))
                elif isinstance(child, Comment):
                    layout.append((child_start, child_end))
                elif isinstance(child, Tag) and str(child).startswith("|+"):
                    # mwparserfromhell represents wiki captions as td tags.
                    captions.append(_Cell(child, child_start, child_end))
                elif isinstance(child, Tag) and str(child.tag).casefold() in {"th", "td"}:
                    implicit.append(_Cell(child, child_start, child_end))
                elif isinstance(child, Tag) and str(child.tag).casefold() == "caption":
                    captions.append(_Cell(child, child_start, child_end))
                elif isinstance(child, Tag) and str(child.tag).casefold() in {
                    "tr",
                    "thead",
                    "tbody",
                    "tfoot",
                }:
                    if implicit:
                        rows.append(implicit)
                        implicit = []
                    inspect(child, child_start, child_end)
                else:
                    unsupported = True
            if implicit:
                rows.append(implicit)

        inspect(node, start, end)
        for descendant in node.contents.filter_tags(recursive=True):
            if str(descendant.tag).casefold() == "table":
                unsupported = True
            for attribute in descendant.attributes:
                if (
                    str(attribute.name).strip().casefold() in {"rowspan", "colspan"}
                    and str(attribute.value).strip() != "1"
                ):
                    unsupported = True
        if rows and any(len(row) != len(rows[0]) for row in rows):
            unsupported = True
        if unsupported or not rows:
            self.flag(
                "complex-table",
                "Nested, spanning, irregular, or unsupported table retained literally; column relationships were not inferred",
                start,
                end,
            )
            self.add_block(str(node), "raw", (self.raw_span(start, end),))
            return

        for begin, finish in layout:
            self.exclude("table-layout", begin, finish)
        for caption in captions:
            caption_start = _content_start(caption.node, caption.start)
            caption_text = str(caption.node.contents)
            if str(caption.node).startswith("|+") and caption_text.startswith("+"):
                caption_text = caption_text[1:]
                caption_start += 1
            text = self.render(mwparserfromhell.parse(caption_text), caption_start)
            self.add_block(text, "paragraph", (self.raw_span(caption.start, caption.end),))
        has_headers = all(str(cell.node.tag).casefold() == "th" for cell in rows[0])
        if has_headers:
            header_cells = rows.pop(0)
            labels: list[str] = []
            for index, cell in enumerate(header_cells):
                label = self.normalized(
                    self.render(cell.node.contents, _content_start(cell.node, cell.start))
                ).strip()
                if not label:
                    label = f"Column {index + 1}"
                    self.flag(
                        "empty-table-header",
                        "An empty header received a numbered label",
                        cell.start,
                        cell.end,
                    )
                labels.append(label)
            headers = tuple(labels)
            header_spans = tuple(self.raw_span(cell.start, cell.end) for cell in header_cells)
        else:
            headers = tuple(f"Column {index + 1}" for index in range(len(rows[0])))
            header_spans = ()
            self.flag(
                "table-without-headers", "Synthetic numbered column labels were used", start, end
            )
        if not rows:
            self.add_block("Columns: " + " | ".join(headers), "paragraph", header_spans)
        for row in rows:
            values = tuple(
                self.normalized(
                    self.render(cell.node.contents, _content_start(cell.node, cell.start))
                ).strip()
                for cell in row
            )
            text = " | ".join(
                f"{label}: {value}" for label, value in zip(headers, values, strict=True)
            )
            self.add_block(
                text,
                "table-row",
                header_spans + tuple(self.raw_span(cell.start, cell.end) for cell in row),
                table_headers=headers,
                table_cells=values,
            )

    def finish(self) -> ParsedDocument:
        canonical = "\n\n".join(block.span.text for block in self.blocks)
        source = self.item.revision
        document = (
            CanonicalDocument(
                canonical_document_id=self.canonical_id,
                document_id=source.document_id,
                revision_id=source.revision_id,
                parser_spec_id=self.spec.parser_spec_id,
                text=canonical,
                text_sha256=sha256_text(canonical),
                title=source.title,
                language=source.language,
                namespace=source.namespace,
                is_redirect=source.is_redirect,
                categories=tuple(self.categories),
            )
            if canonical
            else None
        )
        sections = tuple(
            section.model_copy(
                update={
                    "block_ids": tuple(
                        block.block_id
                        for block in self.blocks
                        if block.section_id == section.section_id
                    )
                }
            )
            for section in self.sections
        )
        return ParsedDocument(
            source=source,
            raw_text=self.raw,
            parser_spec=self.spec,
            document=document,
            sections=sections,
            blocks=tuple(self.blocks),
            quality_flags=tuple(self.flags),
            exclusions=tuple(self.exclusions),
        )

    def parse(self) -> ParsedDocument:
        code = mwparserfromhell.parse(self.raw)
        if str(code) != self.raw:
            raise ValueError("wikitext parser failed to preserve raw source serialization")
        cursor = 0
        for node, start, end in _nodes(code, 0):
            structural = isinstance(node, Heading) or (
                isinstance(node, Tag)
                and (
                    str(node.tag).casefold() == "table"
                    or (str(node.tag).casefold() == "math" and self.standalone(start, end))
                )
            )
            if not structural:
                continue
            self.prose(cursor, start)
            if isinstance(node, Heading):
                self.heading(node, start, end)
            elif isinstance(node, Tag) and str(node.tag).casefold() == "table":
                self.table(node, start, end)
            elif isinstance(node, Tag):
                tex = self.normalized(str(node.contents)).strip()
                if tex:
                    self.add_block(
                        "\\[" + tex + "\\]", "math", (self.raw_span(start, end),), math_tex=tex
                    )
                else:
                    self.exclude("empty-math", start, end)
            cursor = end
        self.prose(cursor, len(self.raw))
        return self.finish()


def parse_source(item: SourceItem, spec: ParserSpec | None = None) -> ParsedDocument:
    """Parse one immutable source revision under the declared local policy."""
    resolved = default_parser_spec() if spec is None else spec
    _check_spec(resolved)
    return _Parser(item, resolved).parse()
