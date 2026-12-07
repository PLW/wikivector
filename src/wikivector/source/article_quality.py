"""Cheap, bounded prose measurements for provisional article candidates.

This is deliberately separate from the canonical, provenance-preserving parser.
Only a bounded source prefix is parsed, templates are not expanded, and counts
stop at the configured admission floors. A lower bound can prove that a floor
is met; it cannot prove that an article is short. Stub detection covers actual
top-level template nodes throughout the scanned prefix, including its tail.
"""

from __future__ import annotations

import re
from itertools import islice
from typing import Literal

import mwparserfromhell
from mwparserfromhell.nodes import (
    Argument,
    Comment,
    ExternalLink,
    Heading,
    HTMLEntity,
    Tag,
    Template,
    Text,
    Wikilink,
)
from mwparserfromhell.wikicode import Wikicode
from pydantic import Field

from wikivector.contracts import NonBlank, Record


class ArticleQualityPolicy(Record):
    min_article_words: int = Field(default=150, ge=0, le=1_000_000)
    min_article_bytes: int = Field(default=0, ge=0, le=16 * 1024 * 1024)
    min_article_sentences: int = Field(default=0, ge=0, le=100_000)
    reject_empty_lead: bool = True
    reject_stub_templates: bool = True
    max_scan_bytes: int = Field(default=256 * 1024, ge=64, le=16 * 1024 * 1024)
    unknown_quality_action: Literal["keep", "reject"]


class ArticleQualityEvidence(Record):
    status: Literal["pass", "fail", "unknown"]
    reason: Literal["empty_lead", "stub_article", "short_article", "unknown_quality"] | None = None
    checked_scope: Literal["lead-only", "bounded-main-prose"] = "bounded-main-prose"
    article_words: int = Field(default=0, ge=0)
    article_bytes: int = Field(default=0, ge=0)
    article_sentences: int = Field(default=0, ge=0)
    measured_metrics: tuple[Literal["words", "bytes", "sentences"], ...] = ()
    counts_exact: bool = False
    counts_capped: bool = False
    scanned_bytes: int = Field(default=0, ge=0)
    source_prefix_truncated: bool = False
    stub_templates: tuple[NonBlank, ...] = ()
    uncertainty_reasons: tuple[NonBlank, ...] = ()


_SPACE = re.compile(r"\s+")
_MAGIC = re.compile(r"__[A-Z][A-Z_]*__")
_WORDS = re.compile(r"[^\W_]+(?:['’‐‑-][^\W_]+)*", re.UNICODE)
_SENTENCES = re.compile(r"[.!?]+(?:[\"'”’)\]]+)?(?=\s|$)")
_UNPARSED_MARKUP = re.compile(r"\{\{|\[\[|\{\||<(?:[A-Za-z!/?])")
_LIST_LINE = re.compile(r"(?m)^[ \t]*[*#;:].*$")
_LAYOUT_NAMES = {
    "about",
    "for",
    "other uses",
    "other people",
    "other places",
    "distinguish",
    "hatnote",
    "main",
    "see also",
    "further",
    "italic title",
    "italictitle",
    "good article",
    "featured article",
    "featuredarticle",
    "short description",
    "shortdesc",
    "nobots",
    "bots",
    "multiple issues",
    "refimprove",
    "unreferenced",
    "orphan",
    "notability",
    "update",
    "primary sources",
    "original research",
    "cleanup",
    "underlinked",
    "overlinked",
    "engvarb",
    "engvara",
    "engvarc",
    "engvarau",
    "engvarnz",
    "engvarie",
    "engvarsa",
    "anchor",
    "anchors",
    "citation needed",
    "cn",
    "fact",
    "clarify",
    "clarification needed",
    "when",
    "who",
    "which",
    "why",
    "dubious",
    "verify source",
    "failed verification",
    "sfn",
    "sfnp",
    "sfnm",
    "harv",
    "harvnb",
    "harvtxt",
    "rp",
    "r",
    "efn",
    "efn-lr",
    "notelist",
    "reflist",
    "refbegin",
    "refend",
    "clear",
    "clear left",
    "clear right",
    "nbsp",
    "nbs",
    "snd",
    "spaced ndash",
    "spaced en dash",
    "spaced em dash",
}
_LAYOUT_PREFIXES = (
    "infobox",
    "taxobox",
    "automatic taxobox",
    "speciesbox",
    "use ",
    "pp-",
    "pp ",
    "redirect",
    "other uses ",
    "other people ",
    "other places ",
    "more citations",
    "citation style",
    "cleanup ",
    "displaytitle:",
    "defaultsort:",
    "coord",
    "ipa-",
    "ipac-",
)
_INLINE_FIRST = {"nowrap", "nobr", "small", "smaller", "big", "larger", "strong", "em", "abbr"}
_SKIP_TAGS = {
    "ref",
    "references",
    "gallery",
    "table",
    "style",
    "script",
    "math",
    "chem",
    "syntaxhighlight",
    "source",
    "pre",
    "nowiki",
    "code",
    "score",
    "timeline",
    "imagemap",
    "blockquote",
}
_INLINE_TAGS = {
    "b",
    "i",
    "strong",
    "em",
    "span",
    "small",
    "big",
    "sup",
    "sub",
    "u",
    "s",
    "del",
    "ins",
    "abbr",
    "p",
    "div",
    "br",
    "hr",
    "li",
    "dt",
    "dd",
}
_APPENDICES = {
    "references",
    "notes",
    "sources",
    "bibliography",
    "further reading",
    "external links",
    "see also",
}
_NONPROSE_CLASSES = {"infobox", "navbox", "hatnote", "metadata", "thumb", "toc", "sidebar", "ambox"}


def template_name(template: Template) -> str:
    return (
        _SPACE.sub(" ", str(template.name).replace("_", " ").strip())
        .casefold()
        .removeprefix("template:")
    )


def is_nonprose_template(name: str) -> bool:
    """v2-only benign template handling; v1 keeps its frozen whitelist."""
    return name in _LAYOUT_NAMES or name.startswith(_LAYOUT_PREFIXES) or name == "ipa"


def _is_stub(name: str) -> bool:
    return name == "stub" or name.endswith("-stub")


class _Prose:
    def __init__(self) -> None:
        self.uncertainty: set[str] = set()

    def template(self, node: Template, depth: int) -> str:
        name = template_name(node)
        if is_nonprose_template(name) or _is_stub(name):
            return " "
        parameter: int | None = None
        if name in {"lang", "langx"}:
            parameter = 2
        elif name in _INLINE_FIRST or re.fullmatch(r"lang-[a-z][a-z0-9-]*", name):
            parameter = 1
        if parameter is not None and node.has(parameter):
            return self.render(node.get(parameter).value, depth=depth + 1)
        self.uncertainty.add("unexpanded_template")
        return " "

    def render(self, code: Wikicode, *, depth: int = 0) -> str:
        if depth > 32:
            self.uncertainty.add("nested_markup_limit")
            return " "
        output: list[str] = []
        for node in code.nodes:
            if isinstance(node, Text):
                raw = str(node)
                # A bounded prefix can end inside markup. The parser then
                # represents that unfinished markup as Text; never count its
                # raw parameters as readable prose.
                if (unfinished := _UNPARSED_MARKUP.search(raw)) is not None:
                    self.uncertainty.add("unparsed_markup")
                    raw = raw[: unfinished.start()]
                output.append(_MAGIC.sub(" ", raw))
            elif isinstance(node, Comment):
                output.append(" ")
            elif isinstance(node, Template):
                output.append(self.template(node, depth))
            elif isinstance(node, Argument):
                self.uncertainty.add("unexpanded_argument")
                output.append(" ")
            elif isinstance(node, Heading):
                if _SPACE.sub(" ", str(node.title).strip()).casefold() in _APPENDICES:
                    break
                output.append("\n\n")
            elif isinstance(node, HTMLEntity):
                output.append(node.normalize())
            elif isinstance(node, Wikilink):
                target = str(node.title).strip()
                namespace = target.partition(":")[0].casefold()
                if not target.startswith(":") and namespace in {"file", "image", "category"}:
                    output.append(" ")
                elif node.text is not None:
                    output.append(self.render(node.text, depth=depth + 1))
                else:
                    output.append(target.lstrip(":").replace("_", " ").partition("#")[0])
            elif isinstance(node, ExternalLink):
                output.append(self.render(node.title, depth=depth + 1) if node.title else " ")
            elif isinstance(node, Tag):
                name = str(node.tag).strip().casefold()
                classes = {
                    token
                    for attribute in node.attributes
                    if str(attribute.name).strip().casefold() in {"class", "role"}
                    for token in str(attribute.value).casefold().split()
                }
                nonprose_layout = name in {"div", "span"} and any(
                    token == label or token.startswith(label + "-")
                    for token in classes
                    for label in _NONPROSE_CLASSES
                )
                if name in _SKIP_TAGS or nonprose_layout:
                    output.append(" ")
                elif name in _INLINE_TAGS:
                    # Preserve wiki list markers until complete lines can be
                    # removed; headings, tables, and lists are not main prose.
                    if name in {"li", "dt", "dd"} and str(node) in {"*", "#", ";", ":"}:
                        output.append(str(node))
                    elif name in {"li", "dt", "dd"}:
                        output.append("\n")
                    elif name in {"br", "hr"}:
                        output.append(" ")
                    elif name in {"p", "div"}:
                        output.append("\n\n" + self.render(node.contents, depth=depth + 1) + "\n\n")
                    else:
                        output.append(self.render(node.contents, depth=depth + 1))
                else:
                    self.uncertainty.add("unsupported_html")
                    output.append(" ")
            else:
                self.uncertainty.add("unsupported_markup")
        return "".join(output)


def render_inline_template(raw: str) -> tuple[str, tuple[str, ...]]:
    """Render only explicitly supported inline templates for the v2 lead scan."""
    renderer = _Prose()
    rendered = renderer.render(mwparserfromhell.parse(raw))
    return _SPACE.sub(" ", rendered).strip(), tuple(sorted(renderer.uncertainty))


def _limited_count(pattern: re.Pattern[str], text: str, limit: int) -> tuple[int, bool]:
    if limit == 0:
        return 0, False
    count = sum(1 for _ in islice(pattern.finditer(text), limit + 1))
    return min(count, limit), count > limit


def assess_article_quality(
    wikitext: str,
    *,
    lead_text: str,
    policy: ArticleQualityPolicy,
    lead_status: Literal["extracted", "unknown", "not_requested"] = "extracted",
    lead_reason: str | None = None,
) -> ArticleQualityEvidence:
    """Measure bounded main prose only for a provisional topical candidate.

    ``counts_exact`` means complete under this documented lexical heuristic,
    never a claim to have expanded Wikipedia templates. Zero floors disable
    that metric. Stub absence means no marker in the scanned source prefix.
    """
    if policy.reject_empty_lead and not lead_text.strip():
        if lead_status == "unknown" and lead_reason not in {
            "no_leading_prose",
            "heading_or_list_before_lead",
        }:
            return ArticleQualityEvidence(
                status="unknown",
                reason="unknown_quality",
                checked_scope="lead-only",
                uncertainty_reasons=("lead_extraction:" + (lead_reason or "unknown"),),
            )
        return ArticleQualityEvidence(status="fail", reason="empty_lead", checked_scope="lead-only")
    prefix = (
        wikitext[: policy.max_scan_bytes]
        .encode("utf-8")[: policy.max_scan_bytes]
        .decode("utf-8", errors="ignore")
    )
    truncated = len(prefix) != len(wikitext)
    code = mwparserfromhell.parse(prefix)
    stubs = tuple(
        sorted(
            {
                template_name(node)
                for node in code.nodes
                if isinstance(node, Template) and _is_stub(template_name(node))
            }
        )
    )
    renderer = _Prose()
    prose = _SPACE.sub(" ", _LIST_LINE.sub("", renderer.render(code))).strip()
    words, words_capped = _limited_count(_WORDS, prose, policy.min_article_words)
    sentences, sentences_capped = _limited_count(_SENTENCES, prose, policy.min_article_sentences)
    byte_count = len(prose.encode("utf-8")) if policy.min_article_bytes else 0
    bytes_capped = byte_count > policy.min_article_bytes
    byte_count = min(byte_count, policy.min_article_bytes)
    capped = words_capped or sentences_capped or bytes_capped
    complete = not truncated and not renderer.uncertainty
    configured: tuple[tuple[Literal["words", "bytes", "sentences"], int], ...] = (
        ("words", policy.min_article_words),
        ("bytes", policy.min_article_bytes),
        ("sentences", policy.min_article_sentences),
    )
    metrics = tuple(name for name, floor in configured if floor)
    meets_floors = (
        words >= policy.min_article_words
        and byte_count >= policy.min_article_bytes
        and sentences >= policy.min_article_sentences
    )
    status: Literal["pass", "fail", "unknown"]
    reason: Literal["empty_lead", "stub_article", "short_article", "unknown_quality"] | None
    if policy.reject_stub_templates and stubs:
        status, reason = "fail", "stub_article"
    elif meets_floors:
        status, reason = "pass", None
    elif complete:
        status, reason = "fail", "short_article"
    else:
        status, reason = "unknown", "unknown_quality"
    uncertainty = set(renderer.uncertainty)
    if truncated:
        uncertainty.add("scan_byte_limit")
    return ArticleQualityEvidence(
        status=status,
        reason=reason,
        article_words=words,
        article_bytes=byte_count,
        article_sentences=sentences,
        measured_metrics=metrics,
        counts_exact=complete and not capped,
        counts_capped=capped,
        scanned_bytes=len(prefix.encode("utf-8")),
        source_prefix_truncated=truncated,
        stub_templates=stubs,
        uncertainty_reasons=tuple(sorted(uncertainty)),
    )
