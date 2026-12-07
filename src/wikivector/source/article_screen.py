"""Versioned, bounded title/lead screening before passage construction.

This is a candidate-reduction heuristic, not a relevance or recall guarantee.
The lead scanner does not expand arbitrary templates or parse a whole article.
v1 retains uncertain leads. v2 makes that choice explicit and applies bounded
article quality checks only to provisional candidates.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, Literal, Self, cast

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from wikivector.contracts import NonBlank, Record
from wikivector.identity import config_hash
from wikivector.source.article_quality import (
    ArticleQualityEvidence,
    ArticleQualityPolicy,
    assess_article_quality,
    is_nonprose_template,
    render_inline_template,
)


class ScreeningRule(Record):
    rule_id: NonBlank = Field(max_length=128)
    pattern: NonBlank = Field(max_length=8192)
    scope: Literal["title", "lead", "title_or_lead"] = "title_or_lead"
    ignore_case: bool = True
    description: str = Field(default="", max_length=2048)
    query_ids: tuple[NonBlank, ...] = ()
    group_ids: tuple[NonBlank, ...] = ()

    @field_validator("pattern")
    @classmethod
    def valid_pattern(cls, value: str) -> str:
        try:
            compiled = re.compile(value)
        except re.error as error:
            raise ValueError(f"invalid screening regex: {error}") from error
        if compiled.search("") is not None:
            raise ValueError("screening regex must not match empty text")
        return value

    @model_validator(mode="after")
    def unique_labels(self) -> Self:
        if len(set(self.query_ids)) != len(self.query_ids) or len(set(self.group_ids)) != len(
            self.group_ids
        ):
            raise ValueError("screening rule query/group IDs must be unique")
        return self


class ScreeningPolicy(Record):
    implementation: Literal["wikivector.article-screen.v1", "wikivector.article-screen.v2"] = (
        "wikivector.article-screen.v1"
    )
    rules: tuple[ScreeningRule, ...] = Field(min_length=1, max_length=1024)
    max_scan_bytes: int = Field(default=64 * 1024, ge=64, le=1024 * 1024)
    max_lead_chars: int = Field(default=4096, ge=1, le=65536)
    quality: ArticleQualityPolicy | None = None
    unknown_lead_action: Literal["keep", "reject"] | None = None

    @model_serializer(mode="wrap")
    def versioned_serialization(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        payload = cast(dict[str, Any], handler(self))
        if self.implementation == "wikivector.article-screen.v1":
            payload.pop("quality", None)
            payload.pop("unknown_lead_action", None)
        return payload

    @model_validator(mode="after")
    def unique_rules(self) -> Self:
        if len({rule.rule_id for rule in self.rules}) != len(self.rules):
            raise ValueError("screening rule IDs must be unique")
        if self.implementation == "wikivector.article-screen.v2":
            if self.quality is None or self.unknown_lead_action is None:
                raise ValueError("v2 screening requires explicit quality and unknown_lead_action")
        elif (
            self.quality is not None
            or self.unknown_lead_action is not None
            or {"quality", "unknown_lead_action"}.intersection(self.model_fields_set)
        ):
            raise ValueError("v1 screening policy does not accept v2 settings")
        return self

    @property
    def policy_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class LeadExtraction(Record):
    status: Literal["extracted", "unknown", "not_requested"]
    text: str
    reason: NonBlank | None = None
    scanned_bytes: int = Field(ge=0)
    source_prefix_truncated: bool = False


class ScreeningMatch(Record):
    rule_id: NonBlank
    field: Literal["title", "lead"]
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    matched_text: str = Field(max_length=256)
    matched_text_truncated: bool = False
    context: str = Field(max_length=384)


class ArticleScreenDecision(Record):
    admitted: bool
    reason: Literal[
        "matched_rule",
        "unknown_lead",
        "no_match",
        "unknown_lead_rejected",
        "empty_lead",
        "stub_article",
        "short_article",
        "unknown_quality",
    ]
    matched_rule_ids: tuple[NonBlank, ...]
    matches: tuple[ScreeningMatch, ...]
    lead: LeadExtraction
    quality: ArticleQualityEvidence | None = None

    @model_serializer(mode="wrap")
    def omit_absent_quality(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        payload = cast(dict[str, Any], handler(self))
        if self.quality is None:
            payload.pop("quality", None)
        return payload


_HEADING = re.compile(r"={1,6}[^\r\n]*?={1,6}[ \t]*(?:\r?\n|$)")
_BLANK_LINE = re.compile(r"(?:\r\n|\r|\n)[ \t]*(?:\r\n|\r|\n)")
_MAGIC = re.compile(r"__[A-Z][A-Z_]*__")
_TAG_START = re.compile(r"<\s*(/?)\s*([A-Za-z][A-Za-z0-9:-]*)\b")
_SPACE = re.compile(r"\s+")
_APOSTROPHES = re.compile(r"'{2,5}")
_CITATIONS = {"sfn", "sfnp", "sfnm", "harv", "harvnb", "harvtxt", "rp", "r"}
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
)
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
}
_NONPROSE_TAGS = {"ref", "references", "gallery", "style", "script"}


@dataclass(frozen=True)
class _Tag:
    name: str
    closing: bool
    self_closing: bool
    end: int


def _tag(text: str, start: int) -> _Tag | None:
    match = _TAG_START.match(text, start)
    if match is None:
        return None
    quote: str | None = None
    position = match.end()
    while position < len(text):
        character = text[position]
        if quote is not None:
            if character == quote:
                quote = None
        elif character in {"'", '"'}:
            quote = character
        elif character == ">":
            return _Tag(
                match[2].casefold(),
                bool(match[1]),
                text[start:position].rstrip().endswith("/"),
                position + 1,
            )
        position += 1
    return None


def _skip_html(text: str, start: int, first: _Tag) -> int | None:
    if first.self_closing:
        return first.end
    depth = 1
    position = first.end
    while (position := text.find("<", position)) >= 0:
        if text.startswith("<!--", position):
            end = text.find("-->", position + 4)
            if end < 0:
                return None
            position = end + 3
            continue
        found = _tag(text, position)
        if found is None:
            position += 1
            continue
        if found.name == first.name:
            if found.closing:
                depth -= 1
            elif not found.self_closing:
                depth += 1
            if depth == 0:
                return found.end
        position = found.end
    return None


def _skip_template(text: str, start: int) -> int | None:
    closers: list[str] = []
    position = start
    end: int | None
    while position < len(text):
        if text.startswith("<!--", position):
            end = text.find("-->", position + 4)
            if end < 0:
                return None
            position = end + 3
        elif text.startswith("<", position):
            found = _tag(text, position)
            if found is not None and found.name in {"nowiki", "pre", "syntaxhighlight", "source"}:
                end = _skip_html(text, position, found)
                if end is None:
                    return None
                position = end
            else:
                position += 1
        elif text.startswith("{{{", position):
            closers.append("}}}")
            position += 3
        elif text.startswith("{{", position):
            closers.append("}}")
            position += 2
        elif closers and text.startswith(closers[-1], position):
            position += len(closers.pop())
            if not closers:
                return position
        else:
            position += 1
        if len(closers) > 64:
            return None
    return None


def _template_name(text: str, start: int, end: int) -> str:
    name = re.split(r"[|}\r\n]", text[start + 2 : end], maxsplit=1)[0]
    return _SPACE.sub(" ", name.replace("_", " ").strip()).casefold().removeprefix("template:")


def _skip_table(text: str, start: int) -> int | None:
    depth = 0
    position = start
    while position < len(text):
        if text.startswith("<!--", position):
            end = text.find("-->", position + 4)
            if end < 0:
                return None
            position = end + 3
        elif text.startswith("{|", position):
            depth += 1
            position += 2
        elif text.startswith("|}", position):
            depth -= 1
            position += 2
            if depth == 0:
                return position
        else:
            position += 1
    return None


def _bounded_prefix(text: str, limit: int) -> tuple[str, bool]:
    # At most limit codepoints are encoded; a long article is never copied in
    # full merely to find its bounded UTF-8 prefix.
    prefix = text[:limit].encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    return prefix, len(prefix) != len(text)


def _skip_image_link(text: str, start: int) -> int | None:
    """v2: skip a whole nonprose image/category link, including nested captions."""
    depth = 0
    position = start
    while position < len(text):
        if text.startswith("<!--", position):
            end = text.find("-->", position + 4)
            if end < 0:
                return None
            position = end + 3
        elif text.startswith("{{", position):
            template_end = _skip_template(text, position)
            if template_end is None:
                return None
            position = template_end
        elif (
            text.startswith("<", position)
            and (tag := _tag(text, position)) is not None
            and tag.name in {"nowiki", "pre", "syntaxhighlight", "source"}
        ):
            block_end = _skip_html(text, position, tag)
            if block_end is None:
                return None
            position = block_end
        elif text.startswith("[[", position):
            depth += 1
            if depth > 64:
                return None
            position += 2
        elif text.startswith("]]", position):
            depth -= 1
            position += 2
            if depth == 0:
                return position
        else:
            position += 1
    return None


def extract_lead(
    wikitext: str,
    *,
    max_scan_bytes: int = 64 * 1024,
    max_lead_chars: int = 4096,
    version: Literal[1, 2] = 1,
) -> LeadExtraction:
    """Extract the first leading prose paragraph, or explain extraction uncertainty.

    Positions in returned screening evidence refer to normalized visible text,
    not raw wikitext offsets. Unknown templates are never silently assumed empty.
    """
    if type(wikitext) is not str:
        raise ValueError("wikitext must be a string")
    if type(max_scan_bytes) is not int or max_scan_bytes < 1:
        raise ValueError("max_scan_bytes must be a positive integer")
    if type(max_lead_chars) is not int or max_lead_chars < 1:
        raise ValueError("max_lead_chars must be a positive integer")
    text, truncated = _bounded_prefix(wikitext, max_scan_bytes)
    parts: list[str] = []
    position = 0
    line_start = True
    ambiguous: str | None = None
    visible_chars = 0
    end: int | None

    def finish(reason: str | None = None) -> LeadExtraction:
        visible = _SPACE.sub(" ", html.unescape("".join(parts))).strip()
        cause = reason or ambiguous
        if len(visible) > max_lead_chars:
            cause = cause or "lead_character_limit"
        if not visible:
            cause = cause or "no_leading_prose"
        return LeadExtraction(
            status="unknown" if cause else "extracted",
            text=visible[:max_lead_chars],
            reason=cause,
            scanned_bytes=len(text[:position].encode("utf-8")),
            source_prefix_truncated=truncated,
        )

    while position < len(text):
        if visible_chars > max_lead_chars:
            return finish("lead_character_limit")
        if text.startswith("<!--", position):
            end = text.find("-->", position + 4)
            if end < 0:
                return finish("unclosed_comment")
            position = end + 3
            continue
        if text.startswith("{{", position):
            end = _skip_template(text, position)
            if end is None:
                return finish("unclosed_or_deep_template")
            name = _template_name(text, position, end)
            if version == 2:
                if not is_nonprose_template(name):
                    rendered, uncertainties = render_inline_template(text[position:end])
                    if rendered:
                        parts.append(rendered)
                        visible_chars += len(rendered)
                        line_start = False
                    if uncertainties:
                        ambiguous = ambiguous or uncertainties[0]
                elif parts:
                    parts.append(" ")
            elif (
                name not in _LAYOUT_NAMES
                and name not in _CITATIONS
                and not name.startswith(_LAYOUT_PREFIXES)
            ):
                ambiguous = ambiguous or "unexpanded_template"
            position = end
            continue
        if text.startswith("{|", position):
            if parts:
                return finish()
            end = _skip_table(text, position)
            if end is None:
                return finish("unclosed_table")
            position = end
            continue
        character = text[position]
        if character in "\r\n":
            if parts and _BLANK_LINE.match(text, position):
                return finish()
            if parts:
                parts.append(" ")
            position += 2 if text.startswith("\r\n", position) else 1
            line_start = True
            continue
        if character.isspace() or (position == 0 and character == "\ufeff"):
            if parts:
                parts.append(" ")
            position += 1
            continue
        if line_start and (_HEADING.match(text, position) or character in "*#;:"):
            return finish(None if parts else "heading_or_list_before_lead")
        if (magic := _MAGIC.match(text, position)) is not None:
            position = magic.end()
            continue
        if text.startswith("[[", position):
            if version == 2:
                pipe = text.find("|", position + 2)
                closer = text.find("]]", position + 2)
                target_end = min((end for end in (pipe, closer) if end >= 0), default=len(text))
                initial_target = text[position + 2 : target_end].strip()
                if not initial_target.startswith(":") and initial_target.partition(":")[
                    0
                ].casefold() in {"file", "image", "category"}:
                    image_end = _skip_image_link(text, position)
                    if image_end is None:
                        return finish("unclosed_or_nested_link")
                    position = image_end
                    continue
            end = text.find("]]", position + 2)
            if end < 0 or "[[" in text[position + 2 : end]:
                return finish("unclosed_or_nested_link")
            inner = text[position + 2 : end]
            target, separator, label = inner.partition("|")
            target = target.strip()
            namespace = target.partition(":")[0].casefold()
            if not target.startswith(":") and namespace in {"file", "image", "category"}:
                position = end + 2
                continue
            display = label if separator else target.lstrip(":").replace("_", " ")
            if not separator:
                display = display.partition("#")[0] or target.lstrip("#")
            if not display or any(mark in display for mark in ("{{", "<", "|")):
                ambiguous = ambiguous or "complex_link_label"
            display = _APOSTROPHES.sub("", display)
            parts.append(display)
            visible_chars += len(display)
            position = end + 2
            line_start = False
            continue
        if character == "<":
            found = _tag(text, position)
            if found is None:
                if _TAG_START.match(text, position):
                    return finish("unclosed_html_tag")
            elif found.name.startswith("h") and found.name[1:] in {"1", "2", "3", "4", "5", "6"}:
                return finish(None if parts else "heading_or_list_before_lead")
            elif found.name == "p":
                if parts:
                    return finish()
                position = found.end
                continue
            elif (
                found.name in _NONPROSE_TAGS
                or (not parts and found.name == "table")
                or (
                    not parts
                    and found.name == "div"
                    and any(
                        label in text[position : found.end].casefold()
                        for label in ("hatnote", "infobox", "navbox", "metadata", "thumb")
                    )
                )
            ):
                if found.closing:
                    return finish("unmatched_html_closer")
                end = _skip_html(text, position, found)
                if end is None:
                    return finish("unclosed_html_block")
                position = end
                continue
            elif found.name in _INLINE_TAGS or found.name == "br":
                if found.name == "br" and parts:
                    parts.append(" ")
                position = found.end
                continue
            elif found is not None:
                ambiguous = ambiguous or "unsupported_html"
                position = found.end
                continue
        if text.startswith("''", position):
            while position < len(text) and text[position] == "'":
                position += 1
            continue
        if character == "[" and text[position + 1 :].startswith(("https://", "http://", "//")):
            end = text.find("]", position + 1)
            if end < 0:
                return finish("unclosed_external_link")
            link = text[position + 1 : end].split(maxsplit=1)
            if len(link) == 2:
                parts.append(link[1])
                visible_chars += len(link[1])
            else:
                ambiguous = ambiguous or "unlabelled_external_link"
            position = end + 1
            line_start = False
            continue
        parts.append(character)
        visible_chars += 1
        position += 1
        line_start = False
    return finish("scan_byte_limit" if truncated else None)


class ArticleScreener:
    """Compile rules once, then apply versioned uncertainty and article quality gates."""

    def __init__(self, policy: ScreeningPolicy) -> None:
        self.policy = ScreeningPolicy.model_validate(policy)
        self._compiled = tuple(
            (rule, re.compile(rule.pattern, re.IGNORECASE if rule.ignore_case else 0))
            for rule in self.policy.rules
        )
        self._query_needs_lead = any(rule.scope != "title" for rule in self.policy.rules)
        self._needs_lead = self._query_needs_lead or (
            self.policy.implementation == "wikivector.article-screen.v2"
            and self.policy.quality is not None
            and self.policy.quality.reject_empty_lead
        )

    def screen(self, title: str, wikitext: str) -> ArticleScreenDecision:
        if type(title) is not str:
            raise ValueError("title must be a string")
        lead = (
            extract_lead(
                wikitext,
                max_scan_bytes=self.policy.max_scan_bytes,
                max_lead_chars=self.policy.max_lead_chars,
                version=2 if self.policy.implementation == "wikivector.article-screen.v2" else 1,
            )
            if self._needs_lead
            else LeadExtraction(status="not_requested", text="", scanned_bytes=0)
        )
        evidence: list[ScreeningMatch] = []
        matched: list[str] = []
        fields: tuple[tuple[Literal["title", "lead"], str], ...] = (
            ("title", title),
            ("lead", lead.text),
        )
        for rule, pattern in self._compiled:
            found = False
            for field, text in fields:
                if rule.scope != "title_or_lead" and rule.scope != field:
                    continue
                match = pattern.search(text)
                if match is None:
                    continue
                found = True
                evidence.append(
                    ScreeningMatch(
                        rule_id=rule.rule_id,
                        field=field,
                        start=match.start(),
                        end=match.end(),
                        matched_text=match[0][:256],
                        matched_text_truncated=len(match[0]) > 256,
                        context=text[max(0, match.start() - 64) : match.start() + 320],
                    )
                )
            if found:
                matched.append(rule.rule_id)
        unknown = self._query_needs_lead and lead.status == "unknown"
        v2 = self.policy.implementation == "wikivector.article-screen.v2"
        unknown_kept = unknown and (not v2 or self.policy.unknown_lead_action == "keep")
        admitted = bool(matched) or unknown_kept
        reason: Literal[
            "matched_rule",
            "unknown_lead",
            "no_match",
            "unknown_lead_rejected",
            "empty_lead",
            "stub_article",
            "short_article",
            "unknown_quality",
        ] = (
            "matched_rule"
            if matched
            else "unknown_lead"
            if unknown_kept
            else "unknown_lead_rejected"
            if unknown
            else "no_match"
        )
        quality: ArticleQualityEvidence | None = None
        if v2 and admitted:
            assert self.policy.quality is not None
            quality = assess_article_quality(
                wikitext,
                lead_text=lead.text,
                policy=self.policy.quality,
                lead_status=lead.status,
                lead_reason=lead.reason,
            )
            if quality.status == "fail" or (
                quality.status == "unknown"
                and self.policy.quality.unknown_quality_action == "reject"
            ):
                admitted = False
                assert quality.reason is not None
                reason = quality.reason
        return ArticleScreenDecision(
            admitted=admitted,
            reason=reason,
            matched_rule_ids=tuple(matched),
            matches=tuple(evidence),
            lead=lead,
            quality=quality,
        )
