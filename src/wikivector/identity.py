"""Versioned content identities with a deliberately small canonical JSON format.

Only JSON values are accepted. Callers with records must explicitly pass their
JSON-mode dump, so fields cannot disappear through an implicit serializer.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Literal

CANONICAL_JSON_VERSION = 1
IDENTITY_VERSION = 1
_MAX_DEPTH = 64
_KIND = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_IDENTIFIER = re.compile(r"([a-z][a-z0-9]*(?:-[a-z0-9]+)*):v1:([0-9a-f]{64})\Z")


class IdentityError(ValueError):
    """An identity input cannot be represented by the declared v1 contract."""


def _utf8(value: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise IdentityError(
            "Text must contain Unicode scalar values, not lone surrogates"
        ) from error


def _json_value(value: object, active: set[int], depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise IdentityError(f"Canonical JSON nesting exceeds {_MAX_DEPTH}")
    if value is None or type(value) in (bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise IdentityError("Canonical JSON numbers must be finite")
        return
    if type(value) is str:
        _utf8(value)
        return
    if type(value) not in (dict, list):
        raise IdentityError(
            "Canonical JSON accepts only null, bool, int, float, str, list and dict"
        )
    container_id = id(value)
    if container_id in active:
        raise IdentityError("Canonical JSON cannot contain a reference cycle")
    active.add(container_id)
    try:
        if isinstance(value, dict):
            for key, child in value.items():
                if type(key) is not str:
                    raise IdentityError("Canonical JSON object keys must be strings")
                _utf8(key)
                _json_value(child, active, depth + 1)
        elif isinstance(value, list):
            for child in value:
                _json_value(child, active, depth + 1)
    finally:
        active.remove(container_id)


def canonical_json(value: object) -> str:
    """Return WikiVector JSON v1, not RFC 8785/JCS.

    Keys are sorted, separators are compact, strings use UTF-8 without Unicode
    normalization, and list order remains significant. Integer and floating
    values remain distinct (including 0.0 versus -0.0). No custom objects,
    tuples, non-string keys, nonfinite numbers, cycles or surrogates are accepted.
    """
    _json_value(value, set(), 0)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def config_hash(value: object) -> str:
    """SHA-256 of the UTF-8 bytes of WikiVector canonical JSON v1."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    """Hash exact UTF-8 text without case, whitespace or Unicode normalization."""
    if type(text) is not str:
        raise IdentityError("Text must be a string")
    return hashlib.sha256(_utf8(text)).hexdigest()


def _kind(kind: str) -> None:
    if type(kind) is not str or len(kind) > 64 or _KIND.fullmatch(kind) is None:
        raise IdentityError(
            "Identity kinds must be lowercase hyphen-separated names, at most 64 chars"
        )


def stable_id(kind: str, value: object) -> str:
    """Hash a versioned envelope; identical payloads in different domains differ."""
    _kind(kind)
    envelope = {
        "domain": "wikivector.identity",
        "identity_version": IDENTITY_VERSION,
        "canonical_json_version": CANONICAL_JSON_VERSION,
        "kind": kind,
        "payload": value,
    }
    return f"{kind}:v{IDENTITY_VERSION}:{config_hash(envelope)}"


def validate_identifier(value: str, expected_kind: str | None = None) -> str:
    """Validate a v1 identifier and optionally require a particular ID domain."""
    if type(value) is not str:
        raise IdentityError("Identifiers must be strings")
    match = _IDENTIFIER.fullmatch(value)
    if match is None or len(match[1]) > 64:
        raise IdentityError("Expected a kind:v1:sha256 identifier")
    if expected_kind is not None:
        _kind(expected_kind)
        if match[1] != expected_kind:
            raise IdentityError(f"Expected an identifier of kind {expected_kind}")
    return value


def _digest(value: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise IdentityError("Expected a lowercase SHA-256 digest")
    return value


def _integer(value: int, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise IdentityError(f"{name} must be an integer >= {minimum}; bool is not an integer here")
    return value


def document_id(wiki: str, page_id: int) -> str:
    """Identify a MediaWiki page across title/namespace moves and revisions."""
    if type(wiki) is not str or not wiki or wiki.strip() != wiki:
        raise IdentityError("wiki must be a nonempty string without surrounding whitespace")
    _utf8(wiki)
    return stable_id("document", {"wiki": wiki, "page_id": _integer(page_id, "page_id", 1)})


def revision_id(document_id: str, source_revision_id: int, content_sha256: str) -> str:
    """Identify source content independently of the dump snapshot containing it."""
    return stable_id(
        "revision",
        {
            "document_id": validate_identifier(document_id, "document"),
            "source_revision_id": _integer(source_revision_id, "source_revision_id", 1),
            "content_sha256": _digest(content_sha256),
        },
    )


def canonical_document_id(revision_id: str, parser_spec_id: str) -> str:
    """Identify the canonical text produced from a revision by a parser spec."""
    return stable_id(
        "canonical-document",
        {
            "revision_id": validate_identifier(revision_id, "revision"),
            "parser_spec_id": validate_identifier(parser_spec_id, "parser-spec"),
        },
    )


def passage_id(
    canonical_document_id: str,
    chunking_spec_id: str,
    ordinal: int,
    char_start: int,
    char_end: int,
    text_sha256: str,
) -> str:
    """Identify an occurrence, even when another passage has identical text.

    Character offsets are a half-open interval in canonical Python Unicode text
    (code points), not bytes or tokenizer offsets.
    """
    _integer(char_start, "char_start", 0)
    _integer(char_end, "char_end", 1)
    if char_end <= char_start:
        raise IdentityError("char_end must be greater than char_start")
    return stable_id(
        "passage",
        {
            "canonical_document_id": validate_identifier(
                canonical_document_id, "canonical-document"
            ),
            "chunking_spec_id": validate_identifier(chunking_spec_id, "chunking-spec"),
            "ordinal": _integer(ordinal, "ordinal", 0),
            "char_start": char_start,
            "char_end": char_end,
            "text_sha256": _digest(text_sha256),
        },
    )


def embedding_input_id(
    input_spec_id: str, role: Literal["query", "passage"], rendered_text: str
) -> str:
    """Identify exact encoder input separately from the passage occurrence."""
    if role not in ("query", "passage") or type(role) is not str:
        raise IdentityError("Embedding input role must be query or passage")
    return stable_id(
        "embedding-input",
        {
            "input_spec_id": validate_identifier(input_spec_id, "input-spec"),
            "role": role,
            "rendered_text_sha256": sha256_text(rendered_text),
        },
    )


def embedding_id(embedding_space_id: str, embedding_input_id: str) -> str:
    """Identify the vector computation; occurrence-to-vector links stay separate."""
    return stable_id(
        "embedding",
        {
            "embedding_space_id": validate_identifier(embedding_space_id, "embedding-space"),
            "embedding_input_id": validate_identifier(embedding_input_id, "embedding-input"),
        },
    )


def release_id(manifest: object) -> str:
    """Hash a release's identity payload, excluding its own ID and volatile metadata.

    The caller chooses the frozen payload; this function never silently drops
    fields, sorts lists or resolves mutable remote references.
    """
    return stable_id("release", manifest)
