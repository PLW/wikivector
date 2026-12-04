"""Bounded, explicit accounting for complete MediaWiki current-revision XML.

Expat callbacks retain only one bounded page and a bounded output queue. The
reader consumes a whole XML document, including sequential concatenated bzip2
streams; arbitrary compressed fragments are not accepted as XML documents.
Page exclusions and errors are values. A terminal stream error is also a value
and must prevent a caller from declaring the file complete.
"""

from __future__ import annotations

import bz2
import hashlib
import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Literal, Self
from urllib.parse import quote, urlsplit
from xml.parsers import expat

from pydantic import Field, model_validator

from wikivector import identity
from wikivector.contracts import (
    ArtifactRef,
    NonBlank,
    Record,
    Sha256,
    SnapshotId,
    SourceRevision,
    SourceSnapshot,
)
from wikivector.protocols import SourceItem
from wikivector.source.fixtures import JsonlSourceRecord, SourceAttribution, SourceFormatError
from wikivector.source.inventory import (
    DumpFile,
    file_signature,
    resolve_source_path,
    validate_base_url,
    verify_open_file,
)

EXPORT_NAMESPACES = (
    "http://www.mediawiki.org/xml/export-0.10/",
    "http://www.mediawiki.org/xml/export-0.11/",
)
XML_NAMESPACE = "http://www.w3.org/XML/1998/namespace"
_SEPARATOR = "|"
_DECIMAL = re.compile(r"[0-9]+\Z")
_SIGNED_DECIMAL = re.compile(r"-?[0-9]+\Z")
_SHA1_BASE36 = re.compile(r"[0-9a-z]{1,31}\Z")


class XmlReadPolicy(Record):
    record_type: Literal["xml_read_policy"] = "xml_read_policy"
    policy_version: Literal["mediawiki-current-v1"] = "mediawiki-current-v1"
    namespaces: tuple[int, ...] = (0,)
    include_redirects: bool = False
    # The existing extractor consumes wikitext. Other content models are counted
    # as exclusions rather than being silently parsed as if they were wikitext.
    content_models: tuple[Literal["wikitext"], ...] = ("wikitext",)
    allow_no_namespace: bool = False
    max_record_bytes: int = Field(default=8 * 1024 * 1024, ge=256, le=256 * 1024 * 1024)
    max_text_bytes: int = Field(default=4 * 1024 * 1024, ge=1, le=64 * 1024 * 1024)
    max_total_decompressed_bytes: int | None = Field(default=None, ge=1)
    read_chunk_bytes: int = Field(default=64 * 1024, ge=64, le=1024 * 1024)
    max_depth: int = Field(default=64, ge=4, le=256)
    max_attribute_bytes: int = Field(default=64 * 1024, ge=32, le=1024 * 1024)
    max_attributes: int = Field(default=128, ge=1, le=1024)
    max_xml_token_bytes: int = Field(default=256 * 1024, ge=256, le=4 * 1024 * 1024)
    max_metadata_bytes: int = Field(default=16 * 1024, ge=128, le=1024 * 1024)
    max_siteinfo_bytes: int = Field(default=1024 * 1024, ge=256, le=8 * 1024 * 1024)
    attribution: NonBlank = "Wikipedia contributors"
    license: NonBlank = "CC-BY-SA-4.0"
    license_url: NonBlank = "https://creativecommons.org/licenses/by-sa/4.0/"

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if not self.namespaces or len(set(self.namespaces)) != len(self.namespaces):
            raise ValueError("namespaces must be nonempty and unique")
        if any(number < 0 for number in self.namespaces):
            raise ValueError("admitted namespaces must be nonnegative")
        if self.content_models != ("wikitext",):
            raise ValueError("the current extractor supports exactly the wikitext content model")
        if self.max_text_bytes > self.max_record_bytes:
            raise ValueError("max_text_bytes must not exceed max_record_bytes")
        return self

    @property
    def policy_id(self) -> str:
        return identity.stable_id("xml-read-policy", self.model_dump(mode="json"))


class SourceXmlRef(Record):
    """Half-open byte coordinates in the *decompressed* XML, not the bzip2 file."""

    record_type: Literal["source_xml_ref"] = "source_xml_ref"
    snapshot_id: SnapshotId
    path: NonBlank
    file_sha256: Sha256
    page_ordinal: int | None = Field(default=None, ge=1)
    decompressed_start: int = Field(ge=0)
    decompressed_end: int = Field(ge=0)
    coordinate_system: Literal["decompressed-xml-utf8-bytes-v1"] = "decompressed-xml-utf8-bytes-v1"

    @model_validator(mode="after")
    def extent(self) -> Self:
        if self.decompressed_end < self.decompressed_start:
            raise ValueError("source extent end precedes start")
        ArtifactRef(path=self.path, sha256=self.file_sha256, size_bytes=0)
        return self


class XmlSourceOutcome(Record):
    record_type: Literal["xml_source_outcome"] = "xml_source_outcome"
    occurrence_id: NonBlank
    ordinal: int = Field(ge=1)
    scope: Literal["page", "stream"] = "page"
    status: Literal["record", "excluded", "failed"]
    source_ref: SourceXmlRef
    page_id: int | None = Field(default=None, gt=0)
    source_revision_id: int | None = Field(default=None, gt=0)
    title: str | None = None
    namespace: int | None = None
    record: JsonlSourceRecord | None = None
    reason: NonBlank | None = None
    message: str | None = Field(default=None, max_length=1200)
    terminal: bool = False

    @model_validator(mode="after")
    def coherent(self) -> Self:
        expected = identity.stable_id(
            "source-occurrence",
            {
                "snapshot_id": self.source_ref.snapshot_id,
                "scope": self.scope,
                "ordinal": self.ordinal,
            },
        )
        if self.occurrence_id != expected:
            raise ValueError("occurrence ID differs from snapshot/scope/ordinal")
        if (self.status == "record") != (self.record is not None):
            raise ValueError("only record outcomes contain a source record")
        if self.status != "record" and self.reason is None:
            raise ValueError("excluded/failed outcomes require an explicit reason")
        if self.terminal and self.status != "failed":
            raise ValueError("only failed outcomes can terminate a stream")
        if self.scope == "stream":
            if not self.terminal or self.source_ref.page_ordinal is not None:
                raise ValueError("stream outcomes must be terminal errors without page ordinals")
        elif self.source_ref.page_ordinal != self.ordinal:
            raise ValueError("page outcome ordinal differs from source reference")
        if self.record is not None:
            revision = self.record.revision
            if (
                self.scope != "page"
                or self.page_id != revision.page_id
                or self.source_revision_id != revision.source_revision_id
                or self.title != revision.title
                or self.namespace != revision.namespace
            ):
                raise ValueError("outcome identity differs from its source record")
        return self


class _StopXml(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass
class _Page:
    start: int
    ordinal: int
    values: dict[str, str] = field(default_factory=dict)
    texts: list[str] = field(default_factory=list)
    text_bytes: int = 0
    text_seen: bool = False
    text_attributes: dict[str, str] = field(default_factory=dict)
    redirected: bool = False
    revision_deleted: bool = False
    revisions: int = 0
    main_slots: int = 0
    failure: tuple[str, str] | None = None

    def fail(self, reason: str, message: str) -> None:
        if self.failure is None:
            self.failure = (reason, message)
            self.texts.clear()


def _split_name(name: str) -> tuple[str, str]:
    if _SEPARATOR in name:
        namespace, local = name.rsplit(_SEPARATOR, 1)
        return namespace, local
    return "", name


def _positive(value: str | None) -> int | None:
    if value is None or not _DECIMAL.fullmatch(value) or len(value) > 20:
        return None
    number = int(value)
    return number if 0 < number <= 2**63 - 1 else None


class _XmlParser:
    def __init__(self, source: XmlSource, item: DumpFile) -> None:
        self.source = source
        self.item = item
        self.policy = source.policy
        self.parser = expat.ParserCreate(namespace_separator=_SEPARATOR)
        self.parser.StartElementHandler = self.start
        self.parser.EndElementHandler = self.end
        self.parser.CharacterDataHandler = self.characters
        self.parser.StartDoctypeDeclHandler = self.doctype
        self.parser.ExternalEntityRefHandler = self.external_entity
        self.parser.EntityDeclHandler = self.entity
        self.parser.XmlDeclHandler = self.xml_declaration
        self.stack: list[str] = []
        self.namespace = ""
        self.page: _Page | None = None
        self.page_count = 0
        self.queue: deque[XmlSourceOutcome] = deque()
        self.siteinfo: dict[str, str] = {}
        self.siteinfo_start: int | None = None
        self.siteinfo_done = False
        self.root_closed = False
        self.capture: str | None = None
        self.capture_depth = 0
        self.capture_bytes = 0
        self.capture_parts: list[str] = []
        self.main_slot_depth: int | None = None
        self.fed_bytes = 0

    def xml_declaration(self, version: str, encoding: str | None, standalone: int) -> None:
        if version != "1.0" or (encoding and encoding.lower().replace("-", "") != "utf8"):
            raise _StopXml("xml_encoding", "only XML 1.0 UTF-8 dump input is supported")

    def doctype(self, name: str, sysid: str | None, pubid: str | None, subset: int) -> None:
        raise _StopXml("forbidden_dtd", "DTD declarations are not allowed in dump inputs")

    def external_entity(
        self,
        context: str,
        base: str | None,
        system: str | None,
        public: str | None,
    ) -> int:
        raise _StopXml("forbidden_entity", "external entities are not allowed in dump inputs")

    def entity(
        self,
        name: str,
        parameter: int,
        value: str | None,
        base: str | None,
        system: str | None,
        public: str | None,
        notation: str | None,
    ) -> None:
        raise _StopXml("forbidden_entity", "entity declarations are not allowed in dump inputs")

    def _capture(self, key: str) -> None:
        if self.capture is not None:
            raise _StopXml("nested_field", "nested XML inside a scalar dump field")
        self.capture = key
        self.capture_depth = len(self.stack)
        self.capture_bytes = 0
        self.capture_parts = []
        existing = self.siteinfo if self.page is None else self.page.values
        if key in existing and self.page is not None:
            self.page.fail("duplicate_field", f"duplicate scalar field: {key}")
        elif key in existing:
            raise _StopXml("duplicate_siteinfo", f"duplicate siteinfo field: {key}")

    def _check_record_size(self, position: int) -> None:
        if self.page is not None and position - self.page.start > self.policy.max_record_bytes:
            self.page.fail("record_too_large", "page exceeds max_record_bytes")
        if (
            self.siteinfo_start is not None
            and not self.siteinfo_done
            and position - self.siteinfo_start > self.policy.max_siteinfo_bytes
        ):
            raise _StopXml("siteinfo_too_large", "siteinfo exceeds max_siteinfo_bytes")

    def start(self, name: str, attrs: dict[str, str]) -> None:
        namespace, local = _split_name(name)
        self._check_record_size(self.parser.CurrentByteIndex)
        if (
            self.stack == ["mediawiki"]
            and local == "page"
            and namespace == self.namespace
            and self.siteinfo_done
        ):
            # A recognized page start is a source occurrence even when its
            # attributes immediately violate a bound. Do not relabel that
            # partial page as an unrelated stream-level error.
            self.page_count += 1
            self.page = _Page(start=self.parser.CurrentByteIndex, ordinal=self.page_count)
        if len(self.stack) >= self.policy.max_depth:
            raise _StopXml("xml_depth_limit", "XML nesting exceeds max_depth")
        if (
            len(attrs) > self.policy.max_attributes
            or sum(
                len(key.encode("utf-8")) + len(value.encode("utf-8"))
                for key, value in attrs.items()
            )
            > self.policy.max_attribute_bytes
        ):
            raise _StopXml("xml_attribute_limit", "XML attributes exceed the configured limit")
        if self.capture is not None:
            raise _StopXml("nested_field", "nested XML inside a scalar dump field")
        if not self.stack:
            if local != "mediawiki":
                raise _StopXml("xml_root", "expected a complete mediawiki XML document")
            if namespace not in EXPORT_NAMESPACES and not (
                namespace == "" and self.policy.allow_no_namespace
            ):
                raise _StopXml("xml_namespace", "unsupported MediaWiki export namespace")
            if attrs.get(f"{XML_NAMESPACE}{_SEPARATOR}lang") != self.source.language:
                raise _StopXml(
                    "language_mismatch", "root xml:lang differs from configured language"
                )
            if namespace and attrs.get("version") != namespace.rstrip("/").rsplit("-", 1)[-1]:
                raise _StopXml("xml_version", "export namespace and version attribute differ")
            self.namespace = namespace
        elif namespace != self.namespace:
            raise _StopXml("xml_namespace", "foreign XML namespace within the dump")
        self.stack.append(local)
        path = tuple(self.stack)
        if len(path) == 2 and path[1] not in {"siteinfo", "page"}:
            raise _StopXml(
                "xml_structure", "mediawiki root permits only siteinfo and page children"
            )
        if local == "page" and path != ("mediawiki", "page"):
            raise _StopXml("xml_structure", "page must be a direct child of mediawiki")
        if path == ("mediawiki", "siteinfo"):
            if self.siteinfo_start is not None or self.page_count:
                raise _StopXml("siteinfo_order", "siteinfo must occur once, before pages")
            self.siteinfo_start = self.parser.CurrentByteIndex
        elif path in {("mediawiki", "siteinfo", "dbname"), ("mediawiki", "siteinfo", "base")}:
            self._capture(local)
        elif path == ("mediawiki", "page"):
            if not self.siteinfo_done:
                raise _StopXml("missing_siteinfo", "pages require validated siteinfo first")
            assert self.page is not None
        elif path[:2] == ("mediawiki", "page"):
            self._page_start(path, attrs)

    def _page_start(self, path: tuple[str, ...], attrs: dict[str, str]) -> None:
        page = self.page
        assert page is not None
        relative = path[2:]
        if len(relative) == 1 and relative[0] in {"title", "ns", "id"}:
            self._capture(f"page_{relative[0]}")
        elif relative == ("redirect",):
            page.redirected = True
        elif relative == ("revision",):
            page.revisions += 1
            page.revision_deleted = "deleted" in attrs
            if page.revisions > 1:
                page.fail("multiple_revisions", "history dumps are unsupported; use a current dump")
        elif (
            len(relative) == 2
            and relative[0] == "revision"
            and relative[1] in {"id", "timestamp", "model", "format", "sha1"}
        ):
            self._capture(f"revision_{relative[1]}")
        elif relative == ("revision", "slots", "slot") and attrs.get("role") == "main":
            page.main_slots += 1
            self.main_slot_depth = len(path)
            if page.main_slots > 1:
                page.fail("multiple_main_slots", "revision has multiple main slots")
        elif (
            len(relative) == 4
            and relative[:3] == ("revision", "slots", "slot")
            and self.main_slot_depth is not None
            and relative[-1] in {"model", "format", "sha1"}
        ):
            self._capture(f"revision_{relative[-1]}")
        elif relative == ("revision", "text") or (
            relative == ("revision", "slots", "slot", "text") and self.main_slot_depth is not None
        ):
            if page.text_seen:
                page.fail("multiple_texts", "revision has multiple primary text fields")
            page.text_seen = True
            page.text_attributes = attrs
            self.capture = "text"
            self.capture_depth = len(path)
            self.capture_bytes = 0

    def characters(self, value: str) -> None:
        self._check_record_size(self.parser.CurrentByteIndex)
        if self.capture is None:
            if self.stack == ["mediawiki"] and value.strip():
                raise _StopXml("xml_structure", "unexpected text outside a page or siteinfo")
            return
        size = len(value.encode("utf-8"))
        self.capture_bytes += size
        if self.capture == "text":
            page = self.page
            assert page is not None
            page.text_bytes += size
            if page.text_bytes > self.policy.max_text_bytes:
                page.fail("text_too_large", "decoded wikitext exceeds max_text_bytes")
            if page.failure is None:
                page.texts.append(value)
        elif self.capture_bytes > self.policy.max_metadata_bytes:
            if self.page is None:
                raise _StopXml("metadata_too_large", "siteinfo field exceeds max_metadata_bytes")
            self.page.fail("metadata_too_large", "page field exceeds max_metadata_bytes")
            self.capture_parts.clear()
        elif self.page is None or self.page.failure is None:
            self.capture_parts.append(value)

    def _end_offset(self) -> int:
        context = self.parser.GetInputContext() or b""
        # Expat points at the closing '<' for a normal end tag and just after a
        # self-closing element. Only the first case needs its tag length added.
        if context.startswith(b"</"):
            closing = context.find(b">")
            # A self-closing <page/> immediately followed by </mediawiki> has
            # CurrentByteIndex at the latter tag, which belongs to its parent.
            closing_local = context[2:closing].strip().rsplit(b":", 1)[-1]
            if closing >= 0 and self.stack and closing_local == self.stack[-1].encode("utf-8"):
                return self.parser.CurrentByteIndex + closing + 1
        return self.parser.CurrentByteIndex

    def end(self, name: str) -> None:
        self._check_record_size(self._end_offset())
        path = tuple(self.stack)
        if self.capture is not None and self.capture_depth == len(path):
            if self.capture != "text":
                destination = self.siteinfo if self.page is None else self.page.values
                if self.page is None or self.page.failure is None:
                    destination[self.capture] = "".join(self.capture_parts)
            self.capture = None
            self.capture_parts.clear()
        if path == ("mediawiki", "siteinfo"):
            if self.siteinfo.get("dbname") != self.source.wiki:
                raise _StopXml("wiki_mismatch", "siteinfo dbname differs from configured wiki")
            site_base = urlsplit(self.siteinfo.get("base", ""))
            configured = urlsplit(self.source.base_url)
            if (
                site_base.scheme not in {"http", "https"}
                or site_base.hostname != configured.hostname
                or site_base.port != configured.port
                or site_base.username is not None
                or site_base.password is not None
            ):
                raise _StopXml("site_mismatch", "siteinfo base differs from the configured site")
            self.siteinfo_done = True
        elif path == ("mediawiki", "page"):
            self.queue.append(self.finish_page(self._end_offset()))
            self.page = None
        elif path == ("mediawiki",):
            if not self.siteinfo_done:
                raise _StopXml("missing_siteinfo", "document lacks validated siteinfo")
            self.root_closed = True
        if self.main_slot_depth == len(path):
            self.main_slot_depth = None
        self.stack.pop()

    def _outcome(
        self,
        *,
        status: Literal["record", "excluded", "failed"],
        end: int,
        reason: str | None = None,
        message: str | None = None,
        record: JsonlSourceRecord | None = None,
        terminal: bool = False,
    ) -> XmlSourceOutcome:
        page = self.page
        scope: Literal["page", "stream"] = "page" if page is not None else "stream"
        ordinal = page.ordinal if page else self.page_count + 1
        start = page.start if page else min(self.parser.CurrentByteIndex, end)
        values = page.values if page else {}
        namespace_text = values.get("page_ns", "")
        namespace = (
            int(namespace_text)
            if len(namespace_text) < 20 and _SIGNED_DECIMAL.fullmatch(namespace_text)
            else None
        )
        snapshot = self.item.snapshot
        return XmlSourceOutcome(
            occurrence_id=identity.stable_id(
                "source-occurrence",
                {"snapshot_id": snapshot.snapshot_id, "scope": scope, "ordinal": ordinal},
            ),
            ordinal=ordinal,
            scope=scope,
            status=status,
            source_ref=SourceXmlRef(
                snapshot_id=snapshot.snapshot_id,
                path=snapshot.dump.path,
                file_sha256=snapshot.dump.sha256,
                page_ordinal=page.ordinal if page else None,
                decompressed_start=max(0, start),
                decompressed_end=max(start, end),
            ),
            page_id=_positive(values.get("page_id")),
            source_revision_id=_positive(values.get("revision_id")),
            title=values.get("page_title"),
            namespace=namespace,
            record=record,
            reason=reason,
            message=message[:1200] if message else message,
            terminal=terminal,
        )

    def finish_page(self, end: int) -> XmlSourceOutcome:
        page = self.page
        assert page is not None
        if page.failure is not None:
            return self._outcome(
                status="failed", end=end, reason=page.failure[0], message=page.failure[1]
            )
        values = page.values
        page_id = _positive(values.get("page_id"))
        title = values.get("page_title", "")
        namespace_text = values.get("page_ns", "")
        if (
            page_id is None
            or not title.strip()
            or len(namespace_text) >= 20
            or not _SIGNED_DECIMAL.fullmatch(namespace_text)
        ):
            return self._outcome(
                status="failed",
                end=end,
                reason="invalid_page_identity",
                message="page requires a positive ID, nonempty title and namespace",
            )
        namespace = int(namespace_text)
        if namespace not in self.policy.namespaces:
            return self._outcome(status="excluded", end=end, reason="namespace_excluded")
        if page.redirected and not self.policy.include_redirects:
            return self._outcome(status="excluded", end=end, reason="redirect_excluded")
        if page.revisions != 1:
            return self._outcome(status="failed", end=end, reason="missing_revision")
        if page.revision_deleted or "deleted" in page.text_attributes:
            return self._outcome(status="excluded", end=end, reason="deleted_text")
        model = values.get("revision_model", "wikitext")
        if model not in self.policy.content_models:
            return self._outcome(
                status="excluded",
                end=end,
                reason="content_model_excluded",
                message=f"content model: {model}",
            )
        if values.get("revision_format", "text/x-wiki") != "text/x-wiki":
            return self._outcome(status="failed", end=end, reason="content_format_mismatch")
        if not page.text_seen:
            return self._outcome(status="failed", end=end, reason="missing_text")
        text = "".join(page.texts)
        declared_bytes = page.text_attributes.get("bytes")
        if declared_bytes is not None and (
            len(declared_bytes) > 20
            or not _DECIMAL.fullmatch(declared_bytes)
            or int(declared_bytes) != page.text_bytes
        ):
            return self._outcome(
                status="failed",
                end=end,
                reason="text_bytes_mismatch",
                message="text bytes differ; stub dumps are not content inputs",
            )
        declared_sha1 = values.get("revision_sha1", "")
        if declared_sha1 and (
            not _SHA1_BASE36.fullmatch(declared_sha1)
            or int(declared_sha1, 36) != int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)
        ):
            return self._outcome(status="failed", end=end, reason="text_sha1_mismatch")
        source_revision_id = _positive(values.get("revision_id"))
        try:
            if source_revision_id is None:
                raise ValueError("revision ID must be a positive integer")
            timestamp = datetime.fromisoformat(values.get("revision_timestamp", ""))
            document_id = identity.document_id(self.source.wiki, page_id)
            sha256 = identity.sha256_text(text)
            revision = SourceRevision(
                document_id=document_id,
                revision_id=identity.revision_id(document_id, source_revision_id, sha256),
                wiki=self.source.wiki,
                page_id=page_id,
                source_revision_id=source_revision_id,
                content_sha256=sha256,
                timestamp=timestamp,
                source_url=f"{self.source.base_url}/w/index.php?oldid={source_revision_id}",
                title=title,
                language=self.source.language,
                namespace=namespace,
                is_redirect=page.redirected,
            )
            record = JsonlSourceRecord(
                revision=revision,
                text=text,
                attribution=SourceAttribution(
                    attribution=self.policy.attribution,
                    license=self.policy.license,
                    license_url=self.policy.license_url,
                    history_url=(
                        f"{self.source.base_url}/w/index.php?title="
                        f"{quote(title.replace(' ', '_'), safe='')}&action=history"
                    ),
                    modifications="None: XML-decoded main-slot wikitext; XML newline normalization applies.",
                ),
            )
        except ValueError as error:
            return self._outcome(
                status="failed", end=end, reason="invalid_revision", message=str(error)
            )
        return self._outcome(status="record", end=end, record=record)

    def terminal(self, reason: str, message: str) -> XmlSourceOutcome:
        # Terminal references describe the consumed prefix through the error
        # position, not all bytes read ahead into the bounded parser buffer.
        end = min(self.fed_bytes, self.parser.CurrentByteIndex + 1)
        return self._outcome(
            status="failed", end=end, reason=reason, message=message, terminal=True
        )

    def feed(self, chunk: bytes) -> None:
        if self.fed_bytes == 0 and (
            chunk.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00", b"\x00<", b"<\x00"))
        ):
            raise _StopXml("xml_encoding", "only UTF-8 encoded XML is supported")
        self.fed_bytes += len(chunk)
        if (
            self.policy.max_total_decompressed_bytes is not None
            and self.fed_bytes > self.policy.max_total_decompressed_bytes
        ):
            raise _StopXml("decompressed_limit", "input exceeds max_total_decompressed_bytes")
        self.parser.Parse(chunk, False)
        self._check_record_size(self.parser.CurrentByteIndex)
        if self.fed_bytes - self.parser.CurrentByteIndex > self.policy.max_xml_token_bytes:
            raise _StopXml("xml_token_limit", "unfinished XML token exceeds max_xml_token_bytes")


def _decoded_chunks(
    stream: BinaryIO,
    item: DumpFile,
    chunk_bytes: int,
    signature: tuple[int, int, int, int, int],
) -> Iterator[bytes]:
    digest = hashlib.sha256()

    def read() -> bytes:
        if file_signature(stream) != signature:
            raise _StopXml("source_changed", "source file changed after checksum verification")
        data = stream.read(chunk_bytes)
        digest.update(data)
        if file_signature(stream) != signature:
            raise _StopXml("source_changed", "source file changed during ingestion")
        return data

    if item.compression == "none":
        while chunk := read():
            yield chunk
    else:
        decompressor: bz2.BZ2Decompressor | None = None
        pending = b""
        saw_stream = False
        while True:
            if decompressor is None:
                if not pending:
                    pending = read()
                if not pending:
                    if not saw_stream:
                        raise EOFError("empty bzip2 source")
                    break
                decompressor = bz2.BZ2Decompressor()
            if decompressor.needs_input:
                if not pending:
                    pending = read()
                if not pending:
                    raise EOFError("truncated bzip2 stream")
                output = decompressor.decompress(pending, max_length=chunk_bytes)
                pending = b""
            else:
                output = decompressor.decompress(b"", max_length=chunk_bytes)
            if output:
                yield output
            if decompressor.eof:
                pending = decompressor.unused_data
                decompressor = None
                saw_stream = True
    if digest.hexdigest() != item.snapshot.dump.sha256:
        raise _StopXml("source_changed", "source checksum changed during ingestion")
    # The ingestion digest only covers bytes as they were read. A same-size
    # rewrite behind the cursor can leave that digest unchanged, even without
    # Python buffering (bzip2 also retains input internally). Timestamps are an
    # early warning, not proof of unchanged content. Rehash the same unbuffered
    # descriptor before permitting successful exhaustion of this generator.
    try:
        final_signature = verify_open_file(stream, item.snapshot.dump)
    except SourceFormatError as error:
        raise _StopXml("source_changed", f"source changed before completion: {error}") from error
    if final_signature != signature:
        raise _StopXml("source_changed", "source file changed before completion")


class XmlSource:
    """A source-protocol adapter with a richer accounting iterator for recovery."""

    def __init__(
        self,
        root: str | Path,
        *,
        wiki: str,
        language: str,
        base_url: str,
        policy: XmlReadPolicy | None = None,
    ) -> None:
        self.root = Path(root)
        # Validate values through ordinary contracts rather than accepting silent
        # trimming or using an arbitrary siteinfo URL to redirect source links.
        identity.document_id(wiki, 1)
        if not language or language.strip() != language:
            raise ValueError("language must be nonempty without surrounding whitespace")
        self.wiki = wiki
        self.language = language
        self.base_url = validate_base_url(base_url)
        self.policy = policy or XmlReadPolicy()

    def iter_outcomes(self, item: DumpFile) -> Iterator[XmlSourceOutcome]:
        if item.snapshot.wiki != self.wiki:
            raise SourceFormatError("snapshot wiki differs from source wiki")
        path = resolve_source_path(self.root, item.snapshot.dump)
        parser = _XmlParser(self, item)
        with path.open("rb", buffering=0) as stream:
            signature = verify_open_file(stream, item.snapshot.dump)
            try:
                for chunk in _decoded_chunks(stream, item, self.policy.read_chunk_bytes, signature):
                    parser.feed(chunk)
                    while parser.queue:
                        yield parser.queue.popleft()
                parser.parser.Parse(b"", True)
                while parser.queue:
                    yield parser.queue.popleft()
                if not parser.root_closed:
                    raise _StopXml("incomplete_document", "input did not close its mediawiki root")
                if (
                    item.expected_page_count is not None
                    and parser.page_count != item.expected_page_count
                ):
                    raise _StopXml(
                        "page_count_mismatch",
                        f"expected {item.expected_page_count} pages; read {parser.page_count}",
                    )
            except (_StopXml, expat.ExpatError, OSError, EOFError, ValueError) as error:
                # Completed pages from this same chunk remain accounted for even
                # when a later byte in the chunk is malformed.
                while parser.queue:
                    yield parser.queue.popleft()
                if isinstance(error, _StopXml):
                    reason = error.reason
                elif isinstance(error, expat.ExpatError):
                    reason = "malformed_xml"
                elif isinstance(error, (OSError, EOFError)):
                    reason = (
                        "compressed_stream_error" if item.compression == "bz2" else "read_error"
                    )
                else:
                    reason = "invalid_xml_metadata"
                yield parser.terminal(reason, str(error))

    def iter_revisions(self, snapshot: SourceSnapshot) -> Iterator[SourceItem]:
        """Source protocol: deliberate exclusions skip, any failure raises.

        Production ingestion uses iter_outcomes so every excluded/failed source
        occurrence can be durably recorded, including duplicate source pages.
        """
        item = DumpFile(
            snapshot=snapshot,
            compression="bz2" if snapshot.dump.media_type == "application/x-bzip2" else "none",
        )
        for outcome in self.iter_outcomes(item):
            if outcome.status == "failed":
                raise SourceFormatError(
                    f"XML source {outcome.scope} {outcome.ordinal}: {outcome.reason}: {outcome.message}"
                )
            if outcome.record is not None:
                yield outcome.record.to_source_item()
