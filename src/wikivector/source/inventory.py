"""Pinned XML input inventories and multistream index planning metadata.

An inventory names complete, independently valid XML documents. A Wikimedia
multistream file is one such document after sequential bzip2 decompression;
individual compressed offsets are *not* standalone XML work units.
"""

from __future__ import annotations

import bz2
import hashlib
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, ClassVar, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from wikivector.contracts import (
    ArtifactRef,
    ContentRecord,
    NonBlank,
    Record,
    SourceSnapshot,
)
from wikivector.source.fixtures import SourceFormatError

HASH_CHUNK_BYTES = 1024 * 1024


def validate_base_url(value: str) -> str:
    """The configured origin is used for exact revision and history URLs."""
    parts = urlsplit(value)
    # Accessing .port validates malformed/out-of-range ports at configuration
    # time rather than during an otherwise valid source read.
    _ = parts.port
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path not in {"", "/"}
        or parts.query
        or parts.fragment
        or value != value.rstrip("/")
    ):
        raise ValueError("base_url must be an HTTP(S) origin without a trailing slash")
    return value


class DumpFile(Record):
    """One complete XML file (possibly concatenated bzip2 streams)."""

    record_type: Literal["dump_file"] = "dump_file"
    snapshot: SourceSnapshot
    compression: Literal["none", "bz2"]
    source_url: NonBlank | None = None
    expected_page_count: int | None = Field(default=None, ge=0)

    @field_validator("source_url")
    @classmethod
    def http_url(cls, value: str | None) -> str | None:
        if value is not None:
            parts = urlsplit(value)
            if (
                parts.scheme not in {"http", "https"}
                or not parts.hostname
                or parts.username is not None
                or parts.password is not None
                or parts.fragment
            ):
                raise ValueError("source_url must be an absolute HTTP(S) URL")
        return value

    @model_validator(mode="after")
    def media_type_matches(self) -> Self:
        expected = "application/x-bzip2" if self.compression == "bz2" else "application/xml"
        if self.snapshot.dump.media_type != expected:
            raise ValueError("dump media type differs from declared compression")
        return self


class DumpInventory(ContentRecord):
    record_type: Literal["dump_inventory"] = "dump_inventory"
    inventory_id: NonBlank
    wiki: NonBlank
    language: NonBlank
    base_url: NonBlank
    name: NonBlank
    files: tuple[DumpFile, ...] = Field(min_length=1)
    _id_field: ClassVar[str] = "inventory_id"
    _id_kind: ClassVar[str] = "dump-inventory"

    _base_url = field_validator("base_url")(validate_base_url)

    @model_validator(mode="after")
    def unique_files(self) -> Self:
        paths = [item.snapshot.dump.path for item in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("dump inventory contains duplicate paths")
        if paths != sorted(paths):
            raise ValueError("dump inventory files must be sorted by relative path")
        if any(item.snapshot.wiki != self.wiki for item in self.files):
            raise ValueError("snapshot wiki differs from inventory wiki")
        if self.wiki.strip() != self.wiki or self.language.strip() != self.language:
            raise ValueError("wiki and language must not have surrounding whitespace")
        return self


def resolve_source_path(root: str | Path, artifact: ArtifactRef) -> Path:
    source_root = Path(root).resolve()
    path = (source_root / artifact.path).resolve()
    if not path.is_relative_to(source_root):
        raise SourceFormatError("source artifact resolves outside the source root")
    if not path.is_file():
        raise SourceFormatError("source artifact is not a regular file")
    return path


def file_signature(stream: BinaryIO) -> tuple[int, int, int, int, int]:
    stat = os.fstat(stream.fileno())
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def verify_open_file(stream: BinaryIO, artifact: ArtifactRef) -> tuple[int, int, int, int, int]:
    """Hash before the first record, retaining the same open descriptor for parsing."""
    before = file_signature(stream)
    if before[2] != artifact.size_bytes:
        raise SourceFormatError("source artifact size differs from inventory")
    digest = hashlib.sha256()
    stream.seek(0)
    for block in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
        digest.update(block)
    if file_signature(stream) != before:
        raise SourceFormatError("source artifact changed while verifying its checksum")
    if digest.hexdigest() != artifact.sha256:
        raise SourceFormatError("source artifact checksum differs from inventory")
    stream.seek(0)
    return before


def inventory_files(
    root: str | Path,
    paths: Sequence[str | Path],
    *,
    wiki: str,
    language: str,
    base_url: str,
    name: str,
    source_urls: Mapping[str, str] | None = None,
    expected_page_counts: Mapping[str, int] | None = None,
) -> DumpInventory:
    """Pin local XML inputs, hashing them in bounded chunks; never fetch anything."""
    files: list[DumpFile] = []
    names = [str(path) for path in paths]
    if len(set(names)) != len(names):
        raise ValueError("duplicate source paths")
    for relative in sorted(names):
        # ArtifactRef performs clean-relative-path validation before resolution.
        stub = ArtifactRef(path=relative, sha256="0" * 64, size_bytes=0)
        path = resolve_source_path(root, stub)
        compression: Literal["none", "bz2"] = "bz2" if path.suffix == ".bz2" else "none"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            before = file_signature(stream)
            for block in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
                digest.update(block)
            if before != file_signature(stream):
                raise SourceFormatError("source artifact changed while creating inventory")
        artifact = ArtifactRef(
            path=relative,
            sha256=digest.hexdigest(),
            size_bytes=before[2],
            media_type="application/x-bzip2" if compression == "bz2" else "application/xml",
        )
        files.append(
            DumpFile(
                snapshot=SourceSnapshot.create(wiki=wiki, name=f"{name}/{relative}", dump=artifact),
                compression=compression,
                source_url=(source_urls or {}).get(relative),
                expected_page_count=(expected_page_counts or {}).get(relative),
            )
        )
    unknown_urls = set(source_urls or {}) - set(names)
    unknown_counts = set(expected_page_counts or {}) - set(names)
    if unknown_urls or unknown_counts:
        raise ValueError("source metadata refers to a path outside the inventory")
    return DumpInventory.create(
        wiki=wiki, language=language, base_url=base_url, name=name, files=tuple(files)
    )


def verify_inventory(root: str | Path, inventory: DumpInventory) -> None:
    for item in inventory.files:
        with resolve_source_path(root, item.snapshot.dump).open("rb") as stream:
            verify_open_file(stream, item.snapshot.dump)


class MultistreamIndexPage(Record):
    """Index text is retained verbatim (Wikimedia may XML-escape its titles)."""

    page_id: int = Field(gt=0)
    title: NonBlank


class MultistreamIndexUnit(Record):
    """One compressed offset, a planning group rather than runnable XML."""

    record_type: Literal["multistream_index_unit"] = "multistream_index_unit"
    compressed_start: int = Field(ge=0)
    compressed_end: int | None = Field(default=None, gt=0)
    pages: tuple[MultistreamIndexPage, ...] = Field(min_length=1)
    standalone_xml: Literal[False] = False

    @model_validator(mode="after")
    def valid_extent(self) -> Self:
        if self.compressed_end is not None and self.compressed_end <= self.compressed_start:
            raise ValueError("compressed stream end must follow its start")
        ids = [page.page_id for page in self.pages]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate page ID within one multistream offset")
        return self


def iter_multistream_units(
    path: str | Path,
    *,
    compressed_size: int | None = None,
    max_line_bytes: int = 16 * 1024,
    max_pages_per_unit: int = 10_000,
) -> Iterator[MultistreamIndexUnit]:
    """Group all adjacent index rows sharing an offset, once, with bounded memory.

    The caller pins/checksums the index separately if using this metadata in a
    future parallel scheduler. Phase 6 ingestion always reads the complete XML.
    """
    if max_line_bytes < 1 or max_pages_per_unit < 1:
        raise ValueError("index limits must be positive")
    if compressed_size is not None and compressed_size < 1:
        raise ValueError("compressed_size must be positive")
    source = Path(path)
    offset: int | None = None
    pages: list[MultistreamIndexPage] = []
    stream = bz2.BZ2File(source, "rb") if source.suffix == ".bz2" else source.open("rb")
    with stream:
        line_number = 0
        while raw := stream.readline(max_line_bytes + 1):
            line_number += 1
            if len(raw) > max_line_bytes:
                raise SourceFormatError(f"multistream index line {line_number} exceeds limit")
            try:
                offset_text, page_text, title = raw.decode("utf-8").rstrip("\r\n").split(":", 2)
                if not offset_text.isascii() or not offset_text.isdecimal():
                    raise ValueError("invalid compressed offset")
                if not page_text.isascii() or not page_text.isdecimal():
                    raise ValueError("invalid page ID")
                next_offset = int(offset_text)
                page = MultistreamIndexPage(page_id=int(page_text), title=title)
                if compressed_size is not None and next_offset >= compressed_size:
                    raise ValueError("compressed offset outside source file")
                if offset is not None and next_offset < offset:
                    raise ValueError("multistream offsets must be monotone")
                if offset is not None and next_offset != offset:
                    yield MultistreamIndexUnit(
                        compressed_start=offset, compressed_end=next_offset, pages=tuple(pages)
                    )
                    pages.clear()
                offset = next_offset
                if len(pages) >= max_pages_per_unit:
                    raise ValueError("pages sharing one compressed offset exceed limit")
                if any(previous.page_id == page.page_id for previous in pages):
                    raise ValueError("duplicate page ID within one multistream offset")
                pages.append(page)
            except (ValueError, UnicodeError) as error:
                raise SourceFormatError(
                    f"invalid multistream index line {line_number}: {error}"
                ) from error
    if offset is not None:
        yield MultistreamIndexUnit(
            compressed_start=offset, compressed_end=compressed_size, pages=tuple(pages)
        )
