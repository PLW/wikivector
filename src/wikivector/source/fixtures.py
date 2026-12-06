"""A bounded, verified JSONL source adapter for fixtures and small snapshots.

This adapter uses explicit configured byte/record budgets, verifies the complete artifact,
and validates every row before yielding anything. The later XML reader will
provide the large streaming source. Snapshot membership is not revision identity.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from wikivector.contracts import ArtifactRef, NonBlank, Record, SourceRevision, SourceSnapshot
from wikivector.identity import sha256_text
from wikivector.protocols import SourceItem
from wikivector.resources import runtime_limits

MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_LINE_BYTES = 4 * 1024 * 1024
MAX_REVISIONS = 10_000


class SourceFormatError(ValueError):
    """The source artifact or one of its records violates the declared snapshot."""


class SourceAttribution(Record):
    attribution: NonBlank
    license: NonBlank
    license_url: NonBlank
    history_url: NonBlank | None = None
    modifications: NonBlank = "None: original decoded wikitext."


class JsonlSourceRecord(Record):
    record_type: Literal["jsonl_source_revision"] = "jsonl_source_revision"
    revision: SourceRevision
    text: str
    attribution: SourceAttribution | None = None

    @model_validator(mode="after")
    def check_source(self) -> Self:
        if sha256_text(self.text) != self.revision.content_sha256:
            raise ValueError("source text does not match revision SHA-256")
        return self

    def to_source_item(self) -> SourceItem:
        return SourceItem(revision=self.revision, text=self.text)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SourceFormatError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise SourceFormatError(f"nonfinite JSON value: {value}")


def _read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise SourceFormatError(f"JSONL source exceeds the {limit} byte adapter limit")
    return data


def snapshot_for_jsonl(path: str | Path, *, wiki: str, name: str) -> SourceSnapshot:
    """Pin a small source file. Move the snapshot and its named file together."""
    source = Path(path)
    data = _read_bounded(source, runtime_limits().source_jsonl_bytes)
    return SourceSnapshot.create(
        wiki=wiki,
        name=name,
        dump=ArtifactRef(
            path=source.name,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            media_type="application/x-ndjson",
        ),
    )


class JsonlSource:
    """One revision per document in one pinned, bounded JSONL snapshot.

    The root and snapshot-relative artifact path identify the file. Duplicate pages
    are rejected, including identical duplicate revisions. Empty files are valid
    empty snapshots; blank lines, duplicate keys, nonfinite JSON, invalid UTF-8,
    unknown fields, foreign wiki records, and text/hash mismatches are errors.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def iter_records(self, snapshot: SourceSnapshot) -> Iterator[JsonlSourceRecord]:
        limits = runtime_limits()
        if snapshot.dump.media_type != "application/x-ndjson":
            raise SourceFormatError("JSONL snapshot media_type must be application/x-ndjson")
        if snapshot.dump.size_bytes > limits.source_jsonl_bytes:
            raise SourceFormatError(
                f"snapshot exceeds the {limits.source_jsonl_bytes:,}-byte JSONL adapter limit"
            )
        root = self.root.resolve()
        path = (root / snapshot.dump.path).resolve()
        if not path.is_relative_to(root):
            raise SourceFormatError("snapshot path resolves outside the source root")
        data = _read_bounded(path, limits.source_jsonl_bytes)
        if len(data) != snapshot.dump.size_bytes:
            raise SourceFormatError("source artifact size differs from snapshot")
        if hashlib.sha256(data).hexdigest() != snapshot.dump.sha256:
            raise SourceFormatError("source artifact checksum differs from snapshot")
        # Split only on LF. splitlines() would silently treat Unicode separators
        # within malformed source data as record boundaries.
        lines = data.split(b"\n")
        if lines[-1] == b"":
            lines.pop()
        if len(lines) > limits.source_revisions:
            raise SourceFormatError(
                f"snapshot exceeds the {limits.source_revisions:,}-revision adapter limit"
            )
        records: list[JsonlSourceRecord] = []
        documents: set[str] = set()
        for number, line in enumerate(lines, start=1):
            try:
                if not line.strip():
                    raise SourceFormatError("blank JSONL records are not permitted")
                if len(line) > limits.source_line_bytes:
                    raise SourceFormatError(
                        f"JSONL record exceeds the {limits.source_line_bytes:,}-byte line limit"
                    )
                decoded = line.decode("utf-8", errors="strict")
                # Parse once for duplicate-key/nonfinite checks, then use JSON
                # schema validation so datetimes retain strict JSON semantics.
                json.loads(
                    decoded, object_pairs_hook=_unique_object, parse_constant=_reject_constant
                )
                record = JsonlSourceRecord.model_validate_json(decoded)
                if record.revision.wiki != snapshot.wiki:
                    raise SourceFormatError("source revision wiki differs from snapshot wiki")
                if record.revision.document_id in documents:
                    raise SourceFormatError("duplicate document in snapshot")
                documents.add(record.revision.document_id)
                records.append(record)
            except (ValueError, UnicodeError) as error:
                raise SourceFormatError(
                    f"invalid source record at line {number}: {error}"
                ) from error
        yield from records

    def iter_revisions(self, snapshot: SourceSnapshot) -> Iterator[SourceItem]:
        for record in self.iter_records(snapshot):
            yield record.to_source_item()


def write_jsonl_snapshot(
    path: str | Path,
    records: Sequence[JsonlSourceRecord],
    *,
    wiki: str,
    name: str,
) -> SourceSnapshot:
    """Create a fixture source without overwriting an existing artifact.

    Validation uses the same read path as consumers. A failed creation removes only
    the new file created by this call. The caller chooses where to persist the
    returned snapshot record.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        try:
            for record in records:
                output.write((record.model_dump_json() + "\n").encode("utf-8"))
            output.flush()
            snapshot = snapshot_for_jsonl(destination, wiki=wiki, name=name)
            tuple(JsonlSource(destination.parent).iter_records(snapshot))
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return snapshot
