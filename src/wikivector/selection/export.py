"""Immutable, independently checked selection exports in a dedicated output store.

The final export manifest is the only completion root. Parts and the complete
selection result are published first; a failed attempt can leave unreferenced
objects, never an apparently completed prefix. Both serialized formats are
validated against the complete result before exposing any page to a reader.

These pilot readers deliberately retain the validated result in memory under
explicit row/byte bounds. They do not establish a streaming-at-Wikipedia-scale
export implementation or qualify a remote filesystem's durability.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, StringConstraints, model_validator

from wikivector.contracts import ArtifactRef, ContentRecord, PassageId, Record, Sha256
from wikivector.identity import canonical_json, sha256_text
from wikivector.resources import runtime_limits
from wikivector.selection.records import (
    SelectedPassage,
    SelectionId,
    SelectionResult,
    members_sha256,
)
from wikivector.storage.base import (
    IntegrityError,
    ReadableArtifactStore,
    content_key,
    publish_bytes,
    publish_file,
)
from wikivector.storage.manifests import record_bytes

type ExportFormat = Literal["jsonl", "parquet"]
ExportId = Annotated[str, StringConstraints(pattern=r"^selection-export:v1:[0-9a-f]{64}$")]
_FORMATS: tuple[ExportFormat, ...] = ("jsonl", "parquet")
_MEDIA_TYPES = {"jsonl": "application/x-ndjson", "parquet": "application/vnd.apache.parquet"}
_MAX_INT64 = 2**63 - 1
_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_ROWS = 1_000_000
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024


def _content_reference(reference: ArtifactRef) -> None:
    if reference.path != content_key(reference.sha256):
        raise ValueError("export payloads must use their immutable content-addressed keys")


class ExportPart(Record):
    format: ExportFormat
    part_index: int = Field(ge=0)
    row_start: int = Field(ge=0, le=_MAX_INT64)
    row_count: int = Field(ge=0, le=_MAX_INT64)
    first_passage_id: PassageId | None
    last_passage_id: PassageId | None
    members_sha256: Sha256
    artifact: ArtifactRef

    @model_validator(mode="after")
    def correct_part(self) -> Self:
        _content_reference(self.artifact)
        if self.artifact.media_type != _MEDIA_TYPES[self.format]:
            raise ValueError("export part media type differs from its format")
        if self.row_start + self.row_count > _MAX_INT64:
            raise ValueError("export row positions must fit signed int64")
        if self.row_count == 0:
            if self.first_passage_id is not None or self.last_passage_id is not None:
                raise ValueError("an empty export part cannot have passage ID boundaries")
        elif (
            self.first_passage_id is None
            or self.last_passage_id is None
            or self.first_passage_id > self.last_passage_id
        ):
            raise ValueError("nonempty export parts require ordered passage ID boundaries")
        return self


class SelectionExportManifest(ContentRecord):
    record_type: Literal["selection_export_manifest"] = "selection_export_manifest"
    export_id: ExportId
    selection_id: SelectionId
    result: ArtifactRef
    member_count: int = Field(ge=0, le=_MAX_INT64)
    occurrence_count: int = Field(ge=0)
    members_sha256: Sha256
    part_rows: int = Field(ge=1, le=_MAX_INT64)
    parts: tuple[ExportPart, ...] = Field(min_length=2)
    completion: Literal["complete"] = "complete"
    _id_field = "export_id"
    _id_kind = "selection-export"

    @model_validator(mode="after")
    def complete_layout(self) -> Self:
        _content_reference(self.result)
        if self.result.media_type != "application/json":
            raise ValueError("selection result reference must be JSON")
        keys = tuple((part.format, part.part_index) for part in self.parts)
        if keys != tuple(sorted(set(keys))):
            raise ValueError("export parts must be unique and ordered by format, then index")
        layouts: list[tuple[tuple[object, ...], ...]] = []
        for format_name in _FORMATS:
            parts = tuple(part for part in self.parts if part.format == format_name)
            if not parts:
                raise ValueError("both JSONL and Parquet exports are required")
            start = 0
            previous: str | None = None
            layout = []
            for index, part in enumerate(parts):
                if part.part_index != index or part.row_start != start:
                    raise ValueError("export parts omit, repeat, or reorder row positions")
                expected = min(self.part_rows, max(0, self.member_count - start))
                if part.row_count != expected:
                    raise ValueError("part row count differs from the declared partitioning")
                if part.row_count == 0 and (self.member_count != 0 or len(parts) != 1):
                    raise ValueError("only an empty selection may have one empty part per format")
                if previous is not None and (
                    part.first_passage_id is None or previous >= part.first_passage_id
                ):
                    raise ValueError("passage IDs must increase strictly across export parts")
                previous = part.last_passage_id
                start += part.row_count
                layout.append(
                    (
                        part.row_start,
                        part.row_count,
                        part.first_passage_id,
                        part.last_passage_id,
                        part.members_sha256,
                    )
                )
            if start != self.member_count:
                raise ValueError("export parts do not cover every selected member")
            layouts.append(tuple(layout))
        if layouts[0] != layouts[1]:
            raise ValueError("JSONL and Parquet parts must describe the same ordered rows")
        return self


def selection_export_key(manifest: SelectionExportManifest) -> str:
    return f"manifests/{manifest.export_id.rsplit(':', 1)[1]}.json"


class ExportPublication(Record):
    manifest: SelectionExportManifest
    artifact: ArtifactRef

    @model_validator(mode="after")
    def correct_reference(self) -> Self:
        payload = record_bytes(self.manifest)
        if (
            self.artifact.path != selection_export_key(self.manifest)
            or self.artifact.media_type != "application/json"
            or self.artifact.sha256 != sha256_text(payload.decode("utf-8"))
            or self.artifact.size_bytes != len(payload)
        ):
            raise ValueError("publication reference does not name the exact export manifest")
        return self


class SelectionCursor(Record):
    """Exclusive position, stable across physical part and scoring batch sizes."""

    selection_id: SelectionId
    after_passage_id: PassageId
    after_index: int = Field(ge=0, le=_MAX_INT64)


class ExportPage(Record):
    selection_id: SelectionId
    members: tuple[SelectedPassage, ...]
    next_cursor: SelectionCursor | None


class ExportVerification(Record):
    export_id: ExportId
    selection_id: SelectionId
    member_count: int = Field(ge=0)
    occurrence_count: int = Field(ge=0)
    members_sha256: Sha256
    jsonl_parts: int = Field(ge=1)
    parquet_parts: int = Field(ge=1)
    verified_artifacts: int = Field(ge=4)
    completion: Literal["complete"] = "complete"


def _field(name: str, dtype: Any) -> Any:
    return pa.field(name, dtype, nullable=False)


def selection_export_schema() -> Any:
    """Typed search columns plus the complete strictly validated canonical record.

    The JSON record retains every Passage/SourceRevision field, source occurrence
    and match. Reading re-derives every typed projection from that record and
    rejects inconsistent or missing projections rather than discarding fields.
    """
    matches = pa.struct(
        [
            _field("phrase_id", pa.string()),
            _field("score", pa.float64()),
            _field("threshold", pa.float64()),
        ]
    )
    occurrences = pa.struct(
        [
            _field("source_id", pa.string()),
            _field("snapshot_id", pa.string()),
            _field("row_index", pa.int64()),
            _field("document_id", pa.string()),
            _field("revision_id", pa.string()),
            _field("source_url", pa.string()),
        ]
    )
    return pa.schema(
        [
            _field("row_index", pa.int64()),
            _field("passage_id", pa.string()),
            _field("document_id", pa.string()),
            _field("revision_id", pa.string()),
            _field("text", pa.large_string()),
            _field("best_phrase_id", pa.string()),
            _field("best_score", pa.float64()),
            _field("matches", pa.list_(_field("element", matches))),
            _field("occurrences", pa.list_(_field("element", occurrences))),
            _field("record_json", pa.large_string()),
        ],
        metadata={b"wikivector.kind": b"selection-members", b"wikivector.schema_version": b"1"},
    )


def _projection(member: SelectedPassage, index: int) -> dict[str, Any]:
    return {
        "row_index": index,
        "passage_id": member.passage_id,
        "document_id": member.passage.document_id,
        "revision_id": member.passage.revision_id,
        "text": member.passage.text,
        "best_phrase_id": member.best_phrase_id,
        "best_score": member.best_score,
        "matches": [
            {"phrase_id": item.phrase_id, "score": item.score, "threshold": item.threshold}
            for item in member.matches
        ],
        "occurrences": [
            {
                "source_id": item.source_id,
                "snapshot_id": item.snapshot_id,
                "row_index": item.row_index,
                "document_id": item.revision.document_id,
                "revision_id": item.revision.revision_id,
                "source_url": item.revision.source_url,
            }
            for item in member.occurrences
        ],
        "record_json": canonical_json(member.model_dump(mode="json")),
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError(f"nonfinite JSON number is forbidden: {value}")


def _parse_record[T: Record](raw: bytes | str, schema: type[T]) -> T:
    try:
        decoded = raw.decode("utf-8", errors="strict") if isinstance(raw, bytes) else raw
        value = json.loads(decoded, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
    except (UnicodeError, RecursionError) as error:
        raise IntegrityError("export JSON must be bounded-depth valid UTF-8") from error
    if not isinstance(value, dict):
        raise ValueError("an export record must be a JSON object")
    return schema.model_validate_json(canonical_json(value))


def _write_jsonl(path: Path, members: tuple[SelectedPassage, ...]) -> None:
    with path.open("xb") as stream:
        for member in members:
            stream.write(record_bytes(member))
        stream.flush()
        os.fsync(stream.fileno())


def _write_parquet(path: Path, members: tuple[SelectedPassage, ...], row_start: int) -> None:
    rows = [_projection(member, row_start + offset) for offset, member in enumerate(members)]
    table = pa.Table.from_pylist(rows, schema=selection_export_schema())
    with path.open("xb") as stream:
        pq.write_table(
            table,
            stream,
            version="2.6",
            compression="zstd",
            use_dictionary=False,
            data_page_version="2.0",
            write_page_checksum=True,
            row_group_size=max(1, min(len(members), 65536)),
        )
        stream.flush()
        os.fsync(stream.fileno())


def _read_jsonl(payload: bytes, expected_count: int) -> tuple[SelectedPassage, ...]:
    if payload and not payload.endswith(b"\n"):
        raise IntegrityError("selection JSONL part must end with a newline")
    lines = payload.splitlines()
    if len(lines) != expected_count:
        raise IntegrityError("selection JSONL row count differs from its part descriptor")
    rows = []
    for line in lines:
        if not line:
            raise IntegrityError("selection JSONL must not contain empty lines")
        member = _parse_record(line, SelectedPassage)
        if record_bytes(member) != line + b"\n":
            raise IntegrityError("selection JSONL rows must use canonical record serialization")
        rows.append(member)
    return tuple(rows)


def _read_parquet(
    path: Path,
    expected_count: int,
    row_start: int,
    *,
    max_uncompressed_bytes: int | None = None,
) -> tuple[SelectedPassage, ...]:
    limits = runtime_limits()
    if max_uncompressed_bytes is None:
        max_uncompressed_bytes = limits.selection_part_bytes
    try:
        reader = pq.ParquetFile(
            path,
            page_checksum_verification=True,
            arrow_extensions_enabled=False,
            # A codec metadata guard, independent of the JSON artifact policy.
            thrift_string_size_limit=_MAX_MANIFEST_BYTES,
            thrift_container_size_limit=1_000_000,
        )
        if not reader.schema_arrow.equals(selection_export_schema(), check_metadata=True):
            raise IntegrityError("selection Parquet schema differs from the declared schema")
        if reader.metadata.format_version != "2.6":
            raise IntegrityError("selection Parquet physical format must be 2.6")
        if reader.metadata.num_rows != expected_count:
            raise IntegrityError("selection Parquet row count differs from its part descriptor")
        uncompressed_bytes = 0
        for group_index in range(reader.metadata.num_row_groups):
            group = reader.metadata.row_group(group_index)
            for column_index in range(group.num_columns):
                column = group.column(column_index)
                if column.file_path:
                    raise IntegrityError("selection Parquet must not reference external files")
                uncompressed_bytes += column.total_uncompressed_size
        if uncompressed_bytes > max_uncompressed_bytes:
            raise IntegrityError("selection Parquet exceeds the uncompressed byte limit")
        table = reader.read(use_threads=False)
        if table.num_rows != expected_count or any(column.null_count for column in table.columns):
            raise IntegrityError("selection Parquet contains nulls or inconsistent row counts")
        rows = cast(list[dict[str, Any]], table.to_pylist())
        result = []
        for offset, row in enumerate(rows):
            member = _parse_record(row["record_json"], SelectedPassage)
            if row != _projection(member, row_start + offset):
                raise IntegrityError("selection Parquet typed columns differ from the full record")
            result.append(member)
        return tuple(result)
    except pa.ArrowException as error:
        raise IntegrityError(f"invalid selection Parquet: {type(error).__name__}") from error


def _validate_part_rows(part: ExportPart, rows: tuple[SelectedPassage, ...]) -> None:
    ids = tuple(member.passage_id for member in rows)
    if ids != tuple(sorted(set(ids))):
        raise IntegrityError("export rows contain duplicate or unordered passage IDs")
    boundaries = (ids[0], ids[-1]) if ids else (None, None)
    if (
        len(rows) != part.row_count
        or boundaries != (part.first_passage_id, part.last_passage_id)
        or members_sha256(rows) != part.members_sha256
    ):
        raise IntegrityError("export rows differ from their count, boundaries, or member digest")


class SelectionExportReader:
    """Read a complete standalone export, verifying every part before any prefix."""

    def __init__(
        self,
        store: ReadableArtifactStore,
        *,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        max_result_bytes: int | None = None,
        max_part_bytes: int | None = None,
    ) -> None:
        limits = runtime_limits()
        max_rows = limits.reader_rows if max_rows is None else max_rows
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("export reader max_rows must be a positive integer")
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise ValueError("export reader max_bytes must be a positive integer")
        # Preserve the old explicit override for callers deliberately applying
        # one bound to both payload kinds. Defaults now come from distinct fields.
        if max_result_bytes is None:
            max_result_bytes = limits.selection_result_bytes if max_bytes is None else max_bytes
        if max_part_bytes is None:
            max_part_bytes = limits.selection_part_bytes if max_bytes is None else max_bytes
        for name, value in (
            ("max_result_bytes", max_result_bytes),
            ("max_part_bytes", max_part_bytes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"export reader {name} must be a positive integer")
        self.store = store
        self.max_rows = max_rows
        self.max_bytes = max_result_bytes  # Backward-compatible result-budget attribute.
        self.max_result_bytes = max_result_bytes
        self.max_part_bytes = max_part_bytes
        self.max_metadata_bytes = limits.artifact_json_bytes

    def _read_manifest(self, reference: ArtifactRef) -> SelectionExportManifest:
        reference = ArtifactRef.model_validate(reference)
        if reference.media_type != "application/json":
            raise IntegrityError("export manifest must be JSON")
        manifest = _parse_record(
            self.store.read_bytes(reference, max_bytes=self.max_metadata_bytes),
            SelectionExportManifest,
        )
        if reference.path != selection_export_key(manifest):
            raise IntegrityError("export manifest key differs from its content identity")
        return manifest

    def _verify_manifest(self, manifest: SelectionExportManifest) -> SelectionResult:
        manifest = SelectionExportManifest.model_validate(manifest)
        if manifest.member_count > self.max_rows:
            raise IntegrityError("selection export exceeds the reader's explicit row limit")
        result = _parse_record(
            self.store.read_bytes(manifest.result, max_bytes=self.max_result_bytes), SelectionResult
        )
        if (
            result.selection_id != manifest.selection_id
            or len(result.members) != manifest.member_count
            or sum(len(member.occurrences) for member in result.members)
            != manifest.occurrence_count
            or result.members_sha256 != manifest.members_sha256
        ):
            raise IntegrityError("export manifest differs from its complete selection result")
        for part in manifest.parts:
            if part.artifact.size_bytes > self.max_part_bytes:
                raise IntegrityError("export part exceeds the reader's explicit byte limit")
            if part.format == "jsonl":
                rows = _read_jsonl(
                    self.store.read_bytes(part.artifact, max_bytes=self.max_part_bytes),
                    part.row_count,
                )
            else:
                # The portable store protocol materializes verified bytes, not arbitrary
                # dataset directories; a later corrupt part cannot expose an early page.
                with tempfile.TemporaryDirectory(prefix="wikivector-selection-read-") as temporary:
                    path = Path(temporary) / "part.parquet"
                    self.store.restore(part.artifact, path)
                    rows = _read_parquet(
                        path,
                        part.row_count,
                        part.row_start,
                        max_uncompressed_bytes=self.max_part_bytes,
                    )
            _validate_part_rows(part, rows)
            expected = result.members[part.row_start : part.row_start + part.row_count]
            if rows != expected:
                raise IntegrityError("export part omits, duplicates, or changes selected members")
        return result

    def read_result(self, reference: ArtifactRef) -> SelectionResult:
        """Return the complete result after verifying its manifest and every part.

        Callers can inspect the saved query, source bindings and input digest
        without parsing or verifying the export a second time. This validates
        saved artifacts; it does not independently replay vector scoring.
        """
        return self._verify_manifest(self._read_manifest(reference))

    def verify(self, reference: ArtifactRef) -> ExportVerification:
        manifest = self._read_manifest(reference)
        self._verify_manifest(manifest)
        return ExportVerification(
            export_id=manifest.export_id,
            selection_id=manifest.selection_id,
            member_count=manifest.member_count,
            occurrence_count=manifest.occurrence_count,
            members_sha256=manifest.members_sha256,
            jsonl_parts=sum(part.format == "jsonl" for part in manifest.parts),
            parquet_parts=sum(part.format == "parquet" for part in manifest.parts),
            verified_artifacts=len(
                {reference.path, manifest.result.path, *(p.artifact.path for p in manifest.parts)}
            ),
        )

    def read_page(
        self,
        reference: ArtifactRef,
        *,
        cursor: SelectionCursor | None = None,
        limit: int = 100,
        format: ExportFormat = "jsonl",
    ) -> ExportPage:
        if type(limit) is not int or limit < 1:
            raise ValueError("page limit must be a positive integer")
        if format not in _FORMATS:
            raise ValueError("selection format must be jsonl or parquet")
        manifest = self._read_manifest(reference)
        result = self._verify_manifest(manifest)
        start = 0
        if cursor is not None:
            cursor = SelectionCursor.model_validate(cursor)
            if (
                cursor.selection_id != result.selection_id
                or cursor.after_index >= len(result.members)
                or result.members[cursor.after_index].passage_id != cursor.after_passage_id
            ):
                raise ValueError("cursor does not identify a member of this logical selection")
            start = cursor.after_index + 1
        stop = min(start + limit, len(result.members))
        next_cursor = None
        if stop < len(result.members):
            next_cursor = SelectionCursor(
                selection_id=result.selection_id,
                after_passage_id=result.members[stop - 1].passage_id,
                after_index=stop - 1,
            )
        return ExportPage(
            selection_id=result.selection_id,
            members=result.members[start:stop],
            next_cursor=next_cursor,
        )

    def iter_rows(
        self, reference: ArtifactRef, *, format: ExportFormat = "jsonl"
    ) -> Iterator[SelectedPassage]:
        if format not in _FORMATS:
            raise ValueError("selection format must be jsonl or parquet")
        manifest = self._read_manifest(reference)
        result = self._verify_manifest(manifest)
        yield from result.members


def verify_export(store: ReadableArtifactStore, reference: ArtifactRef) -> ExportVerification:
    return SelectionExportReader(store).verify(reference)


def export_selection(
    result: SelectionResult,
    store: ReadableArtifactStore,
    *,
    part_rows: int = 1000,
) -> ExportPublication:
    """Publish both formats and, only after full verification, the final manifest.

    Use a dedicated output store, separate from Phase 3's source-release store.
    The source references retained in the result continue to address that source
    store; URLs and complete SourceRevision records are also present in every row.
    Repeating an identical export is idempotent. Changed part sizes or execution
    ledgers can change the physical export ID while keeping the logical selection
    ID and cursors stable.
    """
    result = SelectionResult.model_validate(result)
    if type(part_rows) is not int or not 1 <= part_rows <= _MAX_INT64:
        raise ValueError("export part_rows must be a positive signed int64")
    limits = runtime_limits()
    if len(result.members) > limits.reader_rows:
        raise ValueError("selection export exceeds the configured reader row limit")
    result_payload = record_bytes(result)
    if len(result_payload) > limits.selection_result_bytes:
        raise ValueError("selection result exceeds the configured selection_result_bytes limit")
    result_ref = publish_bytes(store, result_payload, media_type="application/json")
    parts = []
    starts = tuple(range(0, len(result.members), part_rows)) or (0,)
    with tempfile.TemporaryDirectory(prefix="wikivector-selection-export-") as temporary:
        for format_name in _FORMATS:
            for index, start in enumerate(starts):
                rows = result.members[start : start + part_rows]
                path = Path(temporary) / f"{format_name}-{index:06d}.{format_name}"
                if format_name == "jsonl":
                    _write_jsonl(path, rows)
                    if path.stat().st_size > limits.selection_part_bytes:
                        raise ValueError(
                            "selection part exceeds the configured selection_part_bytes limit"
                        )
                    decoded = _read_jsonl(path.read_bytes(), len(rows))
                else:
                    _write_parquet(path, rows, start)
                    if path.stat().st_size > limits.selection_part_bytes:
                        raise ValueError(
                            "selection part exceeds the configured selection_part_bytes limit"
                        )
                    decoded = _read_parquet(
                        path,
                        len(rows),
                        start,
                        max_uncompressed_bytes=limits.selection_part_bytes,
                    )
                if decoded != rows:
                    raise IntegrityError("selection output did not round-trip exactly")
                reference = publish_file(store, path, media_type=_MEDIA_TYPES[format_name])
                parts.append(
                    ExportPart(
                        format=format_name,
                        part_index=index,
                        row_start=start,
                        row_count=len(rows),
                        first_passage_id=rows[0].passage_id if rows else None,
                        last_passage_id=rows[-1].passage_id if rows else None,
                        members_sha256=members_sha256(rows),
                        artifact=reference,
                    )
                )
    manifest = SelectionExportManifest.create(
        selection_id=result.selection_id,
        result=result_ref,
        member_count=len(result.members),
        occurrence_count=sum(len(member.occurrences) for member in result.members),
        members_sha256=result.members_sha256,
        part_rows=part_rows,
        parts=tuple(parts),
    )
    SelectionExportReader(store)._verify_manifest(manifest)
    manifest_payload = record_bytes(manifest)
    if len(manifest_payload) > limits.artifact_json_bytes:
        raise ValueError("selection manifest exceeds the configured artifact_json_bytes limit")
    reference = publish_bytes(
        store,
        manifest_payload,
        media_type="application/json",
        path=selection_export_key(manifest),
    )
    return ExportPublication(manifest=manifest, artifact=reference)
