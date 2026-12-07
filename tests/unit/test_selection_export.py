"""Selection export completeness, provenance, ordered cursors and final-root faults."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from tests.selection_fixtures import make_input
from wikivector.contracts import ArtifactRef
from wikivector.identity import canonical_json
from wikivector.selection import export as export_module
from wikivector.selection.export import (
    ExportPart,
    ExportPublication,
    SelectionCursor,
    SelectionExportManifest,
    SelectionExportReader,
    export_selection,
    selection_export_key,
    selection_export_schema,
    verify_export,
)
from wikivector.selection.records import SelectionResult
from wikivector.selection.reference import reference_select
from wikivector.storage.base import IntegrityError, publish_bytes, publish_file
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import record_bytes


def _result(*, repeated: bool = False, empty: bool = False) -> SelectionResult:
    data = make_input(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
        [[1.0, 0.0]],
        [1.0 if empty else -1.0],
        repeated=repeated,
    )
    result = reference_select(data)
    if empty:
        # The selected member is removed by a new query which has no matching row.
        data = make_input([[0.0, 1.0]], [[1.0, 0.0]], [1.0], repeated=repeated)
        result = reference_select(data)
    return result


def _rewrite_manifest(
    store: FilesystemArtifactStore,
    original: SelectionExportManifest,
    **changes: Any,
) -> tuple[SelectionExportManifest, ArtifactRef]:
    fields = original.model_dump(exclude={"export_id"})
    fields.update(changes)
    manifest = SelectionExportManifest.create(**fields)
    reference = publish_bytes(
        store,
        record_bytes(manifest),
        media_type="application/json",
        path=selection_export_key(manifest),
    )
    return manifest, reference


@pytest.mark.parametrize("part_rows", [1, 2, 3, 4, 99])
@pytest.mark.parametrize("repeated", [False, True])
def test_both_formats_round_trip_all_fields_and_source_links(
    tmp_path: Path, part_rows: int, repeated: bool
) -> None:
    result = _result(repeated=repeated)
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(result, store, part_rows=part_rows)
    assert publication.manifest.selection_id == result.selection_id
    assert publication.manifest.member_count == len(result.members)
    assert publication.manifest.members_sha256 == result.members_sha256
    reader = SelectionExportReader(store)
    for format_name in ("jsonl", "parquet"):
        restored = tuple(reader.iter_rows(publication.artifact, format=format_name))
        assert restored == result.members
        assert [
            (occurrence.snapshot_id, occurrence.revision.model_dump(mode="json"))
            for member in restored
            for occurrence in member.occurrences
        ] == [
            (occurrence.snapshot_id, occurrence.revision.model_dump(mode="json"))
            for member in result.members
            for occurrence in member.occurrences
        ]
    verification = verify_export(store, publication.artifact)
    assert verification.member_count == 4
    assert verification.occurrence_count == (8 if repeated else 4)
    assert verification.members_sha256 == result.members_sha256
    assert verification.completion == "complete"
    assert ExportPublication.model_validate_json(publication.model_dump_json()) == publication


@pytest.mark.parametrize("empty_source", [False, True])
def test_empty_selection_publishes_readable_typed_empty_parts(
    tmp_path: Path, empty_source: bool
) -> None:
    result = (
        reference_select(make_input([], [[1.0, 0.0]], [1.0]))
        if empty_source
        else _result(empty=True)
    )
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(result, store, part_rows=3)
    assert len(publication.manifest.parts) == 2
    for part in publication.manifest.parts:
        assert part.row_start == part.row_count == 0
        assert part.first_passage_id is None
        assert part.last_passage_id is None
    parquet = next(part for part in publication.manifest.parts if part.format == "parquet")
    stored_schema = pq.ParquetFile(store.verified_path(parquet.artifact)).schema_arrow
    assert stored_schema.equals(selection_export_schema(), check_metadata=True)
    report = verify_export(store, publication.artifact)
    assert report.member_count == report.occurrence_count == 0
    page = SelectionExportReader(store).read_page(publication.artifact, limit=1)
    assert page.members == ()
    assert page.next_cursor is None


def test_export_retry_is_idempotent(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    first = export_selection(_result(), store, part_rows=2)
    keys = store.list_keys()
    second = export_selection(_result(), store, part_rows=2)
    assert second == first
    assert store.list_keys() == keys
    assert len(store.list_keys("manifests")) == 1


def test_read_result_returns_complete_binding_only_after_full_verification(tmp_path: Path) -> None:
    result = _result(repeated=True)
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(result, store, part_rows=1)
    reader = SelectionExportReader(store, max_rows=len(result.members))
    assert reader.read_result(publication.artifact) == result
    with pytest.raises(IntegrityError, match="row limit"):
        SelectionExportReader(store, max_rows=1).read_result(publication.artifact)
    final_part = store.root / publication.manifest.parts[-1].artifact.path
    final_part.chmod(0o644)
    final_part.write_bytes(final_part.read_bytes()[:-1])
    with pytest.raises(IntegrityError, match="size mismatch"):
        reader.read_result(publication.artifact)


def test_cursors_follow_global_member_order_and_survive_repartitioning(tmp_path: Path) -> None:
    result = _result(repeated=True)
    store = FilesystemArtifactStore(tmp_path / "exports")
    first = export_selection(result, store, part_rows=1)
    second = export_selection(result, store, part_rows=3)
    assert first.manifest.export_id != second.manifest.export_id
    assert first.manifest.selection_id == second.manifest.selection_id
    reader = SelectionExportReader(store)
    cursor = None
    restored = []
    for index in range(len(result.members)):
        page = reader.read_page(
            first.artifact if index % 2 else second.artifact,
            cursor=cursor,
            limit=1,
            format="parquet" if index % 2 else "jsonl",
        )
        assert len(page.members) == 1
        assert page.members[0] == result.members[index]
        restored.extend(page.members)
        cursor = page.next_cursor
        if cursor is not None:
            assert cursor.after_index == index
            assert cursor.after_passage_id == result.members[index].passage_id
            cursor = SelectionCursor.model_validate_json(cursor.model_dump_json())
    assert cursor is None
    assert tuple(restored) == result.members
    terminal = SelectionCursor(
        selection_id=result.selection_id,
        after_passage_id=result.members[-1].passage_id,
        after_index=len(result.members) - 1,
    )
    assert reader.read_page(first.artifact, cursor=terminal).members == ()


@pytest.mark.parametrize("alter", ["selection_id", "after_passage_id", "after_index"])
def test_cursor_cannot_skip_with_a_wrong_identity_or_position(tmp_path: Path, alter: str) -> None:
    result = _result()
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(result, store)
    fields = {
        "selection_id": result.selection_id,
        "after_passage_id": result.members[0].passage_id,
        "after_index": 0,
    }
    if alter == "selection_id":
        fields[alter] = "selection-result:v1:" + "0" * 64
    elif alter == "after_passage_id":
        fields[alter] = result.members[1].passage_id
    else:
        fields[alter] = 1
    with pytest.raises(ValueError, match="cursor"):
        SelectionExportReader(store).read_page(
            publication.artifact, cursor=SelectionCursor.model_validate(fields)
        )


@pytest.mark.parametrize("part_rows", [0, -1, True, 1.5])
def test_invalid_partition_size_writes_nothing(tmp_path: Path, part_rows: Any) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    with pytest.raises(ValueError, match="part_rows"):
        export_selection(_result(), store, part_rows=part_rows)
    assert store.list_keys() == ()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_page_size_fails(tmp_path: Path, limit: Any) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    with pytest.raises(ValueError, match="limit"):
        SelectionExportReader(store).read_page(publication.artifact, limit=limit)


def test_reader_rejects_unknown_format(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    reader = SelectionExportReader(store)
    with pytest.raises(ValueError, match="format"):
        reader.read_page(publication.artifact, format="csv")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="format"):
        tuple(reader.iter_rows(publication.artifact, format="csv"))  # type: ignore[arg-type]


@pytest.mark.parametrize("mutation", ["duplicate", "omit", "reverse", "source_link"])
def test_recomputed_jsonl_checksum_cannot_hide_bad_rows(tmp_path: Path, mutation: str) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store, part_rows=4)
    original = publication.manifest.parts[0]
    lines = store.read_bytes(original.artifact).splitlines()
    if mutation == "duplicate":
        lines[1] = lines[0]
    elif mutation == "omit":
        lines.pop(1)
    elif mutation == "reverse":
        lines.reverse()
    else:
        row = json.loads(lines[0])
        row["occurrences"][0]["revision"]["source_url"] = "https://example.org/wrong"
        lines[0] = canonical_json(row).encode()
    changed_ref = publish_bytes(store, b"\n".join(lines) + b"\n", media_type="application/x-ndjson")
    changed_part = ExportPart.model_validate({**original.model_dump(), "artifact": changed_ref})
    _, reference = _rewrite_manifest(
        store, publication.manifest, parts=(changed_part, *publication.manifest.parts[1:])
    )
    with pytest.raises((IntegrityError, ValueError)):
        verify_export(store, reference)


def test_complete_result_detects_a_forged_part_member_digest(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store, part_rows=4)
    # Replace every serialized copy of one source URL while preserving a valid
    # SelectedPassage. Updating part hashes cannot change the pinned result.
    members = list(_result().members)
    values = members[0].model_dump(mode="json")
    values["occurrences"][0]["revision"]["source_url"] = "https://example.org/forged"
    members[0] = export_module.SelectedPassage.model_validate_json(canonical_json(values))
    forged = tuple(members)
    parts = []
    for original in publication.manifest.parts:
        path = tmp_path / f"forged.{original.format}"
        if original.format == "jsonl":
            export_module._write_jsonl(path, forged)
        else:
            export_module._write_parquet(path, forged, 0)
        reference = publish_file(store, path, media_type=original.artifact.media_type)
        parts.append(
            ExportPart.model_validate(
                {
                    **original.model_dump(),
                    "artifact": reference,
                    "members_sha256": export_module.members_sha256(forged),
                }
            )
        )
    _, manifest_ref = _rewrite_manifest(store, publication.manifest, parts=tuple(parts))
    with pytest.raises(IntegrityError, match="changes selected members"):
        verify_export(store, manifest_ref)


@pytest.mark.parametrize("mutation", ["row_index", "best_score", "source_url", "schema"])
def test_parquet_typed_projection_and_schema_are_verified(tmp_path: Path, mutation: str) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store, part_rows=4)
    original = publication.manifest.parts[-1]
    rows = pq.ParquetFile(store.verified_path(original.artifact)).read().to_pylist()
    schema = selection_export_schema()
    if mutation == "row_index":
        rows[0]["row_index"] = 5
    elif mutation == "best_score":
        rows[0]["best_score"] = 0.123
    elif mutation == "source_url":
        rows[0]["occurrences"][0]["source_url"] = "https://example.org/forged"
    else:
        schema = schema.remove(schema.get_field_index("text"))
    path = tmp_path / "changed.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, version="2.6")
    changed_ref = publish_file(store, path, media_type=original.artifact.media_type)
    changed_part = ExportPart.model_validate({**original.model_dump(), "artifact": changed_ref})
    _, reference = _rewrite_manifest(
        store, publication.manifest, parts=(*publication.manifest.parts[:-1], changed_part)
    )
    with pytest.raises(IntegrityError, match="schema|typed columns"):
        verify_export(store, reference)


@pytest.mark.parametrize("mutation", ["duplicate", "omit", "reverse"])
def test_recomputed_parquet_checksum_cannot_hide_bad_rows(tmp_path: Path, mutation: str) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store, part_rows=4)
    original = publication.manifest.parts[-1]
    rows = pq.ParquetFile(store.verified_path(original.artifact)).read().to_pylist()
    if mutation == "duplicate":
        rows[1] = rows[0]
    elif mutation == "omit":
        rows.pop(1)
    else:
        rows.reverse()
    path = tmp_path / "bad-rows.parquet"
    pq.write_table(
        pa.Table.from_pylist(rows, schema=selection_export_schema()), path, version="2.6"
    )
    changed_ref = publish_file(store, path, media_type=original.artifact.media_type)
    changed_part = ExportPart.model_validate({**original.model_dump(), "artifact": changed_ref})
    _, reference = _rewrite_manifest(
        store, publication.manifest, parts=(*publication.manifest.parts[:-1], changed_part)
    )
    with pytest.raises(IntegrityError, match="row count|typed columns"):
        verify_export(store, reference)


def test_later_corrupt_part_prevents_even_the_first_row(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store, part_rows=1)
    final_part = publication.manifest.parts[-1]
    path = store.root / final_part.artifact.path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1])
    iterator = SelectionExportReader(store).iter_rows(publication.artifact, format="jsonl")
    with pytest.raises(IntegrityError, match="size mismatch"):
        next(iterator)


def test_result_coverage_revalidated_before_any_output_is_written(tmp_path: Path) -> None:
    result = _result()
    broken_coverage = result.coverage.model_copy(update={"blocks": result.coverage.blocks[:-1]})
    broken = result.model_copy(update={"coverage": broken_coverage})
    store = FilesystemArtifactStore(tmp_path / "exports")
    with pytest.raises(ValidationError, match="coverage"):
        export_selection(broken, store)
    assert store.list_keys() == ()


@pytest.mark.fault
@pytest.mark.parametrize(
    "failure", ["jsonl_write", "parquet_write", "part_publish", "manifest_before_link"]
)
def test_output_failure_leaves_no_completion_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    copied = 0

    def fail_write(*args: Any, **kwargs: Any) -> None:
        raise OSError("injected output write failure")

    def hook(event: str, destination: Path) -> None:
        nonlocal copied
        if event == "after_target_copy":
            copied += 1
            if failure == "part_publish" and copied == 2:
                raise OSError("injected output write failure")
            if failure == "manifest_before_link" and destination.parent.name == "manifests":
                raise OSError("injected output write failure")

    if failure == "jsonl_write":
        monkeypatch.setattr(export_module, "_write_jsonl", fail_write)
    elif failure == "parquet_write":
        monkeypatch.setattr(export_module, "_write_parquet", fail_write)
    store = FilesystemArtifactStore(tmp_path / "exports", fault_hook=hook)
    with pytest.raises(OSError, match="injected"):
        export_selection(_result(), store, part_rows=1)
    assert store.list_keys("manifests") == ()


@pytest.mark.fault
def test_bad_writer_dropping_a_row_cannot_publish_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_writer = export_module._write_jsonl

    def omit(path: Path, rows: tuple[export_module.SelectedPassage, ...]) -> None:
        original_writer(path, rows[1:])

    monkeypatch.setattr(export_module, "_write_jsonl", omit)
    store = FilesystemArtifactStore(tmp_path / "exports")
    with pytest.raises(IntegrityError, match="row count"):
        export_selection(_result(), store, part_rows=4)
    assert store.list_keys("manifests") == ()


@pytest.mark.fault
def test_post_manifest_link_failure_is_uncertain_acknowledgement_and_retry_resolves(
    tmp_path: Path,
) -> None:
    def hook(event: str, destination: Path) -> None:
        if event == "after_link" and destination.parent.name == "manifests":
            raise OSError("injected lost acknowledgement")

    store = FilesystemArtifactStore(tmp_path / "exports", fault_hook=hook)
    with pytest.raises(OSError, match="acknowledgement"):
        export_selection(_result(), store, part_rows=2)
    assert len(store.list_keys("manifests")) == 1
    retry_store = FilesystemArtifactStore(store.root)
    publication = export_selection(_result(), retry_store, part_rows=2)
    assert verify_export(retry_store, publication.artifact).member_count == 4
    assert len(retry_store.list_keys("manifests")) == 1


def test_manifest_rejects_omitted_and_duplicate_part_descriptors(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    manifest = export_selection(_result(), store, part_rows=2).manifest
    fields = manifest.model_dump(exclude={"export_id"})
    for parts in (manifest.parts[:-1], (manifest.parts[0], *manifest.parts)):
        with pytest.raises(ValidationError, match="cover|unique|row"):
            SelectionExportManifest.create(**{**fields, "parts": parts})


def test_result_and_manifest_metadata_must_agree(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    _, reference = _rewrite_manifest(
        store, publication.manifest, occurrence_count=publication.manifest.occurrence_count + 1
    )
    with pytest.raises(IntegrityError, match="complete selection result"):
        verify_export(store, reference)


@pytest.mark.parametrize("limit_name", ["max_rows", "max_bytes"])
def test_reader_enforces_declared_resource_limits(tmp_path: Path, limit_name: str) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    kwargs = {limit_name: 1}
    with pytest.raises(ValueError, match="limit"):
        SelectionExportReader(store, **kwargs).verify(publication.artifact)


def test_parquet_uncompressed_byte_limit_is_checked_before_decode(tmp_path: Path) -> None:
    path = tmp_path / "part.parquet"
    export_module._write_parquet(path, _result().members, 0)
    with pytest.raises(IntegrityError, match="uncompressed byte limit"):
        export_module._read_parquet(path, 4, 0, max_uncompressed_bytes=1)


@pytest.mark.parametrize("field", ["reader_rows", "selection_result_bytes"])
def test_export_admission_fails_before_publication_from_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"{field}: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ValueError, match="limit"):
        export_selection(_result(), store)
    assert store.list_keys() == ()


def test_export_part_limit_leaves_no_committed_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text("selection_part_bytes: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ValueError, match="selection_part_bytes"):
        export_selection(_result(), store)
    assert store.list_keys("manifests") == ()


@pytest.mark.parametrize(
    "field", ["selection_result_bytes", "selection_part_bytes", "artifact_json_bytes"]
)
def test_export_reader_budgets_are_independent_runtime_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    result = _result()
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(result, store, part_rows=2)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"{field}: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ValueError, match="limit"):
        SelectionExportReader(store).verify(publication.artifact)
    policy.write_text("schema_version: 1\n", encoding="utf-8")
    assert tuple(SelectionExportReader(store).iter_rows(publication.artifact)) == result.members


def test_explicit_result_override_does_not_override_configured_part_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text("selection_result_bytes: 1\nselection_part_bytes: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(IntegrityError, match="export part"):
        SelectionExportReader(store, max_result_bytes=1024**2).verify(publication.artifact)
    # Historical explicit max_bytes retains its documented scope over both.
    assert (
        SelectionExportReader(store, max_bytes=1024**2).verify(publication.artifact).member_count
        == 4
    )


def test_duplicate_result_json_keys_are_rejected(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    raw = store.read_bytes(publication.manifest.result)
    duplicate = b'{"schema_version":1,' + raw[1:]
    result_ref = publish_bytes(store, duplicate, media_type="application/json")
    _, reference = _rewrite_manifest(store, publication.manifest, result=result_ref)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        verify_export(store, reference)


def test_result_json_must_be_valid_utf8(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    raw = store.read_bytes(publication.manifest.result)
    result_ref = publish_bytes(store, raw + b"\xff", media_type="application/json")
    _, reference = _rewrite_manifest(store, publication.manifest, result=result_ref)
    with pytest.raises(IntegrityError, match="UTF-8"):
        verify_export(store, reference)


def test_manifest_reference_cannot_point_to_an_uncommitted_object(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "exports")
    publication = export_selection(_result(), store)
    uncommitted = publish_bytes(
        store, record_bytes(publication.manifest), media_type="application/json"
    )
    with pytest.raises(IntegrityError, match="key"):
        verify_export(store, uncommitted)
