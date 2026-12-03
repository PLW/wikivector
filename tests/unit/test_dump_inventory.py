from __future__ import annotations

import bz2
import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from wikivector.source.fixtures import SourceFormatError
from wikivector.source.inventory import (
    DumpInventory,
    inventory_files,
    iter_multistream_units,
    verify_inventory,
)


def inventory(root: Path, paths: list[str]) -> DumpInventory:
    return inventory_files(
        root, paths, wiki="enwiki", language="en", base_url="https://en.wikipedia.org", name="test"
    )


def test_inventory_round_trip_sorted_paths_and_exact_compressed_hashes(tmp_path: Path) -> None:
    (tmp_path / "a.xml").write_bytes(b"<a/>")
    compressed = bz2.compress(b"<b/>")
    (tmp_path / "b.xml.bz2").write_bytes(compressed)
    first = inventory(tmp_path, ["b.xml.bz2", "a.xml"])
    second = inventory(tmp_path, ["a.xml", "b.xml.bz2"])
    assert first == second
    assert [item.compression for item in first.files] == ["none", "bz2"]
    assert first.files[1].snapshot.dump.sha256 == hashlib.sha256(compressed).hexdigest()
    assert first.files[1].snapshot.dump.size_bytes == len(compressed)
    assert DumpInventory.model_validate_json(first.model_dump_json()) == first
    verify_inventory(tmp_path, first)


def test_inventory_change_is_detected_and_identity_changes(tmp_path: Path) -> None:
    path = tmp_path / "source.xml"
    path.write_bytes(b"<one/>")
    first = inventory(tmp_path, [path.name])
    path.write_bytes(b"<two/>")
    with pytest.raises(SourceFormatError, match="checksum"):
        verify_inventory(tmp_path, first)
    second = inventory(tmp_path, [path.name])
    assert first.inventory_id != second.inventory_id
    assert first.files[0].snapshot.snapshot_id != second.files[0].snapshot.snapshot_id
    path.write_bytes(b"<longer/>")
    with pytest.raises(SourceFormatError, match="size"):
        verify_inventory(tmp_path, second)


def test_inventory_rejects_bad_paths_duplicates_and_metadata(tmp_path: Path) -> None:
    (tmp_path / "source.xml").write_bytes(b"<one/>")
    with pytest.raises(ValueError, match="duplicate"):
        inventory(tmp_path, ["source.xml", "source.xml"])
    for paths in [[], ["../source.xml"], [str(tmp_path / "source.xml")]]:
        with pytest.raises(ValueError):
            inventory(tmp_path, paths)
    outside = tmp_path.parent / "outside.xml"
    outside.write_bytes(b"<outside/>")
    (tmp_path / "linked.xml").symlink_to(outside)
    with pytest.raises(SourceFormatError, match="outside"):
        inventory(tmp_path, ["linked.xml"])
    with pytest.raises(ValueError, match="outside the inventory"):
        inventory_files(
            tmp_path,
            ["source.xml"],
            wiki="enwiki",
            language="en",
            base_url="https://en.wikipedia.org",
            name="test",
            expected_page_counts={"unknown.xml": 12},
        )


def test_inventory_is_strict_and_includes_expected_source_counts(tmp_path: Path) -> None:
    (tmp_path / "a.xml").write_bytes(b"<a/>")
    record = inventory_files(
        tmp_path,
        ["a.xml"],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="test",
        source_urls={"a.xml": "https://dumps.wikimedia.org/example.xml"},
        expected_page_counts={"a.xml": 12},
    )
    assert record.files[0].expected_page_count == 12
    value = record.model_dump(mode="json")
    value["files"][0]["expected_page_count"] = "12"
    with pytest.raises(ValidationError):
        DumpInventory.model_validate(value)


def test_multistream_grouping_schedules_shared_offsets_once(tmp_path: Path) -> None:
    raw = "0:10:One\n0:11:Category:東京\n400:12:Café\n400:13:Three\n900:14:Last\n".encode()
    path = tmp_path / "index.txt.bz2"
    path.write_bytes(bz2.compress(raw))
    units = list(iter_multistream_units(path, compressed_size=1200))
    assert [unit.compressed_start for unit in units] == [0, 400, 900]
    assert [unit.compressed_end for unit in units] == [400, 900, 1200]
    assert [[page.page_id for page in unit.pages] for unit in units] == [[10, 11], [12, 13], [14]]
    assert units[0].pages[1].title == "Category:東京"
    assert all(unit.standalone_xml is False for unit in units)


@pytest.mark.parametrize(
    "raw",
    [
        b"10:1:A\n9:2:B\n",
        b"0:1:A\n0:1:A\n",
        b"bad\n",
        b"0:x:A\n",
        b"0:1:\n",
        b"999:1:A\n",
        b"-1:1:A\n",
        b"0:1:\xff\n",
    ],
)
def test_malformed_index_rejected(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "index.txt"
    path.write_bytes(raw)
    with pytest.raises(SourceFormatError):
        list(iter_multistream_units(path, compressed_size=999))


def test_index_limits_are_bounded(tmp_path: Path) -> None:
    path = tmp_path / "index.txt"
    path.write_bytes(b"0:1:One\n0:2:Two\n")
    with pytest.raises(SourceFormatError, match="exceed"):
        list(iter_multistream_units(path, max_pages_per_unit=1))
    with pytest.raises(SourceFormatError, match="exceed"):
        list(iter_multistream_units(path, max_line_bytes=3))
