from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from wikivector.config import load_record
from wikivector.contracts import SourceRevision, SourceSnapshot
from wikivector.protocols import Source
from wikivector.source.fixtures import (
    JsonlSource,
    JsonlSourceRecord,
    SourceFormatError,
    snapshot_for_jsonl,
    write_jsonl_snapshot,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "phase1"


def record() -> JsonlSourceRecord:
    return JsonlSourceRecord(
        revision=load_record(EXAMPLES / "source_revision.json", SourceRevision),
        text="Attention computes weighted sums of value vectors.",
    )


def test_source_protocol_round_trip_and_membership_independence(tmp_path: Path) -> None:
    row = record()
    snapshot = write_jsonl_snapshot(
        tmp_path / "source.jsonl", [row], wiki="fixturewiki", name="first"
    )
    source: Source = JsonlSource(tmp_path)
    first = tuple(source.iter_revisions(snapshot))
    another = SourceSnapshot.create(wiki="fixturewiki", name="later", dump=snapshot.dump)
    assert snapshot.snapshot_id != another.snapshot_id
    assert first == tuple(source.iter_revisions(another)) == (row.to_source_item(),)
    assert JsonlSourceRecord.model_validate_json(row.model_dump_json()) == row


def test_checksum_verified_before_first_yield(tmp_path: Path) -> None:
    path = tmp_path / "source.jsonl"
    snapshot = write_jsonl_snapshot(path, [record()], wiki="fixturewiki", name="one")
    path.write_bytes(path.read_bytes().replace(b"Attention", b"ATTENTION"))
    with pytest.raises(SourceFormatError, match="checksum"):
        next(JsonlSource(tmp_path).iter_revisions(snapshot))


@pytest.mark.parametrize(
    "case",
    ["blank", "duplicate_key", "nonfinite", "unknown", "hash", "utf8", "duplicate_page", "wiki"],
)
def test_bad_records_fail_before_yielding_any_record(tmp_path: Path, case: str) -> None:
    good = record().model_dump_json().encode()
    malformed: bytes
    if case == "blank":
        malformed = b" "
    elif case == "duplicate_key":
        malformed = good[:-1] + b',"text":"different"}'
    elif case == "nonfinite":
        malformed = good[:-1] + b',"ignored":NaN}'
    elif case == "unknown":
        malformed = good[:-1] + b',"ignored":42}'
    elif case == "hash":
        malformed = good.replace(b"Attention computes", b"Harbor computes")
    elif case == "utf8":
        malformed = b"\xff"
    else:
        malformed = good
    path = tmp_path / "source.jsonl"
    path.write_bytes(good + b"\n" + malformed + b"\n")
    snapshot = snapshot_for_jsonl(
        path, wiki="dewiki" if case == "wiki" else "fixturewiki", name="bad"
    )
    with pytest.raises(SourceFormatError):
        next(JsonlSource(tmp_path).iter_revisions(snapshot))


def test_empty_snapshot_and_exact_unicode_content(tmp_path: Path) -> None:
    snapshot = write_jsonl_snapshot(tmp_path / "empty.jsonl", [], wiki="fixturewiki", name="empty")
    assert tuple(JsonlSource(tmp_path).iter_revisions(snapshot)) == ()
    row = record().model_dump(mode="json")
    text = "Café\r\n東京 🧠 e\u0301\u2028x"
    revision = row["revision"]
    from wikivector.identity import revision_id

    revision["content_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    revision["revision_id"] = revision_id(
        revision["document_id"], revision["source_revision_id"], revision["content_sha256"]
    )
    row["text"] = text
    item = JsonlSourceRecord.model_validate_json(json.dumps(row, ensure_ascii=False))
    snapshot = write_jsonl_snapshot(
        tmp_path / "unicode.jsonl", [item], wiki="fixturewiki", name="unicode"
    )
    assert next(JsonlSource(tmp_path).iter_revisions(snapshot)).text == text


def test_writer_refuses_overwrite_and_removes_only_its_failed_creation(tmp_path: Path) -> None:
    path = tmp_path / "source.jsonl"
    write_jsonl_snapshot(path, [record()], wiki="fixturewiki", name="one")
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_jsonl_snapshot(path, [], wiki="fixturewiki", name="two")
    assert path.read_bytes() == original
    with pytest.raises(SourceFormatError, match="duplicate"):
        write_jsonl_snapshot(
            tmp_path / "bad.jsonl", [record(), record()], wiki="fixturewiki", name="bad"
        )
    assert not (tmp_path / "bad.jsonl").exists()


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    snapshot = write_jsonl_snapshot(
        outside / "source.jsonl", [record()], wiki="fixturewiki", name="one"
    )
    root = tmp_path / "inside"
    root.mkdir()
    (root / "source.jsonl").symlink_to(outside / "source.jsonl")
    with pytest.raises(SourceFormatError, match="outside"):
        next(JsonlSource(root).iter_revisions(snapshot))
