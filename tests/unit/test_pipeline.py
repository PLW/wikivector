from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.tokenization_fakes import CodepointTokenizer
from wikivector.config import load_record
from wikivector.contracts import SourceRevision
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.identity import document_id, revision_id, sha256_text
from wikivector.pipeline import PassageBuildReceipt, build_passages
from wikivector.source.chunk import ChunkingPolicy, TraceablePassage
from wikivector.source.fixtures import JsonlSourceRecord, write_jsonl_snapshot
from wikivector.source.records import ParsedDocument


def source_record(text: str, page: int = 1) -> JsonlSourceRecord:
    document = document_id("fixturewiki", page)
    digest = sha256_text(text)
    return JsonlSourceRecord(
        revision=SourceRevision(
            document_id=document,
            revision_id=revision_id(document, 10, digest),
            wiki="fixturewiki",
            page_id=page,
            source_revision_id=10,
            content_sha256=digest,
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source_url=f"https://example.invalid/w/index.php?oldid={page}10",
            title=f"Fixture {page}",
            language="en",
            namespace=0,
        ),
        text=text,
    )


def builder() -> EmbeddingInputBuilder:
    return EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))


def test_end_to_end_build_is_traceable_and_receipted(tmp_path: Path) -> None:
    rows = [
        source_record(
            "'''Attention''' computes weights.\n\n== Definition ==\nA weight is a scalar.\n"
        ),
        source_record("Harbor cafés shelter boats.\n", 2),
        source_record("<!-- Deliberately empty -->", 3),
    ]
    source = tmp_path / "input" / "source.jsonl"
    snapshot = write_jsonl_snapshot(source, rows, wiki="fixturewiki", name="test")
    output = tmp_path / "run"
    receipt = build_passages(
        source_root=source.parent,
        snapshot=snapshot,
        output=output,
        builder=builder(),
        chunking_policy=ChunkingPolicy(target_tokens=64, overlap_tokens=8),
    )
    assert load_record(output / "run.json", PassageBuildReceipt) == receipt
    assert receipt.documents == 3
    assert receipt.empty_documents == 1
    assert receipt.covered_blocks == receipt.eligible_blocks == 3
    assert receipt.passages == 3
    assert receipt.maximum_input_tokens <= 512
    for artifact in receipt.artifacts:
        data = (output / artifact.path).read_bytes()
        assert len(data) == artifact.size_bytes
        assert hashlib.sha256(data).hexdigest() == artifact.sha256
    parsed = [
        ParsedDocument.model_validate_json(line)
        for line in (output / "documents.jsonl").read_text().splitlines()
    ]
    passages = [
        TraceablePassage.model_validate_json(line)
        for line in (output / "passages.jsonl").read_text().splitlines()
    ]
    assert parsed[0].raw_text == rows[0].text
    assert parsed[1].raw_text == rows[1].text
    by_revision = {document.source.revision_id: document for document in parsed}
    for item in passages:
        document = by_revision[item.passage.revision_id]
        assert item.source_url == document.source.source_url
        assert document.document is not None
        assert (
            document.document.text[item.passage.char_start : item.passage.char_end]
            == item.passage.text
        )
        assert builder().validate_prepared(item.embedding_input) == item.embedding_input


def test_changed_snapshot_membership_preserves_passage_ids(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    first = write_jsonl_snapshot(
        source, [source_record("A vector has coordinates.")], wiki="fixturewiki", name="one"
    )
    second = type(first).create(wiki=first.wiki, name="two", dump=first.dump)
    for name, snapshot in (("first", first), ("second", second)):
        build_passages(
            source_root=tmp_path, snapshot=snapshot, builder=builder(), output=tmp_path / name
        )
    assert (tmp_path / "first/passages.jsonl").read_bytes() == (
        tmp_path / "second/passages.jsonl"
    ).read_bytes()
    assert (tmp_path / "first/run.json").read_bytes() != (tmp_path / "second/run.json").read_bytes()


def test_failure_and_existing_output_do_not_publish_a_run(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    snapshot = write_jsonl_snapshot(
        source, [source_record("A harbor shelters ships.")], wiki="fixturewiki", name="one"
    )
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("user content")
    with pytest.raises(FileExistsError):
        build_passages(source_root=tmp_path, snapshot=snapshot, builder=builder(), output=existing)
    assert (existing / "keep.txt").read_text() == "user content"
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="size"):
        build_passages(
            source_root=tmp_path, snapshot=snapshot, builder=builder(), output=tmp_path / "failed"
        )
    assert not (tmp_path / "failed").exists()


def test_passages_cli_builds_with_an_explicit_cached_adapter(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from wikivector.cli import main
    from wikivector.embedding.tokenization import PinnedTokenizer

    source = tmp_path / "source.jsonl"
    snapshot = write_jsonl_snapshot(
        source, [source_record("A scalar is a number.")], wiki="fixturewiki", name="cli"
    )
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(snapshot.model_dump_json())
    monkeypatch.setattr(PinnedTokenizer, "from_cache", lambda *args, **kwargs: CodepointTokenizer())
    assert (
        main(
            [
                "passages",
                "--source-root",
                str(tmp_path),
                "--snapshot",
                str(snapshot_path),
                "--output",
                str(tmp_path / "run"),
                "--cache-dir",
                str(tmp_path / "cached"),
                "--json",
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["documents"] == 1 and receipt["passages"] == 1


@pytest.mark.parametrize(
    "mutation",
    ["binding", "missing", "source_hash", "source_snapshot", "media_type", "empty_count"],
)
def test_receipt_rejects_inconsistent_provenance(tmp_path: Path, mutation: str) -> None:
    source = tmp_path / "source.jsonl"
    snapshot = write_jsonl_snapshot(
        source,
        [source_record("A vector is an element of a vector space.")],
        wiki="fixturewiki",
        name="receipt",
    )
    receipt = build_passages(
        source_root=tmp_path, snapshot=snapshot, builder=builder(), output=tmp_path / "run"
    )
    value = receipt.model_dump(mode="json")
    if mutation == "binding":
        value["chunking_spec"]["implementation_version"] = "unrelated-policy"
    elif mutation == "missing":
        value["artifacts"].pop()
    elif mutation == "source_hash":
        value["artifacts"][0]["sha256"] = "0" * 64
    elif mutation == "source_snapshot":
        value["artifacts"][1]["sha256"] = "0" * 64
    elif mutation == "media_type":
        value["artifacts"][-1]["media_type"] = "application/json"
    else:
        value["documents"] = 0
    with pytest.raises(ValueError):
        PassageBuildReceipt.model_validate_json(json.dumps(value))


@pytest.mark.fault
def test_failed_flush_does_not_publish_completion(tmp_path: Path, monkeypatch) -> None:
    import wikivector.pipeline as pipeline

    source = tmp_path / "source.jsonl"
    snapshot = write_jsonl_snapshot(
        source, [source_record("A scalar is a number.")], wiki="fixturewiki", name="flush"
    )

    def failed_flush(descriptor: int) -> None:
        raise OSError("simulated storage flush failure")

    monkeypatch.setattr(pipeline.os, "fsync", failed_flush)
    with pytest.raises(OSError, match="flush failure"):
        build_passages(
            source_root=tmp_path, snapshot=snapshot, builder=builder(), output=tmp_path / "run"
        )
    assert not (tmp_path / "run").exists()
    assert not list(tmp_path.glob(".wikivector-build-*"))
