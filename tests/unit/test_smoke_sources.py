"""Independent source-pin, attribution, offline replay, and publication checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import ValidationError

from wikivector.config import load_record
from wikivector.contracts import SourceRevision, SourceSnapshot
from wikivector.identity import document_id, revision_id
from wikivector.source import smoke
from wikivector.source.fixtures import JsonlSource, JsonlSourceRecord, SourceAttribution
from wikivector.source.smoke import (
    SmokeFetchReceipt,
    SmokeSourceManifest,
    SmokeSourcePin,
    download_revision,
    fetch_smoke_sources,
    record_from_response,
    verify_smoke_sources,
)
from wikivector.storage.base import ArtifactConflictError, ref_for_file
from wikivector.storage.fs import FilesystemArtifactStore

REPO = Path(__file__).resolve().parents[2]


def source_record(index: int, text: str, *, title: str | None = None) -> JsonlSourceRecord:
    page_id = 700 + index
    revid = 9_000 + index
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document = document_id("enwiki", page_id)
    title = title or f"Test article {index}"
    revision = SourceRevision(
        document_id=document,
        revision_id=revision_id(document, revid, checksum),
        wiki="enwiki",
        page_id=page_id,
        source_revision_id=revid,
        content_sha256=checksum,
        timestamp=datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC),
        source_url=f"https://en.wikipedia.org/w/index.php?oldid={revid}",
        title=title,
        language="en",
        namespace=0,
    )
    return JsonlSourceRecord(
        revision=revision,
        text=text,
        attribution=SourceAttribution(
            attribution=f"Wikipedia contributors to {title}",
            license="CC-BY-SA-4.0",
            license_url="https://creativecommons.org/licenses/by-sa/4.0/",
            history_url=f"https://en.wikipedia.org/w/index.php?curid={page_id}&action=history",
            modifications="None: complete decoded main-slot wikitext.",
        ),
    )


@pytest.fixture
def corpus() -> tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]]:
    records = (
        source_record(0, "'''Vectors''' encode text.\nCafé e\u0301, ∑ and 🧠 stay unchanged.\n"),
        source_record(1, "A harbor shelters ships.\n== Boats ==\n* A small boat\n"),
    )
    pins = tuple(
        SmokeSourcePin(
            revision=record.revision,
            wikitext_size_bytes=len(record.text.encode("utf-8")),
            topic_role="primary" if index == 0 else "unrelated-control",
            attribution=record.attribution,
        )
        for index, record in enumerate(records)
    )
    return SmokeSourceManifest(
        name="unit-smoke-v1", purpose="Offline source plumbing", articles=pins
    ), records


def payload_for(record: JsonlSourceRecord) -> dict[str, Any]:
    return {
        "batchcomplete": True,
        "query": {
            "pages": [
                {
                    "pageid": record.revision.page_id,
                    "ns": 0,
                    "title": record.revision.title,
                    "revisions": [
                        {
                            "revid": record.revision.source_revision_id,
                            "timestamp": record.revision.timestamp.isoformat().replace(
                                "+00:00", "Z"
                            ),
                            "slots": {
                                "main": {
                                    "contentmodel": "wikitext",
                                    "contentformat": "text/x-wiki",
                                    "content": record.text,
                                }
                            },
                        }
                    ],
                }
            ]
        },
    }


def payload_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def prepared(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], output: Path
) -> SmokeFetchReceipt:
    manifest, records = corpus
    by_revision = {record.revision.revision_id: record for record in records}
    return fetch_smoke_sources(
        manifest,
        output,
        fetcher=lambda pin, _agent: by_revision[pin.revision.revision_id],
        pause_seconds=0,
    )


def test_shipped_manifest_has_24_unique_full_articles_with_attribution() -> None:
    manifest = load_record(REPO / "configs/phase5-smoke-sources.json", SmokeSourceManifest)
    assert len(manifest.articles) == 24
    assert 20 <= len(manifest.articles) <= 50
    assert len({pin.revision.document_id for pin in manifest.articles}) == 24
    assert len({pin.revision.source_revision_id for pin in manifest.articles}) == 24
    assert {pin.topic_role for pin in manifest.articles} == {
        "primary",
        "supporting",
        "unrelated-control",
    }
    assert manifest.coverage == "complete-main-slot-wikitext"
    assert all(pin.attribution.license == "CC-BY-SA-4.0" for pin in manifest.articles)
    assert all(pin.attribution.history_url for pin in manifest.articles)
    assert all(
        pin.revision.source_url.endswith(f"oldid={pin.revision.source_revision_id}")
        for pin in manifest.articles
    )
    assert SmokeSourceManifest.model_validate_json(manifest.model_dump_json()) == manifest


@pytest.mark.parametrize("count", [0, 51])
def test_manifest_article_count_is_bounded(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], count: int
) -> None:
    manifest, _ = corpus
    with pytest.raises(ValidationError):
        SmokeSourceManifest(
            name="bad", purpose="bad count", articles=(manifest.articles[0],) * count
        )


def test_manifest_rejects_duplicate_documents_and_unknown_fields(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
) -> None:
    manifest, _ = corpus
    with pytest.raises(ValidationError, match="one pinned revision per document"):
        SmokeSourceManifest(name="bad", purpose="duplicates", articles=manifest.articles * 2)
    payload = manifest.model_dump(mode="json")
    payload["silently_ignore"] = True
    with pytest.raises(ValidationError, match="Extra inputs"):
        SmokeSourceManifest.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_url", "https://en.wikipedia.org/wiki/Unpinned"),
        ("language", "fr"),
        ("namespace", 1),
        ("is_redirect", True),
    ],
)
def test_pin_rejects_nonarticle_or_unpinned_source(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], field: str, value: object
) -> None:
    manifest, _ = corpus
    payload = manifest.articles[0].model_dump(mode="json")
    payload["revision"][field] = value
    with pytest.raises(ValidationError):
        SmokeSourcePin.model_validate_json(json.dumps(payload))


def test_pin_requires_contributor_history(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
) -> None:
    manifest, _ = corpus
    payload = manifest.articles[0].model_dump(mode="json")
    payload["attribution"]["history_url"] = None
    with pytest.raises(ValidationError, match="history"):
        SmokeSourcePin.model_validate_json(json.dumps(payload))


def test_api_response_keeps_exact_unicode_and_reviewed_title_after_a_move(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
) -> None:
    manifest, records = corpus
    payload = payload_for(records[0])
    payload["query"]["pages"][0]["title"] = "A later page title"
    result = record_from_response(payload_bytes(payload), manifest.articles[0])
    assert result == records[0]
    assert len(result.text.encode("utf-8")) != len(result.text)
    assert "e\u0301" in result.text
    assert result.revision.title == records[0].revision.title


@pytest.mark.parametrize(
    "kind",
    [
        "api-error",
        "missing-query",
        "missing-page",
        "extra-page",
        "missing-revision",
        "extra-revision",
        "wrong-page",
        "bool-page",
        "string-page",
        "wrong-ns",
        "bool-ns",
        "wrong-revid",
        "float-revid",
        "wrong-time",
        "naive-time",
        "missing-slot",
        "wrong-contentmodel",
        "missing-content",
        "nonstring-content",
        "changed-content",
        "added-newline",
    ],
)
def test_api_errors_and_wrong_revision_data_fail(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], kind: str
) -> None:
    manifest, records = corpus
    payload = payload_for(records[0])
    page = payload["query"]["pages"][0]
    revision = page["revisions"][0]
    slot = revision["slots"]["main"]
    if kind == "api-error":
        payload["error"] = {"code": "maxlag", "info": "retry explicitly"}
    elif kind == "missing-query":
        del payload["query"]
    elif kind == "missing-page":
        payload["query"]["pages"] = []
    elif kind == "extra-page":
        payload["query"]["pages"].append(page)
    elif kind == "missing-revision":
        page["revisions"] = []
    elif kind == "extra-revision":
        page["revisions"].append(revision)
    elif kind in {"wrong-page", "bool-page", "string-page"}:
        page["pageid"] = {"wrong-page": 999, "bool-page": True, "string-page": str(page["pageid"])}[
            kind
        ]
    elif kind in {"wrong-ns", "bool-ns"}:
        page["ns"] = 1 if kind == "wrong-ns" else False
    elif kind in {"wrong-revid", "float-revid"}:
        revision["revid"] = 999 if kind == "wrong-revid" else float(revision["revid"])
    elif kind == "wrong-time":
        revision["timestamp"] = "2024-01-02T03:04:06Z"
    elif kind == "naive-time":
        revision["timestamp"] = "2024-01-02T03:04:05"
    elif kind == "missing-slot":
        del revision["slots"]["main"]
    elif kind == "wrong-contentmodel":
        slot["contentmodel"] = "json"
    elif kind == "missing-content":
        del slot["content"]
    elif kind == "nonstring-content":
        slot["content"] = [records[0].text]
    elif kind == "changed-content":
        slot["content"] = records[0].text.replace("Vectors", "Objects")
    elif kind == "added-newline":
        slot["content"] += "\n"
    else:
        raise AssertionError(kind)
    with pytest.raises(ValueError):
        record_from_response(payload_bytes(payload), manifest.articles[0])


@pytest.mark.parametrize(
    "where,flag",
    [("revision", "texthidden"), ("revision", "suppressed"), ("slot", "contenthidden")],
)
def test_explicit_suppression_rejects_even_a_contradictory_content_string(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], where: str, flag: str
) -> None:
    manifest, records = corpus
    payload = payload_for(records[0])
    revision = payload["query"]["pages"][0]["revisions"][0]
    target = revision if where == "revision" else revision["slots"]["main"]
    target[flag] = True
    with pytest.raises(ValueError, match="hidden|suppressed|accessible"):
        record_from_response(payload_bytes(payload), manifest.articles[0])


@pytest.mark.parametrize(
    "payload",
    [
        b"[]",
        b"null",
        b'{"query": null}',
        b'{"query": {}, "query": {}}',
        b'{"value": NaN}',
        b"\xff",
        b"{broken",
    ],
)
def test_api_json_is_strict(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], payload: bytes
) -> None:
    with pytest.raises(ValueError):
        record_from_response(payload, corpus[0].articles[0])


def test_api_response_size_bound(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke, "MAX_API_BYTES", 8)
    with pytest.raises(ValueError, match="bounded download"):
        record_from_response(b" " * 9, corpus[0].articles[0])


def test_only_explicit_download_builds_a_revision_pinned_bounded_request(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, records = corpus
    requests = []
    reads = []

    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def read(self, amount: int) -> bytes:
            reads.append(amount)
            return payload_bytes(payload_for(records[0]))

    def open_request(request: Any, *, timeout: int) -> Response:
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr(smoke, "urlopen", open_request)
    assert download_revision(manifest.articles[0], "unit-test/research") == records[0]
    assert len(requests) == 1
    request, timeout = requests[0]
    query = parse_qs(urlsplit(request.full_url).query)
    assert query["revids"] == [str(records[0].revision.source_revision_id)]
    assert query["rvslots"] == ["main"]
    assert "titles" not in query
    assert request.get_header("User-agent") == "unit-test/research"
    assert timeout == 45
    assert reads == [smoke.MAX_API_BYTES + 1]


def test_published_corpus_roundtrips_links_attribution_and_exact_bytes(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], tmp_path: Path
) -> None:
    manifest, records = corpus
    output = tmp_path / "source"
    receipt = prepared(corpus, output)
    assert receipt.documents == 2
    assert receipt.configuration_sha256 == manifest.configuration_sha256
    assert tuple(JsonlSource(output).iter_records(receipt.source_snapshot)) == records
    assert verify_smoke_sources(output, expected_manifest=manifest) == receipt
    assert {artifact.path for artifact in receipt.artifacts} == {
        "source.jsonl",
        "source-snapshot.json",
        "source-manifest.json",
    }
    assert SmokeFetchReceipt.model_validate_json(receipt.model_dump_json()) == receipt


def test_complete_retry_verifies_without_fetch_or_sleep(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "source"
    receipt = prepared(corpus, output)
    before = {file.name: file.read_bytes() for file in output.iterdir() if file.is_file()}

    def forbidden(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("complete cache must not download or sleep")

    monkeypatch.setattr(smoke.time, "sleep", forbidden)
    monkeypatch.setattr(smoke, "urlopen", forbidden)
    assert fetch_smoke_sources(corpus[0], output, fetcher=forbidden) == receipt
    assert {file.name: file.read_bytes() for file in output.iterdir() if file.is_file()} == before


@pytest.mark.parametrize("field", ["attribution", "body"])
def test_misbehaving_fetcher_fails_before_publication(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], tmp_path: Path, field: str
) -> None:
    manifest, records = corpus
    data = records[0].model_dump()
    if field == "attribution":
        data["attribution"] = records[1].attribution
        wrong = JsonlSourceRecord.model_validate(data)
    else:
        data["text"] = records[0].text + "injected"
        wrong = JsonlSourceRecord.model_construct(**data)
    output = tmp_path / "source"
    with pytest.raises(ValueError, match="differs"):
        fetch_smoke_sources(manifest, output, fetcher=lambda _pin, _agent: wrong, pause_seconds=0)
    assert not (output / "fetch-receipt.json").exists()


@pytest.mark.parametrize(
    "filename", ["source.jsonl", "source-snapshot.json", "source-manifest.json"]
)
def test_modified_published_bytes_are_detected_before_reuse(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], tmp_path: Path, filename: str
) -> None:
    output = tmp_path / "source"
    prepared(corpus, output)
    path = output / filename
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="mismatch"):
        verify_smoke_sources(output)


def rewrite_corpus_and_receipt(output: Path, rows: list[dict[str, Any]]) -> None:
    """Recompute outer checksums to test deeper attribution/row verification."""
    previous = load_record(output / "fetch-receipt.json", SmokeFetchReceipt)
    source = output / "source.jsonl"
    source.chmod(0o644)
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    source_ref = ref_for_file(source, "source.jsonl", "application/x-ndjson")
    snapshot = SourceSnapshot.create(
        wiki="enwiki", name=previous.source_snapshot.name, dump=source_ref
    )
    snapshot_path = output / "source-snapshot.json"
    snapshot_path.chmod(0o644)
    snapshot_path.write_text(snapshot.model_dump_json() + "\n")
    snapshot_ref = ref_for_file(snapshot_path, "source-snapshot.json", "application/json")
    manifest_ref = next(item for item in previous.artifacts if item.path == "source-manifest.json")
    receipt = SmokeFetchReceipt(
        configuration_sha256=previous.configuration_sha256,
        source_snapshot=snapshot,
        documents=len(rows),
        artifacts=(manifest_ref, snapshot_ref, source_ref),
    )
    receipt_path = output / "fetch-receipt.json"
    receipt_path.chmod(0o644)
    receipt_path.write_text(receipt.model_dump_json() + "\n")


@pytest.mark.parametrize("mutation", ["attribution", "omission", "duplication", "reordering"])
def test_deeper_source_checks_reject_tamper_even_with_recomputed_outer_hashes(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], tmp_path: Path, mutation: str
) -> None:
    output = tmp_path / "source"
    prepared(corpus, output)
    rows = [record.model_dump(mode="json") for record in corpus[1]]
    if mutation == "attribution":
        rows[0]["attribution"]["attribution"] = "Wrong contributors"
    elif mutation == "omission":
        rows.pop()
    elif mutation == "duplication":
        rows[1] = rows[0]
    elif mutation == "reordering":
        rows.reverse()
    rewrite_corpus_and_receipt(output, rows)
    with pytest.raises(ValueError):
        verify_smoke_sources(output, expected_manifest=corpus[0])


@pytest.mark.fault
@pytest.mark.parametrize(
    "fail_key",
    ["source-manifest.json", "source-snapshot.json", "source.jsonl", "fetch-receipt.json"],
)
def test_interruption_never_commits_receipt_before_every_source_artifact(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_key: str,
) -> None:
    output = tmp_path / "source"
    publish = FilesystemArtifactStore.publish
    attempted = []

    def fail_at_key(self: FilesystemArtifactStore, source: Path, artifact: Any) -> None:
        attempted.append(artifact.path)
        if artifact.path == fail_key:
            raise OSError("simulated publication interruption")
        publish(self, source, artifact)

    monkeypatch.setattr(FilesystemArtifactStore, "publish", fail_at_key)
    with pytest.raises(OSError, match="interruption"):
        prepared(corpus, output)
    assert not (output / "fetch-receipt.json").exists()
    published = {file.name: file.read_bytes() for file in output.iterdir() if file.is_file()}
    monkeypatch.setattr(FilesystemArtifactStore, "publish", publish)
    receipt = prepared(corpus, output)
    assert verify_smoke_sources(output, expected_manifest=corpus[0]) == receipt
    assert all((output / name).read_bytes() == content for name, content in published.items())
    assert attempted[-1] == fail_key


@pytest.mark.fault
def test_lost_receipt_acknowledgement_can_recover_without_another_download(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "source"
    publish = FilesystemArtifactStore.publish

    def lose_ack(self: FilesystemArtifactStore, source: Path, artifact: Any) -> None:
        publish(self, source, artifact)
        if artifact.path == "fetch-receipt.json":
            raise OSError("lost durable receipt acknowledgement")

    monkeypatch.setattr(FilesystemArtifactStore, "publish", lose_ack)
    with pytest.raises(OSError, match="acknowledgement"):
        prepared(corpus, output)
    receipt = verify_smoke_sources(output, expected_manifest=corpus[0])

    def forbidden(*_args: object) -> Any:
        raise AssertionError("must reuse completed source")

    assert fetch_smoke_sources(corpus[0], output, fetcher=forbidden) == receipt


def test_conflicting_existing_source_is_not_overwritten(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]], tmp_path: Path
) -> None:
    output = tmp_path / "source"
    output.mkdir()
    conflicting = output / "source.jsonl"
    conflicting.write_bytes(b"existing unrelated bytes")
    with pytest.raises(ArtifactConflictError):
        prepared(corpus, output)
    assert conflicting.read_bytes() == b"existing unrelated bytes"
    assert not (output / "fetch-receipt.json").exists()


@pytest.mark.parametrize("complete", [False, True])
def test_different_manifest_cannot_reuse_existing_namespace(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    complete: bool,
) -> None:
    output = tmp_path / "source"
    prepared(corpus, output)
    if not complete:
        (output / "fetch-receipt.json").unlink()
    values = corpus[0].model_dump()
    values["purpose"] = "A different configuration"
    different = SmokeSourceManifest.model_validate(values)

    def forbidden(*_args: object) -> Any:
        raise AssertionError("different configuration must fail before network")

    with pytest.raises(ValueError, match="differ"):
        fetch_smoke_sources(different, output, fetcher=forbidden)


def cli_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "smoke_fetch_script", REPO / "scripts/fetch_smoke_sources.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("cached", [False, True])
def test_verify_only_cli_never_calls_a_download(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cached: bool,
) -> None:
    manifest_path = tmp_path / "pins.json"
    manifest_path.write_text(corpus[0].model_dump_json())
    output = tmp_path / "source"
    if cached:
        prepared(corpus, output)
    module = cli_module()

    def forbidden(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("--verify-only must not download")

    monkeypatch.setattr(module, "fetch_smoke_sources", forbidden)
    monkeypatch.setattr(smoke, "urlopen", forbidden)
    result = module.main(
        ["--manifest", str(manifest_path), "--output", str(output), "--verify-only"]
    )
    captured = capsys.readouterr()
    assert result == (0 if cached else 1)
    if cached:
        report = json.loads(captured.out)
        assert report["downloads_requested"] is False
        assert report["documents"] == 2
        assert report["source_root"] == str(output)
    else:
        assert "smoke-fetch" in captured.err
        assert not output.exists()


def test_cli_explicit_fetch_selects_the_download_boundary(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = tmp_path / "pins.json"
    manifest_path.write_text(corpus[0].model_dump_json())
    output = tmp_path / "source"
    module = cli_module()
    calls = []

    def fake_fetch(
        manifest: SmokeSourceManifest, target: Path, *, user_agent: str
    ) -> SmokeFetchReceipt:
        calls.append((manifest, target, user_agent))
        return prepared(corpus, target)

    monkeypatch.setattr(module, "fetch_smoke_sources", fake_fetch)
    assert (
        module.main(
            [
                "--manifest",
                str(manifest_path),
                "--output",
                str(output),
                "--user-agent",
                "unit/research",
            ]
        )
        == 0
    )
    assert calls == [(corpus[0], output, "unit/research")]
    assert json.loads(capsys.readouterr().out)["downloads_requested"] is True


@pytest.mark.parametrize(
    "setting,value",
    [
        ("user_agent", ""),
        ("user_agent", "header\ninjection"),
        ("pause_seconds", -1),
        ("pause_seconds", 6),
        ("pause_seconds", float("nan")),
    ],
)
def test_fetch_rejects_invalid_network_options_before_io(
    corpus: tuple[SmokeSourceManifest, tuple[JsonlSourceRecord, ...]],
    tmp_path: Path,
    setting: str,
    value: Any,
) -> None:
    output = tmp_path / "source"
    options = {setting: value}
    with pytest.raises(ValueError):
        fetch_smoke_sources(corpus[0], output, **options)
    assert not output.exists()
