"""The pilot fetcher samples real dump units; ordinary tests never download them."""

from __future__ import annotations

import bz2
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest

from wikivector.config import load_record
from wikivector.contracts import ArtifactRef
from wikivector.source import dump_sample
from wikivector.source.dump_sample import (
    DumpDownloadPin,
    DumpSampleManifest,
    DumpShardPin,
    derive_samples,
    download_pin,
    fetch_dump_sample,
    verify_dump_sample,
)
from wikivector.storage.fs import FilesystemArtifactStore

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def corpus() -> tuple[DumpSampleManifest, dict[str, bytes]]:
    """Tiny synthetic multistream dump with one header, four units and a footer."""
    name = "enwiki-20261101-pages-articles-multistream1.xml-p1p40.bz2"
    index_name = name.replace("-multistream", "-multistream-index").replace(".xml-", ".txt-")
    base = "https://dumps.wikimedia.org/enwiki/20261101/"
    seed = "offline-pilot-test-v1"
    header = bz2.compress(
        b'<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" xml:lang="en">'
        b"<siteinfo><dbname>enwiki</dbname></siteinfo>\n"
    )
    chunks = []
    indexes = []
    offsets = []
    offset = len(header)
    for start in (1, 11, 21, 31):
        pages = []
        offsets.append(offset)
        for page_id in range(start, start + 10):
            title = 'Research & "Discovery"' if page_id == 2 else f"Café {page_id}"
            text = "Some uncurated article text.\n"
            if page_id % 3 == 0:
                text += "* A list entry\n"
            if page_id % 4 == 0:
                text += "{|\n! Labeled column\n| Cell\n|}\n"
            if page_id % 6 == 0:
                text += "<math>x+y</math>\n"
            if page_id % 11 == 0:
                text += "Long supporting content. " * 1000
            redirect = ""
            if page_id % 5 == 0:
                text = "#REDIRECT [[Other page]]\n"
                redirect = '<redirect title="Other page"/>'
            namespace = 4 if page_id % 9 == 0 else 0
            pages.append(
                f"  <page><title>{escape(title)}</title><ns>{namespace}</ns>"
                f"<id>{page_id}</id>{redirect}<revision><id>{1000 + page_id}</id>"
                f"<text>{escape(text)}</text></revision></page>\n".encode()
            )
            escaped_title = escape(title, {'"': "&quot;"})
            indexes.append(f"{offset}:{page_id}:{escaped_title}\n")
        data = bz2.compress(b"".join(pages))
        chunks.append(data)
        offset += len(data)
    footer = bz2.compress(b"</mediawiki>\n")
    parent = header + b"".join(chunks) + footer
    index = bz2.compress("".join(indexes).encode())
    status = json.dumps(
        {
            "jobs": {
                "articlesmultistreamdump": {
                    "status": "done",
                    "files": {
                        name: {
                            "size": len(parent),
                            "sha1": hashlib.sha1(parent).hexdigest(),
                            "url": "/enwiki/20261101/" + name,
                        },
                        index_name: {
                            "size": len(index),
                            "sha1": hashlib.sha1(index).hexdigest(),
                            "url": "/enwiki/20261101/" + index_name,
                        },
                    },
                }
            }
        }
    ).encode()
    payloads: dict[str, bytes] = {}

    def pin(
        key: str,
        payload: bytes,
        *,
        url: str,
        byte_range: tuple[int, int] | None = None,
        sha1: str | None = None,
    ) -> DumpDownloadPin:
        payloads[key] = payload
        return DumpDownloadPin(
            url=url,
            artifact=ArtifactRef(
                path=key,
                sha256=hashlib.sha256(payload).hexdigest(),
                size_bytes=len(payload),
                media_type="application/octet-stream",
            ),
            byte_range=byte_range,
            parent_size_bytes=len(parent) if byte_range is not None else None,
            sha1=sha1,
        )

    units = []
    for position, start in enumerate(offsets):
        end = offsets[position + 1] - 1 if position + 1 < len(offsets) else len(parent) - 1
        units.append(
            pin(
                f"raw/unit-{start}.bz2",
                parent[start : end + 1],
                url=base + name,
                byte_range=(start, end),
            )
        )
    units.sort(
        key=lambda unit: hashlib.sha256(
            f"{seed}\0unit\0{name}\0{unit.byte_range[0]}".encode()
        ).digest()
    )
    manifest = DumpSampleManifest(
        name="synthetic-dump-pilot",
        dump_date="20261101",
        seed=seed,
        pilot_page_count=6,
        stress_per_feature=1,
        dumpstatus=pin("raw/dumpstatus.json", status, url=base + "dumpstatus.json"),
        header=pin("raw/header.bz2", header, url=base + name, byte_range=(0, len(header) - 1)),
        shards=(
            DumpShardPin(
                name=name,
                url=base + name,
                size_bytes=len(parent),
                published_sha1=hashlib.sha1(parent).hexdigest(),
                index=pin(
                    "raw/index.bz2",
                    index,
                    url=base + index_name,
                    sha1=hashlib.sha1(index).hexdigest(),
                ),
                units=tuple(units),
            ),
        ),
        limitations="Synthetic fixture only; never evidence about semantic or real-dump quality.",
    )
    return manifest, payloads


def prepared(corpus: tuple[DumpSampleManifest, dict[str, bytes]], output: Path) -> Any:
    manifest, payloads = corpus
    return fetch_dump_sample(
        manifest, output, fetcher=lambda pin, _agent: payloads[pin.artifact.path]
    )


def test_shipped_manifest_bounds_real_dump_downloads_and_documents_partial_verification() -> None:
    manifest = load_record(REPO / "configs/phase6-dump-sample.json", DumpSampleManifest)
    assert manifest.dump_date == "20261101"
    assert len(manifest.shards) == 3
    assert [len(shard.units) for shard in manifest.shards] == [2, 2, 2]
    assert manifest.pilot_page_count == 64
    assert sum(pin.artifact.size_bytes for pin in manifest.downloads) == 14_671_220
    assert all(shard.index.sha1 for shard in manifest.shards)
    assert all(unit.sha1 is None for shard in manifest.shards for unit in shard.units)
    assert DumpSampleManifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_deterministic_page_hash_sample_is_independent_of_topic_and_disjoint_from_stress(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]],
) -> None:
    manifest, payloads = corpus
    first, metadata = derive_samples(manifest, lambda pin: payloads[pin.artifact.path])
    second, again = derive_samples(manifest, lambda pin: payloads[pin.artifact.path])
    assert first == second
    assert metadata == again
    expected = sorted(
        range(1, 41),
        key=lambda page: hashlib.sha256(f"{manifest.seed}\0page\0{page}".encode()).digest(),
    )[:6]
    pilot = [page["page_id"] for page in metadata["pilot"]]
    stress = [page["page_id"] for page in metadata["stress"]]
    assert pilot == sorted(expected)
    assert set(pilot).isdisjoint(stress)
    assert len(stress) == len(set(stress))
    assert metadata["candidate_pages"] == 40
    assert metadata["candidate_namespace_counts"] == {"0": 36, "4": 4}
    assert metadata["parent_xml_sha1_verified"] is False
    assert "<mediawiki" in first["pilot.xml"].decode()
    for page in metadata["pilot"] + metadata["stress"]:
        assert page["source_url"].endswith(f"oldid={1000 + page['page_id']}")
        assert "action=history" in page["history_url"]


def test_index_titles_decode_xml_entities_and_shared_offsets_once(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]],
) -> None:
    manifest, payloads = corpus
    shard = manifest.shards[0]
    groups = dump_sample._index(payloads[shard.index.artifact.path], shard.size_bytes)
    assert len(groups) == 4
    assert [len(pages) for pages in groups.values()] == [10, 10, 10, 10]
    assert (
        next(title for pages in groups.values() for page, title in pages if page == 2)
        == 'Research & "Discovery"'
    )


def test_redirect_directive_is_not_classified_as_list(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]],
) -> None:
    manifest, payloads = corpus
    _, metadata = derive_samples(manifest, lambda pin: payloads[pin.artifact.path])
    for page in metadata["pilot"] + metadata["stress"]:
        if "redirect" in page["features"]:
            assert "list" not in page["features"]


def test_cache_replay_is_offline_and_reconstructs_original_ranges(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]], tmp_path: Path
) -> None:
    result = prepared(corpus, tmp_path / "sample")

    def forbidden(*_args: Any) -> bytes:
        raise AssertionError("completed cache must never download")

    assert fetch_dump_sample(corpus[0], tmp_path / "sample", fetcher=forbidden) == result
    assert verify_dump_sample(tmp_path / "sample", expected_manifest=corpus[0]) == result


@pytest.mark.parametrize("key", ["pilot.xml", "stress.xml", "selection.json", "raw/index.bz2"])
def test_any_tampered_artifact_fails_offline_verification(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]], tmp_path: Path, key: str
) -> None:
    prepared(corpus, tmp_path)
    path = tmp_path / key
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        verify_dump_sample(tmp_path)


@pytest.mark.fault
def test_interrupted_derivation_has_no_receipt_and_retry_reuses_raw_downloads(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish = FilesystemArtifactStore.publish

    def fail(self: FilesystemArtifactStore, source: Path, artifact: ArtifactRef) -> None:
        if artifact.path == "selection.json":
            raise OSError("simulated interrupted publication")
        publish(self, source, artifact)

    monkeypatch.setattr(FilesystemArtifactStore, "publish", fail)
    with pytest.raises(OSError, match="interrupted"):
        prepared(corpus, tmp_path)
    assert not (tmp_path / "fetch-receipt.json").exists()
    monkeypatch.setattr(FilesystemArtifactStore, "publish", publish)

    def forbidden(*_args: Any) -> bytes:
        raise AssertionError("durable raw bytes must be reused")

    receipt = fetch_dump_sample(corpus[0], tmp_path, fetcher=forbidden)
    assert receipt.candidates == 40
    assert verify_dump_sample(tmp_path) == receipt


def test_missing_cache_does_not_create_output(tmp_path: Path) -> None:
    path = tmp_path / "missing"
    with pytest.raises(ValueError, match="dump-fetch"):
        verify_dump_sample(path)
    assert not path.exists()


@pytest.mark.parametrize("mutation", ["range-count", "range-sha1", "full-parent-size", "http-url"])
def test_download_pin_rejects_false_range_claims(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]], mutation: str
) -> None:
    manifest, _ = corpus
    values = manifest.header.model_dump(mode="json")
    if mutation == "range-count":
        values["byte_range"][1] -= 1
    elif mutation == "range-sha1":
        values["sha1"] = "0" * 40
    elif mutation == "full-parent-size":
        values["byte_range"] = None
    else:
        values["url"] = values["url"].replace("https://", "http://")
    with pytest.raises(ValueError):
        DumpDownloadPin.model_validate_json(json.dumps(values))


@pytest.mark.parametrize(
    "status,content_range,encoding",
    [(200, "correct", "identity"), (206, "bytes 0-1/2", "identity"), (206, "correct", "gzip")],
)
def test_http_ranges_refuse_full_download_or_wrong_offsets_before_body_read(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]],
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    content_range: str,
    encoding: str,
) -> None:
    pin = corpus[0].header
    start, end = pin.byte_range

    class Response:
        def __enter__(self) -> Any:
            self.status = status
            self.headers = {
                "Content-Encoding": encoding,
                "Content-Range": f"bytes {start}-{end}/{pin.parent_size_bytes}"
                if content_range == "correct"
                else content_range,
            }
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def read(self, *_args: Any) -> bytes:
            raise AssertionError("unverified transfer must not read its body")

    monkeypatch.setattr(dump_sample, "urlopen", lambda *_args, **_kwargs: Response())
    with pytest.raises(ValueError):
        download_pin(pin, "WikiVector/tests")


def test_download_checks_pinned_bytes_even_when_http_range_is_correct(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]], monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, _ = corpus
    pin = manifest.header
    start, end = pin.byte_range

    class Response:
        status = 206
        headers = {"Content-Range": f"bytes {start}-{end}/{pin.parent_size_bytes}"}

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def read(self, limit: int) -> bytes:
            assert limit == pin.artifact.size_bytes + 1
            return b"x" * pin.artifact.size_bytes

    monkeypatch.setattr(dump_sample, "urlopen", lambda *_args, **_kwargs: Response())
    with pytest.raises(ValueError, match="SHA-256"):
        download_pin(pin, "WikiVector/tests")


def test_truncated_or_extra_compressed_streams_are_not_complete_units() -> None:
    data = bz2.compress(b"<page/>")
    with pytest.raises(ValueError, match="complete"):
        dump_sample._decompress(data[:-5], single_stream=True)
    with pytest.raises(ValueError, match="complete"):
        dump_sample._decompress(data + bz2.compress(b"<page/>"), single_stream=True)
    with pytest.raises(ValueError, match="closing XML"):
        dump_sample._decompress(
            data + bz2.compress(b"<page/>"), single_stream=True, allow_footer=True
        )
    assert (
        dump_sample._decompress(
            data + bz2.compress(b"</mediawiki>\n"), single_stream=True, allow_footer=True
        )
        == b"<page/></mediawiki>\n"
    )


def test_shard_or_unit_order_cannot_silently_change_the_sampling_rule(
    corpus: tuple[DumpSampleManifest, dict[str, bytes]],
) -> None:
    manifest, payloads = corpus
    values = manifest.model_dump(mode="json")
    values["shards"][0]["units"].reverse()
    different = DumpSampleManifest.model_validate_json(json.dumps(values))
    with pytest.raises(ValueError, match="unique-offset hash rule"):
        derive_samples(different, lambda pin: payloads[pin.artifact.path])
