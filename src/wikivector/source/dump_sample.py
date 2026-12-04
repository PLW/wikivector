"""Explicit acquisition and offline verification of a bounded real-dump pilot.

The sampling frame is a reproducible subset of complete compressed streams from
the full published shard inventory. It is not a population-uniform Wikipedia
sample. Original compressed bytes, full indexes and dumpstatus are retained;
their checksums never claim that an unfetched parent XML shard was verified.
"""

from __future__ import annotations

import bz2
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pydantic import Field, model_validator

from wikivector.config import load_record
from wikivector.contracts import ArtifactRef, NonBlank, Record
from wikivector.identity import config_hash
from wikivector.storage.base import publish_bytes
from wikivector.storage.fs import FilesystemArtifactStore

DEFAULT_USER_AGENT = "WikiVector/0.7 (https://github.com/PLW/wikivector; bounded dump pilot)"
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_CANDIDATE_BYTES = 128 * 1024 * 1024
STRESS_FEATURES = (
    "math",
    "table",
    "list",
    "unicode-title",
    "long-text",
    "redirect",
    "non-main-namespace",
)


class DumpDownloadPin(Record):
    """A complete small file or an exact inclusive HTTP byte range."""

    url: NonBlank
    artifact: ArtifactRef
    sha1: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    byte_range: tuple[int, int] | None = None
    parent_size_bytes: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def bounded_download(self) -> Self:
        parsed = urlsplit(self.url)
        if parsed.scheme != "https" or parsed.hostname != "dumps.wikimedia.org":
            raise ValueError("pilot pins must name the official HTTPS dump host")
        if parsed.username or parsed.password or parsed.fragment or parsed.query:
            raise ValueError("dump URL must not contain credentials, query or fragment")
        if not 0 < self.artifact.size_bytes <= MAX_DOWNLOAD_BYTES:
            raise ValueError("download must be nonempty and within the 64 MiB bound")
        if self.byte_range is None:
            if self.parent_size_bytes is not None:
                raise ValueError("complete file must not declare a partial parent size")
        else:
            start, end = self.byte_range
            if start < 0 or end < start or end - start + 1 != self.artifact.size_bytes:
                raise ValueError("inclusive byte range differs from pinned byte count")
            if self.parent_size_bytes is None or end >= self.parent_size_bytes:
                raise ValueError("range must be within the declared parent size")
            if self.sha1 is not None:
                raise ValueError("range must not claim the complete parent's SHA-1")
        return self


class DumpShardPin(Record):
    name: NonBlank
    url: NonBlank
    size_bytes: int = Field(gt=0)
    published_sha1: str = Field(pattern=r"^[0-9a-f]{40}$")
    index: DumpDownloadPin
    units: tuple[DumpDownloadPin, ...] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def complete_units(self) -> Self:
        if self.index.byte_range is not None or self.index.sha1 is None:
            raise ValueError("multistream index must be a complete SHA-1-pinned file")
        for unit in self.units:
            if (
                unit.byte_range is None
                or unit.url != self.url
                or unit.parent_size_bytes != self.size_bytes
            ):
                raise ValueError("unit must declare a range of its exact parent shard")
        if len({unit.byte_range for unit in self.units}) != len(self.units):
            raise ValueError("a compressed stream unit must be scheduled only once")
        return self


class DumpSampleManifest(Record):
    record_type: Literal["dump_sample_manifest"] = "dump_sample_manifest"
    name: NonBlank
    wiki: Literal["enwiki"] = "enwiki"
    language: Literal["en"] = "en"
    dump_date: str = Field(pattern=r"^[0-9]{8}$")
    seed: NonBlank
    sampling_rule: Literal["sha256-shards-units-pages-v1"] = "sha256-shards-units-pages-v1"
    pilot_page_count: int = Field(ge=1, le=100)
    stress_per_feature: int = Field(ge=1, le=3)
    dumpstatus: DumpDownloadPin
    header: DumpDownloadPin
    shards: tuple[DumpShardPin, ...] = Field(min_length=1, max_length=8)
    limitations: NonBlank
    attribution: NonBlank = (
        "English Wikipedia contributors; exact revision/history URLs in selection.json."
    )
    license: Literal["CC-BY-SA-4.0"] = "CC-BY-SA-4.0"
    license_url: Literal["https://creativecommons.org/licenses/by-sa/4.0/"] = (
        "https://creativecommons.org/licenses/by-sa/4.0/"
    )

    @model_validator(mode="after")
    def layout(self) -> Self:
        if self.dumpstatus.byte_range is not None:
            raise ValueError("dumpstatus must be downloaded completely")
        if (
            self.dumpstatus.url
            != f"https://dumps.wikimedia.org/enwiki/{self.dump_date}/dumpstatus.json"
        ):
            raise ValueError("dumpstatus URL differs from the declared snapshot")
        if len({shard.name for shard in self.shards}) != len(self.shards):
            raise ValueError("duplicate selected shard")
        first = self.shards[0]
        if (
            self.header.url != first.url
            or self.header.byte_range is None
            or self.header.byte_range[0] != 0
            or self.header.parent_size_bytes != first.size_bytes
        ):
            raise ValueError("header must be the first selected shard's initial stream")
        paths = [pin.artifact.path for pin in self.downloads]
        reserved = {
            "sample-manifest.json",
            "pilot.xml",
            "stress.xml",
            "selection.json",
            "fetch-receipt.json",
        }
        if len(paths) != len(set(paths)) or set(paths) & reserved:
            raise ValueError("download paths must be unique and cannot shadow derived outputs")
        if sum(pin.artifact.size_bytes for pin in self.downloads) > 512 * 1024 * 1024:
            raise ValueError("pilot acquisition exceeds the total 512 MiB bound")
        return self

    @property
    def downloads(self) -> tuple[DumpDownloadPin, ...]:
        return (self.dumpstatus, self.header) + tuple(
            pin for shard in self.shards for pin in (shard.index, *shard.units)
        )

    @property
    def configuration_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class DumpSampleReceipt(Record):
    record_type: Literal["dump_sample_receipt"] = "dump_sample_receipt"
    configuration_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidates: int = Field(gt=0)
    pilot_pages: int = Field(gt=0)
    stress_pages: int = Field(ge=0)
    parent_xml_sha1_verified: Literal[False] = False
    artifacts: tuple[ArtifactRef, ...]

    @model_validator(mode="after")
    def unique_artifacts(self) -> Self:
        if len({ref.path for ref in self.artifacts}) != len(self.artifacts):
            raise ValueError("duplicate fetch receipt artifact")
        return self


def _check_bytes(pin: DumpDownloadPin, payload: bytes) -> None:
    if (
        len(payload) != pin.artifact.size_bytes
        or hashlib.sha256(payload).hexdigest() != pin.artifact.sha256
    ):
        raise ValueError(f"download byte count or SHA-256 mismatch: {pin.artifact.path}")
    if pin.sha1 is not None and hashlib.sha1(payload).hexdigest() != pin.sha1:
        raise ValueError(f"complete-file published SHA-1 mismatch: {pin.artifact.path}")


def download_pin(pin: DumpDownloadPin, user_agent: str) -> bytes:
    """Explicit network boundary; never silently fall back to a full XML download."""
    if not user_agent.strip() or "\n" in user_agent or "\r" in user_agent:
        raise ValueError("a nonempty single-line User-Agent is required")
    headers = {"User-Agent": user_agent, "Accept-Encoding": "identity"}
    if pin.byte_range is not None:
        start, end = pin.byte_range
        headers["Range"] = f"bytes={start}-{end}"
    with urlopen(Request(pin.url, headers=headers), timeout=60) as response:
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("encoded HTTP transfer cannot establish exact compressed offsets")
        if pin.byte_range is None:
            if response.status != 200:
                raise ValueError("complete file download requires HTTP 200")
        else:
            start, end = pin.byte_range
            expected = f"bytes {start}-{end}/{pin.parent_size_bytes}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("range download requires HTTP 206 with the exact Content-Range")
        payload: bytes = response.read(pin.artifact.size_bytes + 1)
    _check_bytes(pin, payload)
    return payload


def _rank(seed: str, kind: str, value: str) -> bytes:
    return hashlib.sha256(f"{seed}\0{kind}\0{value}".encode()).digest()


def _decompress(data: bytes, *, single_stream: bool = False, allow_footer: bool = False) -> bytes:
    if single_stream:
        decoder = bz2.BZ2Decompressor()
        result = decoder.decompress(data, max_length=MAX_DECOMPRESSED_BYTES + 1)
        if not decoder.eof:
            raise ValueError("range must contain exactly one complete bounded bzip2 stream")
        if decoder.unused_data:
            # The final indexed unit can be followed by a separately compressed
            # XML closing tag. No other trailing stream or unindexed page is accepted.
            if not allow_footer:
                raise ValueError("range must contain exactly one complete bounded bzip2 stream")
            footer = _decompress(decoder.unused_data, single_stream=True)
            if footer.strip() != b"</mediawiki>":
                raise ValueError("only the closing XML tag may follow the final indexed unit")
            result += footer
    else:
        with bz2.BZ2File(io.BytesIO(data)) as stream:
            result = stream.read(MAX_DECOMPRESSED_BYTES + 1)
    if len(result) > MAX_DECOMPRESSED_BYTES:
        raise ValueError("decompressed pilot material exceeds the 128 MiB bound")
    return result


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _index(data: bytes, parent_size: int) -> dict[int, list[tuple[int, str]]]:
    groups: dict[int, list[tuple[int, str]]] = {}
    previous = -1
    for line in _decompress(data).decode("utf-8").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            raise ValueError("multistream index must contain offset:page-id:title")
        offset, page = int(fields[0]), int(fields[1])
        if offset < previous or not 0 < offset < parent_size or page <= 0:
            raise ValueError("multistream index offsets or page IDs are invalid")
        previous = offset
        # Wikimedia indexes retain XML-escaped titles (including &amp; and
        # &quot;). Decode XML's own entities, not the broader HTML entity set.
        try:
            title = ET.fromstring("<title>" + fields[2] + "</title>").text or ""
        except ET.ParseError as error:
            raise ValueError("invalid XML-escaped title in multistream index") from error
        groups.setdefault(offset, []).append((page, title))
    if not groups:
        raise ValueError("empty multistream index")
    return groups


def _validate_frame(
    manifest: DumpSampleManifest, read: Callable[[DumpDownloadPin], bytes]
) -> dict[str, dict[int, list[tuple[int, str]]]]:
    try:
        status = json.loads(read(manifest.dumpstatus))
        job = status["jobs"]["articlesmultistreamdump"]
        if job["status"] != "done":
            raise ValueError("parent multistream dump job is not complete")
        files = job["files"]
        names = [
            name for name in files if "-pages-articles-multistream" in name and ".xml-" in name
        ]
        chosen = sorted(names, key=lambda name: _rank(manifest.seed, "shard", name))[
            : len(manifest.shards)
        ]
        if chosen != [shard.name for shard in manifest.shards]:
            raise ValueError("selected shards do not follow the full-inventory hash rule")
        result = {}
        for shard in manifest.shards:
            parent = files[shard.name]
            if (parent["size"], parent["sha1"], "https://dumps.wikimedia.org" + parent["url"]) != (
                shard.size_bytes,
                shard.published_sha1,
                shard.url,
            ):
                raise ValueError("parent shard metadata differs from pinned dumpstatus")
            index_name = shard.name.replace("-multistream", "-multistream-index").replace(
                ".xml-", ".txt-"
            )
            index_info = files[index_name]
            if (
                index_info["size"],
                index_info["sha1"],
                "https://dumps.wikimedia.org" + index_info["url"],
            ) != (shard.index.artifact.size_bytes, shard.index.sha1, shard.index.url):
                raise ValueError("complete index metadata differs from pinned dumpstatus")
            groups = _index(read(shard.index), shard.size_bytes)
            offsets = list(groups)
            selected = sorted(
                offsets, key=lambda offset: _rank(manifest.seed, "unit", f"{shard.name}\0{offset}")
            )[: len(shard.units)]
            expected = [
                (
                    offset,
                    offsets[offsets.index(offset) + 1] - 1
                    if offsets.index(offset) + 1 < len(offsets)
                    else shard.size_bytes - 1,
                )
                for offset in selected
            ]
            if expected != [pin.byte_range for pin in shard.units]:
                raise ValueError(
                    "selected compressed units do not follow the unique-offset hash rule"
                )
            result[shard.name] = groups
        if manifest.header.byte_range != (0, min(result[manifest.shards[0].name]) - 1):
            raise ValueError("header range does not end at the first indexed compressed offset")
        return result
    except (KeyError, TypeError) as error:
        raise ValueError("invalid pinned dumpstatus metadata") from error


@dataclass(frozen=True)
class _Page:
    page_id: int
    title: str
    namespace: int
    revision_id: int | None
    text: str
    raw: bytes
    unit: str
    features: tuple[str, ...]

    def provenance(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "title": self.title,
            "namespace": self.namespace,
            "revision_id": self.revision_id,
            "raw_xml_sha256": hashlib.sha256(self.raw).hexdigest(),
            "wikitext_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "compressed_unit": self.unit,
            "features": self.features,
            "source_url": None
            if self.revision_id is None
            else f"https://en.wikipedia.org/w/index.php?oldid={self.revision_id}",
            "history_url": f"https://en.wikipedia.org/w/index.php?curid={self.page_id}&action=history",
        }


def _page(raw: bytes, header: bytes, unit: str) -> _Page:
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("DTD/entity declarations are forbidden in dump sample XML")
    root = ET.fromstring(header + raw + b"</mediawiki>")
    page = root.find("{*}page")
    if page is None:
        raise ValueError("compressed unit contains no complete page")
    page_id = int(page.findtext("{*}id", "0"))
    title = page.findtext("{*}title", "")
    namespace = int(page.findtext("{*}ns", "0"))
    revision = page.find("{*}revision")
    revision_id = None if revision is None else int(revision.findtext("{*}id", "0"))
    text = page.findtext("{*}revision/{*}text", "")
    if page_id <= 0 or not title:
        raise ValueError("sample page lacks an exact source page identity")
    features = []
    if "<math" in text.lower():
        features.append("math")
    if "{|" in text:
        features.append("table")
    if re.search(r"^[*;:]|^#(?!redirect\b)", text, flags=re.MULTILINE | re.IGNORECASE):
        features.append("list")
    if not title.isascii():
        features.append("unicode-title")
    if len(text.encode("utf-8")) >= 20_000:
        features.append("long-text")
    if page.find("{*}redirect") is not None:
        features.append("redirect")
    if namespace != 0:
        features.append("non-main-namespace")
    return _Page(page_id, title, namespace, revision_id, text, raw, unit, tuple(features))


def derive_samples(
    manifest: DumpSampleManifest, read: Callable[[DumpDownloadPin], bytes]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Pure deterministic derivation; input bytes must match all reviewed pins."""

    def verified(pin: DumpDownloadPin) -> bytes:
        payload = read(pin)
        _check_bytes(pin, payload)
        return payload

    groups = _validate_frame(manifest, verified)
    header = _decompress(verified(manifest.header), single_stream=True)
    if b"<!DOCTYPE" in header.upper() or b"<!ENTITY" in header.upper():
        raise ValueError("DTD/entity declarations are forbidden in the XML header")
    root = ET.fromstring(header + b"</mediawiki>")
    if (
        root.tag
        not in {
            "{http://www.mediawiki.org/xml/export-0.10/}mediawiki",
            "{http://www.mediawiki.org/xml/export-0.11/}mediawiki",
        }
        or root.attrib.get("{http://www.w3.org/XML/1998/namespace}lang") != "en"
        or root.findtext("{*}siteinfo/{*}dbname") != "enwiki"
    ):
        raise ValueError("header must declare English Wikipedia and a supported XML namespace")
    candidates: list[_Page] = []
    candidate_bytes = 0
    for shard in manifest.shards:
        for unit in shard.units:
            assert unit.byte_range is not None
            raw = _decompress(
                verified(unit),
                single_stream=True,
                allow_footer=unit.byte_range[1] == shard.size_bytes - 1,
            )
            candidate_bytes += len(raw)
            if candidate_bytes > MAX_CANDIDATE_BYTES:
                raise ValueError("combined pilot candidate frame exceeds the 128 MiB bound")
            matches = list(re.finditer(rb"[ \t]*<page>.*?</page>\s*", raw, flags=re.DOTALL))
            remainder = re.sub(rb"[ \t]*<page>.*?</page>\s*", b"", raw, flags=re.DOTALL).strip()
            if remainder not in {b"", b"</mediawiki>"}:
                raise ValueError("compressed unit contains incomplete or unexpected XML material")
            pages = [_page(match.group(), header, unit.artifact.path) for match in matches]
            assert unit.byte_range is not None
            if [(page.page_id, page.title) for page in pages] != groups[shard.name][
                unit.byte_range[0]
            ]:
                raise ValueError(
                    "compressed unit pages do not match every indexed source occurrence"
                )
            candidates.extend(pages)
    if len({page.page_id for page in candidates}) != len(candidates):
        raise ValueError("duplicate page identities across sampled compressed units")
    if len(candidates) < manifest.pilot_page_count:
        raise ValueError("candidate frame is too small for the declared pilot count")
    ranked = sorted(candidates, key=lambda page: _rank(manifest.seed, "page", str(page.page_id)))
    pilot = sorted(ranked[: manifest.pilot_page_count], key=lambda page: page.page_id)
    used = {page.page_id for page in pilot}
    stress: list[_Page] = []
    reasons: dict[int, str] = {}
    feature_counts = {}
    for feature in STRESS_FEATURES:
        eligible = [
            page for page in candidates if feature in page.features and page.page_id not in used
        ]
        eligible.sort(key=lambda page: _rank(manifest.seed, f"stress:{feature}", str(page.page_id)))
        chosen = eligible[: manifest.stress_per_feature]
        feature_counts[feature] = len(chosen)
        for page in chosen:
            used.add(page.page_id)
            reasons[page.page_id] = feature
            stress.append(page)
    stress.sort(key=lambda page: page.page_id)
    metadata = {
        "sampling_rule": manifest.sampling_rule,
        "seed": manifest.seed,
        "configuration_sha256": manifest.configuration_sha256,
        "candidate_pages": len(candidates),
        "candidate_namespace_counts": {
            str(ns): sum(page.namespace == ns for page in candidates)
            for ns in sorted({page.namespace for page in candidates})
        },
        "pilot_pages": len(pilot),
        "stress_pages": len(stress),
        "stress_feature_counts": feature_counts,
        "limitations": manifest.limitations,
        "parent_xml_sha1_verified": False,
        "modifications": "Complete raw <page> XML fragments retained byte-for-byte; sampled and reordered inside the verified original header plus a closing mediawiki tag. No wikitext edits.",
        "attribution": manifest.attribution,
        "license": manifest.license,
        "license_url": manifest.license_url,
        "pilot": [page.provenance() for page in pilot],
        "stress": [{**page.provenance(), "selected_for": reasons[page.page_id]} for page in stress],
    }
    outputs = {
        "pilot.xml": header + b"".join(page.raw for page in pilot) + b"</mediawiki>\n",
        "stress.xml": header + b"".join(page.raw for page in stress) + b"</mediawiki>\n",
        "selection.json": _json_bytes(metadata),
    }
    return outputs, metadata


def verify_dump_sample(
    output: Path, *, expected_manifest: DumpSampleManifest | None = None
) -> DumpSampleReceipt:
    """Verify retained raw bytes and independently regenerate both XML samples offline."""
    if not (output / "fetch-receipt.json").is_file():
        raise ValueError("dump pilot is absent or incomplete; run the explicit dump-fetch command")
    manifest = load_record(output / "sample-manifest.json", DumpSampleManifest)
    if expected_manifest is not None and manifest != expected_manifest:
        raise ValueError("stored dump sample differs from the requested sampling manifest")
    receipt = load_record(output / "fetch-receipt.json", DumpSampleReceipt)
    if receipt.configuration_sha256 != manifest.configuration_sha256:
        raise ValueError("dump sample configuration checksum mismatch")
    store = FilesystemArtifactStore(output)
    expected_paths = {pin.artifact.path for pin in manifest.downloads} | {
        "sample-manifest.json",
        "pilot.xml",
        "stress.xml",
        "selection.json",
    }
    if {ref.path for ref in receipt.artifacts} != expected_paths:
        raise ValueError("dump sample receipt omits or adds an artifact")
    for ref in receipt.artifacts:
        store.verify(ref)
    outputs, metadata = derive_samples(
        manifest, lambda pin: store.read_bytes(pin.artifact, max_bytes=MAX_DOWNLOAD_BYTES)
    )
    for name, payload in outputs.items():
        ref = next(ref for ref in receipt.artifacts if ref.path == name)
        if hashlib.sha256(payload).hexdigest() != ref.sha256 or len(payload) != ref.size_bytes:
            raise ValueError(f"derived sample does not reproduce retained raw dump data: {name}")
    if (receipt.candidates, receipt.pilot_pages, receipt.stress_pages) != (
        metadata["candidate_pages"],
        metadata["pilot_pages"],
        metadata["stress_pages"],
    ):
        raise ValueError("dump sample receipt source counts differ from deterministic selection")
    return receipt


def fetch_dump_sample(
    manifest: DumpSampleManifest,
    output: Path,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    fetcher: Callable[[DumpDownloadPin, str], bytes] = download_pin,
) -> DumpSampleReceipt:
    """Download bounded pinned ranges explicitly, publishing the completion receipt last."""
    if not user_agent.strip() or "\n" in user_agent or "\r" in user_agent:
        raise ValueError("a nonempty single-line User-Agent is required")
    if (output / "fetch-receipt.json").exists():
        return verify_dump_sample(output, expected_manifest=manifest)
    if (output / "sample-manifest.json").exists() and load_record(
        output / "sample-manifest.json", DumpSampleManifest
    ) != manifest:
        raise ValueError("incomplete source directory belongs to a different sampling manifest")
    store = FilesystemArtifactStore(output)
    artifacts = [
        publish_bytes(
            store, (manifest.model_dump_json(indent=2) + "\n").encode(), path="sample-manifest.json"
        )
    ]
    for pin in manifest.downloads:
        if (output / pin.artifact.path).exists():
            store.verify(pin.artifact)
        else:
            payload = fetcher(pin, user_agent)
            _check_bytes(pin, payload)
            publish_bytes(
                store, payload, path=pin.artifact.path, media_type=pin.artifact.media_type
            )
        artifacts.append(pin.artifact)
    outputs, metadata = derive_samples(
        manifest, lambda pin: store.read_bytes(pin.artifact, max_bytes=MAX_DOWNLOAD_BYTES)
    )
    for name, payload in outputs.items():
        artifacts.append(
            publish_bytes(
                store,
                payload,
                path=name,
                media_type="application/xml" if name.endswith(".xml") else "application/json",
            )
        )
    receipt = DumpSampleReceipt(
        configuration_sha256=manifest.configuration_sha256,
        candidates=metadata["candidate_pages"],
        pilot_pages=metadata["pilot_pages"],
        stress_pages=metadata["stress_pages"],
        artifacts=tuple(artifacts),
    )
    publish_bytes(
        store, (receipt.model_dump_json(indent=2) + "\n").encode(), path="fetch-receipt.json"
    )
    return verify_dump_sample(output, expected_manifest=manifest)
