"""Explicit download and offline verification of a small pinned Wikipedia corpus.

Revision pins and their complete main-slot text checksums are reviewed source
inputs. This module is never called by ordinary tests or inference. Downloaded
data is published with the existing immutable filesystem boundary, with the
completion receipt last. A retry can reuse identical previously published bytes.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import Field, model_validator

from wikivector.config import load_record
from wikivector.contracts import ArtifactRef, NonBlank, Record, SourceRevision, SourceSnapshot
from wikivector.identity import config_hash
from wikivector.source.fixtures import (
    JsonlSource,
    JsonlSourceRecord,
    SourceAttribution,
    write_jsonl_snapshot,
)
from wikivector.storage.base import ref_for_file
from wikivector.storage.fs import FilesystemArtifactStore

API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = (
    "WikiVector/0.6 (https://github.com/PLW/wikivector; reproducible research fixtures)"
)
MAX_API_BYTES = 16 * 1024 * 1024


class SmokeSourcePin(Record):
    revision: SourceRevision
    wikitext_size_bytes: int = Field(gt=0, le=4 * 1024 * 1024)
    topic_role: Literal["primary", "supporting", "unrelated-control"]
    attribution: SourceAttribution

    @model_validator(mode="after")
    def wikipedia_article(self) -> Self:
        source = self.revision
        if (
            source.wiki != "enwiki"
            or source.language != "en"
            or source.namespace != 0
            or source.is_redirect
        ):
            raise ValueError("smoke pins must name English Wikipedia main-space nonredirects")
        if source.source_url != (
            f"https://en.wikipedia.org/w/index.php?oldid={source.source_revision_id}"
        ):
            raise ValueError("smoke sources require exact revision permalinks")
        if not self.attribution.history_url:
            raise ValueError("smoke sources require a contributor-history attribution link")
        return self


class SmokeSourceManifest(Record):
    record_type: Literal["smoke_source_manifest"] = "smoke_source_manifest"
    name: NonBlank
    purpose: NonBlank
    coverage: Literal["complete-main-slot-wikitext"] = "complete-main-slot-wikitext"
    articles: tuple[SmokeSourcePin, ...] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def unique_articles(self) -> Self:
        if len({item.revision.document_id for item in self.articles}) != len(self.articles):
            raise ValueError("smoke corpus must contain one pinned revision per document")
        return self

    @property
    def configuration_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))


class SmokeFetchReceipt(Record):
    record_type: Literal["smoke_fetch_receipt"] = "smoke_fetch_receipt"
    configuration_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_snapshot: SourceSnapshot
    documents: int = Field(gt=0, le=50)
    artifacts: tuple[ArtifactRef, ArtifactRef, ArtifactRef]

    @model_validator(mode="after")
    def artifact_layout(self) -> Self:
        expected = {
            "source-manifest.json": "application/json",
            "source-snapshot.json": "application/json",
            "source.jsonl": "application/x-ndjson",
        }
        if (
            len({item.path for item in self.artifacts}) != 3
            or {item.path: item.media_type for item in self.artifacts} != expected
        ):
            raise ValueError("smoke receipt must name its source manifest, snapshot and JSONL")
        if self.source_snapshot.wiki != "enwiki":
            raise ValueError("smoke snapshot must be English Wikipedia")
        source_ref = next(item for item in self.artifacts if item.path == "source.jsonl")
        if self.source_snapshot.dump != source_ref:
            raise ValueError("smoke source artifact differs from its pinned snapshot")
        return self


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Wikipedia API JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite Wikipedia API JSON value: {value}")


def record_from_response(payload: bytes, pin: SmokeSourcePin) -> JsonlSourceRecord:
    """Verify API identity and unmodified text, retaining the reviewed title.

    An old revision can outlive a page move. The API's current page title is not
    used to replace the title pinned in the manifest, or to identify the page.
    """
    if len(payload) > MAX_API_BYTES:
        raise ValueError("Wikipedia API response exceeds the bounded download limit")
    try:
        data = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        if not isinstance(data, dict) or "error" in data:
            raise ValueError("Wikipedia API returned an error instead of the pinned revision")
        pages = data["query"]["pages"]
        if not isinstance(pages, list) or len(pages) != 1:
            raise ValueError("expected exactly one Wikipedia page for the pinned revision")
        page = pages[0]
        revisions = page["revisions"]
        if not isinstance(revisions, list) or len(revisions) != 1:
            raise ValueError("expected exactly one accessible Wikipedia revision")
        revision = revisions[0]
        if any(key in revision for key in ("texthidden", "suppressed", "contenthidden")):
            raise ValueError("Wikipedia revision content is hidden or suppressed")
        if (
            type(page["pageid"]) is not int
            or page["pageid"] != pin.revision.page_id
            or type(page["ns"]) is not int
            or page["ns"] != 0
            or type(revision["revid"]) is not int
            or revision["revid"] != pin.revision.source_revision_id
        ):
            raise ValueError("Wikipedia source identity differs from the pinned revision")
        timestamp = datetime.fromisoformat(revision["timestamp"].replace("Z", "+00:00"))
        if timestamp != pin.revision.timestamp:
            raise ValueError("Wikipedia revision timestamp differs from its pin")
        slot = revision["slots"]["main"]
        if any(key in slot for key in ("texthidden", "suppressed", "contenthidden")):
            raise ValueError("Wikipedia main-slot content is hidden or suppressed")
        if slot.get("contentmodel", "wikitext") != "wikitext":
            raise ValueError("Wikipedia main slot is not wikitext")
        text = slot["content"]
        if type(text) is not str:
            raise ValueError("Wikipedia main-slot content must be a string")
        encoded = text.encode("utf-8", errors="strict")
        if len(encoded) != pin.wikitext_size_bytes:
            raise ValueError("Wikipedia wikitext byte count differs from its pin")
        if hashlib.sha256(encoded).hexdigest() != pin.revision.content_sha256:
            raise ValueError("Wikipedia wikitext SHA-256 differs from its pin")
        return JsonlSourceRecord(revision=pin.revision, text=text, attribution=pin.attribution)
    except (KeyError, TypeError, AttributeError, UnicodeError) as error:
        raise ValueError(
            "Wikipedia API response omits or invalidates pinned revision data"
        ) from error


def download_revision(pin: SmokeSourcePin, user_agent: str) -> JsonlSourceRecord:
    """The only network path; called only by the explicit smoke-fetch command."""
    query = urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "revisions",
            "revids": str(pin.revision.source_revision_id),
            "rvslots": "main",
            "rvprop": "ids|timestamp|content",
            "maxlag": "5",
        }
    )
    request = Request(f"{API_URL}?{query}", headers={"User-Agent": user_agent})
    with urlopen(request, timeout=45) as response:
        payload = response.read(MAX_API_BYTES + 1)
    return record_from_response(payload, pin)


def _check_record(record: JsonlSourceRecord, pin: SmokeSourcePin) -> None:
    if record.revision != pin.revision or record.attribution != pin.attribution:
        raise ValueError("downloaded source identity or attribution differs from the reviewed pin")
    data = record.text.encode("utf-8")
    if (
        len(data) != pin.wikitext_size_bytes
        or hashlib.sha256(data).hexdigest() != pin.revision.content_sha256
    ):
        raise ValueError("downloaded source text differs from the reviewed pin")


def verify_smoke_sources(
    output: Path, *, expected_manifest: SmokeSourceManifest | None = None
) -> SmokeFetchReceipt:
    """Verify the complete corpus and its attribution locally, with no network."""
    if not output.is_dir():
        raise ValueError("smoke source directory is absent; run the explicit smoke-fetch command")
    store = FilesystemArtifactStore(output)
    receipt = load_record(output / "fetch-receipt.json", SmokeFetchReceipt)
    for artifact in receipt.artifacts:
        store.verify(artifact)
    manifest = load_record(output / "source-manifest.json", SmokeSourceManifest)
    if expected_manifest is not None and manifest != expected_manifest:
        raise ValueError("stored smoke source pins differ from the requested manifest")
    if receipt.configuration_sha256 != manifest.configuration_sha256:
        raise ValueError("smoke source configuration checksum mismatch")
    snapshot = load_record(output / "source-snapshot.json", SourceSnapshot)
    if snapshot != receipt.source_snapshot or snapshot.name != manifest.name:
        raise ValueError("smoke source snapshot differs from its receipt or manifest")
    records = tuple(JsonlSource(output).iter_records(snapshot))
    if len(records) != receipt.documents or len(records) != len(manifest.articles):
        raise ValueError("smoke source row count differs from the complete article manifest")
    for record, pin in zip(records, manifest.articles, strict=True):
        _check_record(record, pin)
    return receipt


def fetch_smoke_sources(
    manifest: SmokeSourceManifest,
    output: Path,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    fetcher: Callable[[SmokeSourcePin, str], JsonlSourceRecord] = download_revision,
    pause_seconds: float = 1.0,
) -> SmokeFetchReceipt:
    """Download exact revisions, publish verified files, then commit a receipt.

    A complete existing corpus is checked and reused without a network request.
    An incomplete attempt can be retried with the same manifest. Conflicting
    published bytes fail through the immutable store instead of being replaced.
    """
    if not user_agent.strip() or "\n" in user_agent or "\r" in user_agent:
        raise ValueError("a nonempty single-line User-Agent is required")
    if not 0 <= pause_seconds <= 5:
        raise ValueError("download pacing must be between zero and five seconds")
    if (output / "fetch-receipt.json").exists():
        return verify_smoke_sources(output, expected_manifest=manifest)
    if (output / "source-manifest.json").exists():
        if load_record(output / "source-manifest.json", SmokeSourceManifest) != manifest:
            raise ValueError("incomplete source directory belongs to different revision pins")
    records: list[JsonlSourceRecord] = []
    for pin in manifest.articles:
        if records and pause_seconds:
            time.sleep(pause_seconds)
        record = fetcher(pin, user_agent)
        _check_record(record, pin)
        records.append(record)
    # Stage locally; FilesystemArtifactStore performs a separate target-side
    # copy/fsync/verification/link. A cross-filesystem move is never the boundary.
    store = FilesystemArtifactStore(output)
    with tempfile.TemporaryDirectory(prefix="wikivector-smoke-") as temporary:
        root = Path(temporary)
        snapshot = write_jsonl_snapshot(
            root / "source.jsonl", records, wiki="enwiki", name=manifest.name
        )
        (root / "source-manifest.json").write_text(
            manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (root / "source-snapshot.json").write_text(
            snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        artifacts = tuple(
            ref_for_file(root / name, name, media)
            for name, media in (
                ("source-manifest.json", "application/json"),
                ("source-snapshot.json", "application/json"),
                ("source.jsonl", "application/x-ndjson"),
            )
        )
        receipt = SmokeFetchReceipt(
            configuration_sha256=manifest.configuration_sha256,
            source_snapshot=snapshot,
            documents=len(records),
            artifacts=(artifacts[0], artifacts[1], artifacts[2]),
        )
        for artifact in receipt.artifacts:
            store.publish(root / artifact.path, artifact)
        # Validate the materialized source before committing completion.
        if tuple(JsonlSource(output).iter_records(snapshot)) != tuple(records):
            raise ValueError("published source does not reconstruct all downloaded records")
        receipt_path = root / "fetch-receipt.json"
        receipt_path.write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
        store.publish(
            receipt_path, ref_for_file(receipt_path, "fetch-receipt.json", "application/json")
        )
    return verify_smoke_sources(output, expected_manifest=manifest)
