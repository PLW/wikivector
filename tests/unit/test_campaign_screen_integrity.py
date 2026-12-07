from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.unit.test_campaign import VECTOR, WATER, make_campaign
from tests.unit.test_campaign_screen import policy
from tests.unit.test_xml_reader import page
from wikivector.campaign_screen import (
    ScreeningBatchReceipt,
    ScreeningOptions,
    _screen_shard,
    get_screened_shard,
    iter_screened_outcomes,
    screen_campaign,
)
from wikivector.contracts import ArtifactRef, Record
from wikivector.dump_pipeline import _lines
from wikivector.identity import stable_id
from wikivector.source.xml_reader import XmlSourceOutcome
from wikivector.storage.base import IntegrityError, publish_bytes
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import record_bytes


def overwrite_record(root: Path, path: str, record: Record) -> ArtifactRef:
    """Inject self-consistent metadata corruption past the immutable writer guard."""
    raw = record_bytes(record)
    target = root / path
    target.chmod(0o644)
    target.write_bytes(raw)
    return ArtifactRef(
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        media_type="application/json",
    )


def replace_single_candidate_part(root: Path, rows: list[dict]) -> None:
    store = FilesystemArtifactStore(root)
    manifest_ref, manifest = get_screened_shard(root, "shard01")
    assert manifest.batches == 1 and len(manifest.candidate_parts) == 1
    receipt = ScreeningBatchReceipt.model_validate_json(store.read_bytes(manifest.last_receipt))
    part = publish_bytes(
        store,
        "".join(json.dumps(row) + "\n" for row in rows).encode(),
        media_type="application/x-ndjson",
    )
    receipt_ref = overwrite_record(
        root,
        manifest.last_receipt.path,
        receipt.model_copy(update={"candidates": part}),
    )
    overwrite_record(
        root,
        manifest_ref.path,
        manifest.model_copy(update={"candidate_parts": (part,), "last_receipt": receipt_ref}),
    )


def test_screened_manifest_cannot_drop_committed_failure_provenance(tmp_path):
    sample = make_campaign(
        tmp_path,
        [
            [
                page(1, revision_id=100, text=VECTOR),
                page(2, revision_id=101, text=VECTOR).replace("<id>2</id>", "<id>invalid</id>", 1),
            ],
            [page(3, revision_id=102, text=WATER)],
        ],
    )
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    root = Path(result["output"])
    reference, manifest = get_screened_shard(root, "shard01")
    assert manifest.counts.failed_outcomes == 1 and len(manifest.failure_parts) == 1
    overwrite_record(root, reference.path, manifest.model_copy(update={"failure_parts": ()}))
    with pytest.raises(IntegrityError):
        get_screened_shard(root, "shard01")


@pytest.mark.parametrize("field", ["rule_counts", "excluded_reasons"])
def test_screened_manifest_counters_are_bound_to_committed_receipts(tmp_path, field):
    sample = make_campaign(tmp_path)
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    root = Path(result["output"])
    reference, manifest = get_screened_shard(root, "shard01")
    overwrite_record(
        root, reference.path, manifest.model_copy(update={field: {"uncommitted-counter": 1}})
    )
    with pytest.raises(IntegrityError):
        get_screened_shard(root, "shard01")


def test_short_candidate_part_fails_before_exposing_any_article(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    root = Path(result["output"])
    _, manifest = get_screened_shard(root, "shard01")
    store = FilesystemArtifactStore(root)
    rows = [json.loads(line) for line in store.read_bytes(manifest.candidate_parts[0]).splitlines()]
    assert len(rows) == manifest.candidate_count == 2
    replace_single_candidate_part(root, rows[:1])
    with pytest.raises(IntegrityError):
        next(iter_screened_outcomes(root, "shard01"))


def test_candidate_part_source_interval_is_checked_before_exposing_any_article(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    root = Path(result["output"])
    _, manifest = get_screened_shard(root, "shard01")
    store = FilesystemArtifactStore(root)
    rows = [json.loads(line) for line in store.read_bytes(manifest.candidate_parts[0]).splitlines()]
    assert [row["outcome"]["ordinal"] for row in rows] == [1, 2]
    # Keep the ordinary source model internally coherent. The nonexistent third
    # occurrence must be rejected against the receipt's actual two-outcome span.
    moved = rows[1]["outcome"]
    moved["ordinal"] = moved["source_ref"]["page_ordinal"] = 3
    moved["occurrence_id"] = stable_id(
        "source-occurrence",
        {"snapshot_id": moved["source_ref"]["snapshot_id"], "scope": "page", "ordinal": 3},
    )
    XmlSourceOutcome.model_validate_json(json.dumps(moved))
    replace_single_candidate_part(root, rows)
    with pytest.raises(IntegrityError):
        next(iter_screened_outcomes(root, "shard01"))


def test_terminal_stream_failure_after_committed_page_resumes_with_exact_accounting(tmp_path):
    sample = make_campaign(
        tmp_path,
        [[page(1, revision_id=100, text=VECTOR), "<"], [page(2, revision_id=101, text=WATER)]],
    )
    inventory = sample.initialize()
    options = ScreeningOptions(batch_records=1)
    partial = _screen_shard(sample.plan, inventory.shards[0], policy(), options, max_batches=1)
    assert partial["counts"]["pages"] == 1 and not partial["source_exhausted"]
    resumed = _screen_shard(sample.plan, inventory.shards[0], policy(), options)
    _, manifest = get_screened_shard(resumed["output"], "shard01")
    assert manifest.source_exhausted and not manifest.source_complete
    assert manifest.counts.outcomes == 2 and manifest.counts.pages == 1
    assert manifest.counts.failed_outcomes == manifest.counts.incomplete_files == 1
    assert manifest.counts.completed_files == 0 and manifest.candidate_count == 1
    assert [row.ordinal for row in iter_screened_outcomes(resumed["output"], "shard01")] == [1]
    store = FilesystemArtifactStore(resumed["output"])
    failure = list(_lines(store.verified_path(manifest.failure_parts[0]), XmlSourceOutcome))
    assert len(failure) == 1 and failure[0].scope == "stream" and failure[0].terminal
    assert failure[0].ordinal == 2 and failure[0].source_ref.page_ordinal is None
    repeated = _screen_shard(sample.plan, inventory.shards[0], policy(), options)
    assert repeated["new_batches"] == 0 and repeated["counts"] == resumed["counts"]
