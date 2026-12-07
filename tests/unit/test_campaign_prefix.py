from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fakes import PreparedFakeEncoder
from tests.unit.test_campaign import MIXED, VECTOR, WATER, make_campaign
from tests.unit.test_xml_reader import page
from wikivector import campaign_prefix
from wikivector.campaign import selection_directory, shard_prefix, shard_store
from wikivector.campaign_prefix import inspect_failures, select_committed_campaign
from wikivector.dump_pipeline import run_dump_pipeline
from wikivector.source.inventory import DumpInventory
from wikivector.storage.base import ArtifactConflictError, IntegrityError
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import ReleaseReader


def ingest_first(sample, inventory, *, max_batches=None):
    shard = inventory.shards[0]
    pinned = DumpInventory.model_validate_json(
        FilesystemArtifactStore(sample.plan.artifact_root).read_bytes(shard.inventory)
    )
    return run_dump_pipeline(
        store=shard_store(sample.plan, shard),
        source_root=sample.plan.source_root,
        inventory=pinned,
        builder=sample.builder,
        encoder=sample.encoder,
        state_root=sample.plan.state_root / "shards" / shard.shard_id,
        run_name=shard.run_name,
        options=sample.plan.pipeline_options,
        read_policy=sample.plan.read_policy,
        parser_spec=sample.plan.parser_spec,
        chunking_policy=sample.plan.chunking_policy,
        max_batches=max_batches,
    )


def forbidden(*args, **kwargs):
    pytest.fail("prefix operation must not encode or run a full dump audit")


def stop_heavy_work(monkeypatch):
    monkeypatch.setattr("wikivector.dump_pipeline.verify_dump_run", forbidden)
    monkeypatch.setattr("wikivector.campaign.verify_dump_run", forbidden)
    monkeypatch.setattr("wikivector.campaign.verify_shard", forbidden)
    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", forbidden)


def test_partial_prefix_publishes_usable_corpus_without_full_completion(tmp_path, monkeypatch):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    source = ingest_first(sample, inventory, max_batches=1)
    assert not source.complete
    stop_heavy_work(monkeypatch)
    calls = []
    real_reader = ReleaseReader.verified_rows

    def verified_once(self, reference):
        calls.append(reference)
        return real_reader(self, reference)

    monkeypatch.setattr(ReleaseReader, "verified_rows", verified_once)
    result = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    assert len(calls) == 1
    assert result["publication_complete"]
    assert not result["corpus_complete"] and not result["complete"]
    assert not result["full_dump_audit_performed"]
    assert not result["source_exhausted_at_checkpoint"]
    assert result["unique_passages"] == result["input_passages"] == 1
    root = Path(result["output"])
    rows = [
        json.loads(line) for line in (root / "selected-passages.jsonl").read_text().splitlines()
    ]
    assert rows[0]["selected_passage"]["passage"]["text"] == VECTOR
    assert rows[0]["locations"][0]["shard_id"] == "shard01"
    selection_root = selection_directory(sample.plan, prepared, query)
    assert not (selection_root / "manifest.json").exists()
    assert not (selection_root / "shards/shard01/manifest.json").exists()
    assert not (sample.plan.artifact_root / "ingestion-complete.json").exists()
    assert (root / "completion.json").is_file()


def test_three_page_failures_are_reported_and_do_not_block_committed_successes(
    tmp_path, monkeypatch
):
    pages = [page(index, revision_id=100 + index, text=VECTOR) for index in range(1, 6)]
    sample = make_campaign(tmp_path, [pages, [page(10, revision_id=200, text=WATER)]])
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    from wikivector.dump_pipeline import parse_source as real_parse

    def reject_three(record, specification):
        if record.revision.page_id in {2, 3, 4}:
            raise ValueError("deliberate recoverable page failure")
        return real_parse(record, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", reject_three)
    source = ingest_first(sample, inventory)
    assert source.counts.failed == 3 and source.counts.passages == 2
    stop_heavy_work(monkeypatch)
    with monkeypatch.context() as read_only:
        read_only.setattr(ReleaseReader, "verified_rows", forbidden)
        read_only.setattr(ReleaseReader, "verify", forbidden)
        diagnostic = inspect_failures(sample.plan, limit=2)
    assert diagnostic["failed_outcomes"] == 3
    assert diagnostic["reason_counts"] == {"parse_chunk_error": 3}
    assert len(diagnostic["failures"]) == 2 and diagnostic["failure_details_truncated"]
    assert diagnostic["failures"][0]["page_id"] == 2
    result = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    assert result["unique_passages"] == result["input_passages"] == 2
    assert result["failed_outcomes"] == 3
    assert result["failure_reason_counts"] == {"parse_chunk_error": 3}
    failures = [
        json.loads(line)
        for line in (Path(result["output"]) / "failed-outcomes.jsonl").read_text().splitlines()
    ]
    assert [row["page_id"] for row in failures] == [2, 3, 4]
    assert result["included_counts"]["failed"] == 3
    assert not result["corpus_complete"]


def test_sixteen_release_preview_verifies_only_selected_releases_then_reuses(tmp_path, monkeypatch):
    pages = [page(index, revision_id=100 + index, text=VECTOR) for index in range(1, 19)]
    sample = make_campaign(tmp_path, [pages, [page(50, revision_id=200, text=WATER)]])
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    ingest_first(sample, inventory)
    stop_heavy_work(monkeypatch)
    calls = []
    real_reader = ReleaseReader.verified_rows

    def verified_once(self, reference):
        calls.append(reference)
        return real_reader(self, reference)

    monkeypatch.setattr(ReleaseReader, "verified_rows", verified_once)
    result = select_committed_campaign(
        sample.plan, prepared, vectors, query, shard_id="first", max_releases=16
    )
    assert len(calls) == len(set(calls)) == 16
    assert result["observed_releases"] == 18 and result["release_exports"] == 16
    assert result["input_passages"] == result["unique_passages"] == 16
    assert result["truncated_by_limit"]
    assert result["included_through_sequence"] == 15
    monkeypatch.setattr(campaign_prefix, "blocked_select", forbidden)
    calls.clear()
    repeated = select_committed_campaign(
        sample.plan, prepared, vectors, query, shard_id="first", max_releases=16
    )
    assert len(calls) == 16
    assert repeated["output"] == result["output"]
    assert repeated["reused_release_exports"] == 16


def test_later_checkpoint_publishes_new_snapshot_and_reuses_existing_unit(tmp_path, monkeypatch):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    ingest_first(sample, inventory, max_batches=1)
    first = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    before = (Path(first["output"]) / "manifest.json").read_bytes()
    ingest_first(sample, inventory)
    stop_heavy_work(monkeypatch)
    second = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    assert second["unique_passages"] == 2
    assert second["reused_release_exports"] == 1
    assert second["output"] != first["output"]
    assert (Path(first["output"]) / "manifest.json").read_bytes() == before


def test_checkpoint_is_frozen_before_new_receipts_appear(tmp_path, monkeypatch):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    ingest_first(sample, inventory, max_batches=1)
    real_snapshot = campaign_prefix._snapshot

    def capture_then_resume(plan, shard):
        captured = real_snapshot(plan, shard)
        ingest_first(sample, inventory)
        return captured

    monkeypatch.setattr(campaign_prefix, "_snapshot", capture_then_resume)
    result = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    assert result["observed_through_sequence"] == result["included_through_sequence"] == 0
    assert result["input_passages"] == result["unique_passages"] == 1
    assert not result["source_exhausted_at_checkpoint"]


def test_uncheckpointed_accepted_suffix_is_excluded(tmp_path):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    ingest_first(sample, inventory)
    shard = inventory.shards[0]
    checkpoints = (
        shard_store(sample.plan, shard).root / shard_prefix(sample.plan, shard) / "checkpoints"
    )
    for path in checkpoints.glob("*.json"):
        if path.stem != "000000000000":
            path.unlink()
    result = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    assert result["input_passages"] == 1
    assert result["observed_through_sequence"] == 0


@pytest.mark.parametrize("corruption", ["missing_receipt", "checkpoint_counts", "outcomes"])
def test_corrupted_journal_or_accounting_fails_closed(tmp_path, corruption):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    ingest_first(sample, inventory, max_batches=1)
    shard = inventory.shards[0]
    root = shard_store(sample.plan, shard).root / shard_prefix(sample.plan, shard)
    if corruption == "missing_receipt":
        (root / "receipts/000000000000.json").unlink()
    elif corruption == "checkpoint_counts":
        path = root / "checkpoints/000000000000.json"
        raw = json.loads(path.read_text())
        raw["counts"]["passages"] += 1
        path.chmod(0o644)
        path.write_text(json.dumps(raw))
    else:
        raw = json.loads((root / "prepared/000000000000.json").read_text())
        path = shard_store(sample.plan, shard).root / raw["outcomes"]["path"]
        path.chmod(0o644)
        path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(IntegrityError):
        select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    assert not list(
        selection_directory(sample.plan, prepared, query).glob(
            "committed-prefixes/*/completion.json"
        )
    )


@pytest.mark.parametrize(
    "filename", ["selected-passages.jsonl", "manifest.json", "failed-outcomes.jsonl"]
)
def test_existing_partial_publication_cannot_be_overwritten_after_tampering(tmp_path, filename):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    ingest_first(sample, inventory, max_batches=1)
    result = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    path = Path(result["output"]) / filename
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises((IntegrityError, ArtifactConflictError)):
        select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_release_limits_fail_before_work(tmp_path, limit):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    with pytest.raises(ValueError, match="max-releases"):
        select_committed_campaign(
            sample.plan, prepared, vectors, query, shard_id="first", max_releases=limit
        )


def test_trailing_zero_passage_failure_remains_in_untruncated_accounting(tmp_path, monkeypatch):
    sample = make_campaign(
        tmp_path,
        [
            [page(1, revision_id=100, text=VECTOR), page(2, revision_id=101, text=MIXED)],
            [page(3, revision_id=102, text=WATER)],
        ],
    )
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    from wikivector.dump_pipeline import parse_source as real_parse

    def reject_last(record, specification):
        if record.revision.page_id == 2:
            raise ValueError("last page failed")
        return real_parse(record, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", reject_last)
    ingest_first(sample, inventory)
    result = select_committed_campaign(
        sample.plan, prepared, vectors, query, shard_id="first", max_releases=1
    )
    assert result["release_exports"] == 1 and not result["truncated_by_limit"]
    assert result["included_counts"]["failed"] == 1
    assert result["included_through_sequence"] == result["observed_through_sequence"]
