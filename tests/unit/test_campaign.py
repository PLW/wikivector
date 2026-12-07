from __future__ import annotations

import bz2
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.fakes import PreparedFakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from tests.unit.test_xml_reader import FOOTER, HEADER, page
from wikivector import campaign
from wikivector.campaign import (
    CampaignInventory,
    CampaignPlan,
    DiskReserveError,
    SelectionUnit,
    aggregate_selection,
    create_inventory,
    query_directory,
    run_campaign,
    select_campaign,
    selection_directory,
    shard_prefix,
    shard_store,
    status,
    verify_campaign,
)
from wikivector.campaign_queries import (
    PreparedQueryBank,
    bind_query,
    load_prepared_bank,
    prepare_query_bank,
)
from wikivector.config import resolve_query
from wikivector.contracts import QuerySpec
from wikivector.dump_pipeline import iter_dump_receipts
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.pipeline_records import DumpRunManifest
from wikivector.selection.export import export_selection
from wikivector.selection.records import SelectedPassage
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import from_storage_releases
from wikivector.source.chunk import ChunkingPolicy
from wikivector.storage.base import ArtifactConflictError, IntegrityError
from wikivector.storage.fs import FilesystemArtifactStore

VECTOR = "A vector has coordinates."
MIXED = "An embedding uses vector coordinates."
WATER = "A boat floats on water."
QUERY_VECTOR = "Vector spaces"
QUERY_WATER = "Boats on water"
VECTORS = {
    VECTOR: (1.0, 0.0, 0.0),
    MIXED: (0.8, 0.6, 0.0),
    WATER: (0.0, 1.0, 0.0),
    QUERY_VECTOR: (1.0, 0.0, 0.0),
    QUERY_WATER: (0.0, 1.0, 0.0),
}


@dataclass
class CampaignFixture:
    plan: CampaignPlan
    builder: EmbeddingInputBuilder
    encoder: PreparedFakeEncoder
    query_encoder: PreparedFakeEncoder
    factory_calls: int = 0

    def factory(self):
        self.factory_calls += 1
        return self.builder, self.encoder

    def initialize(self) -> CampaignInventory:
        return create_inventory(self.plan)

    def prepared(self, threshold: float = 0.9):
        output = query_directory(self.plan)
        prepare_query_bank(self.plan.query_bank, output, encoder=self.query_encoder)
        prepared, vectors = load_prepared_bank(output)
        return prepared, vectors, bind_query(prepared, threshold=threshold)

    def run(self, **options):
        return run_campaign(self.plan, encoder_factory=self.factory, **options)

    def corpus(self, prepared: PreparedQueryBank, query: QuerySpec) -> list[dict]:
        path = selection_directory(self.plan, prepared, query) / "selected-passages.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]


def make_campaign(
    tmp_path: Path,
    pages_by_shard: list[list[str]] | None = None,
    *,
    minimum_free_disk_gib: float = 0.0,
) -> CampaignFixture:
    source = tmp_path / "sources"
    source.mkdir()
    if pages_by_shard is None:
        pages_by_shard = [
            [page(1, revision_id=100, text=VECTOR), page(2, revision_id=101, text=MIXED)],
            [page(3, revision_id=102, text=WATER)],
        ]
    source_paths = []
    for index, pages in enumerate(pages_by_shard, start=1):
        path = source / f"part-{index:02d}.xml.bz2"
        path.write_bytes(bz2.compress((HEADER + "".join(pages) + FOOTER).encode()))
        source_paths.append(path)
    checksums = tmp_path / "SHA256SUMS"
    checksums.write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in source_paths
        )
    )
    bank = tmp_path / "query-bank.csv"
    with bank.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("phrase_id", "group_id", "text"))
        writer.writerows(
            [
                ("vectors", "mathematics", QUERY_VECTOR),
                ("boats", "transport", QUERY_WATER),
            ]
        )
    builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))
    plan = CampaignPlan(
        campaign_name="tiny-campaign",
        source_root=source,
        source_glob="*.xml.bz2",
        expected_shards=2,
        checksum_manifest=checksums,
        checksum_manifest_url="https://example.test/enwiki/20261101/SHA256SUMS",
        artifact_root=tmp_path / "artifacts",
        state_root=tmp_path / "state",
        report_root=tmp_path / "reports",
        query_bank=bank,
        cache_dir=tmp_path / "cache",
        passage_device="cpu",
        cpu_threads=1,
        batch_records=1,
        encode_batch_rows=1,
        partition_rows=1,
        minimum_free_disk_gib=minimum_free_disk_gib,
        input_policy=builder.policy,
        chunking_policy=ChunkingPolicy(target_tokens=96, overlap_tokens=8),
    )
    return CampaignFixture(
        plan,
        builder,
        PreparedFakeEncoder(builder, dict(VECTORS)),
        PreparedFakeEncoder(builder, dict(VECTORS)),
    )


def test_two_shard_campaign_reuses_one_encoder_and_reuses_complete_runs(tmp_path: Path) -> None:
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    assert sample.initialize() == inventory
    result = sample.run()
    assert result["state"] == "complete" and result["ingestion_complete"]
    assert sample.factory_calls == 1 and sample.encoder.encoded_rows == 3
    assert [row["state"] for row in status(sample.plan)["shards"]] == ["complete", "complete"]
    audit = verify_campaign(sample.plan)
    assert audit["campaign_complete"] and audit["verified_shards"] == 2
    assert audit["counts"]["successful"] == audit["counts"]["passages"] == 3
    assert audit["counts"]["completed_files"] == 2
    assert audit["unique_documents"] == 3 and audit["duplicate_source_occurrences"] == 0
    complete_path = sample.plan.artifact_root / "ingestion-complete.json"
    original = complete_path.read_bytes()

    def no_encoder():
        pytest.fail("completed shards must not load or call an encoder")

    repeated = run_campaign(sample.plan, encoder_factory=no_encoder)
    assert repeated["state"] == "complete"
    assert complete_path.read_bytes() == original and sample.encoder.encoded_rows == 3


def test_campaign_pause_resumes_without_reencoding_committed_rows(tmp_path: Path) -> None:
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    paused = sample.run(max_batches=1)
    assert paused["state"] == "paused" and not paused["complete"]
    assert sample.encoder.encoded_rows == 1 and sample.factory_calls == 1
    first = inventory.shards[0]
    store = shard_store(sample.plan, first)
    key = shard_prefix(sample.plan, first) + "/receipts/000000000000.json"
    receipt = store.read_key(key)
    assert [row["state"] for row in status(sample.plan)["shards"]] == ["in_progress", "pending"]
    resumed = sample.run()
    assert resumed["state"] == "complete" and sample.encoder.encoded_rows == 3
    assert sample.factory_calls == 2  # One lazy encoder load per active invocation.
    assert store.read_key(key) == receipt
    assert verify_campaign(sample.plan)["counts"]["passages"] == 3


@pytest.mark.parametrize("failure", ["count", "checksum", "missing_checksum", "symlink"])
def test_source_admission_requires_exact_count_checksums_and_regular_files(
    tmp_path: Path, failure: str
) -> None:
    sample = make_campaign(tmp_path)
    plan = sample.plan
    if failure == "count":
        plan = plan.model_copy(update={"expected_shards": 3})
    elif failure == "checksum":
        lines = plan.checksum_manifest.read_text().splitlines()
        lines[0] = "0" * 64 + "  part-01.xml.bz2"
        plan.checksum_manifest.write_text("\n".join(lines) + "\n")
    elif failure == "missing_checksum":
        plan.checksum_manifest.write_text(plan.checksum_manifest.read_text().splitlines()[0] + "\n")
    else:
        path = plan.source_root / "part-02.xml.bz2"
        path.unlink()
        path.symlink_to(plan.source_root / "part-01.xml.bz2")
    with pytest.raises((ValueError, IntegrityError)):
        create_inventory(plan)
    assert not (plan.artifact_root / "inventory.json").exists()
    assert sample.encoder.calls == 0


def test_changed_pinned_source_and_plan_are_rejected_before_encoding(tmp_path: Path) -> None:
    sample = make_campaign(tmp_path)
    sample.initialize()
    changed_plan = sample.plan.model_copy(update={"batch_records": 2})
    with pytest.raises(ArtifactConflictError, match="plan"):
        run_campaign(changed_plan, encoder_factory=sample.factory)
    source = sample.plan.source_root / "part-01.xml.bz2"
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="size|checksum|source"):
        sample.run()
    assert sample.encoder.encoded_rows == 0


def test_encoder_factory_must_obey_pinned_input_policy(tmp_path: Path) -> None:
    sample = make_campaign(tmp_path)
    sample.initialize()
    changed = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=25))
    sample.builder = changed
    sample.encoder.builder = changed
    with pytest.raises(ValueError, match="policy|plan|builder"):
        sample.run()
    assert sample.encoder.encoded_rows == 0


def test_complete_dump_with_failed_page_is_not_complete_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wikivector.dump_pipeline import parse_source as real_parse

    sample = make_campaign(tmp_path)
    inventory = sample.initialize()

    def reject_one(item, specification):
        if item.revision.page_id == 1:
            raise ValueError("deliberate page parse failure")
        return real_parse(item, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", reject_one)
    with pytest.raises(ValueError, match="failed source"):
        sample.run()
    shard = inventory.shards[0]
    store = shard_store(sample.plan, shard)
    manifest = DumpRunManifest.model_validate_json(
        store.read_key(shard_prefix(sample.plan, shard) + "/manifest.json")
    )
    assert manifest.complete and manifest.counts.failed == 1
    states = status(sample.plan)
    assert not states["ingestion_complete"] and states["shards"][0]["state"] == "failed"
    assert not (sample.plan.artifact_root / "ingestion-complete.json").exists()
    with pytest.raises(ValueError, match="incomplete or failed"):
        verify_campaign(sample.plan)


def test_multistore_selection_reuses_units_and_threshold_change_uses_new_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    result = sample.run(selection=(prepared, vectors, query))
    selection = result["selection"]
    assert selection["complete"] and selection["unique_passages"] == 2
    assert selection["source_occurrences"] == 2 and selection["release_exports"] == 3
    assert selection["group_matches"] == {"mathematics": 1, "transport": 1}
    rows = sample.corpus(prepared, query)
    assert {row["selected_passage"]["passage"]["text"] for row in rows} == {VECTOR, WATER}
    assert {location["source_store"] for row in rows for location in row["locations"]} == {
        "shards/shard01/store",
        "shards/shard02/store",
    }
    output = selection_directory(sample.plan, prepared, query)
    original_manifest = (output / "manifest.json").read_bytes()
    units = [
        SelectionUnit.model_validate_json(path.read_bytes())
        for path in output.glob("shards/*/batches/*.json")
    ]
    assert sorted(unit.publication.manifest.member_count for unit in units) == [0, 1, 1]

    def no_rescore(*args, **kwargs):
        pytest.fail("committed selection units must verify/reuse without rescoring")

    with monkeypatch.context() as patch:
        patch.setattr(campaign, "blocked_select", no_rescore)
        repeated = select_campaign(sample.plan, prepared, vectors, query)
    assert repeated["corpus"] == selection["corpus"]
    assert (output / "manifest.json").read_bytes() == original_manifest
    lower = bind_query(prepared, threshold=0.7)
    expanded = select_campaign(sample.plan, prepared, vectors, lower)
    assert expanded["unique_passages"] == 3 and expanded["source_occurrences"] == 3
    assert selection_directory(sample.plan, prepared, lower) != output
    assert (output / "manifest.json").read_bytes() == original_manifest
    assert sample.encoder.encoded_rows == 3 and sample.query_encoder.encoded_rows == 2


def test_selection_recovers_export_published_before_unit_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = make_campaign(tmp_path)
    sample.initialize()
    sample.run()
    prepared, vectors, query = sample.prepared()
    original_save = campaign.save_record
    interrupted = False

    def interrupt_receipt(store, path, value):
        nonlocal interrupted
        if isinstance(value, SelectionUnit) and not interrupted:
            interrupted = True
            raise RuntimeError("export durable but selection receipt interrupted")
        return original_save(store, path, value)

    with monkeypatch.context() as patch:
        patch.setattr(campaign, "save_record", interrupt_receipt)
        with pytest.raises(RuntimeError, match="selection receipt interrupted"):
            select_campaign(sample.plan, prepared, vectors, query)
    output = selection_directory(sample.plan, prepared, query)
    assert not (output / "manifest.json").exists()
    assert not list(output.glob("shards/*/batches/*.json"))
    assert list(output.glob("manifests/*.json"))
    recovered = select_campaign(sample.plan, prepared, vectors, query)
    assert recovered["complete"] and recovered["unique_passages"] == 2
    assert sample.encoder.encoded_rows == 3 and sample.query_encoder.encoded_rows == 2


def test_aggregate_consolidates_duplicate_passage_across_distinct_stores(tmp_path: Path) -> None:
    duplicate = page(1, revision_id=100, text=VECTOR)
    sample = make_campaign(tmp_path, [[duplicate], [duplicate]])
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    result = sample.run(selection=(prepared, vectors, query))
    assert result["selection"]["unique_passages"] == 1
    assert result["selection"]["source_occurrences"] == 2
    assert result["selection"]["query_matches"] == {"vectors": 1}
    (row,) = sample.corpus(prepared, query)
    member = SelectedPassage.model_validate_json(json.dumps(row["selected_passage"]))
    assert len(member.occurrences) == len(row["locations"]) == 2
    assert len({occurrence.source_id for occurrence in member.occurrences}) == 2
    audit = verify_campaign(sample.plan)
    assert audit["unique_documents"] == 1 and audit["duplicate_source_occurrences"] == 1
    assert (
        select_campaign(sample.plan, prepared, vectors, query)["corpus"]
        == result["selection"]["corpus"]
    )


@pytest.mark.parametrize("conflict", ["document", "native_revision"])
def test_cross_shard_identity_conflicts_prevent_ingestion_and_selection_completion(
    tmp_path: Path, conflict: str
) -> None:
    first = page(1, revision_id=100, text=VECTOR)
    second = (
        page(1, revision_id=101, text=WATER)
        if conflict == "document"
        else page(2, revision_id=100, text=WATER)
    )
    sample = make_campaign(tmp_path, [[first], [second]])
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    with pytest.raises(IntegrityError, match="conflict|revision"):
        sample.run()
    assert not (sample.plan.artifact_root / "ingestion-complete.json").exists()
    with pytest.raises(IntegrityError, match="conflict|revision"):
        select_campaign(sample.plan, prepared, vectors, query)
    assert not (selection_directory(sample.plan, prepared, query) / "manifest.json").exists()


@pytest.mark.parametrize("mismatch", ["vectors", "text"])
def test_selection_requires_exact_prepared_query_text_and_vectors(
    tmp_path: Path, mismatch: str
) -> None:
    sample = make_campaign(tmp_path)
    sample.initialize()
    sample.run()
    prepared, vectors, query = sample.prepared()
    if mismatch == "vectors":
        vectors = np.asarray(vectors[::-1], dtype=np.float32).copy()
    else:
        changed = query.phrases[0].model_copy(update={"text": "Different concept with the same ID"})
        query = query.model_copy(update={"phrases": (changed, *query.phrases[1:])})
    with pytest.raises((ValueError, IntegrityError), match="query|phrase|vector|prepared"):
        select_campaign(sample.plan, prepared, vectors, query)
    assert not (selection_directory(sample.plan, prepared, query) / "manifest.json").exists()


@pytest.mark.parametrize("foreign", ["query", "source"])
def test_existing_unit_cannot_substitute_a_valid_export_from_another_binding(
    tmp_path: Path, foreign: str
) -> None:
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    sample.run(selection=(prepared, vectors, query))
    target = FilesystemArtifactStore(selection_directory(sample.plan, prepared, query))
    unit_path = sorted(target.root.glob("shards/shard01/batches/*.json"))[0]
    unit = SelectionUnit.model_validate_json(unit_path.read_bytes())
    selected_shard = inventory.shards[1] if foreign == "source" else inventory.shards[0]
    source = shard_store(sample.plan, selected_shard)
    release = next(
        receipt.release
        for _, receipt in iter_dump_receipts(
            source, run_name=selected_shard.run_name, namespace=sample.plan.namespace
        )
        if receipt.release is not None
    )
    actual_query = bind_query(prepared, threshold=0.7) if foreign == "query" else query
    resolved = resolve_query(
        actual_query, corpus_embedding=prepared.embedding, encoder_embedding=prepared.embedding
    )
    data = from_storage_releases(
        source,
        [release],
        query=resolved,
        phrase_ids=prepared.phrase_ids,
        phrase_vectors=vectors,
        max_rows=sample.plan.batch_passages,
        repeat_verification=False,
    )
    foreign_export = export_selection(blocked_select(data), target, part_rows=1000)
    substituted = unit.model_copy(update={"publication": foreign_export})
    unit_path.chmod(0o644)
    unit_path.write_text(substituted.model_dump_json())
    with pytest.raises(IntegrityError, match="query|source|binding|selection|release|input"):
        select_campaign(sample.plan, prepared, vectors, query)


def test_final_aggregate_rejects_truncated_source_receipt_coverage(tmp_path: Path) -> None:
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    sample.run(selection=(prepared, vectors, query))
    shard = inventory.shards[0]
    source = shard_store(sample.plan, shard)
    receipts = list(
        iter_dump_receipts(source, run_name=shard.run_name, namespace=sample.plan.namespace)
    )
    # The EOF receipt closes the source inventory even when it has no vectors.
    # Truncating it must not turn a validated complete shard into an accepted prefix.
    (source.root / receipts[-1][0].path).unlink()
    with pytest.raises(
        (IntegrityError, ValueError), match="receipt|manifest|checkpoint|complete|coverage"
    ):
        aggregate_selection(sample.plan, inventory, prepared, query)


def test_disk_reserve_stop_between_batches_resumes_without_reencoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = make_campaign(tmp_path, minimum_free_disk_gib=1.0)
    free = {"bytes": 2 * 1024**3}
    monkeypatch.setattr(
        campaign.shutil, "disk_usage", lambda path: SimpleNamespace(free=free["bytes"])
    )
    sample.initialize()
    original_progress = campaign.progress

    def stop_after_first(event, **values):
        original_progress(event, **values)
        if event == "batch_committed":
            free["bytes"] = 0

    with monkeypatch.context() as patch:
        patch.setattr(campaign, "progress", stop_after_first)
        with pytest.raises(DiskReserveError, match="reserve"):
            sample.run()
    assert sample.encoder.encoded_rows == 1
    assert status(sample.plan)["shards"][0]["state"] == "in_progress"
    free["bytes"] = 2 * 1024**3
    assert sample.run()["state"] == "complete"
    assert sample.encoder.encoded_rows == 3


def test_run_selects_each_committed_batch_before_shard_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared()

    def no_whole_shard_audit(*args, **kwargs):
        raise AssertionError("an unfinished shard must not be fully audited to select a batch")

    monkeypatch.setattr(campaign, "verify_shard", no_whole_shard_audit)
    paused = sample.run(shard_id="first", max_batches=1, selection=(prepared, vectors, query))
    assert paused["state"] == "paused"
    output = selection_directory(sample.plan, prepared, query)
    batch = output / "shards" / "shard01" / "batches" / "000000000000.json"
    assert batch.is_file()
    unit = SelectionUnit.model_validate_json(batch.read_bytes())
    assert unit.publication.manifest.member_count == 1
    assert not (output / "shards" / "shard01" / "manifest.json").exists()
    assert not (output / "manifest.json").exists()
