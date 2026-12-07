from __future__ import annotations

import bz2
import json
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pytest

from tests.fakes import PreparedFakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from tests.unit.test_xml_reader import FOOTER, HEADER, page
from wikivector.dump_pipeline import (
    DumpBatchProgress,
    iter_dump_outcomes,
    iter_dump_receipts,
    iter_dump_releases,
    run_dump_pipeline,
    verify_dump_run,
)
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.pipeline_records import (
    DumpCheckpoint,
    DumpPipelineOptions,
    DumpRunManifest,
    PreparedDumpBatch,
)
from wikivector.source.chunk import ChunkingPolicy
from wikivector.source.fixtures import SourceFormatError
from wikivector.source.inventory import DumpInventory, inventory_files
from wikivector.storage.base import ArtifactConflictError, IntegrityError
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.manifests import ReleaseReader

TEXTS = ("A vector has coordinates.", "A boat floats on water.", "An orchard contains fruit trees.")


@dataclass
class Fixture:
    root: Path
    source: Path
    inventory: DumpInventory
    store: FilesystemArtifactStore
    state: Path
    builder: EmbeddingInputBuilder
    encoder: PreparedFakeEncoder

    def run(self, **kwargs):
        return run_dump_pipeline(
            store=self.store,
            source_root=self.source,
            inventory=kwargs.pop("inventory", self.inventory),
            builder=self.builder,
            encoder=self.encoder,
            state_root=self.state,
            run_name=kwargs.pop("run_name", "unit-pilot"),
            options=kwargs.pop(
                "options",
                DumpPipelineOptions(batch_records=2, partition_rows=1, encode_batch_rows=1),
            ),
            chunking_policy=ChunkingPolicy(target_tokens=96, overlap_tokens=8),
            **kwargs,
        )

    def verify(self):
        return verify_dump_run(self.store, run_name="unit-pilot", state_root=self.state)


def fixture(tmp_path: Path, pages: list[str] | None = None, *, suffix: str = FOOTER) -> Fixture:
    source = tmp_path / "input"
    source.mkdir()
    pages = (
        pages
        if pages is not None
        else [
            page(index + 1, revision_id=100 + index, text=text, title=f"Article {index + 1}")
            for index, text in enumerate(TEXTS)
        ]
    )
    (source / "source.xml").write_text(HEADER + "".join(pages) + suffix, encoding="utf-8")
    inventory = inventory_files(
        source,
        ["source.xml"],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="unit dump",
    )
    builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))
    encoder = PreparedFakeEncoder(
        builder, {text: tuple(float(i == j) for i in range(3)) for j, text in enumerate(TEXTS)}
    )
    return Fixture(
        tmp_path,
        source,
        inventory,
        FilesystemArtifactStore(tmp_path / "artifacts"),
        tmp_path / "scratch",
        builder,
        encoder,
    )


def test_sequential_dump_accounting_vectors_and_final_manifest(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    result = sample.run()
    assert result.complete and result.source_exhausted
    assert result.manifest is not None
    assert result.counts.successful == result.counts.pages == result.counts.passages == 3
    assert result.counts.completed_files == 1
    assert result.counts.excluded == result.counts.failed == 0
    assert result.batches == 2
    assert sample.encoder.encoded_rows == 3
    assert result.report.worker_count == 1
    assert result.report.staged_records_high_water <= 2
    assert result.report.staged_passages_high_water <= 2
    assert result.report.encoded_rows == 3
    outcomes = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))
    assert [row.ordinal for row in outcomes] == [1, 2, 3]
    assert [row.revision.source_revision_id for row in outcomes] == [100, 101, 102]
    rows = [
        row
        for ref in iter_dump_releases(sample.store, run_name="unit-pilot")
        for row in ReleaseReader(sample.store).iter_rows(ref)
    ]
    assert [row.passage.text for row in rows] == list(TEXTS)
    assert [row.source_revision.source_url for row in rows] == [
        f"https://en.wikipedia.org/w/index.php?oldid={number}" for number in (100, 101, 102)
    ]
    verified = sample.verify()
    assert verified.complete and verified.counts == result.counts
    assert verified.vector_releases == 2
    repeated = sample.run()
    assert repeated.reused and repeated.manifest == result.manifest
    assert repeated.report.encoded_rows == 0
    assert sample.encoder.encoded_rows == 3


@pytest.mark.parametrize("field", ["canonical_jsonl_bytes", "source_revisions", "reader_rows"])
def test_finalized_batch_policy_failure_precedes_encoder_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    sample = fixture(tmp_path)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"{field}: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ValueError, match=field):
        sample.run()
    assert sample.encoder.calls == sample.encoder.encoded_rows == 0
    assert not any("/encoded/" in key or "/receipts/" in key for key in sample.store.list_keys())
    # Prepared source work remains reusable when the operator admits the batch.
    policy.write_text("schema_version: 1\n", encoding="utf-8")
    recovered = sample.run()
    assert recovered.complete
    assert recovered.counts.successful == recovered.counts.passages == 3
    assert sample.encoder.encoded_rows == 3


def test_finalized_batch_canonical_budget_is_per_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = fixture(tmp_path)

    def pause(event: str, sequence: int) -> None:
        if event == "after_prepared_receipt" and sequence == 0:
            raise RuntimeError("prepared pause")

    with pytest.raises(RuntimeError, match="prepared pause"):
        sample.run(fault_hook=pause)
    key = next(key for key in sample.store.list_keys() if "/prepared/" in key)
    prepared = PreparedDumpBatch.model_validate_json(sample.store.read_key(key))
    sizes = [
        binding.artifact.size_bytes
        for binding in prepared.build_artifacts
        if binding.relative_path in {"documents.jsonl", "passages.jsonl"}
    ]
    assert len(sizes) == 2 and max(sizes) < sum(sizes)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"canonical_jsonl_bytes: {max(sizes)}\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    assert sample.run().complete
    assert sample.encoder.encoded_rows == 3


def test_resumed_batch_checks_every_canonical_line_before_any_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = [
        page(1, revision_id=100, text=TEXTS[0], title="Short title"),
        page(2, revision_id=101, text=TEXTS[1], title="Long title " + "x" * 10000),
    ]
    sample = fixture(tmp_path, pages)

    def pause(event: str, sequence: int) -> None:
        if event == "after_prepared_receipt" and sequence == 0:
            raise RuntimeError("prepared pause")

    with pytest.raises(RuntimeError, match="prepared pause"):
        sample.run(fault_hook=pause)
    key = next(key for key in sample.store.list_keys() if "/prepared/" in key)
    prepared = PreparedDumpBatch.model_validate_json(sample.store.read_key(key))
    lines = [
        sample.store.verified_path(binding.artifact).read_bytes().splitlines(keepends=True)
        for binding in prepared.build_artifacts
        if binding.relative_path in {"documents.jsonl", "passages.jsonl"}
    ]
    limit = max(len(rows[0]) for rows in lines)
    assert all(len(rows) == 2 for rows in lines)
    assert any(len(rows[1]) > limit for rows in lines)
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"canonical_line_bytes: {limit}\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ValueError, match="canonical_line_bytes|oversized"):
        sample.run()
    assert sample.encoder.calls == sample.encoder.encoded_rows == 0


@pytest.mark.fault
@pytest.mark.parametrize(
    "event",
    [
        "after_prepared_receipt",
        "after_encoded_receipt",
        "after_release",
        "after_stage_receipt",
        "after_batch_receipt",
        "after_checkpoint",
    ],
)
def test_each_durable_boundary_recovers_without_duplicate_acceptance_or_reencoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    sample = fixture(tmp_path)
    options = DumpPipelineOptions(batch_records=8, partition_rows=1, encode_batch_rows=1)

    def interrupt(actual: str, sequence: int) -> None:
        if actual == event and sequence == 0:
            raise RuntimeError("simulated abrupt interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        sample.run(options=options, fault_hook=interrupt)
    encoded_before = sample.encoder.encoded_rows
    # All three parsed records were durably prepared before these fault points.
    # Losing the entire mutable instance state must not require reparsing them.
    shutil.rmtree(sample.state)

    def no_reparse(*args, **kwargs):
        pytest.fail("durably prepared records were parsed again")

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", no_reparse)
    result = sample.run(options=options)
    assert result.complete
    assert result.counts.successful == result.counts.pages == result.counts.passages == 3
    assert sample.encoder.encoded_rows == 3
    if event != "after_prepared_receipt":
        assert result.report.encoded_rows == 0 and encoded_before == 3
    assert len(list(iter_dump_receipts(sample.store, run_name="unit-pilot"))) == 1
    assert sample.verify().complete


def test_controlled_pause_replays_active_file_without_reencoding_committed_rows(
    tmp_path: Path,
) -> None:
    sample = fixture(tmp_path)
    partial = sample.run(max_batches=1)
    assert not partial.complete and partial.manifest is None
    assert partial.counts.successful == 2 and partial.cursor.next_ordinal == 3
    assert sample.encoder.encoded_rows == 2
    resumed = sample.run()
    assert resumed.complete and resumed.counts.successful == 3
    assert resumed.report.encoded_rows == 1
    assert sample.encoder.encoded_rows == 3
    assert sample.verify().counts == resumed.counts


@pytest.mark.parametrize("batch_records", [2, 8])
def test_progress_callback_observes_commit_and_checkpoint_and_can_pause(
    tmp_path: Path, batch_records: int
) -> None:
    sample = fixture(tmp_path)
    options = DumpPipelineOptions(
        batch_records=batch_records, partition_rows=1, encode_batch_rows=1
    )
    events: list[DumpBatchProgress] = []

    def observe(event: DumpBatchProgress) -> None:
        checkpoint_key = (
            f"namespaces/dev/dump-runs/unit-pilot/checkpoints/{event.sequence:012d}.json"
        )
        checkpoint = DumpCheckpoint.model_validate_json(sample.store.read_key(checkpoint_key))
        assert checkpoint.receipt == event.receipt
        assert checkpoint.cursor == event.cursor and checkpoint.counts == event.counts
        sample.store.verify(event.receipt)
        assert event.release is not None
        sample.store.verify(event.release)
        # A separate connection observes only committed ledger writes. The
        # callback must not run while acceptance is still a pending transaction.
        database = next(sample.state.glob("*/index.sqlite3"))
        connection = sqlite3.connect(database)
        try:
            assert connection.execute("SELECT COUNT(*) FROM accepted").fetchone()[0] == (
                event.counts.successful
            )
            assert connection.execute("SELECT COUNT(*) FROM vector_rows").fetchone()[0] == (
                event.counts.passages
            )
        finally:
            connection.close()
        events.append(event)

    def pause(event: DumpBatchProgress) -> None:
        observe(event)
        raise RuntimeError("coordinator reserve reached")

    with pytest.raises(RuntimeError, match="coordinator reserve"):
        sample.run(options=options, on_batch=pause)
    committed = min(batch_records, len(TEXTS))
    assert events[0].sequence == 0 and events[0].newly_committed_batches == 1
    assert events[0].counts.successful == sample.encoder.encoded_rows == committed
    assert not any(key.endswith("/manifest.json") for key in sample.store.list_keys())

    resumed = sample.run(options=options, on_batch=observe)
    assert resumed.complete and sample.encoder.encoded_rows == len(TEXTS)
    assert resumed.report.encoded_rows == len(TEXTS) - committed
    assert [event.sequence for event in events] == list(range(resumed.batches))
    assert events[0].counts.successful == committed  # Immutable progress snapshot.
    assert all(event.newly_committed_batches == 1 for event in events)
    assert sample.verify().counts == resumed.counts

    # A completed run can finalize/reuse its manifest without replaying progress
    # or invoking a guard for work that has already been accepted.
    def unexpected_callback(*args) -> None:
        pytest.fail("accepted history was replayed to an operational callback")

    assert sample.run(
        options=options, on_batch=unexpected_callback, before_batch=unexpected_callback
    ).reused


@pytest.mark.parametrize("pending_prepared", [False, True])
def test_before_batch_guard_stops_fresh_or_prepared_work_before_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pending_prepared: bool
) -> None:
    from wikivector.dump_pipeline import parse_source as real_parse

    sample = fixture(tmp_path)
    options = DumpPipelineOptions(batch_records=8, partition_rows=1, encode_batch_rows=1)
    if pending_prepared:

        def leave_prepared(event: str, sequence: int) -> None:
            if event == "after_prepared_receipt":
                raise RuntimeError("prepared work retained")

        with pytest.raises(RuntimeError, match="prepared work"):
            sample.run(options=options, fault_hook=leave_prepared)

    parsed: list[int] = []

    def record_parse(item, specification):
        parsed.append(item.revision.page_id)
        return real_parse(item, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", record_parse)

    def reserve_guard() -> None:
        raise RuntimeError("insufficient space for another batch")

    with pytest.raises(RuntimeError, match="insufficient space"):
        sample.run(options=options, before_batch=reserve_guard)
    assert not parsed and sample.encoder.encoded_rows == 0
    assert not any("/encoded/" in key or "/receipts/" in key for key in sample.store.list_keys())
    assert any("/prepared/" in key for key in sample.store.list_keys()) == pending_prepared
    result = sample.run(options=options)
    assert result.complete and sample.encoder.encoded_rows == len(TEXTS)
    assert parsed == ([] if pending_prepared else [1, 2, 3])


def test_before_batch_guard_runs_again_after_committed_work(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    events: list[DumpBatchProgress] = []
    checks = 0

    def guard() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError("reserve reached between batches")

    with pytest.raises(RuntimeError, match="between batches"):
        sample.run(on_batch=events.append, before_batch=guard)
    assert len(events) == 1 and events[0].counts.successful == 2
    assert sample.encoder.encoded_rows == 2
    assert not any("/prepared/000000000001.json" in key for key in sample.store.list_keys())
    resumed = sample.run(on_batch=events.append)
    assert resumed.complete and sample.encoder.encoded_rows == 3
    assert [event.sequence for event in events] == [0, 1]
    assert sample.verify().counts == resumed.counts


def test_full_last_batch_requires_explicit_eof_receipt(tmp_path: Path) -> None:
    sample = fixture(
        tmp_path, [page(i + 1, revision_id=100 + i, text=text) for i, text in enumerate(TEXTS[:2])]
    )
    partial = sample.run(max_batches=1)
    assert partial.counts.successful == 2
    assert not partial.complete and not partial.source_exhausted
    assert partial.counts.completed_files == 0
    resumed = sample.run()
    assert resumed.complete and resumed.batches == 2
    assert resumed.report.encoded_rows == 0
    assert sample.encoder.encoded_rows == 2


def test_duplicates_conflicts_exclusions_and_empty_definitions_are_counted(tmp_path: Path) -> None:
    first = page(1, revision_id=100, text=TEXTS[0])
    pages = [
        first,
        first,  # An identical occurrence, retained as an exclusion.
        page(1, revision_id=199, text=TEXTS[1]),  # Current-document conflict.
        page(9, revision_id=100, text=TEXTS[1]),  # Native revision conflict.
        page(2, revision_id=101, text=TEXTS[1], redirect=True),
        page(3, revision_id=102, text=TEXTS[2], namespace=1),
        page(4, revision_id=104, text="<!-- Deliberately empty -->"),
        page(5, revision_id=105, text_tag='<text deleted="deleted"/>'),
    ]
    sample = fixture(tmp_path, pages)
    result = sample.run(options=DumpPipelineOptions(batch_records=1))
    outcomes = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))
    assert result.complete and result.counts.pages == len(pages)
    assert result.counts.successful == 2 and result.counts.passages == 1
    assert outcomes[1].status == "excluded" and outcomes[1].reason == "duplicate_revision"
    assert outcomes[1].duplicate_of == outcomes[0].occurrence_id
    assert outcomes[2].status == outcomes[3].status == "failed"
    assert {outcomes[2].reason, outcomes[3].reason} == {"document_conflict", "revision_conflict"}
    assert outcomes[4].status == outcomes[5].status == "excluded"
    assert outcomes[6].status == "successful" and outcomes[6].passages == 0
    assert outcomes[7].status == "excluded"
    assert sample.encoder.encoded_rows == 1
    assert sample.verify().counts == result.counts


def test_parse_failure_has_explicit_outcome_and_later_sources_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = fixture(tmp_path)
    from wikivector.dump_pipeline import parse_source as real_parse

    def controlled_failure(item, specification):
        if item.revision.page_id == 2:
            raise ValueError("deliberate parser validation failure")
        return real_parse(item, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", controlled_failure)
    result = sample.run()
    assert result.complete and result.counts.successful == 2 and result.counts.failed == 1
    outcomes = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))
    assert outcomes[1].reason == "parse_chunk_error"
    assert sample.verify().counts == result.counts


def test_malformed_tail_commits_error_but_never_claims_complete(tmp_path: Path) -> None:
    sample = fixture(tmp_path, suffix="<page><title>Broken")
    result = sample.run()
    assert not result.complete and result.source_exhausted
    assert result.counts.successful == 3
    assert result.counts.incomplete_files == 1 and result.counts.completed_files == 0
    assert result.counts.failed == 1
    last = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))[-1]
    assert last.terminal and last.status == "failed"
    verification = sample.verify()
    assert verification.verified and not verification.complete
    repeated = sample.run()
    assert repeated.manifest == result.manifest and sample.encoder.encoded_rows == 3


@pytest.mark.fault
def test_source_mutation_after_durable_receipt_prevents_complete_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wikivector.source.inventory import file_signature as real_signature
    from wikivector.source.xml_reader import XmlReadPolicy

    sample = fixture(tmp_path)
    path = sample.source / "source.xml"
    original = path.read_bytes()

    def unchanged_timestamps(stream: BinaryIO) -> tuple[int, int, int, int, int]:
        signature = real_signature(stream)
        return (*signature[:3], 0, 0)

    # Model a filesystem whose timestamps cannot distinguish a rapid same-size
    # rewrite. Only consumed bytes change, so disabling read-ahead is insufficient.
    monkeypatch.setattr("wikivector.source.inventory.file_signature", unchanged_timestamps)
    monkeypatch.setattr("wikivector.source.xml_reader.file_signature", unchanged_timestamps)

    def mutate_after_publication(event: str, sequence: int) -> None:
        if event == "after_batch_receipt" and sequence == 0:
            assert len(list(iter_dump_receipts(sample.store, run_name="unit-pilot"))) == 1
            path.write_bytes(original.replace(b"vector", b"VECTOR", 1))

    result = sample.run(
        options=DumpPipelineOptions(batch_records=1, partition_rows=1, encode_batch_rows=1),
        read_policy=XmlReadPolicy(read_chunk_bytes=64),
        fault_hook=mutate_after_publication,
    )
    assert result.source_exhausted and not result.complete
    assert result.counts.successful == result.counts.pages == 3
    assert result.counts.failed == result.counts.incomplete_files == 1
    assert result.counts.completed_files == 0
    outcomes = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))
    assert [row.revision.source_revision_id for row in outcomes[:-1]] == [100, 101, 102]
    assert outcomes[-1].terminal and outcomes[-1].reason == "source_changed"
    assert sample.encoder.encoded_rows == 3
    assert len(list(iter_dump_receipts(sample.store, run_name="unit-pilot"))) == 4
    assert result.manifest is not None
    manifest = DumpRunManifest.model_validate_json(sample.store.read_bytes(result.manifest))
    assert not manifest.complete and manifest.counts == result.counts
    verification = sample.verify()
    assert verification.verified and not verification.complete
    assert verification.counts == result.counts


def test_empty_xml_and_only_exclusions_still_have_complete_accounting(tmp_path: Path) -> None:
    sample = fixture(tmp_path, [])
    result = sample.run()
    assert result.complete and result.counts.pages == result.counts.passages == 0
    assert result.counts.completed_files == 1 and result.batches == 1
    assert not list(iter_dump_releases(sample.store, run_name="unit-pilot"))
    assert sample.encoder.calls == 0
    assert sample.verify().complete


def test_configuration_and_source_changes_reject_resume(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    sample.run(max_batches=1)
    with pytest.raises(ArtifactConflictError, match="different inventory bytes or configuration"):
        sample.run(options=DumpPipelineOptions(batch_records=7))
    path = sample.source / "source.xml"
    path.write_bytes(path.read_bytes().replace(b"Article 3", b"Article X"))
    with pytest.raises(SourceFormatError, match="checksum"):
        sample.run()
    changed = inventory_files(
        sample.source,
        ["source.xml"],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="unit dump",
    )
    with pytest.raises(ArtifactConflictError, match="different inventory"):
        sample.run(inventory=changed)


def test_wrong_encoder_space_fails_before_any_journal_write(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    sample.encoder.builder = EmbeddingInputBuilder(
        CodepointTokenizer(), InputPolicy(metadata_max_tokens=25)
    )
    with pytest.raises(ValueError, match="shared builder/tokenizer"):
        sample.run()
    assert not sample.store.list_keys()


@pytest.mark.fault
@pytest.mark.parametrize(
    "publication_event", ["after_file_fsync", "after_link", "after_directory_fsync"]
)
def test_uncertain_receipt_acknowledgement_is_safely_adopted(
    tmp_path: Path,
    publication_event: str,
) -> None:
    sample = fixture(tmp_path)
    once = False

    def fail(event: str, path: Path) -> None:
        nonlocal once
        if event == publication_event and path.parent.name == "receipts" and not once:
            once = True
            raise OSError("simulated storage acknowledgement failure")

    sample.store = FilesystemArtifactStore(sample.store.root, fault_hook=fail)
    with pytest.raises(OSError, match="acknowledgement"):
        sample.run()
    checkpoint = (
        sample.store.root / "namespaces/dev/dump-runs/unit-pilot/checkpoints/000000000000.json"
    )
    assert not checkpoint.exists()
    sample.store = FilesystemArtifactStore(sample.store.root)
    result = sample.run()
    assert result.complete and result.counts.successful == 3
    assert sample.encoder.encoded_rows == 3  # The first batch's vectors were durable.
    assert checkpoint.exists()
    assert sample.verify().complete


def test_truncated_outcomes_or_vector_bytes_are_detected_before_resume(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    sample.run(max_batches=1)
    _, receipt = next(iter_dump_receipts(sample.store, run_name="unit-pilot"))
    prepared = PreparedDumpBatch.model_validate_json(sample.store.read_bytes(receipt.prepared))
    path = sample.store.verified_path(prepared.outcomes)
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-7])
    with pytest.raises(IntegrityError, match="size|SHA-256"):
        sample.run()
    with pytest.raises(IntegrityError, match="size|SHA-256"):
        sample.verify()


def test_checkpoint_without_receipt_and_wrong_checkpoint_are_errors(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    sample.run(max_batches=1)
    checkpoint = (
        sample.store.root / "namespaces/dev/dump-runs/unit-pilot/checkpoints/000000000000.json"
    )
    data = json.loads(checkpoint.read_text())
    data["counts"]["passages"] += 1
    checkpoint.chmod(0o644)
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(IntegrityError, match="checkpoint conflicts"):
        sample.run()


def test_json_escaping_limit_records_failure_and_processing_continues(tmp_path: Path) -> None:
    # Fourfold escaping is included in the source byte budget, before parser work.
    sample = fixture(
        tmp_path,
        [page(1, revision_id=100, text='"\\' * 1000), page(2, revision_id=101, text=TEXTS[1])],
    )
    result = sample.run(options=DumpPipelineOptions(batch_source_bytes=2048))
    assert result.complete and result.counts.failed == 1 and result.counts.successful == 1
    outcomes = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))
    assert outcomes[0].reason == "staging_source_limit"
    assert sample.encoder.encoded_rows == 1
    assert sample.verify().complete


def test_multifile_concatenated_streams_and_cross_file_dedup(tmp_path: Path) -> None:
    sample = fixture(tmp_path, [page(1, revision_id=100, text=TEXTS[0])])
    file_path = sample.source / "second.xml.bz2"
    file_path.write_bytes(
        bz2.compress(HEADER.encode())
        + bz2.compress(
            (
                page(1, revision_id=100, text=TEXTS[0]) + page(2, revision_id=101, text=TEXTS[1])
            ).encode()
        )
        + bz2.compress(FOOTER.encode())
    )
    sample.inventory = inventory_files(
        sample.source,
        ["source.xml", "second.xml.bz2"],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="multiple valid XML inputs",
    )
    result = sample.run()
    assert result.complete and result.counts.completed_files == 2
    assert (
        result.counts.pages == 3 and result.counts.successful == 2 and result.counts.excluded == 1
    )
    assert sample.encoder.encoded_rows == 2
    assert sample.verify().complete


def test_artifact_byte_budget_spills_batches_without_losing_pending_record(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    options = DumpPipelineOptions(batch_records=10, batch_artifact_bytes=16 * 1024)
    result = sample.run(options=options)
    assert result.complete and result.counts.pages == 3 and result.counts.successful == 3
    assert result.report.staged_artifact_high_water_bytes <= options.batch_artifact_bytes
    assert result.batches >= 2
    assert [row.ordinal for row in iter_dump_outcomes(sample.store, run_name="unit-pilot")] == [
        1,
        2,
        3,
    ]
    assert sample.encoder.encoded_rows == 3
    assert sample.verify().complete


def test_one_record_over_passage_budget_is_failed_explicitly(tmp_path: Path) -> None:
    sample = fixture(
        tmp_path,
        [
            page(1, revision_id=100, text=(TEXTS[0] + " ") * 20),
            page(2, revision_id=101, text=TEXTS[1]),
        ],
    )
    result = sample.run(options=DumpPipelineOptions(batch_passages=1))
    assert result.complete and result.counts.failed == result.counts.successful == 1
    outcomes = list(iter_dump_outcomes(sample.store, run_name="unit-pilot"))
    assert outcomes[0].reason == "staging_artifact_limit"
    assert outcomes[1].status == "successful"
    assert sample.verify().complete


def test_encoder_failure_keeps_prepared_sources_without_accepting_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = fixture(tmp_path)
    sample.encoder.vectors_by_content[TEXTS[0]] = (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="normalized nonzero"):
        sample.run()
    assert not list(iter_dump_receipts(sample.store, run_name="unit-pilot"))
    assert sample.verify().batches == 0
    sample.encoder.vectors_by_content[TEXTS[0]] = (1.0, 0.0, 0.0)
    from wikivector.dump_pipeline import parse_source as real_parse

    reparsed = []

    def count_parse(item, specification):
        reparsed.append(item.revision.page_id)
        return real_parse(item, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", count_parse)
    result = sample.run()
    assert result.complete
    assert reparsed == [3]  # First two documents were durably prepared before encode failure.
    assert sample.verify().complete


def test_completed_files_are_not_reopened_by_xml_reader_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = fixture(tmp_path, [page(1, revision_id=100, text=TEXTS[0])])
    (sample.source / "z-second.xml").write_text(
        HEADER + page(2, revision_id=101, text=TEXTS[1]) + FOOTER, encoding="utf-8"
    )
    sample.inventory = inventory_files(
        sample.source,
        ["source.xml", "z-second.xml"],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="two inputs",
    )
    first = sample.run(max_batches=1)
    assert first.counts.completed_files == 1 and first.cursor.file_index == 1
    from wikivector.source.xml_reader import XmlSource

    original = XmlSource.iter_outcomes
    opened = []

    def traced(self, source):
        opened.append(source.snapshot.dump.path)
        yield from original(self, source)

    monkeypatch.setattr(XmlSource, "iter_outcomes", traced)
    result = sample.run()
    assert result.complete and opened == ["z-second.xml"]
    assert result.counts.successful == 2


def test_missing_accepted_receipt_cannot_be_skipped_using_checkpoint(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    sample.run(max_batches=1)
    reference, _ = next(iter_dump_receipts(sample.store, run_name="unit-pilot"))
    (sample.store.root / reference.path).unlink()
    with pytest.raises(IntegrityError, match="checkpoint exists without"):
        sample.run()


def test_actual_vector_truncation_is_detected_without_loading_encoder(tmp_path: Path) -> None:
    sample = fixture(tmp_path)
    sample.run()
    _, receipt = next(iter_dump_receipts(sample.store, run_name="unit-pilot"))
    from wikivector.pipeline_records import EncodedDumpBatch

    encoded = EncodedDumpBatch.model_validate_json(sample.store.read_bytes(receipt.encoded))
    assert encoded.vectors is not None
    path = sample.store.verified_path(encoded.vectors)
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(IntegrityError, match="size|SHA-256"):
        sample.verify()


def test_storage_inventory_recognizes_completed_dump_journal_roots(tmp_path: Path) -> None:
    from wikivector.storage.manifests import reconcile_inventory

    sample = fixture(tmp_path)
    sample.run()
    report = reconcile_inventory(sample.store)
    assert report.ok, report.problems
    assert report.unreferenced == ()
    assert any(key.endswith("/manifest.json") for key in report.reachable)
    assert any("/checkpoints/" in key for key in report.reachable)
    assert any("/receipts/" in key for key in report.reachable)


@pytest.mark.fault
@pytest.mark.parametrize(
    "event", ["after_prepared_receipt", "after_encoded_receipt", "after_batch_receipt"]
)
def test_storage_inventory_preserves_verified_resumable_work(tmp_path: Path, event: str) -> None:
    from wikivector.storage.manifests import reconcile_inventory

    sample = fixture(tmp_path)

    def stop(actual: str, sequence: int) -> None:
        if actual == event and sequence == 0:
            raise RuntimeError("interrupted before completed run")

    with pytest.raises(RuntimeError, match="interrupted"):
        sample.run(fault_hook=stop)
    report = reconcile_inventory(sample.store)
    assert report.ok, report.problems
    assert report.unreferenced == ()
    verified = sample.verify()
    assert not verified.complete
    assert verified.batches == int(event == "after_batch_receipt")


def test_storage_inventory_does_not_whitelist_unverified_journal_paths(tmp_path: Path) -> None:
    from wikivector.storage.manifests import reconcile_inventory

    sample = fixture(tmp_path)
    sample.run(max_batches=1)
    root = sample.store.root / "namespaces/dev/dump-runs/unit-pilot"
    extra = root / "receipts" / "000000000099.json"
    extra.write_text('{"record_type":"dump_batch_receipt"}')
    report = reconcile_inventory(sample.store)
    assert not report.ok
    assert any("verified receipt prefix" in problem.message for problem in report.problems)
    assert extra.relative_to(sample.store.root).as_posix() in report.corrupt


def test_storage_inventory_detects_corrupt_pending_batch_and_absent_configuration(
    tmp_path: Path,
) -> None:
    from wikivector.storage.manifests import reconcile_inventory

    sample = fixture(tmp_path)

    def stop(event: str, sequence: int) -> None:
        if event == "after_prepared_receipt":
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        sample.run(fault_hook=stop)
    prepared_path = (
        sample.store.root / "namespaces/dev/dump-runs/unit-pilot/prepared/000000000000.json"
    )
    prepared = PreparedDumpBatch.model_validate_json(prepared_path.read_bytes())
    data = sample.store.verified_path(prepared.outcomes)
    data.chmod(0o644)
    data.write_bytes(b"bad bytes")
    report = reconcile_inventory(sample.store)
    assert not report.ok and report.problems
    configuration = sample.store.root / "namespaces/dev/dump-runs/unit-pilot/configuration.json"
    configuration.unlink()
    report = reconcile_inventory(sample.store)
    assert not report.ok
    assert any("without its pinned configuration" in item.message for item in report.problems)
