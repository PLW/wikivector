"""Independent release joins and receipt-last failure/retry oracles."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from tests.tokenization_fakes import CodepointTokenizer
from wikivector.contracts import ArtifactRef, EmbeddingSpec, SourceRevision, StageReceipt
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.identity import document_id, revision_id, sha256_text
from wikivector.pipeline import build_passages
from wikivector.source.chunk import ChunkingPolicy, TraceablePassage
from wikivector.source.fixtures import JsonlSourceRecord, write_jsonl_snapshot
from wikivector.source.records import ParsedDocument
from wikivector.storage import limits
from wikivector.storage.base import (
    ArtifactConflictError,
    IntegrityError,
    publish_bytes,
    publish_file,
)
from wikivector.storage.fs import BoundedArtifactCache, FilesystemArtifactStore
from wikivector.storage.manifests import (
    ReleaseReader,
    SourceBinding,
    StorageRelease,
    publish_release,
    publish_shard,
    publish_stage,
    reconcile_inventory,
    record_bytes,
    release_key,
    stage_key,
)
from wikivector.storage.shards import (
    ShardDescriptor,
    prepare_shards,
    write_document_shard,
    write_embedding_shard,
)


def _source(text: str, page: int) -> JsonlSourceRecord:
    document = document_id("fixturewiki", page)
    digest = sha256_text(text)
    return JsonlSourceRecord(
        revision=SourceRevision(
            document_id=document,
            revision_id=revision_id(document, 100 + page, digest),
            wiki="fixturewiki",
            page_id=page,
            source_revision_id=100 + page,
            content_sha256=digest,
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            source_url=f"https://example.invalid/w/index.php?oldid={100 + page}",
            title=f"Fixture {page}",
            language="en",
            namespace=0,
        ),
        text=text,
    )


@dataclass
class Assembled:
    store: FilesystemArtifactStore
    release: StorageRelease
    release_ref: ArtifactRef
    stage: StageReceipt
    stage_ref: ArtifactRef
    source_run: Path
    vectors: np.ndarray
    passages: tuple[TraceablePassage, ...]


@pytest.fixture
def assembled(tmp_path: Path) -> Assembled:
    store = FilesystemArtifactStore(tmp_path / "durable")
    source = tmp_path / "source.jsonl"
    snapshot = write_jsonl_snapshot(
        source,
        (
            _source("Attention assigns weights.\n\nA vector has coordinates.", 1),
            _source("A harbor shelters boats.", 2),
            _source("<!-- Deliberately empty source -->", 3),
        ),
        wiki="fixturewiki",
        name="reviewed-fixture",
    )
    policy = InputPolicy(metadata_max_tokens=16)
    tokenizer = CodepointTokenizer()
    run = tmp_path / "phase2-run"
    receipt = build_passages(
        source_root=source.parent,
        snapshot=snapshot,
        builder=EmbeddingInputBuilder(tokenizer, policy),
        output=run,
        chunking_policy=ChunkingPolicy(target_tokens=32, overlap_tokens=6),
    )
    records = tuple(
        TraceablePassage.model_validate_json(line)
        for line in (run / "passages.jsonl").read_text().splitlines()
    )
    parsed = tuple(
        ParsedDocument.model_validate_json(line)
        for line in (run / "documents.jsonl").read_text().splitlines()
    )
    embedding = EmbeddingSpec(
        model_repository="wikivector/hand-constructed-vectors",
        model_revision="2" * 40,
        tokenizer_repository=tokenizer.repository,
        tokenizer_revision=tokenizer.revision,
        encoder_kind="test-fake",
        dimension=2,
        pooling="none",
        input=policy.specification,
    )
    vectors = np.array(
        [[1.0, 0.0] if index % 2 == 0 else [0.0, 1.0] for index in range(len(records))],
        dtype=np.float32,
    )
    original = {
        artifact.path: publish_file(store, run / artifact.path, media_type=artifact.media_type)
        for artifact in receipt.artifacts
    }
    source_receipt = publish_file(store, run / "run.json", media_type="application/json")
    config = "a" * 64
    documents = tuple(document.document for document in parsed if document.document is not None)
    document_shard = write_document_shard(
        documents, tmp_path / "document-shard", configuration_sha256=config
    )
    prepared = (
        document_shard,
        *prepare_shards(
            tuple(record.passage for record in records),
            vectors,
            embedding,
            tmp_path / "shards",
            partition_rows=1,
            configuration_sha256=config,
        ),
    )
    descriptor_refs = tuple(publish_shard(store, shard) for shard in prepared)
    outputs = list(original.values())
    outputs.extend(reference for shard in prepared for _, reference in shard.files)
    outputs.extend(descriptor_refs)
    stage = StageReceipt.create(
        stage="export",
        implementation="storage-unit-fixture",
        implementation_version="1",
        configuration_sha256=config,
        inputs=(source_receipt,),
        outputs=tuple({reference.path: reference for reference in outputs}.values()),
    )
    stage_ref = publish_stage(store, stage)
    release = StorageRelease.create(
        configuration_sha256=config,
        embedding=embedding,
        sources=(SourceBinding(snapshot=snapshot, artifact=original["source/source.jsonl"]),),
        documents=original["documents.jsonl"],
        traceable_passages=original["passages.jsonl"],
        source_receipt=source_receipt,
        shards=descriptor_refs,
        stage_receipts=(stage_ref,),
    )
    release_ref = publish_release(store, release)
    return Assembled(store, release, release_ref, stage, stage_ref, run, vectors, records)


def _change_release(release: StorageRelease, **changes) -> StorageRelease:
    return StorageRelease.create(**{**release.model_dump(exclude={"release_id"}), **changes})


def _accept_changed_outputs(
    assembled: Assembled,
    *,
    extra_outputs: tuple[ArtifactRef, ...],
    shards: tuple[ArtifactRef, ...],
) -> StorageRelease:
    outputs = (*assembled.stage.outputs, *extra_outputs)
    receipt = StageReceipt.create(
        stage="export",
        implementation="storage-altered-fixture",
        implementation_version="2",
        configuration_sha256=assembled.release.configuration_sha256,
        inputs=assembled.stage.inputs,
        outputs=tuple({reference.path: reference for reference in outputs}.values()),
    )
    reference = publish_stage(assembled.store, receipt)
    return _change_release(assembled.release, shards=shards, stage_receipts=(reference,))


def test_independent_reader_resolves_every_vector_to_exact_passage_and_revision(assembled):
    # This is deliberately a new store/reader instance, with no writer objects.
    store = FilesystemArtifactStore(assembled.store.root)
    reader = ReleaseReader(store)
    verified = reader.verify(assembled.release_ref)
    rows = tuple(reader.iter_rows(assembled.release_ref))
    assert verified.source_revisions == verified.documents == 3
    assert verified.empty_documents == 1
    assert verified.passages == verified.vector_rows == len(assembled.passages)
    assert verified.passage_shards == verified.embedding_shards == len(assembled.passages)
    assert verified.document_shards == 1
    assert [row.global_row_index for row in rows] == list(range(len(rows)))
    assert tuple(row.passage for row in rows) == tuple(item.passage for item in assembled.passages)
    np.testing.assert_array_equal(np.stack([row.vector for row in rows]), assembled.vectors)
    for row in rows:
        assert row.source_revision.revision_id == row.passage.revision_id
        assert row.source_revision.document_id == row.passage.document_id
        assert not row.vector.flags.writeable


def test_release_roundtrip_and_repeated_publication_are_idempotent(assembled):
    before = assembled.store.list_keys()
    assert StorageRelease.model_validate_json(record_bytes(assembled.release)) == assembled.release
    assert publish_stage(assembled.store, assembled.stage) == assembled.stage_ref
    assert publish_release(assembled.store, assembled.release) == assembled.release_ref
    assert assembled.store.list_keys() == before
    report = reconcile_inventory(assembled.store)
    assert report.ok
    assert report.accepted_stages == report.releases == 1
    assert report.unreferenced == report.temporary == report.missing == report.corrupt == ()
    assert set(report.reachable) == set(before)


def test_reader_uses_bounded_cache_without_changing_artifact_identity(assembled, tmp_path):
    cache = BoundedArtifactCache(assembled.store, tmp_path / "ssd-cache", max_bytes=128 * 1024)
    cached = ReleaseReader(assembled.store, cache=cache)
    assert cached.verify(assembled.release_ref) == ReleaseReader(assembled.store).verify(
        assembled.release_ref
    )
    rows = tuple(cached.iter_rows(assembled.release_ref))
    np.testing.assert_array_equal(np.stack([row.vector for row in rows]), assembled.vectors)


def test_dev_and_prod_acceptance_namespaces_are_separate(assembled):
    production = publish_stage(assembled.store, assembled.stage, namespace="prod")
    assert production.path.startswith("namespaces/prod/stages/")
    assert production.path != assembled.stage_ref.path
    assert production.sha256 == assembled.stage_ref.sha256
    assert reconcile_inventory(assembled.store).accepted_stages == 2
    # An immutable release still resolves its original dev receipt from either host.
    assert ReleaseReader(assembled.store).verify(assembled.release_ref).accepted_stages == 1


def test_conflicting_logical_stage_is_rejected_without_changing_winner(assembled):
    loser = publish_bytes(assembled.store, b"conflicting payload", media_type="text/plain")
    changed = StageReceipt.create(
        **{**assembled.stage.model_dump(exclude={"receipt_id"}), "outputs": (loser,)}
    )
    assert changed.receipt_id != assembled.stage.receipt_id
    assert stage_key(changed) == stage_key(assembled.stage)
    before = assembled.store.read_bytes(assembled.stage_ref)
    with pytest.raises(ArtifactConflictError):
        publish_stage(assembled.store, changed)
    assert assembled.store.read_bytes(assembled.stage_ref) == before
    inventory = reconcile_inventory(assembled.store)
    assert inventory.ok and inventory.accepted_stages == 1
    assert loser.path in inventory.unreferenced
    assert loser.path not in inventory.reachable


def test_concurrent_repeated_stage_has_one_accepted_output(tmp_path):
    store = FilesystemArtifactStore(tmp_path / "store")
    source = publish_bytes(store, b"source", media_type="text/plain")
    result = publish_bytes(store, b"result", media_type="text/plain")
    receipt = StageReceipt.create(
        stage="parse",
        implementation="concurrent-test",
        implementation_version="1",
        configuration_sha256="b" * 64,
        inputs=(source,),
        outputs=(result,),
    )
    with ThreadPoolExecutor(max_workers=4) as workers:
        refs = tuple(workers.map(lambda _: publish_stage(store, receipt), range(8)))
    assert all(reference == refs[0] for reference in refs)
    assert len(store.list_keys("namespaces/dev/stages/")) == 1
    inventory = reconcile_inventory(store)
    assert inventory.ok and inventory.accepted_stages == 1
    assert inventory.unreferenced == ()


def test_concurrent_conflicting_attempts_accept_exactly_one_winner(tmp_path):
    store = FilesystemArtifactStore(tmp_path / "store")
    source = publish_bytes(store, b"source", media_type="text/plain")
    outputs = tuple(
        publish_bytes(store, value, media_type="text/plain") for value in (b"first", b"second")
    )
    receipts = tuple(
        StageReceipt.create(
            stage="parse",
            implementation="concurrent-conflict-test",
            implementation_version="1",
            configuration_sha256="b" * 64,
            inputs=(source,),
            outputs=(output,),
        )
        for output in outputs
    )
    barrier = Barrier(2)

    def compete(receipt):
        barrier.wait(timeout=10)
        try:
            return publish_stage(store, receipt)
        except ArtifactConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = tuple(workers.map(compete, receipts))
    winners = [reference for reference in results if reference is not None]
    assert len(winners) == 1
    winner = StageReceipt.model_validate_json(store.read_bytes(winners[0]))
    report = reconcile_inventory(store)
    assert report.ok and report.accepted_stages == 1
    assert len(report.unreferenced) == 1
    assert winner.outputs[0].path in report.reachable


def test_relocating_store_keeps_release_keys_and_every_row_identity(assembled, tmp_path):
    destination = tmp_path / "another-mounted-root"
    shutil.copytree(assembled.store.root, destination)
    moved = ReleaseReader(FilesystemArtifactStore(destination))
    assert moved.verify(assembled.release_ref) == ReleaseReader(assembled.store).verify(
        assembled.release_ref
    )
    assert [row.passage.passage_id for row in moved.iter_rows(assembled.release_ref)] == [
        item.passage.passage_id for item in assembled.passages
    ]


@pytest.mark.fault
@pytest.mark.parametrize("event", ["after_target_copy", "after_file_fsync", "after_verify"])
def test_interrupted_receipt_write_has_no_accepted_stage(tmp_path, event):
    store = FilesystemArtifactStore(tmp_path / "store")
    source = publish_bytes(store, b"source", media_type="text/plain")
    result = publish_bytes(store, b"complete but uncommitted", media_type="text/plain")
    receipt = StageReceipt.create(
        stage="parse",
        implementation="failure-test",
        implementation_version="1",
        configuration_sha256="b" * 64,
        inputs=(source,),
        outputs=(result,),
    )

    def interrupt(name, destination):
        if name == event and "stages" in destination.parts:
            raise OSError("simulated interruption")

    interrupted = FilesystemArtifactStore(store.root, fault_hook=interrupt)
    with pytest.raises(OSError, match="simulated"):
        publish_stage(interrupted, receipt)
    assert not (store.root / stage_key(receipt)).exists()
    inventory = reconcile_inventory(store)
    assert inventory.ok and inventory.accepted_stages == 0
    assert set(inventory.unreferenced) == {source.path, result.path}
    publish_stage(store, receipt)
    assert reconcile_inventory(store).unreferenced == ()


@pytest.mark.fault
@pytest.mark.parametrize("event", ["after_link", "after_directory_fsync"])
def test_post_commit_lost_acknowledgement_reconciles_by_retry(tmp_path, event):
    store = FilesystemArtifactStore(tmp_path / "store")
    source = publish_bytes(store, b"source", media_type="text/plain")
    result = publish_bytes(store, b"result", media_type="text/plain")
    receipt = StageReceipt.create(
        stage="parse",
        implementation="post-commit-failure",
        implementation_version="1",
        configuration_sha256="b" * 64,
        inputs=(source,),
        outputs=(result,),
    )

    def interrupt(name, destination):
        if name == event and "stages" in destination.parts:
            raise OSError("acknowledgement lost")

    with pytest.raises(OSError, match="acknowledgement"):
        publish_stage(FilesystemArtifactStore(store.root, fault_hook=interrupt), receipt)
    assert (store.root / stage_key(receipt)).is_file()
    recovered = publish_stage(store, receipt)
    assert StageReceipt.model_validate_json(store.read_bytes(recovered)) == receipt
    inventory = reconcile_inventory(store)
    assert inventory.ok and inventory.accepted_stages == 1
    assert inventory.unreferenced == ()


def test_missing_stage_output_is_never_accepted(tmp_path):
    store = FilesystemArtifactStore(tmp_path / "store")
    source = publish_bytes(store, b"source", media_type="text/plain")
    missing = ArtifactRef(path="missing", sha256="0" * 64, size_bytes=3)
    receipt = StageReceipt.create(
        stage="parse",
        implementation="missing-output",
        implementation_version="1",
        configuration_sha256="b" * 64,
        inputs=(source,),
        outputs=(missing,),
    )
    with pytest.raises(FileNotFoundError):
        publish_stage(store, receipt)
    assert not store.list_keys("namespaces/")


def test_release_refuses_unaccepted_receipt_cas_alias(assembled):
    alias = publish_bytes(
        assembled.store, record_bytes(assembled.stage), media_type="application/json"
    )
    with pytest.raises(ValueError, match="accepted dev/prod"):
        _change_release(assembled.release, stage_receipts=(alias,))


def test_release_refuses_wrong_config_and_embedding_space(assembled):
    wrong_config = _change_release(assembled.release, configuration_sha256="f" * 64)
    with pytest.raises(IntegrityError, match="configuration"):
        publish_release(assembled.store, wrong_config)
    embedding = EmbeddingSpec.model_validate(
        {**assembled.release.embedding.model_dump(), "model_revision": "3" * 40}
    )
    with pytest.raises(IntegrityError, match="incompatible"):
        publish_release(assembled.store, _change_release(assembled.release, embedding=embedding))
    assert len(assembled.store.list_keys("releases/")) == 1


def test_release_rejects_reordered_passage_partitions(assembled):
    reordered = list(assembled.release.shards)
    # one documents shard then alternating one-row passage/embedding shards
    reordered[1], reordered[3] = reordered[3], reordered[1]
    bad = _change_release(assembled.release, shards=tuple(reordered))
    with pytest.raises(IntegrityError, match="contiguous"):
        publish_release(assembled.store, bad)


def test_release_rejects_mapping_for_another_valid_passage(assembled, tmp_path):
    prepared = write_embedding_shard(
        (assembled.passages[1].passage,),
        assembled.vectors[:1],
        assembled.release.embedding,
        tmp_path / "wrong-row-mapping",
        row_start=0,
        configuration_sha256=assembled.release.configuration_sha256,
    )
    wrong_ref = publish_shard(assembled.store, prepared)
    shards = list(assembled.release.shards)
    shards[2] = wrong_ref
    bad = _accept_changed_outputs(
        assembled,
        extra_outputs=(*(reference for _, reference in prepared.files), wrong_ref),
        shards=tuple(shards),
    )
    with pytest.raises(IntegrityError, match="does not resolve"):
        publish_release(assembled.store, bad)


def test_release_requires_equal_vector_and_passage_rows(assembled):
    bad = _change_release(assembled.release, shards=assembled.release.shards[:-1])
    with pytest.raises(IntegrityError, match="row counts"):
        publish_release(assembled.store, bad)


def test_release_rejects_duplicate_descriptor_references(assembled):
    with pytest.raises(ValueError, match="duplicate"):
        _change_release(
            assembled.release, shards=(*assembled.release.shards, assembled.release.shards[0])
        )


@pytest.mark.fault
@pytest.mark.parametrize("mutation", ["truncate", "same-size"])
def test_reader_detects_corrupt_payload_before_yielding_any_row(assembled, mutation):
    descriptor = ShardDescriptor.model_validate_json(
        assembled.store.read_bytes(assembled.release.shards[-1])
    )
    reference = descriptor.manifest.artifact
    path = assembled.store.root / reference.path
    original = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(original[:-1] if mutation == "truncate" else b"x" + original[1:])
    reader = ReleaseReader(assembled.store)
    with pytest.raises(IntegrityError, match="mismatch"):
        next(reader.iter_rows(assembled.release_ref))
    inventory = reconcile_inventory(assembled.store)
    assert not inventory.ok
    assert reference.path in inventory.corrupt
    assert inventory.releases == 0


@pytest.mark.fault
def test_inventory_lists_missing_committed_input_and_orphan_attempt(assembled):
    missing = assembled.release.documents
    (assembled.store.root / missing.path).unlink()
    orphan = publish_bytes(assembled.store, b"abandoned output", media_type="text/plain")
    attempt = assembled.store.root / ".wv-interrupted.tmp"
    attempt.write_bytes(b"partial")
    inventory = reconcile_inventory(assembled.store)
    assert not inventory.ok
    assert missing.path in inventory.missing
    assert orphan.path in inventory.unreferenced
    assert ".wv-interrupted.tmp" in inventory.temporary
    assert attempt.read_bytes() == b"partial"


@pytest.mark.fault
def test_inventory_does_not_count_second_stage_with_previously_found_missing_input(assembled):
    publish_stage(assembled.store, assembled.stage, namespace="prod")
    (assembled.store.root / assembled.release.documents.path).unlink()
    report = reconcile_inventory(assembled.store)
    assert not report.ok
    assert report.accepted_stages == 0
    assert report.releases == 0


def test_reader_limits_fail_explicitly_without_partial_results(assembled):
    with pytest.raises(IntegrityError, match="row limit"):
        ReleaseReader(assembled.store, max_rows=1).verify(assembled.release_ref)
    with pytest.raises(ValueError, match="max_rows"):
        ReleaseReader(assembled.store, max_rows=True)
    with pytest.raises(ValueError, match="max_jsonl_bytes"):
        ReleaseReader(assembled.store, max_jsonl_bytes=0)


def test_reader_and_release_publication_honor_explicit_runtime_budget(assembled, monkeypatch):
    size = max(
        assembled.release.documents.size_bytes, assembled.release.traceable_passages.size_bytes
    )
    monkeypatch.setenv(limits.CANONICAL_JSONL_LIMIT_ENV, "1")
    with pytest.raises(ValueError):
        ReleaseReader(assembled.store).verify(assembled.release_ref)
    reader = ReleaseReader(assembled.store, max_jsonl_bytes=size)
    assert reader.verify(assembled.release_ref).vector_rows == len(assembled.passages)
    assert len(tuple(reader.iter_rows(assembled.release_ref))) == len(assembled.passages)
    assert (
        publish_release(assembled.store, assembled.release, max_jsonl_bytes=size)
        == assembled.release_ref
    )
    with pytest.raises(ValueError):
        ReleaseReader(assembled.store, max_jsonl_bytes=size - 1).verify(assembled.release_ref)


def test_release_reader_keeps_line_limit_separate_from_artifact_budget(
    assembled, monkeypatch, tmp_path
):
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text("schema_version: 1\ncanonical_line_bytes: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(IntegrityError, match="line"):
        ReleaseReader(assembled.store, max_jsonl_bytes=1024**3).verify(assembled.release_ref)


@pytest.mark.parametrize(
    "field",
    [
        "artifact_json_bytes",
        "source_jsonl_bytes",
        "source_line_bytes",
        "source_revisions",
        "reader_rows",
    ],
)
def test_release_reader_uses_independent_configured_budgets(
    assembled, monkeypatch, tmp_path, field
):
    policy = tmp_path / "resource-limits.yaml"
    policy.write_text(f"{field}: 1\n", encoding="utf-8")
    monkeypatch.setenv("WV_RESOURCE_LIMITS", str(policy))
    with pytest.raises(ValueError):
        ReleaseReader(assembled.store).verify(assembled.release_ref)
    policy.write_text("schema_version: 1\n", encoding="utf-8")
    assert ReleaseReader(assembled.store).verify(assembled.release_ref).vector_rows == len(
        assembled.passages
    )


def test_wrong_release_key_is_rejected_even_with_valid_json(assembled):
    alias = publish_bytes(
        assembled.store,
        record_bytes(assembled.release),
        media_type="application/json",
        path="releases/" + "f" * 64 + ".json",
    )
    with pytest.raises(IntegrityError, match="release key"):
        ReleaseReader(assembled.store).verify(alias)


def test_inventory_rejects_duplicate_json_keys_in_accepted_receipt(tmp_path):
    store = FilesystemArtifactStore(tmp_path / "store")
    key = "namespaces/dev/stages/" + "f" * 64 + ".json"
    publish_bytes(store, b'{"schema_version":1,"schema_version":1}\n', path=key)
    report = reconcile_inventory(store)
    assert not report.ok and key in report.corrupt
    assert any("duplicate JSON" in issue.message for issue in report.problems)


def test_stage_key_binds_config_inputs_and_version_but_not_outputs(assembled):
    payload = assembled.stage.model_dump(exclude={"receipt_id"})
    other_config = StageReceipt.create(**{**payload, "configuration_sha256": "d" * 64})
    other_version = StageReceipt.create(**{**payload, "implementation_version": "2"})
    other_inputs = StageReceipt.create(**{**payload, "inputs": assembled.stage.outputs[:1]})
    assert (
        len(
            {
                stage_key(stage)
                for stage in (assembled.stage, other_config, other_version, other_inputs)
            }
        )
        == 4
    )
    with pytest.raises(ValueError, match="namespace"):
        stage_key(assembled.stage, namespace="unknown")


def test_full_provenance_receipt_retains_jsonl_hashes_and_snapshot_identity(assembled):
    release_json = json.loads(assembled.store.read_bytes(assembled.release_ref))
    source = release_json["sources"][0]
    assert source["snapshot"]["dump"]["path"] == "source.jsonl"
    assert source["artifact"]["path"].startswith("objects/sha256/")
    assert source["snapshot"]["dump"]["sha256"] == source["artifact"]["sha256"]
    assert release_key(assembled.release) == assembled.release_ref.path
    assert (
        assembled.store.read_bytes(assembled.release.traceable_passages)
        == (assembled.source_run / "passages.jsonl").read_bytes()
    )
