from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import PreparedFakeEncoder
from tests.unit.test_campaign import MIXED, VECTOR, WATER, make_campaign
from tests.unit.test_campaign_prefix import ingest_first
from tests.unit.test_xml_reader import page
from wikivector import campaign_stream
from wikivector.campaign import shard_prefix, shard_store
from wikivector.campaign_prefix import select_committed_campaign
from wikivector.campaign_queries import bind_query
from wikivector.campaign_stream import StreamBatchReceipt, StreamConfiguration, run_stream_campaign
from wikivector.contracts import ArtifactRef
from wikivector.storage.base import IntegrityError, publish_bytes
from wikivector.storage.fs import FilesystemArtifactStore


def rows(result, shard_index=0):
    shard = result["shards"][shard_index]
    store = FilesystemArtifactStore(shard["output"])
    return [
        json.loads(line)
        for line in store.read_bytes(ArtifactRef.model_validate(shard["corpus"])).splitlines()
    ]


def run(sample, prepared, vectors, query, **kwargs):
    return run_stream_campaign(
        sample.plan, prepared, vectors, query, encoder_factory=sample.factory, **kwargs
    )


def forbidden(*args, **kwargs):
    pytest.fail("selected-only stream must not perform full archival publication or verification")


def test_exact_selection_happens_before_publication_and_retains_only_selected_vectors(
    tmp_path, monkeypatch
):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    monkeypatch.setattr("wikivector.dump_pipeline._publish_prepared", forbidden)
    monkeypatch.setattr("wikivector.dump_pipeline._finish_batch", forbidden)
    monkeypatch.setattr("wikivector.dump_pipeline.verify_dump_run", forbidden)
    result = run(sample, prepared, vectors, query)
    assert result["campaign_complete"]
    assert result["source_audit"]["unique_documents"] == 3
    assert result["candidate_passages"] == 3
    assert result["selected_passages"] == 2 and result["rejected_passages"] == 1
    assert sample.encoder.encoded_rows == 3 and sample.factory_calls == 1
    output_rows = rows(result) + rows(result, 1)
    assert [
        item["selected_passage"]["traceable_passage"]["passage"]["text"] for item in output_rows
    ] == [VECTOR, WATER]
    for shard_result in result["shards"]:
        store = FilesystemArtifactStore(shard_result["output"])
        receipt_files = sorted((store.root / "receipts").glob("*.json"))
        for path in receipt_files:
            receipt = StreamBatchReceipt.model_validate_json(path.read_bytes())
            retained = np.load(store.verified_path(receipt.selected_vectors), allow_pickle=False)
            assert retained.shape == (receipt.selected_passages, 3)
            assert (
                receipt.candidate_passages == receipt.selected_passages + receipt.rejected_passages
            )
        for path in store.root.rglob("*"):
            if path.is_file():
                assert MIXED.encode() not in path.read_bytes()
    for shard in inventory.shards:
        assert not (
            shard_store(sample.plan, shard).root
            / shard_prefix(sample.plan, shard)
            / "configuration.json"
        ).exists()
    assert not (sample.plan.artifact_root / "ingestion-complete.json").exists()
    assert output_rows[0]["selected_passage"]["scores"] == [1.0, 0.0]
    assert output_rows[0]["selected_passage"]["matching_phrase_ids"] == ["vectors"]
    assert output_rows[0]["selected_passage"]["source_xml"]["page_ordinal"] == 1


def test_selected_rows_and_scores_equal_standard_archival_selector(tmp_path):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    streamed = run(sample, prepared, vectors, query, shard_id="first")
    ingest_first(sample, inventory)
    archived = select_committed_campaign(sample.plan, prepared, vectors, query, shard_id="first")
    standard = [
        json.loads(line)["selected_passage"]
        for line in (Path(archived["output"]) / "selected-passages.jsonl").read_text().splitlines()
    ]
    standard_by_id = {item["passage"]["passage_id"]: item for item in standard}
    actual = rows(streamed)
    assert len(actual) == len(standard) == 2
    for item in actual:
        selected = item["selected_passage"]
        expected = standard_by_id[selected["traceable_passage"]["passage"]["passage_id"]]
        assert selected["traceable_passage"]["passage"] == expected["passage"]
        assert selected["matching_phrase_ids"] == [
            match["phrase_id"] for match in expected["matches"]
        ]
        scores = dict(
            zip([phrase.phrase_id for phrase in query.phrases], selected["scores"], strict=True)
        )
        assert [scores[match["phrase_id"]] for match in expected["matches"]] == [
            match["score"] for match in expected["matches"]
        ]


def test_pause_resume_does_not_reencode_committed_candidates_or_load_finished_encoder(
    tmp_path, monkeypatch
):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    first = run(sample, prepared, vectors, query, shard_id="first", max_batches=1)
    assert first["candidate_passages"] == sample.encoder.encoded_rows == 1
    assert not first["shards"][0]["source_exhausted"]
    second = run(sample, prepared, vectors, query, shard_id="first")
    assert second["candidate_passages"] == sample.encoder.encoded_rows == 2
    assert second["selected_passages"] == 1 and second["rejected_passages"] == 1
    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", forbidden)
    repeated = run_stream_campaign(
        sample.plan, prepared, vectors, query, encoder_factory=forbidden, shard_id="first"
    )
    assert repeated["shards"][0]["new_batches"] == 0
    assert repeated["shards"][0]["manifest"] == second["shards"][0]["manifest"]


def test_after_committed_skips_archived_candidates_and_binds_frozen_base(tmp_path, monkeypatch):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    ingest_first(sample, inventory, max_batches=1)
    assert sample.encoder.encoded_rows == 1
    archived = {
        str(path.relative_to(sample.plan.artifact_root)): path.read_bytes()
        for path in (sample.plan.artifact_root / "shards").rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr("wikivector.dump_pipeline.verify_dump_run", forbidden)
    monkeypatch.setattr("wikivector.campaign.verify_dump_run", forbidden)
    result = run(sample, prepared, vectors, query, shard_id="first", after_committed=True)
    assert sample.encoder.encoded_rows == 2
    assert result["candidate_passages"] == result["selected_passages"] == 1
    shard = result["shards"][0]
    assert shard["base_archive_counts"]["passages"] == 1
    assert shard["base_archive_checkpoint"]
    assert not shard["base_selection_included"]
    assert not shard["selection_complete_for_original_shard"]
    assert rows(result)[0]["selected_passage"]["traceable_passage"]["passage"]["text"] == MIXED
    assert archived == {
        str(path.relative_to(sample.plan.artifact_root)): path.read_bytes()
        for path in (sample.plan.artifact_root / "shards").rglob("*")
        if path.is_file()
    }
    repeated = run_stream_campaign(
        sample.plan,
        prepared,
        vectors,
        query,
        encoder_factory=forbidden,
        shard_id="first",
        after_committed=True,
    )
    assert repeated["shards"][0]["base_archive_checkpoint"] == shard["base_archive_checkpoint"]


def test_default_skips_archived_shards_and_explicit_old_shard_requires_continuation(tmp_path):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    ingest_first(sample, inventory, max_batches=1)
    with pytest.raises(ValueError, match="after-committed"):
        run(sample, prepared, vectors, query, shard_id="first")
    result = run(sample, prepared, vectors, query)
    assert result["skipped_archived_shards"] == ["shard01"]
    assert [row["shard_id"] for row in result["shards"]] == ["shard02"]
    assert not result["campaign_complete"]


@pytest.mark.parametrize(
    "event,expected_encoded", [("after_selected_payloads", 3), ("after_batch_receipt", 2)]
)
def test_crash_before_or_after_receipt_has_bounded_replay(tmp_path, event, expected_encoded):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)

    def fail_once(name, sequence):
        if name == event and sequence == 0:
            raise RuntimeError("controlled interruption")

    with pytest.raises(RuntimeError, match="controlled interruption"):
        run(sample, prepared, vectors, query, shard_id="first", fault_hook=fail_once)
    result = run(sample, prepared, vectors, query, shard_id="first")
    assert sample.encoder.encoded_rows == expected_encoded
    assert result["candidate_passages"] == result["selected_passages"] == 2
    assert len(rows(result)) == 2


def test_failed_page_is_explicit_and_does_not_discard_successful_selected_rows(
    tmp_path, monkeypatch
):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    from wikivector.dump_pipeline import parse_source as real_parse

    def reject_second(record, specification):
        if record.revision.page_id == 2:
            raise ValueError("controlled page failure")
        return real_parse(record, specification)

    monkeypatch.setattr("wikivector.dump_pipeline.parse_source", reject_second)
    result = run(sample, prepared, vectors, query, shard_id="first")
    shard = result["shards"][0]
    assert shard["counts"]["failed"] == 1
    assert shard["failure_reason_counts"] == {"parse_chunk_error": 1}
    assert shard["source_exhausted"] and not shard["source_complete_without_failures"]
    assert not shard["selection_complete_for_original_shard"]
    assert result["selected_passages"] == 1


def test_threshold_changes_create_distinct_stream_identity(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    first = run(sample, prepared, vectors, query, shard_id="first")
    lower = bind_query(prepared, threshold=0.7)
    second = run(sample, prepared, vectors, lower, shard_id="first")
    assert first["output"] != second["output"]
    assert first["selected_passages"] == 1 and second["selected_passages"] == 2


@pytest.mark.parametrize("artifact", ["selected_vectors", "selected_rows", "outcomes"])
def test_corruption_of_retained_payload_fails_before_resuming_encoding(tmp_path, artifact):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    result = run(sample, prepared, vectors, query, shard_id="first", max_batches=1)
    store = FilesystemArtifactStore(result["shards"][0]["output"])
    receipt = StreamBatchReceipt.model_validate_json(
        (store.root / "receipts/000000000000.json").read_bytes()
    )
    path = store.root / getattr(receipt, artifact).path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(IntegrityError):
        run_stream_campaign(
            sample.plan, prepared, vectors, query, encoder_factory=forbidden, shard_id="first"
        )


def test_spawned_cpu_preparation_preserves_selected_output(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    result = run(sample, prepared, vectors, query, shard_id="first", cpu_workers=2, cpu_prefetch=2)
    assert result["cpu_workers"] == result["cpu_prefetch"] == 2
    assert result["candidate_passages"] == result["selected_passages"] == 2
    assert [
        row["selected_passage"]["traceable_passage"]["passage"]["text"] for row in rows(result)
    ] == [VECTOR, MIXED]


def test_repeated_source_occurrence_is_excluded_with_parallel_preparation(tmp_path):
    repeated = page(1, revision_id=100, text=VECTOR)
    sample = make_campaign(
        tmp_path,
        [
            [repeated, repeated, page(2, revision_id=101, text=MIXED)],
            [page(3, revision_id=102, text=WATER)],
        ],
    )
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    result = run(sample, prepared, vectors, query, shard_id="first", cpu_workers=2, cpu_prefetch=3)
    assert result["shards"][0]["counts"]["excluded"] == 1
    assert result["candidate_passages"] == sample.encoder.encoded_rows == 2
    assert len(rows(result)) == 2


@pytest.mark.parametrize("conflict", ["document", "native_revision"])
def test_cross_shard_source_conflicts_preclude_campaign_completion(tmp_path, conflict):
    second = (
        page(1, revision_id=101, text=MIXED)
        if conflict == "document"
        else page(2, revision_id=100, text=MIXED)
    )
    sample = make_campaign(tmp_path, [[page(1, revision_id=100, text=VECTOR)], [second]])
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    with pytest.raises(IntegrityError, match="conflicting"):
        run(sample, prepared, vectors, query)


def test_batch_progress_exposes_stage_timings_and_counts(tmp_path, capsys):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    run(sample, prepared, vectors, query, shard_id="first", max_batches=1)
    events = [
        json.loads(line.removeprefix("[campaign] "))
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("[campaign] ")
    ]
    batch = next(event for event in events if event["event"] == "stream_batch_committed")
    for key in (
        "prepare_seconds",
        "prepared_cpu_seconds",
        "encoding_seconds",
        "selection_seconds",
        "publication_acceptance_seconds",
        "batch_seconds",
        "elapsed_seconds",
    ):
        assert batch[key] >= 0
    assert batch["batch_candidate_passages"] == batch["batch_selected_passages"] == 1


@pytest.mark.parametrize("field", ["input_policy", "namespace"])
def test_retained_row_metadata_is_bound_to_source_and_input_configuration(tmp_path, field):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    result = run(sample, prepared, vectors, query, shard_id="first", max_batches=1)
    store = FilesystemArtifactStore(result["shards"][0]["output"])
    config = StreamConfiguration.model_validate_json(store.read_key("configuration.json"))
    receipt = StreamBatchReceipt.model_validate_json(store.read_key("receipts/000000000000.json"))
    selected = json.loads(store.read_bytes(receipt.selected_rows))
    if field == "input_policy":
        selected["traceable_passage"]["embedding_input"]["policy_id"] = (
            "input-policy:v1:" + "0" * 64
        )
    else:
        selected["traceable_passage"]["passage"]["namespace"] = 99
    ref = publish_bytes(
        store, (json.dumps(selected) + "\n").encode(), media_type="application/x-ndjson"
    )
    changed = receipt.model_copy(update={"selected_rows": ref})
    with pytest.raises(IntegrityError, match="binding"):
        campaign_stream._verify_batch(store, config, changed, query, vectors)


def test_exact_duplicate_source_is_counted_separately_from_unique_selected_passages(tmp_path):
    repeated = page(1, revision_id=100, text=VECTOR)
    sample = make_campaign(tmp_path, [[repeated], [repeated]])
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    result = run(sample, prepared, vectors, query)
    assert result["campaign_complete"]
    assert result["selected_passages"] == 2
    assert result["source_audit"]["unique_selected_passages"] == 1
    assert result["source_audit"]["duplicate_source_occurrences"] == 1


def test_same_passage_with_different_scores_across_shards_precludes_complete_claim(
    tmp_path, monkeypatch
):
    repeated = page(1, revision_id=100, text=VECTOR)
    sample = make_campaign(tmp_path, [[repeated], [repeated]])
    sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.7)
    real_encode = sample.encoder.encode_prepared
    calls = 0

    def changed_second(inputs):
        nonlocal calls
        output = real_encode(inputs)
        calls += 1
        if calls == 2:
            output = np.array([[0.8, 0.6, 0.0]], dtype=np.float32)
        return output

    monkeypatch.setattr(sample.encoder, "encode_prepared", changed_second)
    with pytest.raises(IntegrityError, match="conflicting metadata or scores"):
        run(sample, prepared, vectors, query)


def screen_first(sample, inventory, *, max_batches=None):
    from wikivector.campaign_screen import ScreeningOptions, _screen_shard
    from wikivector.source.article_screen import ScreeningPolicy, ScreeningRule

    policy = ScreeningPolicy(
        rules=(ScreeningRule(rule_id="vector", pattern=r"\bvector\b", scope="title_or_lead"),)
    )
    result = _screen_shard(
        sample.plan,
        inventory.shards[0],
        policy,
        ScreeningOptions(batch_records=2),
        max_batches=max_batches,
    )
    return Path(result["output"]), result


def screened_sample(tmp_path):
    source_rows = [
        page(index, revision_id=100 + index, text=text)
        for index, text in enumerate([WATER, VECTOR, WATER, MIXED, WATER], start=1)
    ]
    sample = make_campaign(tmp_path, [source_rows, [page(10, revision_id=200, text=WATER)]])
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    screened, result = screen_first(sample, inventory)
    assert result["candidate_count"] == 2 and result["counts"]["rejected_articles"] == 3
    return sample, inventory, prepared, vectors, query, screened


def test_screened_candidates_preserve_original_ordinals_and_encode_only_admitted_articles(
    tmp_path, monkeypatch
):
    sample, inventory, prepared, vectors, query, screened = screened_sample(tmp_path)
    monkeypatch.setattr("wikivector.campaign_stream.XmlSource.iter_outcomes", forbidden)
    result = run(sample, prepared, vectors, query, shard_id="first", screened_corpus=screened)
    shard = result["shards"][0]
    assert result["mode"] == "screened-selected-only-stream"
    assert result["candidate_passages"] == sample.encoder.encoded_rows == 2
    assert result["selected_passages"] == 1 and result["rejected_passages"] == 1
    assert shard["counts"]["pages"] == 2
    assert shard["screening_counts"]["pages"] == 5
    assert shard["screening_counts"]["rejected_articles"] == 3
    assert shard["counts_scope"] == "screened-candidates"
    assert shard["cursor_kind"] == "screened-candidate-index"
    assert shard["last_original_source_ordinal"] == 4
    assert shard["selection_complete_for_configured_scope"]
    assert not shard["selection_complete_for_original_shard"]
    retained = rows(result)[0]["selected_passage"]
    assert retained["source_xml"]["page_ordinal"] == 2
    assert retained["source_revision"]["page_id"] == 2
    assert retained["traceable_passage"]["passage"]["text"] == VECTOR
    store = FilesystemArtifactStore(shard["output"])
    config = StreamConfiguration.model_validate_json(store.read_key("configuration.json"))
    assert config.implementation == "wikivector.screened-selected-stream.v1"
    assert config.screened_candidates == 2 and config.screened_manifest
    assert config.pipeline.inventory.files[0].snapshot.dump.path == inventory.shards[0].source_file


def test_screened_resume_uses_candidate_index_without_reencoding_or_reopening_xml(
    tmp_path, monkeypatch
):
    sample, _, prepared, vectors, query, screened = screened_sample(tmp_path)
    monkeypatch.setattr("wikivector.campaign_stream.XmlSource.iter_outcomes", forbidden)
    first = run(
        sample, prepared, vectors, query, shard_id="first", screened_corpus=screened, max_batches=1
    )
    first_shard = first["shards"][0]
    assert first_shard["cursor"]["next_ordinal"] == 2
    assert first_shard["last_original_source_ordinal"] == 2
    second = run(sample, prepared, vectors, query, shard_id="first", screened_corpus=screened)
    assert sample.encoder.encoded_rows == 2
    assert second["shards"][0]["last_original_source_ordinal"] == 4
    assert second["shards"][0]["source_exhausted"]
    repeated = run_stream_campaign(
        sample.plan,
        prepared,
        vectors,
        query,
        encoder_factory=forbidden,
        shard_id="first",
        screened_corpus=screened,
    )
    assert repeated["shards"][0]["new_batches"] == 0


def test_screened_input_with_source_failure_remains_usable_and_incomplete(tmp_path, monkeypatch):
    source_rows = [page(1, revision_id=101, text=VECTOR), page(2, revision_id=0, text=WATER)]
    sample = make_campaign(tmp_path, [source_rows, [page(3, revision_id=103, text=WATER)]])
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    screened, screening = screen_first(sample, inventory)
    assert screening["counts"]["failed_outcomes"] == 1
    monkeypatch.setattr("wikivector.campaign_stream.XmlSource.iter_outcomes", forbidden)
    result = run(sample, prepared, vectors, query, shard_id="first", screened_corpus=screened)
    shard = result["shards"][0]
    assert result["selected_passages"] == 1
    assert shard["screening_counts"]["failed_outcomes"] == 1
    assert not shard["screening_source_complete"]
    assert not shard["source_complete_without_failures"]
    assert not shard["selection_complete_for_configured_scope"]


def test_empty_screened_corpus_does_not_load_encoder(tmp_path, monkeypatch):
    sample = make_campaign(
        tmp_path, [[page(1, revision_id=101, text=WATER)], [page(2, revision_id=102, text=WATER)]]
    )
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    screened, screening = screen_first(sample, inventory)
    assert screening["candidate_count"] == 0
    monkeypatch.setattr("wikivector.campaign_stream.XmlSource.iter_outcomes", forbidden)
    result = run_stream_campaign(
        sample.plan,
        prepared,
        vectors,
        query,
        encoder_factory=forbidden,
        shard_id="first",
        screened_corpus=screened,
    )
    assert result["candidate_passages"] == result["selected_passages"] == 0
    assert result["shards"][0]["selection_complete_for_configured_scope"]
    assert rows(result) == []


def test_screened_mode_rejects_archive_continuation_combination(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    prepared, vectors, query = sample.prepared()
    with pytest.raises(ValueError, match="cannot be combined"):
        run(
            sample,
            prepared,
            vectors,
            query,
            after_committed=True,
            screened_corpus=tmp_path / "screened",
        )


def test_partial_screening_manifest_cannot_be_mistaken_for_finished_candidates(tmp_path):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared()
    screened, screening = screen_first(sample, inventory, max_batches=1)
    assert not screening["source_exhausted"]
    with pytest.raises(ValueError, match="completed screening manifest"):
        run_stream_campaign(
            sample.plan,
            prepared,
            vectors,
            query,
            encoder_factory=forbidden,
            shard_id="first",
            screened_corpus=screened,
        )


def test_sixteen_screened_batches_stop_at_candidate_count_not_original_ordinal(
    tmp_path, monkeypatch
):
    source_rows = [
        page(index, revision_id=100 + index, text=VECTOR if index % 2 == 0 else WATER)
        for index in range(1, 37)
    ]
    sample = make_campaign(tmp_path, [source_rows, [page(100, revision_id=300, text=WATER)]])
    inventory = sample.initialize()
    prepared, vectors, query = sample.prepared(threshold=0.82)
    screened, screening = screen_first(sample, inventory)
    assert screening["candidate_count"] == 18
    monkeypatch.setattr("wikivector.campaign_stream.XmlSource.iter_outcomes", forbidden)
    result = run(
        sample,
        prepared,
        vectors,
        query,
        shard_id="first",
        screened_corpus=screened,
        max_batches=16,
        cpu_workers=2,
        cpu_prefetch=2,
    )
    shard = result["shards"][0]
    assert shard["batches"] == shard["candidate_passages"] == sample.encoder.encoded_rows == 16
    assert shard["cursor"]["next_ordinal"] == 17
    assert shard["last_original_source_ordinal"] == 32
    assert not shard["source_exhausted"]
