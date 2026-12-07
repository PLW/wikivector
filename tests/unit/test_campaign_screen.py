from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tests.unit.test_campaign import MIXED, VECTOR, WATER, make_campaign
from tests.unit.test_xml_reader import page
from wikivector.campaign_screen import (
    RejectedArticleSample,
    ScreeningOptions,
    _screen_shard,
    get_screened_shard,
    iter_screened_outcomes,
    screen_campaign,
    screening_directory,
)
from wikivector.dump_pipeline import _lines
from wikivector.source.article_screen import ScreeningPolicy, ScreeningRule
from wikivector.storage.base import IntegrityError
from wikivector.storage.fs import FilesystemArtifactStore


def policy():
    return ScreeningPolicy(rules=(ScreeningRule(rule_id="vectors", pattern=r"\bvector(?:s)?\b"),))


def artifacts(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def forbidden(*args, **kwargs):
    pytest.fail("article screening must not canonically parse, chunk or embed any article")


def test_screen_retains_original_articles_without_parsing_or_encoding(tmp_path, monkeypatch):
    sample = make_campaign(tmp_path)
    sample.initialize()
    for target in (
        "wikivector.dump_pipeline.parse_source",
        "wikivector.dump_pipeline.chunk_document",
    ):
        monkeypatch.setattr(target, forbidden)
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    assert result["counts"]["eligible_records"] == 3
    assert result["counts"]["candidate_articles"] == 2
    assert result["counts"]["rejected_articles"] == 1
    assert result["admission_fraction"] == 2 / 3
    assert sample.encoder.encoded_rows == 0 and sample.factory_calls == 0
    root = Path(result["output"])
    first = list(iter_screened_outcomes(root, "shard01"))
    assert [row.record.text for row in first] == [VECTOR, MIXED]
    assert [row.ordinal for row in first] == [1, 2]
    assert all(row.source_ref.page_ordinal == row.ordinal for row in first)
    assert list(iter_screened_outcomes(root, "shard02")) == []
    _, manifest = get_screened_shard(root, "shard02")
    assert manifest.source_complete and manifest.candidate_count == 0
    store = FilesystemArtifactStore(root)
    rejected = list(_lines(store.verified_path(manifest.rejected_sample), RejectedArticleSample))
    assert len(rejected) == 1 and rejected[0].outcome.record is None
    assert not rejected[0].decision.admitted


def test_screen_checks_title_and_first_paragraph_not_later_sections(tmp_path):
    sample = make_campaign(
        tmp_path,
        [
            [
                page(
                    1,
                    revision_id=100,
                    title="Orchard",
                    text="An orchard grows fruit.\n\nVector methods are used later.",
                ),
                page(2, revision_id=101, title="Vector spaces", text=WATER),
            ],
            [page(3, revision_id=102, text=WATER)],
        ],
    )
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    retained = list(iter_screened_outcomes(result["output"], "shard01"))
    assert [row.ordinal for row in retained] == [2]
    assert result["counts"]["candidate_articles"] == 1


def test_bounded_screen_resume_preserves_articles_and_blocks_partial_consumption(tmp_path):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    options = ScreeningOptions(batch_records=1)
    first = _screen_shard(sample.plan, inventory.shards[0], policy(), options, max_batches=1)
    assert not first["source_exhausted"] and first["counts"]["pages"] == 1
    with pytest.raises(ValueError, match="no completed screening manifest"):
        get_screened_shard(first["output"], "shard01")
    resumed = _screen_shard(sample.plan, inventory.shards[0], policy(), options)
    assert resumed["source_exhausted"] and resumed["counts"]["pages"] == 2
    assert [row.ordinal for row in iter_screened_outcomes(resumed["output"], "shard01")] == [1, 2]
    before = artifacts(Path(resumed["output"]))
    repeated = _screen_shard(sample.plan, inventory.shards[0], policy(), options)
    assert repeated["new_batches"] == 0
    assert before == artifacts(Path(resumed["output"]))


@pytest.mark.parametrize("event", ["after_screening_payloads", "after_screening_receipt"])
def test_screen_recovers_interrupted_payload_or_receipt_publication(tmp_path, event):
    sample = make_campaign(tmp_path)
    inventory = sample.initialize()
    options = ScreeningOptions(batch_records=1)

    def interrupt(name, sequence):
        if name == event and sequence == 0:
            raise RuntimeError("screening interruption")

    with pytest.raises(RuntimeError, match="screening interruption"):
        _screen_shard(sample.plan, inventory.shards[0], policy(), options, fault_hook=interrupt)
    result = _screen_shard(sample.plan, inventory.shards[0], policy(), options)
    assert result["counts"]["pages"] == 2
    assert len(list(iter_screened_outcomes(result["output"], "shard01"))) == 2


def test_screened_candidate_payload_tamper_is_rejected_before_yield(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    root = Path(result["output"])
    _, manifest = get_screened_shard(root, "shard01")
    path = root / manifest.candidate_parts[0].path
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(IntegrityError, match="size|checksum|mismatch"):
        next(iter_screened_outcomes(root, "shard01"))


def test_rejected_hash_sample_is_reproducible_across_batch_boundaries(tmp_path):
    pages = [page(index, revision_id=100 + index, text=WATER) for index in range(1, 13)]
    sample = make_campaign(tmp_path, [pages, [page(99, revision_id=199, text=WATER)]])
    sample.initialize()
    observed = []
    for batch_records in (1, 5):
        options = ScreeningOptions(batch_records=batch_records, audit_sample_size=3)
        result = screen_campaign(sample.plan, policy(), cpu_workers=1, options=options)
        store = FilesystemArtifactStore(result["output"])
        _, manifest = get_screened_shard(store.root, "shard01")
        sample_rows = list(
            _lines(store.verified_path(manifest.rejected_sample), RejectedArticleSample)
        )
        assert len(sample_rows) == 3
        for row in sample_rows:
            assert (
                row.priority
                == hashlib.sha256(
                    (options.audit_seed + ":" + row.outcome.occurrence_id).encode()
                ).hexdigest()
            )
        observed.append([(row.priority, row.outcome.occurrence_id) for row in sample_rows])
    assert observed[0] == observed[1]


def test_parallel_shard_screening_produces_identical_immutable_artifacts(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    result = screen_campaign(sample.plan, policy(), cpu_workers=1)
    root = Path(result["output"])
    before = artifacts(root)
    root.rename(root.with_name(root.name + "-serial"))
    repeated = screen_campaign(sample.plan, policy(), cpu_workers=2)
    assert repeated["cpu_workers"] == 2
    assert artifacts(root) == before


def test_different_rule_policy_creates_new_candidate_identity(tmp_path):
    sample = make_campaign(tmp_path)
    sample.initialize()
    vector_policy = policy()
    boat_policy = ScreeningPolicy(rules=(ScreeningRule(rule_id="boats", pattern=r"\bboat\b"),))
    assert screening_directory(sample.plan, vector_policy) != screening_directory(
        sample.plan, boat_policy
    )
    result = screen_campaign(sample.plan, boat_policy, cpu_workers=1)
    assert result["counts"]["candidate_articles"] == 1
    assert list(iter_screened_outcomes(result["output"], "shard01")) == []


def test_source_failure_is_explicit_and_does_not_discard_valid_candidates(tmp_path):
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
    _, manifest = get_screened_shard(result["output"], "shard01")
    assert manifest.source_exhausted and not manifest.source_complete
    assert manifest.counts.failed_outcomes == 1 and manifest.candidate_count == 1
    assert len(list(iter_screened_outcomes(result["output"], "shard01"))) == 1
