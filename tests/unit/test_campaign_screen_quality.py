"""Screening accounting, historical compatibility, and v2 quality integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.unit.test_campaign import MIXED, VECTOR, WATER, make_campaign
from tests.unit.test_campaign_screen import artifacts
from tests.unit.test_campaign_stream import rows, run
from tests.unit.test_xml_reader import page
from wikivector.campaign_screen import (
    ScreenedShardManifest,
    ScreeningBatchReceipt,
    ScreeningConfiguration,
    ScreeningOptions,
    _check_receipt,
    _decision_counts,
    get_screened_shard,
    iter_screened_outcomes,
    screen_campaign,
)
from wikivector.contracts import ArtifactRef
from wikivector.identity import canonical_json
from wikivector.source.article_quality import ArticleQualityPolicy
from wikivector.source.article_screen import ScreeningPolicy, ScreeningRule
from wikivector.storage.base import IntegrityError


def replace_artifact(path: Path, payload: bytes) -> None:
    """Build a historical or deliberately damaged fixture without changing hardlinks."""
    path.unlink()
    path.write_bytes(payload)
    path.chmod(0o444)


def vector_policy(*, version: int = 1) -> ScreeningPolicy:
    rules = (ScreeningRule(rule_id="vectors", pattern=r"\bvector\b"),)
    if version == 1:
        return ScreeningPolicy(rules=rules)
    return ScreeningPolicy(
        implementation="wikivector.article-screen.v2",
        rules=rules,
        unknown_lead_action="reject",
        quality=ArticleQualityPolicy(min_article_words=4, unknown_quality_action="reject"),
    )


def v1_screen(tmp_path):
    sample = make_campaign(
        tmp_path,
        [
            [
                page(1, revision_id=101, text=VECTOR),
                page(2, revision_id=102, text="{{mystery}}"),
                page(3, revision_id=103, text=WATER),
                page(4, revision_id=104, text=VECTOR, redirect=True),
            ],
            [page(5, revision_id=105, text=WATER)],
        ],
    )
    sample.initialize()
    result = screen_campaign(sample.plan, vector_policy(), shard_id="first", cpu_workers=1)
    root = Path(result["output"])
    configuration = ScreeningConfiguration.model_validate_json(
        (root / "shards/shard01/configuration.json").read_bytes()
    )
    receipt = ScreeningBatchReceipt.model_validate_json(
        (root / "shards/shard01/receipts/000000000000.json").read_bytes()
    )
    return sample, result, root, configuration, receipt


def test_report_distinguishes_regex_and_uncertainty_with_explicit_denominators(tmp_path):
    _, result, root, _, receipt = v1_screen(tmp_path)
    assert result["counts"]["pages"] == 4
    assert result["counts"]["eligible_records"] == 3
    assert result["counts"]["excluded_outcomes"] == 1
    assert result["admission_fraction"] == 2 / 3
    assert result["admission_fraction_denominator"] == "eligible_records"
    assert result["regex_admitted_articles"] == 1
    assert result["regex_admission_fraction"] == 1 / 3
    assert result["unknown_lead_admissions"] == 1
    assert result["unknown_lead_admission_fraction"] == 1 / 3
    assert result["admitted_fraction_of_source_pages"] == 1 / 2
    assert result["quality_checked_articles"] == 0
    assert result["decision_counts"] == {
        "matched_rule": 1,
        "unknown_lead": 1,
        "no_match": 1,
    }
    _, manifest = get_screened_shard(root, "shard01")
    assert manifest.decision_counts == receipt.decision_counts == result["decision_counts"]


@pytest.mark.parametrize(
    "decisions",
    [
        {"matched_rule": 2, "no_match": 1},
        {"matched_rule": 1, "unknown_lead": 1, "no_match": 2},
        {"matched_rule": 1, "unknown_lead": 1, "invented_reason": 1},
        {"matched_rule": 1, "unknown_lead": 1, "short_article": 1},
        {"matched_rule": 1, "unknown_lead": 1, "no_match": -1},
    ],
)
def test_receipt_rejects_inconsistent_or_inapplicable_dispositions(tmp_path, decisions):
    _, _, _, configuration, receipt = v1_screen(tmp_path)
    changed = receipt.model_copy(update={"decision_counts": decisions})
    with pytest.raises(IntegrityError, match="counters or configuration"):
        _check_receipt(configuration, changed, receipt.before)


def test_manifest_dispositions_must_match_committed_receipts(tmp_path):
    _, _, root, _, _ = v1_screen(tmp_path)
    path = root / "shards/shard01/manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["decision_counts"] = {"matched_rule": 1, "unknown_lead": 1, "no_match": 2}
    replace_artifact(path, canonical_json(manifest).encode())
    with pytest.raises(IntegrityError, match="coverage differs"):
        get_screened_shard(root, "shard01")


def test_historical_v1_missing_dispositions_roundtrip_and_resume_without_rewriting(tmp_path):
    sample, _, root, configuration, receipt = v1_screen(tmp_path)
    receipt_path = root / "shards/shard01/receipts/000000000000.json"
    historical_receipt = (
        receipt.model_copy(update={"decision_counts": None}).model_dump_json(indent=2) + "\n"
    ).encode()
    restored = ScreeningBatchReceipt.model_validate_json(historical_receipt)
    assert restored.decision_counts is None
    assert (restored.model_dump_json(indent=2) + "\n").encode() == historical_receipt
    assert _decision_counts(restored) == {
        "matched_rule": 1,
        "unknown_lead": 1,
        "no_match": 1,
    }
    _check_receipt(configuration, restored, restored.before)
    replace_artifact(receipt_path, historical_receipt)
    reference = ArtifactRef(
        path=receipt_path.relative_to(root).as_posix(),
        sha256=hashlib.sha256(historical_receipt).hexdigest(),
        size_bytes=len(historical_receipt),
        media_type="application/json",
    )
    checkpoint_path = root / "shards/shard01/checkpoints/000000000000.json"
    checkpoint = json.loads(checkpoint_path.read_bytes())
    checkpoint["receipt"] = reference.model_dump(mode="json")
    replace_artifact(checkpoint_path, (json.dumps(checkpoint, indent=2) + "\n").encode())
    manifest_path = root / "shards/shard01/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest.pop("decision_counts")
    manifest["last_receipt"] = reference.model_dump(mode="json")
    historical_manifest = (json.dumps(manifest, indent=2) + "\n").encode()
    replace_artifact(manifest_path, historical_manifest)
    assert (
        ScreenedShardManifest.model_validate_json(historical_manifest).model_dump_json(indent=2)
        + "\n"
    ).encode() == historical_manifest
    before = artifacts(root)
    resumed = screen_campaign(sample.plan, vector_policy(), shard_id="first", cpu_workers=1)
    assert resumed["new_pages"] == resumed["new_candidates"] == 0
    assert resumed["decision_counts"] == _decision_counts(restored)
    assert artifacts(root) == before
    assert len(list(iter_screened_outcomes(root, "shard01"))) == 2


def v2_campaign(tmp_path):
    source = [
        page(1, revision_id=101, text=WATER),
        page(2, revision_id=102, text="Vector."),
        page(3, revision_id=103, text=VECTOR),
        page(4, revision_id=104, text="{{mystery}}"),
        page(5, revision_id=105, text=MIXED + "\n{{mathematics-stub}}"),
        page(6, revision_id=106, title="Vector", text=""),
        page(7, revision_id=107, text=MIXED),
    ]
    sample = make_campaign(tmp_path, [source, [page(8, revision_id=108, text=WATER)]])
    sample.initialize()
    return sample


def test_v2_quality_rejections_resume_to_identical_candidate_corpus(tmp_path):
    sample = v2_campaign(tmp_path)
    policy = vector_policy(version=2)
    options = ScreeningOptions(batch_records=2)
    partial = screen_campaign(
        sample.plan, policy, shard_id="first", cpu_workers=1, max_batches=1, options=options
    )
    assert not partial["screening_complete_for_requested_shards"]
    assert partial["decision_counts"] == {"no_match": 1, "short_article": 1}
    result = screen_campaign(sample.plan, policy, shard_id="first", cpu_workers=1, options=options)
    assert result["counts"]["candidate_articles"] == result["regex_admitted_articles"] == 2
    assert result["counts"]["rejected_articles"] == 5
    assert result["unknown_lead_admissions"] == 0
    assert result["quality_checked_articles"] == 5
    assert result["decision_counts"] == {
        "no_match": 1,
        "short_article": 1,
        "matched_rule": 2,
        "unknown_lead_rejected": 1,
        "stub_article": 1,
        "empty_lead": 1,
    }
    root = Path(result["output"])
    assert [row.ordinal for row in iter_screened_outcomes(root, "shard01")] == [3, 7]
    _, manifest = get_screened_shard(root, "shard01")
    assert manifest.decision_counts == result["decision_counts"]
    before = artifacts(root)
    root.rename(root.with_name(root.name + "-resumed"))
    screen_campaign(sample.plan, policy, shard_id="first", cpu_workers=1, options=options)
    assert artifacts(root) == before


def test_v2_stream_consumes_only_quality_approved_articles(tmp_path, monkeypatch):
    sample = v2_campaign(tmp_path)
    prepared, vectors, query = sample.prepared(threshold=0.82)
    screened = screen_campaign(
        sample.plan, vector_policy(version=2), shard_id="first", cpu_workers=1
    )

    def forbidden(*args, **kwargs):
        pytest.fail("screened stream must not rescan original XML")

    monkeypatch.setattr("wikivector.campaign_stream.XmlSource.iter_outcomes", forbidden)
    result = run(
        sample,
        prepared,
        vectors,
        query,
        shard_id="first",
        screened_corpus=Path(screened["output"]),
    )
    assert result["candidate_passages"] == sample.encoder.encoded_rows == 2
    assert result["selected_passages"] == 1
    assert result["rejected_passages"] == 1
    selected = rows(result)[0]["selected_passage"]
    assert selected["traceable_passage"]["passage"]["text"] == VECTOR
    assert selected["source_xml"]["page_ordinal"] == 3
