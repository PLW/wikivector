"""Saved-vector diagnostics with explicit fake geometry, never relevance claims."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import PreparedFakeEncoder
from tests.unit import test_dump_pipeline, test_workflow
from wikivector.campaign import CampaignPlan, create_inventory, query_directory, run_campaign
from wikivector.campaign_diagnostics import score_campaign
from wikivector.campaign_queries import prepare_query_bank
from wikivector.embedding.input import EmbeddingInputBuilder
from wikivector.source.chunk import ChunkingPolicy
from wikivector.storage.base import ArtifactConflictError, IntegrityError, sha256_file

source = test_workflow.source
BANK = Path(__file__).resolve().parents[2] / "docs/modern-ai-query-bank-v1.csv"


def make_plan(tmp_path: Path, builder: EmbeddingInputBuilder, *, source_root: Path | None = None):
    source_root = source_root or tmp_path / "dump-input"
    source_root.mkdir(exist_ok=True)
    return CampaignPlan(
        campaign_name="diagnostic-test",
        source_root=source_root,
        source_glob="*.xml",
        expected_shards=1,
        checksum_manifest=tmp_path / "SHA256SUMS",
        checksum_manifest_url="https://example.invalid/dump/SHA256SUMS",
        artifact_root=tmp_path / "campaign-artifacts",
        state_root=tmp_path / "campaign-state",
        report_root=tmp_path / "campaign-reports",
        query_bank=BANK,
        cache_dir=tmp_path / "missing-model-cache",
        namespace="dev",
        passage_device="cpu",
        batch_records=1,
        batch_passages=32,
        encode_batch_rows=2,
        partition_rows=2,
        minimum_free_disk_gib=0.0,
        input_policy=builder.policy,
        chunking_policy=ChunkingPolicy(target_tokens=96, overlap_tokens=8),
    )


def query_encoder(builder: EmbeddingInputBuilder) -> PreparedFakeEncoder:
    with BANK.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return PreparedFakeEncoder(
        builder,
        {row["text"]: tuple(float(j == i % 3) for j in range(3)) for i, row in enumerate(rows)},
    )


@dataclass
class ScoringFixture:
    plan: CampaignPlan
    workflow_root: Path
    query_encoder: PreparedFakeEncoder
    passage_encoder: PreparedFakeEncoder

    def score(self, **kwargs):
        return score_campaign(
            self.plan,
            workflow_root=self.workflow_root,
            **{
                "max_rows": 10,
                "review_per_query": 1,
                "random_review_rows": 2,
                "cutoffs": (0.0, 0.5, 1.0),
                **kwargs,
            },
        )


@pytest.fixture
def scoring(source, tmp_path: Path) -> ScoringFixture:
    run = source.run(tmp_path / "workflow")
    plan = make_plan(tmp_path, source.builder)
    encoder = query_encoder(source.builder)
    prepare_query_bank(plan.query_bank, query_directory(plan), encoder=encoder)
    return ScoringFixture(plan, run.root, encoder, source.passage_encoder)


def no_encoding(*args, **kwargs):
    raise AssertionError("saved-vector diagnostics must not execute either encoder")


def test_scores_all_forty_queries_and_saves_exact_review_provenance(scoring, monkeypatch):
    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", no_encoding)
    result = scoring.score()
    root = Path(result["output"])
    assert result["rows"] == 3
    assert result["unique_passages"] == 3
    assert len(result["queries"]) == len(result["phrase_ids"]) == 40
    assert result["union_counts"] == {"0.0": 3, "0.5": 3, "1.0": 3}
    assert all(item["matches"] == {"0.0": 3, "0.5": 1, "1.0": 1} for item in result["queries"])
    scores = np.load(root / "part-0000.npy", allow_pickle=False)
    assert scores.shape == (3, 40) and scores.dtype == np.float64
    np.testing.assert_array_equal(scores.sum(axis=0), np.ones(40))
    assert set(np.unique(scores)) == {0.0, 1.0}
    rows = [json.loads(line) for line in (root / "part-0000.rows.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert [item["row"] for item in rows] == [0, 1, 2]
    review = [json.loads(line) for line in (root / "review.jsonl").read_text().splitlines()]
    assert len([item for item in review if item["sample_kind"] == "per_query_top"]) == 40
    assert len([item for item in review if item["sample_kind"] == "uniform_random"]) == 2
    for item in review:
        assert len(item["scores"]) == 40
        assert item["passage"]["text"] in test_workflow.TEXTS
        assert item["passage"]["title"]
        assert "section_path" in item["passage"]
        assert "oldid=" in item["occurrence"]["revision"]["source_url"]
        assert item["source_release"]["path"].startswith("releases/")
        assert item["occurrence"]["revision"]["document_id"] == item["passage"]["document_id"]
    assert scoring.query_encoder.encoded_rows == 40
    assert scoring.passage_encoder.encoded_rows == 3


def test_identical_score_request_reuses_verified_artifacts_without_scoring(scoring, monkeypatch):
    first = scoring.score()
    root = Path(first["output"])
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    monkeypatch.setattr("wikivector.campaign_diagnostics.score_matrix", no_encoding)
    monkeypatch.setattr("wikivector.campaign_diagnostics.from_storage_releases", no_encoding)
    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", no_encoding)
    repeated = scoring.score()
    assert repeated["reused"] is True
    assert {key: value for key, value in first.items() if key != "reused"} == {
        key: value for key, value in repeated.items() if key != "reused"
    }
    assert before == {path.name: path.read_bytes() for path in root.iterdir()}


@pytest.mark.parametrize("filename", ["part-0000.npy", "part-0000.rows.jsonl", "review.jsonl"])
def test_reuse_rejects_tampered_score_and_review_artifacts(scoring, filename):
    first = scoring.score()
    path = Path(first["output"]) / filename
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(IntegrityError):
        scoring.score()


def test_request_metadata_cannot_be_rebound_to_existing_output(scoring):
    first = scoring.score()
    with pytest.raises(ArtifactConflictError):
        scoring.score(output=Path(first["output"]), review_per_query=2)


def test_summary_metadata_tampering_is_detected_by_completion_reference(scoring):
    first = scoring.score()
    path = Path(first["output"]) / "summary.json"
    summary = json.loads(path.read_text())
    summary["rows"] = 999
    path.chmod(0o644)
    path.write_text(json.dumps(summary))
    with pytest.raises(IntegrityError):
        scoring.score()


@pytest.mark.parametrize(
    "cutoffs", [(), (float("nan"),), (float("inf"),), (-1.1,), (1.1,), (True,)]
)
def test_invalid_diagnostic_cutoffs_are_rejected(scoring, cutoffs):
    with pytest.raises(ValueError, match="cutoffs"):
        scoring.score(cutoffs=cutoffs)


def test_score_rejects_release_larger_than_explicit_bound(scoring):
    with pytest.raises(ValueError, match="row|limit"):
        scoring.score(max_rows=2)


def test_score_does_not_write_inside_saved_workflow(scoring):
    with pytest.raises(ValueError, match="separate"):
        scoring.score(output=scoring.workflow_root / "scores")
    assert not (scoring.workflow_root / "scores").exists()


def test_accepted_partial_dump_probe_can_be_scored_without_more_ingestion(tmp_path, monkeypatch):
    sample = test_dump_pipeline.fixture(tmp_path)
    plan = make_plan(tmp_path, sample.builder, source_root=sample.source)
    digest, _ = sha256_file(sample.source / "source.xml")
    plan.checksum_manifest.write_text(f"{digest}  source.xml\n")
    create_inventory(plan)
    encoder = query_encoder(sample.builder)
    prepare_query_bank(plan.query_bank, query_directory(plan), encoder=encoder)
    paused = run_campaign(
        plan, encoder_factory=lambda: (sample.builder, sample.encoder), max_batches=1
    )
    assert paused["state"] == "paused"
    assert sample.encoder.encoded_rows == 1
    monkeypatch.setattr(PreparedFakeEncoder, "encode_prepared", no_encoding)
    result = score_campaign(
        plan,
        shard_id="first",
        max_releases=1,
        max_rows=10,
        review_per_query=1,
        random_review_rows=1,
        cutoffs=(0.5,),
    )
    assert result["rows"] == 1
    assert len(result["queries"]) == 40
    assert result["union_counts"] == {"0.5": 1}
    assert sum(item["matches"]["0.5"] for item in result["queries"]) == 14
    assert sample.encoder.encoded_rows == 1
    assert len(result["request"]["source_releases"]) == 1
