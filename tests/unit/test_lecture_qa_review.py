from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments.lecture_qa.common import file_sha256
from experiments.lecture_qa.review import METRICS, summarize_review


def write_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def fixture_rows(articles: list[str]) -> tuple[list[dict], list[dict]]:
    keys, scores = [], []
    for number, article in enumerate(articles):
        for arm in ("base", "qlora"):
            identifier = f"blind-{number}-{arm}"
            key = {
                "response_id": identifier,
                "qa_id": f"question-{number}",
                "arm": arm,
                "eval_track": "known_source",
                "document_id": article,
                "qa_split": "test",
                "evaluation_identity": "evaluation-1",
            }
            value = 2 if arm == "base" else 3 if article == "article-a" else 1
            score = {
                "response_id": identifier,
                "qa_id": key["qa_id"],
                "eval_track": key["eval_track"],
                **{metric: str(value) for metric in METRICS},
            }
            keys.append(key)
            scores.append(score)
    return keys, scores


def publish(tmp_path: Path, keys: list[dict], scores: list[dict]) -> tuple[Path, Path]:
    key_path = write_csv(tmp_path / "review-key.csv", keys)
    score_path = write_csv(tmp_path / "review.csv", scores)
    (tmp_path / "report.json").write_text(json.dumps({"review_key_sha256": file_sha256(key_path)}))
    return score_path, key_path


def test_bootstrap_resamples_articles_with_all_question_pairs(tmp_path: Path) -> None:
    # Ten correlated +1 pairs belong to one article; one -1 pair to a second.
    # A question bootstrap would falsely narrow this interval toward +1.
    keys, scores = fixture_rows(["article-a"] * 10 + ["article-b"])
    score_path, key_path = publish(tmp_path, keys, scores)
    report = summarize_review(score_path, key_path, bootstrap_samples=1000)
    assert report["mapping_verified"] is True
    assert report["complete"] is True
    for comparison in report["paired_comparisons"]:
        assert comparison["arm_a"] == "base" and comparison["arm_b"] == "qlora"
        assert comparison["paired_questions"] == 11
        assert comparison["article_clusters"] == 2
        assert comparison["mean_difference"] == pytest.approx(9 / 11)
        assert comparison["confidence_interval"] == [-1, 1]
    assert "not gold-standard accuracy" in report["interpretation"]


def test_bootstrap_is_deterministic_and_independent_of_csv_row_order(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a", "article-b", "article-c"])
    score_path, key_path = publish(tmp_path, keys, scores)
    first = summarize_review(score_path, key_path, seed=8, bootstrap_samples=200)
    score_path, key_path = publish(tmp_path, list(reversed(keys)), list(reversed(scores)))
    second = summarize_review(score_path, key_path, seed=8, bootstrap_samples=200)
    assert first["paired_comparisons"] == second["paired_comparisons"]
    assert first["aggregates"] == second["aggregates"]


def test_missing_and_partial_scores_are_counted_without_imputation(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a", "article-b"])
    for metric in METRICS:
        scores[0][metric] = ""
        scores[1][metric] = ""
    scores[1]["correctness_0_4"] = "3.5"
    del scores[2]
    score_path, key_path = publish(tmp_path, keys, scores)
    report = summarize_review(score_path, key_path, bootstrap_samples=100)
    assert report["coverage"] == {
        "mapped_response_rows": 4,
        "submitted_response_rows": 3,
        "missing_response_rows": 1,
        "submitted_unscored_rows": 1,
        "partially_scored_rows": 1,
        "fully_scored_rows": 1,
        "scored_cells": 4,
        "missing_score_cells": 8,
    }
    assert report["complete"] is False
    assert all(row["paired_questions"] == 0 for row in report["paired_comparisons"])
    assert all(row["mean_difference"] is None for row in report["paired_comparisons"])


@pytest.mark.parametrize("bad_score", ["NaN", "inf", "-0.1", "4.1", "good"])
def test_invalid_rubric_cells_fail(tmp_path: Path, bad_score: str) -> None:
    keys, scores = fixture_rows(["article-a"])
    scores[0]["correctness_0_4"] = bad_score
    score_path, key_path = publish(tmp_path, keys, scores)
    with pytest.raises(ValueError, match="correctness_0_4"):
        summarize_review(score_path, key_path, bootstrap_samples=100)


def test_unknown_duplicate_or_remapped_blind_ids_fail(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a"])
    score_path, key_path = publish(tmp_path, keys, scores + [scores[0]])
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        summarize_review(score_path, key_path, bootstrap_samples=100)
    scores[0]["response_id"] = "unknown"
    write_csv(score_path, scores)
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        summarize_review(score_path, key_path, bootstrap_samples=100)
    scores[0]["response_id"] = keys[0]["response_id"]
    scores[0]["qa_id"] = "another-question"
    write_csv(score_path, scores)
    with pytest.raises(ValueError, match="mapped qa_id"):
        summarize_review(score_path, key_path, bootstrap_samples=100)


def test_mapping_tampering_is_detected_before_attributing_scores(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a"])
    score_path, key_path = publish(tmp_path, keys, scores)
    keys[0]["arm"] = "changed"
    write_csv(key_path, keys)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        summarize_review(score_path, key_path, bootstrap_samples=100)


def test_conflicting_articles_or_mixed_dev_test_are_rejected(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a", "article-b"])
    keys[1]["document_id"] = "conflicting-article"
    score_path, key_path = publish(tmp_path, keys, scores)
    with pytest.raises(ValueError, match="conflicting article"):
        summarize_review(score_path, key_path, bootstrap_samples=100)
    keys[1]["document_id"] = keys[0]["document_id"]
    keys[2]["qa_split"] = keys[3]["qa_split"] = "dev"
    publish(tmp_path, keys, scores)
    with pytest.raises(ValueError, match="different QA splits"):
        summarize_review(score_path, key_path, bootstrap_samples=100)


def test_single_article_has_no_spurious_confidence_interval(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a", "article-a"])
    score_path, key_path = publish(tmp_path, keys, scores)
    report = summarize_review(score_path, key_path, bootstrap_samples=100)
    assert all(row["mean_difference"] == 1 for row in report["paired_comparisons"])
    assert all(row["confidence_interval"] is None for row in report["paired_comparisons"])
    assert all(
        row["interval_status"] == "insufficient_article_clusters"
        for row in report["paired_comparisons"]
    )


def test_archived_key_needs_explicit_original_hash_without_evaluator_report(tmp_path: Path) -> None:
    keys, scores = fixture_rows(["article-a"])
    score_path, key_path = publish(tmp_path, keys, scores)
    original_hash = file_sha256(key_path)
    (tmp_path / "report.json").unlink()
    with pytest.raises(ValueError, match="evaluator report.json"):
        summarize_review(score_path, key_path, bootstrap_samples=100)
    report = summarize_review(
        score_path, key_path, expected_key_sha256=original_hash, bootstrap_samples=100
    )
    assert report["mapping_verified"] is True
