"""Summarize blinded human rubric scores with paired article-cluster intervals.

Scores are human judgments on a 0--4 rubric, not a gold-standard accuracy rate.
The evaluator's immutable mapping is verified before scores are attributed to arms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import file_sha256, read_json, write_json

METRICS = ("correctness_0_4", "grounding_0_4", "usefulness_0_4")
PAIRED_METRICS = ("correctness_0_4", "usefulness_0_4")
KEY_FIELDS = {"response_id", "qa_id", "arm", "eval_track", "document_id"}


def _read_csv(path: str | Path, required: set[str]) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not required <= set(names):
            raise ValueError(f"Missing or duplicate CSV columns in {path}; need {sorted(required)}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row width in {path}")
    return rows


def _quantile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _paired_interval(
    differences: list[tuple[str, float]], *, seed: int, samples: int, confidence: float
) -> dict[str, Any]:
    by_article: dict[str, list[float]] = defaultdict(list)
    for document_id, difference in differences:
        by_article[document_id].append(difference)
    result: dict[str, Any] = {
        "paired_questions": len(differences),
        "article_clusters": len(by_article),
        "mean_difference": sum(value for _, value in differences) / len(differences)
        if differences
        else None,
        "confidence_interval": None,
    }
    if len(by_article) < 2:
        result["interval_status"] = "insufficient_article_clusters"
        return result
    # Keep all complete question pairs from each sampled article together.
    # Unequal cluster sizes are retained: the estimand is a question-weighted mean.
    clusters = [
        (sum(by_article[article]), len(by_article[article])) for article in sorted(by_article)
    ]
    generator = random.Random(seed)
    draws = []
    for _ in range(samples):
        selected = [generator.choice(clusters) for _ in clusters]
        draws.append(sum(total for total, _ in selected) / sum(count for _, count in selected))
    draws.sort()
    tail = (1 - confidence) / 2
    result["confidence_interval"] = [_quantile(draws, tail), _quantile(draws, 1 - tail)]
    result["interval_status"] = "article_cluster_percentile_bootstrap"
    return result


def summarize_review(
    review_csv: str | Path,
    review_key: str | Path,
    *,
    expected_key_sha256: str | None = None,
    seed: int = 3407,
    bootstrap_samples: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Read one comparable evaluation slice; never infer missing human scores.

    The key hash defaults to review_key.parent/report.json, written by the evaluator.
    An explicitly supplied hash permits reviewing a moved/archived mapping. Pairing
    rejects multiple responses for the same question/arm rather than mixing grid
    configurations. Dev and test judgments must be summarized separately.
    """
    if (
        type(seed) is not int
        or seed < 0
        or type(bootstrap_samples) is not int
        or bootstrap_samples < 100
    ):
        raise ValueError("seed must be nonnegative and bootstrap_samples must be an integer >=100")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 < confidence < 1
    ):
        raise ValueError("confidence must be between zero and one")
    report_path = Path(review_key).parent / "report.json"
    if expected_key_sha256 is None:
        if not report_path.is_file():
            raise ValueError("Need the evaluator report.json or explicit expected_key_sha256")
        expected_key_sha256 = read_json(report_path).get("review_key_sha256")
    actual_key_hash = file_sha256(review_key)
    if expected_key_sha256 != actual_key_hash:
        raise ValueError("Review mapping SHA-256 differs from the immutable evaluator mapping")
    key_rows = _read_csv(review_key, KEY_FIELDS)
    if not key_rows:
        raise ValueError("Review mapping contains no responses")
    keys: dict[str, dict[str, str]] = {}
    question_metadata: dict[str, tuple[str, str, str]] = {}
    assigned_pairs = set()
    for row in key_rows:
        if any(not row[field].strip() for field in KEY_FIELDS):
            raise ValueError("Review mapping has an empty required identifier")
        identifier = row["response_id"]
        pair = (row["eval_track"], row["qa_id"], row["arm"])
        if identifier in keys or pair in assigned_pairs:
            raise ValueError(
                "Duplicate response or ambiguous question/arm assignment in review mapping"
            )
        metadata = (row["eval_track"], row["document_id"], row.get("qa_split", ""))
        if question_metadata.setdefault(row["qa_id"], metadata) != metadata:
            raise ValueError("A question maps to conflicting article, track, or QA split")
        keys[identifier] = row
        assigned_pairs.add(pair)
    splits = {row.get("qa_split", "") for row in key_rows}
    if len(splits) > 1:
        raise ValueError("Do not combine different QA splits in one human review summary")
    scores: dict[str, dict[str, float]] = {}
    for row in _read_csv(review_csv, {"response_id", *METRICS}):
        identifier = row["response_id"]
        if identifier not in keys or identifier in scores:
            raise ValueError("Unknown or duplicate response_id in scored review")
        key = keys[identifier]
        for field in ("qa_id", "eval_track"):
            if field in row and row[field] != key[field]:
                raise ValueError(f"Scored review changed the mapped {field}")
        values = {}
        for metric in METRICS:
            cell = row[metric].strip()
            if cell:
                try:
                    value = float(cell)
                except ValueError as error:
                    raise ValueError(f"{identifier}: {metric} must be numeric or blank") from error
                if not math.isfinite(value) or not 0 <= value <= 4:
                    raise ValueError(f"{identifier}: {metric} must be finite and between 0 and 4")
                values[metric] = value
        scores[identifier] = values
    groups: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for identifier, row in keys.items():
        groups[row["eval_track"], row["arm"]][row["qa_id"]] = identifier
    aggregates = []
    for (track, arm), identifiers in sorted(groups.items()):
        metrics = {}
        for metric in METRICS:
            metric_scores = [
                scores[identifier][metric]
                for identifier in identifiers.values()
                if metric in scores.get(identifier, {})
            ]
            metrics[metric] = {
                "count": len(metric_scores),
                "missing": len(identifiers) - len(metric_scores),
                "mean": sum(metric_scores) / len(metric_scores) if metric_scores else None,
            }
        aggregates.append(
            {
                "eval_track": track,
                "arm": arm,
                "mapped_responses": len(identifiers),
                "scores": metrics,
            }
        )
    comparisons = []
    for track in sorted({track for track, _ in groups}):
        arms = sorted(arm for group_track, arm in groups if group_track == track)
        for arm_a, arm_b in itertools.combinations(arms, 2):
            left, right = groups[track, arm_a], groups[track, arm_b]
            common = sorted(left.keys() & right.keys())
            for metric in PAIRED_METRICS:
                differences = [
                    (
                        keys[left[question]]["document_id"],
                        scores[right[question]][metric] - scores[left[question]][metric],
                    )
                    for question in common
                    if metric in scores.get(left[question], {})
                    and metric in scores.get(right[question], {})
                ]
                local_seed = int.from_bytes(
                    hashlib.sha256(
                        json.dumps([seed, track, arm_a, arm_b, metric], ensure_ascii=False).encode()
                    ).digest(),
                    "big",
                )
                comparisons.append(
                    {
                        "eval_track": track,
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "metric": metric,
                        "difference": "arm_b minus arm_a",
                        "mapped_question_pairs": len(common),
                        "missing_score_pairs": len(common) - len(differences),
                        "questions_only_in_arm_a": len(left.keys() - right.keys()),
                        "questions_only_in_arm_b": len(right.keys() - left.keys()),
                        **_paired_interval(
                            differences,
                            seed=local_seed,
                            samples=bootstrap_samples,
                            confidence=confidence,
                        ),
                    }
                )
    scored_cells = sum(len(values) for values in scores.values())
    return {
        "schema_version": 1,
        "operation": "summarize-human-lecture-qa-review",
        "review_sha256": file_sha256(review_csv),
        "review_key_sha256": actual_key_hash,
        "mapping_verified": True,
        "qa_split": next(iter(splits)) or None,
        "evaluation_identities": sorted(
            {row.get("evaluation_identity", "") for row in key_rows} - {""}
        ),
        "coverage": {
            "mapped_response_rows": len(keys),
            "submitted_response_rows": len(scores),
            "missing_response_rows": len(keys) - len(scores),
            "submitted_unscored_rows": sum(not values for values in scores.values()),
            "partially_scored_rows": sum(
                0 < len(values) < len(METRICS) for values in scores.values()
            ),
            "fully_scored_rows": sum(len(values) == len(METRICS) for values in scores.values()),
            "scored_cells": scored_cells,
            "missing_score_cells": len(keys) * len(METRICS) - scored_cells,
        },
        "complete": scored_cells == len(keys) * len(METRICS),
        "aggregates": aggregates,
        "paired_comparisons": comparisons,
        "bootstrap": {
            "seed": seed,
            "samples": bootstrap_samples,
            "confidence": confidence,
            "unit": "document_id article clusters",
            "estimator": "question-weighted paired mean difference",
        },
        "interpretation": "Descriptive human 0-4 rubric judgments, not gold-standard accuracy. Intervals resample articles with all their complete question pairs; missing scores are not imputed. Few articles make intervals unstable. Intervals do not correct reference-answer bias, rater bias, hyperparameter selection, or multiple comparisons.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-csv", required=True)
    parser.add_argument("--review-key", required=True)
    parser.add_argument("--expected-key-sha256")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = summarize_review(
        args.review_csv,
        args.review_key,
        expected_key_sha256=args.expected_key_sha256,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        confidence=args.confidence,
    )
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
