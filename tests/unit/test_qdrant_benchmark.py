"""ANN measurements must prove their path and remain separate from tiny fixtures."""

from __future__ import annotations

import pytest

from wikivector.index.benchmark import AnnBenchmarkOptions, _counter_totals
from wikivector.index.qdrant import QdrantError
from wikivector.index.records import IndexSpecification


def telemetry(*collections):
    return {"result": {"collections": {"collections": list(collections)}}}


def collection(name: str, hnsw: int, exact: int):
    return {
        "id": name,
        "shards": [
            {
                "local": {
                    "segments": [
                        {
                            "vector_index_searches": [
                                {
                                    "unfiltered_hnsw": {"count": hnsw},
                                    "unfiltered_exact": {"count": exact},
                                }
                            ]
                        }
                    ]
                }
            }
        ],
    }


def test_ann_path_evidence_is_scoped_to_the_actual_benchmark_collection() -> None:
    report = telemetry(collection("my-benchmark", 0, 64), collection("unrelated", 1000, 0))
    assert _counter_totals(report, "my-benchmark") == {
        "unfiltered_hnsw": 0,
        "unfiltered_exact": 64,
        "unfiltered_plain": 0,
    }


@pytest.mark.parametrize(
    "report",
    [
        {},
        telemetry(),
        telemetry({"id": "benchmark", "shards": []}),
        telemetry(collection("benchmark", 1, 0), collection("benchmark", 2, 0)),
        telemetry(collection("benchmark", -1, 0)),
    ],
)
def test_missing_ambiguous_or_invalid_telemetry_cannot_prove_ann(report) -> None:
    with pytest.raises(QdrantError):
        _counter_totals(report, "benchmark")


def test_tiny_correctness_collection_is_ineligible_for_the_ann_benchmark() -> None:
    with pytest.raises(ValueError):
        AnnBenchmarkOptions(points=6)
    with pytest.raises(ValueError):
        AnnBenchmarkOptions(limit=10, hnsw_ef=5)


def test_pinned_qdrant_api_rejects_a_sub_10kb_full_scan_threshold() -> None:
    # Observed Qdrant 1.17.0 rejects this with422. Validate before creating a collection.
    with pytest.raises(ValueError):
        IndexSpecification(full_scan_threshold_kb=0)
    assert IndexSpecification(full_scan_threshold_kb=10).full_scan_threshold_kb == 10
