"""A separate seeded numerical ANN benchmark, never a semantic retrieval claim.

The small integration collection establishes import and hydration correctness.
This benchmark uses enough points to build HNSW, requires every vector indexed,
and checks live telemetry deltas to prove graph search was actually exercised.
Its reference is Qdrant exact search; float64 scores are an independent numeric
diagnostic. Neither comparison changes exhaustive selection's boundary rule.
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from wikivector.contracts import Record
from wikivector.index.qdrant import QdrantError, QdrantREST


class AnnBenchmarkOptions(Record):
    points: int = Field(default=10_000, ge=2048, le=100_000)
    dimension: int = Field(default=768, ge=16, le=768)
    queries: int = Field(default=32, ge=1, le=256)
    limit: int = Field(default=10, ge=1, le=100)
    hnsw_ef: int = Field(default=1024, ge=1, le=4096)
    seed: int = Field(default=87301, ge=0, le=2**32 - 1)
    indexing_timeout: float = Field(default=120.0, gt=0, le=600, allow_inf_nan=False)
    minimum_recall: float = Field(default=0.9, ge=0, le=1, allow_inf_nan=False)
    purpose: Literal["synthetic numerical ANN recall; no semantic coverage claim"] = (
        "synthetic numerical ANN recall; no semantic coverage claim"
    )

    @model_validator(mode="after")
    def enough_search_width(self) -> AnnBenchmarkOptions:
        if self.hnsw_ef < self.limit:
            raise ValueError("benchmark hnsw_ef must be at least the requested candidate limit")
        return self


def _normalized(rng: np.random.Generator, shape: tuple[int, int]) -> npt.NDArray[np.float32]:
    values = rng.standard_normal(shape, dtype=np.float64)
    values /= np.linalg.norm(values, axis=1)[:, None]
    return values.astype("<f4")


def _counter_totals(telemetry: dict[str, Any], collection: str) -> dict[str, int]:
    """Restrict telemetry evidence to this unique, isolated benchmark collection."""
    names = ("unfiltered_hnsw", "unfiltered_plain", "unfiltered_exact")
    totals = dict.fromkeys(names, 0)
    try:
        collections = telemetry["result"]["collections"]["collections"]
        matches = [value for value in collections if value["id"] == collection]
        if len(matches) != 1:
            raise QdrantError("benchmark collection absent or duplicated in telemetry")
        segments = [
            segment for shard in matches[0]["shards"] for segment in shard["local"]["segments"]
        ]
        if not segments:
            raise QdrantError("detailed segment telemetry is required to prove the ANN path")
        for segment in segments:
            for counters in segment["vector_index_searches"]:
                for name in names:
                    value = counters.get(name, {}).get("count", 0)
                    if type(value) is not int or value < 0:
                        raise QdrantError("invalid ANN path telemetry counter")
                    totals[name] += value
    except (KeyError, TypeError) as error:
        raise QdrantError(
            "detailed segment telemetry is unavailable; ANN path is unproven"
        ) from error
    return totals


def _points(response: dict[str, Any], *, expected: int, count: int) -> list[dict[str, Any]]:
    if response.get("status") != "ok":
        raise QdrantError("benchmark query did not succeed")
    try:
        points = response["result"]["points"]
        ids = [point["id"] for point in points]
        if (
            len(ids) != expected
            or len(set(ids)) != len(ids)
            or any(type(identifier) is not int or not 0 <= identifier < count for identifier in ids)
            or any(not math.isfinite(point["score"]) for point in points)
        ):
            raise QdrantError(
                "benchmark query returned wrong count, duplicate IDs, or invalid scores"
            )
        return cast(list[dict[str, Any]], points)
    except (KeyError, TypeError) as error:
        raise QdrantError("benchmark query result has invalid structure") from error


def run_ann_benchmark(
    url: str,
    output_dir: Path,
    *,
    options: AnnBenchmarkOptions | None = None,
    api_key: str | None = None,
) -> dict[str, object]:
    policy = AnnBenchmarkOptions.model_validate(options or AnnBenchmarkOptions())
    output_dir.mkdir(parents=True, exist_ok=False)
    transport = QdrantREST(url, api_key=api_key)
    rng = np.random.default_rng(policy.seed)
    vectors = _normalized(rng, (policy.points, policy.dimension))
    queries = _normalized(rng, (policy.queries, policy.dimension))
    for name, values in (("vectors.npy", vectors), ("queries.npy", queries)):
        with (output_dir / name).open("xb") as stream:
            np.lib.format.write_array(stream, values, version=(1, 0), allow_pickle=False)
    # Never collide with or delete a serving collection; this name is created
    # inside the benchmark and deleted in its own finally block only.
    collection = "wv_ann_benchmark_" + uuid.uuid4().hex
    path = "/collections/" + collection
    created = False
    configuration: dict[str, object] = {
        "vectors": {
            "size": policy.dimension,
            "distance": "Cosine",
            "datatype": "float32",
            "on_disk": True,
        },
        "shard_number": 1,
        "hnsw_config": {
            "m": 16,
            "ef_construct": 128,
            # Qdrant 1.17.0 rejects values below 10. Telemetry, not a guessed
            # threshold alone, proves that this benchmark used HNSW.
            "full_scan_threshold": 10,
            "on_disk": True,
        },
        "optimizers_config": {"default_segment_number": 1, "indexing_threshold": 1},
    }
    report: dict[str, object] = {
        "schema_version": 1,
        "record_type": "qdrant_ann_benchmark",
        "purpose": policy.purpose,
        "options": policy.model_dump(mode="json"),
        "generator": "numpy.default_rng.PCG64.standard_normal-f64-normalize-cast-f32",
        "numpy_version": np.__version__,
        "vector_array_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
        "query_array_sha256": hashlib.sha256(queries.tobytes()).hexdigest(),
        "vectors_npy_sha256": hashlib.sha256((output_dir / "vectors.npy").read_bytes()).hexdigest(),
        "queries_npy_sha256": hashlib.sha256((output_dir / "queries.npy").read_bytes()).hexdigest(),
        "collection": collection,
        "configuration": configuration,
        "ok": False,
        "ann_path_proven": False,
    }
    try:
        report["server_version"] = transport.request("GET", "/")["version"]
        response = transport.request("PUT", path, configuration)
        if response.get("status") != "ok" or response.get("result") is not True:
            raise QdrantError("benchmark collection was not created")
        created = True
        for start in range(0, policy.points, 256):
            response = transport.request(
                "PUT",
                path + "/points?wait=true",
                {
                    "points": [
                        {"id": index, "vector": vectors[index].tolist()}
                        for index in range(start, min(start + 256, policy.points))
                    ]
                },
            )
            if (
                response.get("status") != "ok"
                or response.get("result", {}).get("status") != "completed"
            ):
                raise QdrantError("benchmark upload was not completed")
        deadline = time.monotonic() + policy.indexing_timeout
        while True:
            info = transport.request("GET", path)["result"]
            if (
                info["status"] == "green"
                and info["optimizer_status"] == "ok"
                and info["indexed_vectors_count"] == policy.points
            ):
                break
            if time.monotonic() >= deadline:
                raise QdrantError("benchmark requires every vector indexed before measuring recall")
            time.sleep(0.1)
        exact_count = transport.request("POST", path + "/points/count", {"exact": True})["result"][
            "count"
        ]
        if exact_count != policy.points:
            raise QdrantError("benchmark uploaded point count differs from the generated corpus")
        report["point_count"] = exact_count
        report["indexed_vector_count"] = info["indexed_vectors_count"]
        report["segments_count"] = info["segments_count"]
        report["resolved_collection_configuration"] = info["config"]
        truth: list[list[dict[str, Any]]] = []
        exact_ms: list[float] = []
        for vector in queries:
            started = time.perf_counter()
            response = transport.request(
                "POST",
                path + "/points/query",
                {"query": vector.tolist(), "limit": policy.limit, "params": {"exact": True}},
            )
            exact_ms.append((time.perf_counter() - started) * 1000)
            truth.append(_points(response, expected=policy.limit, count=policy.points))
        before = _counter_totals(transport.request("GET", "/telemetry?details_level=8"), collection)
        recalls: list[float] = []
        ann_ms: list[float] = []
        found_ids: list[list[int]] = []
        for vector, expected in zip(queries, truth, strict=True):
            started = time.perf_counter()
            response = transport.request(
                "POST",
                path + "/points/query",
                {
                    "query": vector.tolist(),
                    "limit": policy.limit,
                    "params": {"exact": False, "hnsw_ef": policy.hnsw_ef},
                },
            )
            ann_ms.append((time.perf_counter() - started) * 1000)
            actual = _points(response, expected=policy.limit, count=policy.points)
            found_ids.append([item["id"] for item in actual])
            recalls.append(
                len({item["id"] for item in actual} & {item["id"] for item in expected})
                / policy.limit
            )
        after = _counter_totals(transport.request("GET", "/telemetry?details_level=8"), collection)
        deltas = {key: after[key] - before[key] for key in before}
        report["search_counter_deltas"] = deltas
        report["ann_path_proven"] = (
            deltas["unfiltered_hnsw"] >= policy.queries
            and deltas["unfiltered_exact"] == 0
            and deltas["unfiltered_plain"] == 0
        )
        if not report["ann_path_proven"]:
            raise QdrantError(
                "ANN telemetry does not prove HNSW-only execution for the measured queries"
            )
        # Independent high-precision diagnostic on exact results. fsum avoids
        # calling the service scorer or Phase 4 membership implementation.
        errors: list[float] = []
        for vector, expected in zip(queries, truth, strict=True):
            query_values = [float(value) for value in vector]
            query_norm = math.sqrt(math.fsum(value * value for value in query_values))
            for item in expected:
                row = [float(value) for value in vectors[item["id"]]]
                norm = math.sqrt(math.fsum(value * value for value in row))
                score = math.fsum(a * b for a, b in zip(row, query_values, strict=True)) / (
                    norm * query_norm
                )
                errors.append(abs(item["score"] - score))
        score_error = max(errors, default=0.0)
        recall = math.fsum(recalls) / policy.queries
        report.update(
            {
                "reference": "Qdrant query exact=true over the identical float32 cosine collection",
                "recall_at_k": recall,
                "minimum_per_query_recall": min(recalls),
                "recall_per_query": recalls,
                "exact_ids": [[item["id"] for item in result] for result in truth],
                "ann_ids": found_ids,
                "latency_includes_http_round_trip": True,
                "exact_mean_ms": math.fsum(exact_ms) / policy.queries,
                "ann_mean_ms": math.fsum(ann_ms) / policy.queries,
                "float64_fsum_score_max_abs_error": score_error,
                "float64_diagnostic_atol": 2e-6,
                "ok": recall >= policy.minimum_recall and score_error <= 2e-6,
                "limitations": [
                    "Synthetic isotropic vectors do not measure Wikipedia semantic coverage.",
                    "This operating point does not qualify filtered-query recall or every corpus distribution.",
                    "HNSW construction is not assumed deterministic across rebuilds or hardware.",
                    "The benchmark is independent of authoritative exhaustive membership.",
                ],
            }
        )
    except (QdrantError, OSError, ValueError, KeyError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        if created:
            try:
                transport.request("DELETE", path)
                report["collection_deleted"] = True
            except QdrantError:
                report["collection_deleted"] = False
                report["ok"] = False
        from wikivector.identity import canonical_json

        (output_dir / "report.json").write_text(canonical_json(report) + "\n", encoding="utf-8")
    return report
