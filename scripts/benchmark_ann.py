#!/usr/bin/env python3
"""Run the separate HNSW path/recall benchmark; no API process or model is required."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from wikivector.identity import canonical_json
from wikivector.index.benchmark import AnnBenchmarkOptions, run_ann_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant-url", default=os.environ.get("WV_QDRANT_URL"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points", type=int, default=10_000)
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--hnsw-ef", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=87301)
    parser.add_argument("--indexing-timeout", type=float, default=120.0)
    parser.add_argument("--minimum-recall", type=float, default=0.9)
    args = parser.parse_args()
    if not args.qdrant_url:
        parser.error("--qdrant-url or WV_QDRANT_URL is required")
    options = AnnBenchmarkOptions(
        points=args.points,
        dimension=args.dimension,
        queries=args.queries,
        limit=args.limit,
        hnsw_ef=args.hnsw_ef,
        seed=args.seed,
        indexing_timeout=args.indexing_timeout,
        minimum_recall=args.minimum_recall,
    )
    report = run_ann_benchmark(
        args.qdrant_url,
        args.output_dir,
        options=options,
        api_key=os.environ.get("WV_QDRANT_API_KEY"),
    )
    print(canonical_json(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
