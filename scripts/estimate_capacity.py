#!/usr/bin/env python3
"""Project corpus sizes from a passage receipt without loading its JSONL records.

This is a capacity estimate, not full provenance validation or a topical-recall
estimate. It reads the small receipt and stats its artifacts; no model, vector
database, network request or large JSONL parse is involved.
"""

from __future__ import annotations

import argparse
import json
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wikivector.config import load_record
from wikivector.identity import canonical_json
from wikivector.pipeline import PassageBuildReceipt

if TYPE_CHECKING:
    from wikivector.resources import ResourceLimits

GIB = 1024**3
DEFAULT_SCENARIOS = ((10_000, 200_000), (20_000, 400_000))


def _positive_integer(value: int, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class Scenario:
    documents: int
    passages: int

    def __post_init__(self) -> None:
        _positive_integer(self.documents, "documents")
        _positive_integer(self.passages, "passages")


@dataclass(frozen=True, slots=True)
class SampleSizes:
    documents: int
    passages: int
    raw_source_bytes: int
    document_jsonl_bytes: int
    passage_jsonl_bytes: int

    def __post_init__(self) -> None:
        for name in (
            "documents",
            "passages",
            "raw_source_bytes",
            "document_jsonl_bytes",
            "passage_jsonl_bytes",
        ):
            _positive_integer(getattr(self, name), name)


def vector_mapping_bytes(passages: int) -> int:
    """Exact v1 compact VectorRowIds JSON, including its trailing newline.

    Passage IDs are fixed-width ``passage:v1:`` plus 64 hexadecimal characters.
    Derive the envelope and incremental row cost from the canonical serializer,
    without constructing a corpus-sized list or importing the storage reader.
    """
    _positive_integer(passages, "passages")

    def encoded_size(count: int) -> int:
        value = {
            "schema_version": 1,
            "record_type": "vector_row_ids",
            "passage_ids": [f"passage:v1:{index:064x}" for index in range(count)],
        }
        return len((canonical_json(value) + "\n").encode("utf-8"))

    first, second = encoded_size(1), encoded_size(2)
    return first + (passages - 1) * (second - first)


def _scaled_bytes(observed: int, observed_count: int, projected_count: int) -> int:
    # Integer ceiling avoids floating-point rounding at large corpus sizes.
    return (observed * projected_count + observed_count - 1) // observed_count


def _check(name: str, value: int, limit_name: str, limits: ResourceLimits, unit: str) -> dict:
    limit = getattr(limits, limit_name)
    return {
        "item": name,
        "value": value,
        "unit": unit,
        "limit_name": limit_name,
        "limit": limit,
        "within_limit": value <= limit,
    }


def project(
    sample: SampleSizes, scenario: Scenario, *, dimension: int, limits: ResourceLimits
) -> dict[str, Any]:
    """Estimate like-for-like serialized sizes, and check monolithic read bounds."""
    _positive_integer(dimension, "dimension")
    sizes = {
        "raw_source_jsonl": _scaled_bytes(
            sample.raw_source_bytes, sample.documents, scenario.documents
        ),
        "documents_jsonl": _scaled_bytes(
            sample.document_jsonl_bytes, sample.documents, scenario.documents
        ),
        "traceable_passages_jsonl": _scaled_bytes(
            sample.passage_jsonl_bytes, sample.passages, scenario.passages
        ),
        "float32_vector_payload": scenario.passages * dimension * 4,
        "vector_row_ids_json": vector_mapping_bytes(scenario.passages),
    }
    checks = [
        _check("source.jsonl", sizes["raw_source_jsonl"], "source_jsonl_bytes", limits, "bytes"),
        _check("source revisions", scenario.documents, "source_revisions", limits, "records"),
        _check(
            "documents.jsonl", sizes["documents_jsonl"], "canonical_jsonl_bytes", limits, "bytes"
        ),
        _check(
            "passages.jsonl",
            sizes["traceable_passages_jsonl"],
            "canonical_jsonl_bytes",
            limits,
            "bytes",
        ),
        _check(
            "passage-vector-ids.json",
            sizes["vector_row_ids_json"],
            "artifact_json_bytes",
            limits,
            "bytes",
        ),
        _check(
            "combined release rows",
            max(scenario.documents, scenario.passages),
            "reader_rows",
            limits,
            "rows",
        ),
    ]
    return {
        "documents": scenario.documents,
        "passages": scenario.passages,
        "estimated_bytes": sizes,
        "estimated_gib": {key: round(value / GIB, 4) for key, value in sizes.items()},
        "accounted_representations_bytes": sum(sizes.values()),
        "accounted_representations_gib": round(sum(sizes.values()) / GIB, 4),
        "monolithic_limit_checks": checks,
        "known_monolithic_bounds_fit": all(item["within_limit"] for item in checks),
        "recommended_layout": "bounded source batches and multiple immutable storage releases",
    }


def inspect_receipt(
    receipt_path: Path, *, limits: ResourceLimits
) -> tuple[PassageBuildReceipt, SampleSizes]:
    """Validate the receipt schema and file sizes, without hashing large artifacts."""
    receipt_path = receipt_path.resolve(strict=True)
    root = receipt_path.parent
    receipt = load_record(receipt_path, PassageBuildReceipt, max_bytes=limits.artifact_json_bytes)
    references = {item.path: item for item in receipt.artifacts}
    for reference in receipt.artifacts:
        path = (root / reference.path).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("receipt artifact escapes the passage-run directory")
        metadata = path.stat()
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"receipt artifact is not a regular file: {reference.path}")
        if metadata.st_size != reference.size_bytes:
            raise ValueError(f"artifact size differs from receipt: {reference.path}")
    sample = SampleSizes(
        documents=receipt.documents,
        passages=receipt.passages,
        raw_source_bytes=receipt.source_snapshot.dump.size_bytes,
        document_jsonl_bytes=references["documents.jsonl"].size_bytes,
        passage_jsonl_bytes=references["passages.jsonl"].size_bytes,
    )
    return receipt, sample


def estimate_capacity(
    receipt_path: Path,
    scenarios: tuple[Scenario, ...],
    *,
    dimension: int = 768,
    limits: ResourceLimits | None = None,
) -> dict[str, Any]:
    from wikivector.resources import runtime_limits

    if not scenarios:
        raise ValueError("at least one scenario is required")
    _positive_integer(dimension, "dimension")
    limits = runtime_limits() if limits is None else limits
    receipt, sample = inspect_receipt(receipt_path, limits=limits)
    return {
        "schema_version": 1,
        "record_type": "capacity_estimate",
        "purpose": "capacity planning; not a release verification or topical-coverage claim",
        "receipt_path": str(receipt_path.resolve()),
        "source_snapshot_id": receipt.source_snapshot.snapshot_id,
        "validation_performed": "receipt schema and artifact file sizes only",
        "checksums_verified": False,
        "source_and_passage_records_loaded": False,
        "encoder_executed": False,
        "vector_assumptions": {
            "dimension": dimension,
            "dtype": "float32",
            "bytes_per_coordinate": 4,
            "npy_headers_included": False,
        },
        "mapping_assumptions": {
            "schema_version": 1,
            "passage_id_format": "passage:v1:<64 lowercase hexadecimal characters>",
            "serialization": "canonical compact UTF-8 JSON plus one newline",
            "bytes_per_additional_row": vector_mapping_bytes(2) - vector_mapping_bytes(1),
            "envelope_bytes": 2 * vector_mapping_bytes(1) - vector_mapping_bytes(2),
        },
        "resource_limits": limits.model_dump(mode="json"),
        "current_run": project(
            sample, Scenario(sample.documents, sample.passages), dimension=dimension, limits=limits
        ),
        "projections": [
            project(sample, scenario, dimension=dimension, limits=limits) for scenario in scenarios
        ],
        "not_estimated": [
            "peak Python or container RAM; serialized size is not a RAM ceiling",
            "GPU peak memory and throughput; these depend on batch size and token lengths",
            "largest source/canonical record; no large JSONL file is scanned",
            "Parquet copies, NPY headers, physical deduplication and filesystem overhead",
            "Qdrant index, payload and HNSW overhead",
            "selection result JSON and export parts; these depend on matches and phrase evidence",
            "retained inspection files, concurrent scratch, retries and additional releases",
            "original dump archives, model cache and operational logs",
        ],
        "planning_notes": [
            "Document and raw-source bytes scale by document count; traceable bytes scale by passage count.",
            "Projections use this pilot's composition, tokenizer and chunking; a topical corpus may differ.",
            "Accounted bytes cover only listed representations; they are not a complete disk reservation.",
            "Passing the listed bounds is not admission approval: line, schema and content-dependent limits remain.",
            "Monolithic bound failures do not preclude the aggregate corpus; publish bounded batches instead.",
        ],
    }


def _scenario(value: str) -> Scenario:
    pieces = value.split(":")
    if len(pieces) != 2 or any(not item.isascii() or not item.isdecimal() for item in pieces):
        raise argparse.ArgumentTypeError("use DOCUMENTS:PASSAGES, for example 20000:400000")
    try:
        return Scenario(int(pieces[0]), int(pieces[1]))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _print_human(report: dict[str, Any]) -> None:
    print("Capacity estimate — receipt schema and sizes only; checksums not verified")
    current = report["current_run"]
    print(f"Measured pilot: {current['documents']:,} documents; {current['passages']:,} passages")
    for name, value in current["estimated_bytes"].items():
        print(f"  {name}: {value:,} bytes ({value / GIB:.3f} GiB)")
    mapping = next(
        item
        for item in current["monolithic_limit_checks"]
        if item["item"] == "passage-vector-ids.json"
    )
    mapping_status = "fits" if mapping["within_limit"] else "EXCEEDS"
    print(
        f"  Current row-ID mapping {mapping_status} artifact_json_bytes: "
        f"{mapping['value']:,} / {mapping['limit']:,} bytes"
    )
    for item in current["monolithic_limit_checks"]:
        if not item["within_limit"]:
            print(
                f"  Current-run bound exceeded: {item['item']}: "
                f"{item['value']:,} > {item['limit']:,} {item['unit']}"
            )
    for scenario in report["projections"]:
        print(
            f"\nScenario: {scenario['documents']:,} documents / {scenario['passages']:,} passages"
        )
        for name, value in scenario["estimated_bytes"].items():
            print(f"  {name}: {value:,} bytes ({value / GIB:.3f} GiB)")
        print(f"  Listed representations: {scenario['accounted_representations_gib']:.3f} GiB")
        failures = [
            item for item in scenario["monolithic_limit_checks"] if not item["within_limit"]
        ]
        if failures:
            print("  A single monolithic run exceeds these configured bounds:")
            for item in failures:
                print(f"    {item['item']}: {item['value']:,} > {item['limit']:,} {item['unit']}")
        else:
            print("  Listed monolithic bounds fit; content-dependent checks remain.")
    print("\nUse bounded source batches and immutable releases for the aggregate corpus.")
    print("Peak RAM, Parquet/index/export copies, scratch and retention are not included.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--passage-run", type=Path, help="Existing passage build directory")
    source.add_argument("--receipt", type=Path, help="Existing passage build run.json")
    parser.add_argument(
        "--scenario", action="append", type=_scenario, help="Repeat DOCUMENTS:PASSAGES projections"
    )
    parser.add_argument(
        "--dimension", type=int, default=768, help="Vector dimension; E5 baseline 768"
    )
    parser.add_argument(
        "--check-current",
        action="store_true",
        help="Exit 1 if a listed byte/row bound fails for the current measured passage run",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the complete machine-readable report"
    )
    arguments = parser.parse_args(argv)
    receipt = arguments.receipt or arguments.passage_run / "run.json"
    scenarios = tuple(arguments.scenario or [Scenario(*item) for item in DEFAULT_SCENARIOS])
    try:
        report = estimate_capacity(receipt, scenarios, dimension=arguments.dimension)
    except (OSError, ValueError) as error:
        print(f"Capacity estimate failed: {error}", file=sys.stderr)
        return 2
    if arguments.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        _print_human(report)
    if arguments.check_current and not report["current_run"]["known_monolithic_bounds_fit"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
