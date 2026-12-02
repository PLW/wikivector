#!/usr/bin/env python3
"""Verify reviewed selection examples and exact batch invariance offline.

--write regenerates schemas and derived records only. It never modifies the
hand-authored oracle.json vectors, thresholds, expected membership, or scores.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from wikivector.config import load_record
from wikivector.contracts import QueryPhrase, QuerySpec
from wikivector.selection.demo import (
    DemoCaseResult,
    OracleCase,
    OracleExpectedMember,
    OracleMatch,
    OraclePassage,
    OraclePhrase,
    OracleThreshold,
    SelectionDemoReport,
    SelectionOracle,
    check_expected,
    oracle_dataset,
)
from wikivector.selection.export import (
    ExportPage,
    ExportPart,
    ExportPublication,
    ExportVerification,
    SelectionCursor,
    SelectionExportManifest,
    SelectionExportReader,
    export_selection,
)
from wikivector.selection.records import (
    BatchCoverage,
    BlockCoverage,
    CorpusBinding,
    QualifyingMatch,
    SelectedPassage,
    SelectionCoverage,
    SelectionResult,
    SourceOccurrence,
)
from wikivector.selection.reference import reference_select
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import QueryVectorIds, SelectionDataset, SerializedSelectionRow
from wikivector.storage.demo import StorageOracle
from wikivector.storage.fs import FilesystemArtifactStore

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples" / "phase4"
SCHEMAS = REPO / "schemas" / "phase4"
BATCHINGS = ((1, 1), (2, 1), (3, 2), (256, 32))
MODELS: tuple[type[BaseModel], ...] = (
    CorpusBinding,
    SourceOccurrence,
    QualifyingMatch,
    SelectedPassage,
    BatchCoverage,
    BlockCoverage,
    SelectionCoverage,
    SelectionResult,
    SerializedSelectionRow,
    SelectionDataset,
    QueryVectorIds,
    ExportPart,
    SelectionExportManifest,
    ExportPublication,
    SelectionCursor,
    ExportPage,
    ExportVerification,
    OraclePassage,
    OraclePhrase,
    OracleThreshold,
    OracleMatch,
    OracleExpectedMember,
    OracleCase,
    SelectionOracle,
    DemoCaseResult,
    SelectionDemoReport,
)


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def build_examples() -> dict[Path, bytes]:
    generated = {
        SCHEMAS / f"{model.__name__}.schema.json": _json(model.model_json_schema())
        for model in MODELS
    }
    oracle = load_record(EXAMPLES / "oracle.json", SelectionOracle)
    with tempfile.TemporaryDirectory(prefix="wikivector-phase4-examples-") as temporary:
        for case in oracle.cases:
            dataset = oracle_dataset(oracle, case)
            data = dataset.prepare()
            check_expected(data, oracle, case)
            reference = reference_select(data)
            for passage_rows, phrase_rows in BATCHINGS:
                candidate = blocked_select(
                    data, passage_block_size=passage_rows, phrase_batch_size=phrase_rows
                )
                if (
                    candidate.selection_id != reference.selection_id
                    or candidate.members != reference.members
                    or candidate.members_sha256 != reference.members_sha256
                ):
                    raise ValueError(f"batch-dependent selection in {case.name}")
            result = blocked_select(data, passage_block_size=2, phrase_batch_size=1)
            store = FilesystemArtifactStore(Path(temporary) / case.name)
            publication = export_selection(result, store, part_rows=2)
            reader = SelectionExportReader(store)
            verification = reader.verify(publication.artifact)
            if tuple(reader.iter_rows(publication.artifact, format="parquet")) != result.members:
                raise ValueError(f"independent exported rows differ in {case.name}")
            generated[EXAMPLES / f"{case.name}.selection.json"] = _json(
                result.model_dump(mode="json")
            )
            generated[EXAMPLES / f"{case.name}.export.json"] = _json(
                publication.model_dump(mode="json")
            )
            generated[EXAMPLES / f"{case.name}.verification.json"] = _json(
                verification.model_dump(mode="json")
            )
            if case.name == "inclusive_union":
                generated[EXAMPLES / "selection-input.json"] = _json(
                    dataset.model_dump(mode="json")
                )
    # Separate, explicitly synthetic 3-D query examples for the real Phase 3
    # storage adapter. These match the existing handwritten storage vector space.
    storage_oracle = load_record(REPO / "examples/phase3/storage_oracle.json", StorageOracle)
    query = QuerySpec(
        query_id="phase4-storage-basis",
        embedding=storage_oracle.embedding,
        phrases=(
            QueryPhrase(phrase_id="x", text="Synthetic positive x basis", threshold=1.0),
            QueryPhrase(phrase_id="y", text="Synthetic positive y basis", threshold=1.0),
        ),
    )
    generated[EXAMPLES / "storage-query.json"] = _json(query.model_dump(mode="json"))
    ids = QueryVectorIds(embedding=storage_oracle.embedding, phrase_ids=("x", "y"))
    generated[EXAMPLES / "storage-query-vector-ids.json"] = _json(ids.model_dump(mode="json"))
    buffer = io.BytesIO()
    np.lib.format.write_array(
        buffer, np.array([[1, 0, 0], [0, 1, 0]], dtype="<f4"), version=(1, 0), allow_pickle=False
    )
    generated[EXAMPLES / "storage-query-vectors.npy"] = buffer.getvalue()
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    generated = build_examples()
    for path, data in generated.items():
        if arguments.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif not path.is_file() or path.read_bytes() != data:
            raise SystemExit(f"Reviewed Phase 4 artifact differs: {path.relative_to(REPO)}")
    inventory = {EXAMPLES / "oracle.json": (EXAMPLES / "oracle.json").read_bytes(), **generated}
    catalog = _json(
        {
            "schema_version": 1,
            "numerical_policy": "f32-dot-f64-ordered-clamp-gte-v1",
            "oracle_cases": 7,
            "batchings": BATCHINGS,
            "schemas": len(MODELS),
            "files": [
                {
                    "path": path.relative_to(REPO).as_posix(),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": len(data),
                }
                for path, data in sorted(inventory.items())
            ],
        }
    )
    path = EXAMPLES / "catalog.json"
    if arguments.write:
        path.write_bytes(catalog)
    elif not path.is_file() or path.read_bytes() != catalog:
        raise SystemExit("Phase 4 example catalog differs")
    print(
        f"Phase 4: {len(MODELS)} schemas; 7 handwritten cases; {len(BATCHINGS)} exact batching choices; JSONL/Parquet verified"
    )


if __name__ == "__main__":
    main()
