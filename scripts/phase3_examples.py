#!/usr/bin/env python3
"""Verify reviewed storage records, schemas, and an independently read oracle.

Default execution is offline and read-only. --write refreshes generated records
and schemas after review; it never writes the hand-authored vector oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from pydantic import BaseModel

from wikivector.storage.demo import OracleVector, StorageOracle, prepare_oracle_inputs
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.importer import PublicationResult, VectorRowIds, publish_passage_run
from wikivector.storage.manifests import (
    InventoryProblem,
    InventoryReport,
    ReleaseReader,
    ReleaseVerification,
    SourceBinding,
    StorageRelease,
    reconcile_inventory,
)
from wikivector.storage.qualification import (
    FilesystemObservation,
    MountRecord,
    PackageVersion,
    QualificationCheck,
    QualificationCount,
    QualificationReport,
)
from wikivector.storage.shards import RowMapping, ShardDescriptor

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples" / "phase3"
SCHEMAS = REPO / "schemas" / "phase3"
MODELS: tuple[type[BaseModel], ...] = (
    ShardDescriptor,
    RowMapping,
    SourceBinding,
    StorageRelease,
    ReleaseVerification,
    InventoryProblem,
    InventoryReport,
    VectorRowIds,
    PublicationResult,
    StorageOracle,
    OracleVector,
    FilesystemObservation,
    MountRecord,
    PackageVersion,
    QualificationCheck,
    QualificationCount,
    QualificationReport,
)


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def build_examples() -> dict[Path, bytes]:
    generated: dict[Path, bytes] = {}
    for model in MODELS:
        generated[SCHEMAS / f"{model.__name__}.schema.json"] = _json_bytes(
            model.model_json_schema()
        )
    with tempfile.TemporaryDirectory(prefix="wikivector-phase3-examples-") as temporary:
        root = Path(temporary)
        run, vectors, ids, spec = prepare_oracle_inputs(
            REPO / "examples", root / "inputs", receipt_package_version="0.4.0"
        )
        store = FilesystemArtifactStore(root / "store")
        result = publish_passage_run(
            store,
            run_root=run,
            vectors_path=vectors,
            vector_ids_path=ids,
            embedding=spec,
            partition_rows=2,
        )
        release = StorageRelease.model_validate_json(store.read_bytes(result.release))
        generated[EXAMPLES / "storage-release.json"] = _json_bytes(release.model_dump(mode="json"))
        generated[EXAMPLES / "stage-receipt.json"] = _json_bytes(
            json.loads(store.read_bytes(result.stage_receipt))
        )
        generated[EXAMPLES / "publication.json"] = _json_bytes(result.model_dump(mode="json"))
        inventory = reconcile_inventory(store)
        if not inventory.ok or inventory.unreferenced or inventory.temporary:
            raise ValueError("fresh oracle store does not reconcile cleanly")
        generated[EXAMPLES / "inventory.json"] = _json_bytes(inventory.model_dump(mode="json"))
        seen: set[str] = set()
        for reference in release.shards:
            descriptor = ShardDescriptor.model_validate_json(store.read_bytes(reference))
            kind = descriptor.manifest.kind
            if kind not in seen:
                seen.add(kind)
                generated[EXAMPLES / f"{kind}-shard.json"] = _json_bytes(
                    descriptor.model_dump(mode="json")
                )
        oracle = StorageOracle.model_validate_json((EXAMPLES / "storage_oracle.json").read_bytes())
        rows = tuple(ReleaseReader(store).iter_rows(result.release))
        if len(rows) != len(oracle.rows):
            raise ValueError("independent reader row count differs from handwritten oracle")
        for index, (actual, expected) in enumerate(zip(rows, oracle.rows, strict=True)):
            if (
                actual.global_row_index != index
                or actual.passage.passage_id != expected.passage_id
                or tuple(float(value) for value in actual.vector) != expected.vector
                or actual.source_revision.revision_id != actual.passage.revision_id
            ):
                raise ValueError("independent reader differs from handwritten vector/source oracle")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    generated = build_examples()
    for path, data in generated.items():
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif not path.is_file() or path.read_bytes() != data:
            raise SystemExit(f"Reviewed Phase 3 artifact differs: {path.relative_to(REPO)}")
    catalog = _json_bytes(
        {
            "schema_version": 1,
            "oracle_rows": 6,
            "schemas": len(MODELS),
            "records": len(generated) - len(MODELS),
            "files": [
                {
                    "path": path.relative_to(REPO).as_posix(),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": len(data),
                }
                for path, data in sorted(generated.items())
            ],
        }
    )
    catalog_path = EXAMPLES / "catalog.json"
    if args.write:
        catalog_path.write_bytes(catalog)
    elif not catalog_path.is_file() or catalog_path.read_bytes() != catalog:
        raise SystemExit("Phase 3 example catalog differs")
    print(f"Phase 3: {len(MODELS)} schemas; 6 independently reconciled vector/passage/source rows")


if __name__ == "__main__":
    main()
