#!/usr/bin/env python3
"""Verify reviewed Phase 8 JSON contracts without services, a model or downloads."""

from __future__ import annotations

import json
from pathlib import Path

from wikivector.api.encoding import QueryExecutionProfile
from wikivector.api.records import SearchRequest, SelectionCreateRequest
from wikivector.catalog.records import CatalogSchemaStatusV2
from wikivector.contracts import Record
from wikivector.index.records import IndexSpecification, QdrantValidation
from wikivector.service.application import HttpCursor
from wikivector.service.records import RegisteredServingRelease, ServingRelease

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS: dict[str, type[Record]] = {
    "query_execution_profile": QueryExecutionProfile,
    "qdrant_index_specification": IndexSpecification,
    "qdrant_validation": QdrantValidation,
    "serving_release": ServingRelease,
    "registered_serving_release": RegisteredServingRelease,
    "search_request": SearchRequest,
    "selection_create_request": SelectionCreateRequest,
    "http_selection_cursor": HttpCursor,
    "catalog_schema_status_v2": CatalogSchemaStatusV2,
}


def check() -> dict[str, object]:
    for name, schema in SCHEMAS.items():
        actual = json.loads((ROOT / "schemas/phase8" / f"{name}.schema.json").read_text())
        if actual != schema.model_json_schema():
            raise ValueError(f"Phase 8 schema differs from reviewed contract: {name}")
    examples = {
        "query-profile.json": QueryExecutionProfile,
        "serving-release.json": RegisteredServingRelease,
        "search.json": SearchRequest,
        "selection.json": SelectionCreateRequest,
    }
    records = {}
    for name, schema in examples.items():
        record = schema.model_validate_json((ROOT / "examples/phase8" / name).read_bytes())
        if schema.model_validate_json(record.model_dump_json()) != record:
            raise ValueError(f"Phase 8 example fails round trip: {name}")
        records[name] = record
    registered = RegisteredServingRelease.model_validate(records["serving-release.json"])
    profile = QueryExecutionProfile.model_validate(records["query-profile.json"])
    if profile != registered.binding.query_profile:
        raise ValueError("reviewed release and query profile differ")
    for name in ("search.json", "selection.json"):
        request = records[name]
        assert isinstance(request, (SearchRequest, SelectionCreateRequest))
        if request.query.embedding != profile.embedding:
            raise ValueError("reviewed request uses a different embedding space")
    return {
        "status": "pass",
        "schemas": len(SCHEMAS),
        "examples": len(examples),
        "release_id": registered.binding.release.release_id,
    }


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
