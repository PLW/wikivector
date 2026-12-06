"""Explicit CPU selection commands; imported only after the CLI selects them."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from wikivector.config import ConfigError, load_record, resolve_query
from wikivector.contracts import ArtifactRef, QuerySpec, ThresholdPolicy
from wikivector.resources import runtime_limits
from wikivector.selection.export import (
    ExportPublication,
    SelectionCursor,
    SelectionExportReader,
    export_selection,
)
from wikivector.selection.records import SelectionResult
from wikivector.selection.reference import reference_select
from wikivector.selection.scorer import blocked_select
from wikivector.selection.source import (
    QueryVectorIds,
    from_storage_releases,
    load_dataset,
    load_query_vectors,
)
from wikivector.storage.base import validate_key
from wikivector.storage.fs import FilesystemArtifactStore


def _absolute(path: Path) -> Path:
    # Preserve symlink components for the artifact store's own safety checks.
    return Path(os.path.abspath(path))


def _overlap(first: Path, second: Path) -> bool:
    left, right = first.resolve(), second.resolve()
    return left.is_relative_to(right) or right.is_relative_to(left)


def _reference(store: FilesystemArtifactStore, key: str, *, family: str) -> ArtifactRef:
    key = validate_key(key)
    if re.fullmatch(rf"{family}/[0-9a-f]{{64}}\.json", key) is None:
        raise ValueError(f"select an immutable {family}/<hash>.json key")
    raw = store.read_key(key, max_bytes=runtime_limits().artifact_json_bytes)
    return ArtifactRef(
        path=key,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        media_type="application/json",
    )


def _positive_options(arguments: argparse.Namespace) -> None:
    for name in ("passage_block_size", "phrase_batch_size", "part_rows", "max_rows", "limit"):
        value = getattr(arguments, name, None)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name.replace('_', '-')} must be a positive integer")
    if getattr(arguments, "part_rows", 1) > 2**63 - 1:
        raise ValueError("part-rows must fit signed int64")


def _check_paths(arguments: argparse.Namespace, output: Path) -> None:
    report = arguments.report
    if report is not None and _absolute(report).resolve().is_relative_to(output.resolve()):
        raise ValueError("reports must be outside the immutable selection output store")
    source_root = getattr(arguments, "store_root", None)
    if source_root is not None:
        source_root = _absolute(source_root)
        if _overlap(source_root, output):
            raise ValueError("source artifact store and selection output store must not overlap")
        if report is not None and _absolute(report).resolve().is_relative_to(source_root.resolve()):
            raise ValueError("reports must be outside the immutable source artifact store")
    input_files = [
        value
        for name in ("input", "oracle", "query", "query_vectors", "query_vector_ids", "cursor")
        if (value := getattr(arguments, name, None)) is not None
    ]
    input_files.extend(getattr(arguments, "threshold_policy", ()))
    for path in input_files:
        if _absolute(path).resolve().is_relative_to(output.resolve()):
            raise ValueError("selection input and cursor files must be outside the output store")
        if report is not None and _absolute(report).resolve() == _absolute(path).resolve():
            raise ValueError("a report must not overwrite a selection input file")


def _publication_report(result: SelectionResult, publication: ExportPublication) -> dict[str, Any]:
    return {
        "selection_id": result.selection_id,
        "numerical_policy": result.numerical_policy,
        "total_rows": result.coverage.total_rows,
        "eligible_rows": result.coverage.eligible_rows,
        "filtered_rows": result.coverage.filtered_rows,
        "compared_pairs": result.coverage.compared_pairs,
        "selected_passages": len(result.members),
        "source_occurrences": sum(len(member.occurrences) for member in result.members),
        "publication": publication.model_dump(mode="json"),
    }


def run_selection(arguments: argparse.Namespace) -> int:
    """Run one explicit command without models, downloads, or external services."""
    from wikivector.cli import _write_report

    try:
        operation = arguments.selection_command
        output = _absolute(arguments.output)
        _positive_options(arguments)
        _check_paths(arguments, output)
        details: dict[str, Any]
        if operation == "demo":
            from wikivector.selection.demo import run_demo

            demo = run_demo(
                arguments.oracle,
                output,
                passage_block_size=arguments.passage_block_size,
                phrase_batch_size=arguments.phrase_batch_size,
                part_rows=arguments.part_rows,
            )
            details = {"demo": demo.model_dump(mode="json")}
        elif operation in {"verify", "page"}:
            if not output.is_dir():
                raise ValueError("selection output store does not exist")
            store = FilesystemArtifactStore(output)
            reference = _reference(store, arguments.manifest_key, family="manifests")
            reader = SelectionExportReader(store)
            if operation == "verify":
                details = reader.verify(reference).model_dump(mode="json")
            else:
                cursor = (
                    load_record(arguments.cursor, SelectionCursor) if arguments.cursor else None
                )
                page = reader.read_page(
                    reference, cursor=cursor, limit=arguments.limit, format=arguments.format
                )
                details = page.model_dump(mode="json")
        else:
            if operation == "run":
                data = load_dataset(arguments.input, max_rows=arguments.max_rows)
            elif operation == "release":
                root = _absolute(arguments.store_root)
                if not root.is_dir():
                    raise ValueError("source artifact store does not exist")
                source_store = FilesystemArtifactStore(root)
                query_spec = load_record(arguments.query, QuerySpec)
                ids = load_record(arguments.query_vector_ids, QueryVectorIds)
                policies = tuple(
                    load_record(path, ThresholdPolicy) for path in arguments.threshold_policy
                )
                query = resolve_query(
                    query_spec,
                    corpus_embedding=ids.embedding,
                    encoder_embedding=ids.embedding,
                    policies=policies,
                )
                phrase_ids, query_vectors = load_query_vectors(
                    arguments.query_vectors, arguments.query_vector_ids, query
                )
                references = tuple(
                    _reference(source_store, key, family="releases")
                    for key in arguments.release_key
                )
                data = from_storage_releases(
                    source_store,
                    references,
                    query=query,
                    phrase_ids=phrase_ids,
                    phrase_vectors=query_vectors,
                    max_rows=arguments.max_rows,
                )
            else:
                raise ValueError(f"unsupported selection command: {operation}")
            if getattr(arguments, "engine", "blocked") == "reference":
                result = reference_select(data)
            else:
                result = blocked_select(
                    data,
                    passage_block_size=arguments.passage_block_size,
                    phrase_batch_size=arguments.phrase_batch_size,
                )
            # Invalid input or an interrupted scan cannot create an output manifest.
            publication = export_selection(
                result, FilesystemArtifactStore(output), part_rows=arguments.part_rows
            )
            details = _publication_report(result, publication)
        payload = {"operation": operation, "output": str(output), **details}
        rendered = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
        if arguments.report is not None:
            _write_report(_absolute(arguments.report), rendered)
        if arguments.as_json:
            print(rendered)
        else:
            print(f"Selection {operation}: PASS")
            print(f"Selection output store (this environment): {output}")
            print(rendered)
        return 0
    except (ConfigError, ValueError, OSError, RuntimeError, ArithmeticError) as error:
        print(f"Selection operation failed: {error}", file=sys.stderr)
        return 2
