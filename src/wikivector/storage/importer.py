"""Publish a bounded Phase 2 run and explicitly aligned precomputed vectors.

This adapter performs no encoding, downloads, database access, or implicit
truncation. It retains the complete original provenance alongside typed shards.
"""

from __future__ import annotations

import importlib.metadata
import json
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from wikivector.config import load_record
from wikivector.contracts import ArtifactRef, EmbeddingSpec, PassageId, Record, StageReceipt
from wikivector.identity import canonical_json, config_hash
from wikivector.pipeline import PassageBuildReceipt
from wikivector.resources import runtime_limits
from wikivector.source.chunk import ChunkedDocument, TraceablePassage
from wikivector.source.fixtures import JsonlSource
from wikivector.source.records import ParsedDocument
from wikivector.storage.base import (
    IntegrityError,
    ReadableArtifactStore,
    publish_file,
    ref_for_file,
    verify_file,
)
from wikivector.storage.limits import (
    canonical_jsonl_limit,
    require_canonical_jsonl_size,
)
from wikivector.storage.manifests import (
    ReleaseReader,
    ReleaseVerification,
    SourceBinding,
    StorageRelease,
    publish_release,
    publish_release_verified,
    publish_shard,
    publish_stage,
    validate_build_counts,
)
from wikivector.storage.shards import (
    prepare_shards,
    read_embedding_shard,
    write_document_shard,
)


class VectorRowIds(Record):
    """The explicit vector row order supplied by the upstream encoder."""

    record_type: Literal["vector_row_ids"] = "vector_row_ids"
    passage_ids: tuple[PassageId, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_rows(self) -> Self:
        if len(self.passage_ids) != len(set(self.passage_ids)):
            raise ValueError("duplicate vector passage IDs")
        return self


def load_vector_row_ids(path: Path) -> VectorRowIds:
    """Read data-sized row mappings under the shared artifact metadata policy."""
    return load_record(path, VectorRowIds, max_bytes=runtime_limits().artifact_json_bytes)


@dataclass(frozen=True)
class ValidatedPassageRun:
    root: Path
    receipt: PassageBuildReceipt
    documents: tuple[ParsedDocument, ...]
    passages: tuple[TraceablePassage, ...]


class PublicationResult(Record):
    release: ArtifactRef
    stage_receipt: ArtifactRef
    verification: ReleaseVerification


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key in source artifact")
        value[key] = item
    return value


def _read_jsonl[T: BaseModel](
    path: Path, schema: type[T], *, max_jsonl_bytes: int
) -> tuple[T, ...]:
    require_canonical_jsonl_size(path.stat().st_size, max_bytes=max_jsonl_bytes, label=path.name)
    records: list[T] = []
    consumed = 0
    line_limit = runtime_limits().canonical_line_bytes
    with path.open("rb") as handle:
        for number, raw in enumerate(iter(lambda: handle.readline(line_limit + 1), b""), 1):
            consumed += len(raw)
            require_canonical_jsonl_size(consumed, max_bytes=max_jsonl_bytes, label=path.name)
            if len(raw) > line_limit or not raw.strip():
                raise ValueError(f"invalid or oversized JSONL line {number}")
            value = json.loads(raw, object_pairs_hook=_unique_object)
            records.append(schema.model_validate_json(canonical_json(value)))
    return tuple(records)


def load_passage_run(root: Path, *, max_jsonl_bytes: int | None = None) -> ValidatedPassageRun:
    """Verify every original artifact and reconstruct complete provenance checks."""
    limit = canonical_jsonl_limit(max_jsonl_bytes)
    root = root.resolve(strict=True)
    receipt = load_record(
        root / "run.json", PassageBuildReceipt, max_bytes=runtime_limits().artifact_json_bytes
    )
    for reference in receipt.artifacts:
        path = root / reference.path
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("source artifact escapes the passage run directory")
        verify_file(path, reference)
    # Check both files before constructing any parsed records. A large passage
    # file must not fail only after the documents have already been materialized.
    for name in ("documents.jsonl", "passages.jsonl"):
        require_canonical_jsonl_size((root / name).stat().st_size, max_bytes=limit, label=name)
    documents = _read_jsonl(root / "documents.jsonl", ParsedDocument, max_jsonl_bytes=limit)
    passages = _read_jsonl(root / "passages.jsonl", TraceablePassage, max_jsonl_bytes=limit)
    if len(documents) != receipt.documents or len(passages) != receipt.passages:
        raise IntegrityError("Phase 2 receipt row counts differ from its data")
    if not passages:
        raise ValueError("an immutable vector release requires at least one passage")
    source = tuple(JsonlSource(root / "source").iter_revisions(receipt.source_snapshot))
    if tuple(row.revision for row in source) != tuple(row.source for row in documents):
        raise IntegrityError("source revision order/content differs from parsed documents")
    if len({row.source.revision_id for row in documents}) != len(documents):
        raise IntegrityError("duplicate source revisions")
    if len({row.passage.passage_id for row in passages}) != len(passages):
        raise IntegrityError("duplicate passage IDs")
    by_revision: dict[str, list[TraceablePassage]] = defaultdict(list)
    for passage in passages:
        by_revision[passage.passage.revision_id].append(passage)
    flattened: list[str] = []
    for parsed in documents:
        if parsed.parser_spec != receipt.parser_spec:
            raise IntegrityError("parsed document policy differs from the run receipt")
        rows = tuple(by_revision.pop(parsed.source.revision_id, []))
        ChunkedDocument(
            parsed_document=parsed,
            chunking_policy=receipt.chunking_policy,
            chunking_spec=receipt.chunking_spec,
            input_policy=receipt.input_policy,
            tokenizer_spec=receipt.tokenizer_spec,
            passages=rows,
        )
        flattened.extend(row.passage.passage_id for row in rows)
    if by_revision or tuple(flattened) != tuple(row.passage.passage_id for row in passages):
        raise IntegrityError("passage revision membership/order differs from the source run")
    if sum(row.document is None for row in documents) != receipt.empty_documents:
        raise IntegrityError("empty document count differs from the receipt")
    eligible = sum(block.eligible for doc in documents for block in doc.blocks)
    if eligible != receipt.eligible_blocks:
        raise IntegrityError("eligible block count differs from the receipt")
    if max(row.embedding_input.token_count for row in passages) != receipt.maximum_input_tokens:
        raise IntegrityError("maximum input count differs from the receipt")
    validate_build_counts(receipt, documents, passages)
    return ValidatedPassageRun(root, receipt, documents, passages)


def publication_configuration(
    run: ValidatedPassageRun, embedding: EmbeddingSpec, *, partition_rows: int
) -> str:
    return publication_configuration_for_receipt(
        run.receipt,
        embedding,
        partition_rows=partition_rows,
        pyarrow_version=importlib.metadata.version("pyarrow"),
    )


def publication_configuration_for_receipt(
    receipt: PassageBuildReceipt,
    embedding: EmbeddingSpec,
    *,
    partition_rows: int,
    pyarrow_version: str,
) -> str:
    """Reconstruct the writer configuration using its recorded library version.

    Independent workflow replay can verify the original publication contract
    without confusing the reader's current PyArrow version with the writer's.
    """
    if type(partition_rows) is not int or not 1 <= partition_rows <= 1_000_000:
        raise ValueError("partition_rows must be an integer in [1, 1000000]")
    if type(pyarrow_version) is not str or not pyarrow_version.strip():
        raise ValueError("pyarrow_version must identify the actual writer version")
    expected = receipt
    if embedding.input != expected.input_policy.specification:
        raise ValueError("embedding input specification differs from the prepared passages")
    if (embedding.tokenizer_repository, embedding.tokenizer_revision) != (
        expected.tokenizer_spec.repository,
        expected.tokenizer_spec.revision,
    ):
        raise ValueError("embedding tokenizer differs from the prepared passages")
    if embedding.vector_dtype != "float32":
        raise ValueError("Phase 3 storage requires float32 vectors")
    return config_hash(
        {
            "implementation": "wikivector.storage.import",
            "implementation_version": "1",
            "parser": expected.parser_spec.model_dump(mode="json"),
            "chunking": expected.chunking_spec.model_dump(mode="json"),
            "input_policy": expected.input_policy.model_dump(mode="json"),
            "embedding": embedding.model_dump(mode="json"),
            "partition_rows": partition_rows,
            "parquet_version": "2.6",
            "pyarrow_version": pyarrow_version,
            "npy_version": "1.0",
            "array_layout": "little-endian-float32-C",
        }
    )


def publish_passage_run(
    store: ReadableArtifactStore,
    *,
    run_root: Path,
    vectors_path: Path,
    vector_ids_path: Path,
    embedding: EmbeddingSpec,
    namespace: Literal["dev", "prod"] = "dev",
    partition_rows: int = 65_536,
    scratch_root: Path | None = None,
    max_jsonl_bytes: int | None = None,
    repeat_verification: bool = True,
) -> PublicationResult:
    """Validate, prepare shards, publish a stage receipt, then a verified release.

    Input row order is explicit and must equal the original passage order. No
    encoder or tokenizer is invoked. Logical retries share the same stage key.
    Disabling repeat_verification retains full publication validation and reuses
    its report instead of immediately reading the complete release a second time.
    """
    if type(repeat_verification) is not bool:
        raise ValueError("repeat_verification must be a boolean")
    limit = canonical_jsonl_limit(max_jsonl_bytes)
    expected_inputs = tuple(
        ref_for_file(path, key, media)
        for path, key, media in (
            (run_root / "run.json", "inputs/run.json", "application/json"),
            (vectors_path, "inputs/vectors.npy", "application/x-npy"),
            (vector_ids_path, "inputs/vector-ids.json", "application/json"),
        )
    )
    run = load_passage_run(run_root, max_jsonl_bytes=limit)
    configuration = publication_configuration(run, embedding, partition_rows=partition_rows)
    row_ids = load_vector_row_ids(vector_ids_path)
    passages = tuple(row.passage for row in run.passages)
    if row_ids.passage_ids != tuple(row.passage_id for row in passages):
        raise ValueError("vector row IDs/order differ from the passage run; align them explicitly")
    read_embedding_shard(vectors_path, specification=embedding, expected_rows=len(passages))
    # All immutable inputs are checksummed by publish_file and revalidated above.
    receipt_ref = publish_file(store, run.root / "run.json", media_type="application/json")
    vectors_ref = publish_file(store, vectors_path, media_type="application/x-npy")
    ids_ref = publish_file(store, vector_ids_path, media_type="application/json")
    for expected, stored in zip(expected_inputs, (receipt_ref, vectors_ref, ids_ref), strict=True):
        if (expected.sha256, expected.size_bytes) != (stored.sha256, stored.size_bytes):
            raise IntegrityError("input changed between validation and immutable publication")
    original: dict[str, ArtifactRef] = {}
    for artifact in run.receipt.artifacts:
        reference = publish_file(store, run.root / artifact.path, media_type=artifact.media_type)
        if (reference.sha256, reference.size_bytes) != (artifact.sha256, artifact.size_bytes):
            raise IntegrityError("input changed while it was being published")
        original[artifact.path] = reference
    outputs = list(original.values())
    descriptors: list[ArtifactRef] = []
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wikivector-shards-", dir=scratch_root) as temporary:
        scratch = Path(temporary)
        # Never construct derived output from the caller's mutable mmap after
        # accepting its input bytes. Restore the verified immutable inputs first.
        stored_vectors = scratch / "input-vectors.npy"
        stored_ids = scratch / "input-vector-ids.json"
        store.restore(vectors_ref, stored_vectors)
        store.restore(ids_ref, stored_ids)
        if load_vector_row_ids(stored_ids) != row_ids:
            raise IntegrityError("stored vector row IDs differ from validated row IDs")
        vectors = read_embedding_shard(
            stored_vectors, specification=embedding, expected_rows=len(passages)
        )
        canonical = tuple(doc.document for doc in run.documents if doc.document is not None)
        prepared_documents = tuple(
            write_document_shard(
                canonical[start : start + partition_rows],
                scratch / f"documents-{start:012d}",
                row_start=start,
                configuration_sha256=configuration,
            )
            for start in range(0, len(canonical), partition_rows)
        )
        prepared_passages = prepare_shards(
            passages,
            vectors,
            embedding,
            scratch / "passages",
            partition_rows=partition_rows,
            configuration_sha256=configuration,
        )
        for prepared in (*prepared_documents, *prepared_passages):
            descriptors.append(publish_shard(store, prepared))
            outputs.extend(reference for _, reference in prepared.files)
    outputs.extend(descriptors)
    unique_outputs = tuple({reference.path: reference for reference in outputs}.values())
    stage = StageReceipt.create(
        stage="export",
        implementation="wikivector.storage.import",
        implementation_version="1",
        configuration_sha256=configuration,
        inputs=(receipt_ref, vectors_ref, ids_ref),
        outputs=unique_outputs,
    )
    stage_ref = publish_stage(store, stage, namespace=namespace)
    snapshot = run.receipt.source_snapshot
    release = StorageRelease.create(
        configuration_sha256=configuration,
        embedding=embedding,
        sources=(
            SourceBinding(snapshot=snapshot, artifact=original["source/" + snapshot.dump.path]),
        ),
        documents=original["documents.jsonl"],
        traceable_passages=original["passages.jsonl"],
        source_receipt=receipt_ref,
        shards=tuple(descriptors),
        stage_receipts=(stage_ref,),
    )
    if repeat_verification:
        release_ref = publish_release(store, release, max_jsonl_bytes=limit)
        verification = ReleaseReader(store, max_jsonl_bytes=limit).verify(release_ref)
    else:
        release_ref, verification = publish_release_verified(store, release, max_jsonl_bytes=limit)
    return PublicationResult(
        release=release_ref, stage_receipt=stage_ref, verification=verification
    )
