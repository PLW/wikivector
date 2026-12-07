"""Receipt-last acceptance, immutable releases, and independent inventory readers.

The Phase 1 records remain frozen. ``StorageRelease`` is a new envelope with its
own identity domain; it binds the physical shard descriptors and the complete
Phase 2 provenance. A stage receipt at its guarded namespace key is the sole
acceptance record. Object existence alone never means a stage was accepted.

This initial reader targets the bounded JSONL source adapter. It keeps passage
metadata in memory, reads one vector partition at a time, and applies explicit
size/row limits. It neither loads an encoder nor opens a database connection.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, StringConstraints, model_validator

from wikivector.contracts import (
    ArtifactRef,
    CanonicalDocument,
    ContentRecord,
    EmbeddingSpec,
    NonBlank,
    Passage,
    Record,
    Sha256,
    SourceRevision,
    SourceSnapshot,
    StageReceipt,
    validate_passage_document,
)
from wikivector.identity import canonical_json, stable_id
from wikivector.pipeline import PassageBuildReceipt
from wikivector.resources import runtime_limits
from wikivector.source.chunk import ChunkedDocument, TraceablePassage
from wikivector.source.fixtures import JsonlSourceRecord
from wikivector.source.records import ParsedDocument
from wikivector.storage.base import (
    IntegrityError,
    ReadableArtifactStore,
    content_key,
    publish_bytes,
)
from wikivector.storage.fs import BoundedArtifactCache, FilesystemArtifactStore
from wikivector.storage.limits import (
    DEFAULT_CANONICAL_JSONL_BYTES,
    canonical_jsonl_limit,
    require_canonical_jsonl_size,
)
from wikivector.storage.shards import (
    PreparedShard,
    ShardDescriptor,
    read_document_shard,
    read_embedding_shard,
    read_mapping,
    read_passage_shard,
    validate_prepared_shard,
)

Namespace = Literal["dev", "prod"]
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
# Backward-compatible import name; runtime defaults are resolved in limits.py.
DEFAULT_JSONL_BYTES = DEFAULT_CANONICAL_JSONL_BYTES
DEFAULT_READER_ROWS = 1_000_000


class SourceBinding(Record):
    """Relocate snapshot bytes without changing their source snapshot identity."""

    snapshot: SourceSnapshot
    artifact: ArtifactRef

    @model_validator(mode="after")
    def matching_source(self) -> Self:
        if (
            self.snapshot.dump.sha256 != self.artifact.sha256
            or self.snapshot.dump.size_bytes != self.artifact.size_bytes
            or self.snapshot.dump.media_type != self.artifact.media_type
            or self.artifact.media_type != "application/x-ndjson"
        ):
            raise ValueError("stored source artifact differs from the pinned snapshot")
        _require_object(self.artifact)
        return self


class StorageRelease(ContentRecord):
    """One complete Phase 2 build and its explicitly aligned vector shards.

    The singular source receipt establishes the v1 one-build scope. Source
    snapshots retain their original logical dump path, while SourceBinding
    supplies the content-addressed location in this store.
    """

    record_type: Literal["storage_release"] = "storage_release"
    release_id: Annotated[str, StringConstraints(pattern=r"^storage-release:v1:[0-9a-f]{64}$")]
    configuration_sha256: Sha256
    embedding: EmbeddingSpec
    sources: tuple[SourceBinding, ...] = Field(min_length=1, max_length=1)
    documents: ArtifactRef
    traceable_passages: ArtifactRef
    source_receipt: ArtifactRef
    shards: tuple[ArtifactRef, ...] = Field(min_length=2)
    stage_receipts: tuple[ArtifactRef, ...] = Field(min_length=1)
    _id_field = "release_id"
    _id_kind = "storage-release"

    @model_validator(mode="after")
    def consistent_references(self) -> Self:
        if self.embedding.vector_dtype != "float32":
            raise ValueError("storage release v1 requires float32 vectors")
        for reference in (self.documents, self.traceable_passages):
            if reference.media_type != "application/x-ndjson":
                raise ValueError("provenance records must be JSONL artifacts")
        for reference in (self.source_receipt, *self.shards, *self.stage_receipts):
            if reference.media_type != "application/json":
                raise ValueError("manifests and receipts must be JSON artifacts")
        for reference in (
            self.documents,
            self.traceable_passages,
            self.source_receipt,
            *self.shards,
        ):
            _require_object(reference)
        _unique_references(self.shards, "shard descriptors")
        _unique_references(self.stage_receipts, "stage receipts")
        for reference in self.stage_receipts:
            _namespace_from_key(reference.path)
        return self


class ReleaseVerification(Record):
    release_id: NonBlank
    source_snapshots: int = Field(ge=1)
    source_revisions: int = Field(ge=0)
    documents: int = Field(ge=0)
    empty_documents: int = Field(ge=0)
    passages: int = Field(ge=0)
    vector_rows: int = Field(ge=0)
    document_shards: int = Field(ge=0)
    passage_shards: int = Field(ge=1)
    embedding_shards: int = Field(ge=1)
    accepted_stages: int = Field(ge=1)
    verified_artifacts: int = Field(ge=1)
    reachable_keys: tuple[str, ...]


class InventoryProblem(Record):
    key: NonBlank
    message: NonBlank


class InventoryReport(Record):
    """Read-only reconciliation. Unreferenced objects are not deleted here.

    Any problem makes the inventory unsuitable for garbage collection. This
    avoids classifying objects hidden behind a corrupt manifest as safe to drop.
    Concurrent writers can add files after the enumeration: run reconciliation
    with publishers quiescent before acting on a future cleanup plan.
    """

    ok: bool
    accepted_stages: int = Field(ge=0)
    releases: int = Field(ge=0)
    total_files: int = Field(ge=0)
    reachable: tuple[str, ...]
    unreferenced: tuple[str, ...]
    temporary: tuple[str, ...]
    missing: tuple[str, ...]
    corrupt: tuple[str, ...]
    problems: tuple[InventoryProblem, ...]


@dataclass(frozen=True)
class ResolvedVectorRow:
    global_row_index: int
    passage: Passage
    source_revision: SourceRevision
    vector: npt.NDArray[np.float32]


@dataclass(frozen=True)
class _LoadedRelease:
    release: StorageRelease
    sources: dict[str, JsonlSourceRecord]
    documents: tuple[ParsedDocument, ...]
    passages: tuple[Passage, ...]
    descriptors: tuple[ShardDescriptor, ...]
    verification: ReleaseVerification


def _require_object(reference: ArtifactRef) -> None:
    if reference.path != content_key(reference.sha256):
        raise ValueError("release artifacts must use the canonical content-addressed key")


def _unique_references(references: Sequence[ArtifactRef], label: str) -> None:
    if len({reference.path for reference in references}) != len(references):
        raise ValueError(f"duplicate paths in {label}")


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise IntegrityError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise IntegrityError(f"nonfinite JSON number: {value}")


def _parse_record[RecordT: Record](raw: bytes, schema: type[RecordT]) -> RecordT:
    try:
        value: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
        return schema.model_validate_json(canonical_json(value))
    except (ValueError, UnicodeError, TypeError, RecursionError) as error:
        raise IntegrityError(f"invalid {schema.__name__}: {error}") from error


def _json_lines[RecordT: Record](
    raw: bytes, schema: type[RecordT], *, max_rows: int, max_line_bytes: int
) -> tuple[RecordT, ...]:
    if not raw:
        return ()
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    if len(lines) > max_rows:
        raise IntegrityError(f"{schema.__name__} exceeds the explicit reader row limit")
    result = []
    for number, line in enumerate(lines, start=1):
        if not line.strip() or len(line) > max_line_bytes:
            raise IntegrityError(f"invalid {schema.__name__} line {number}: blank or overlong")
        result.append(_parse_record(line, schema))
    return tuple(result)


def record_bytes(record: Record) -> bytes:
    """Stable UTF-8 JSON bytes used for storage manifests and stage receipts."""
    return (canonical_json(record.model_dump(mode="json")) + "\n").encode("utf-8")


def stage_key(receipt: StageReceipt, *, namespace: Namespace = "dev") -> str:
    """A logical stage excludes outputs, so conflicting attempts share one guard."""
    if namespace not in {"dev", "prod"}:
        raise ValueError("namespace must be dev or prod")
    value = receipt.model_dump(mode="json", exclude={"receipt_id", "outputs"})
    digest = stable_id("logical-stage", value).rsplit(":", 1)[1]
    return f"namespaces/{namespace}/stages/{digest}.json"


def _namespace_from_key(key: str) -> Namespace:
    parts = key.split("/")
    if (
        len(parts) != 4
        or parts[0] != "namespaces"
        or parts[1] not in {"dev", "prod"}
        or parts[2] != "stages"
        or len(parts[3]) != 69
        or not parts[3].endswith(".json")
        or any(character not in "0123456789abcdef" for character in parts[3][:-5])
    ):
        raise ValueError("stage receipt must reference an accepted dev/prod logical-stage key")
    return "dev" if parts[1] == "dev" else "prod"


def release_key(release: StorageRelease) -> str:
    return f"releases/{release.release_id.rsplit(':', 1)[1]}.json"


def publish_shard(store: ReadableArtifactStore, prepared: PreparedShard) -> ArtifactRef:
    """Verify the closed local shard; publish payloads before its descriptor."""
    validate_prepared_shard(prepared)
    for path, reference in prepared.files:
        _require_object(reference)
        store.publish(path, reference)
    return publish_bytes(store, record_bytes(prepared.descriptor), media_type="application/json")


def publish_stage(
    store: ReadableArtifactStore,
    receipt: StageReceipt,
    *,
    namespace: Namespace = "dev",
) -> ArtifactRef:
    """Accept exactly one immutable output set for a logical stage.

    All referenced bytes are verified before the final guarded receipt write.
    A failed acknowledgement after the receipt link is an uncertain outcome,
    not a rollback: re-read or retry the same operation to resolve it safely.
    """
    receipt = StageReceipt.model_validate(receipt)
    _unique_references(receipt.inputs, "stage inputs")
    _unique_references(receipt.outputs, "stage outputs")
    paths: dict[str, ArtifactRef] = {}
    for reference in (*receipt.inputs, *receipt.outputs):
        if _is_temporary(reference.path):
            raise IntegrityError("a stage cannot accept a temporary artifact")
        previous = paths.setdefault(reference.path, reference)
        if previous != reference:
            raise IntegrityError("one stage path has conflicting artifact references")
        store.verify(reference)
    return publish_bytes(
        store,
        record_bytes(receipt),
        media_type="application/json",
        path=stage_key(receipt, namespace=namespace),
    )


def publish_release(
    store: ReadableArtifactStore,
    release: StorageRelease,
    *,
    cache: BoundedArtifactCache | None = None,
    max_jsonl_bytes: int | None = None,
) -> ArtifactRef:
    """Verify the complete independent read path before exposing the release."""
    reference, _ = publish_release_verified(
        store, release, cache=cache, max_jsonl_bytes=max_jsonl_bytes
    )
    return reference


def publish_release_verified(
    store: ReadableArtifactStore,
    release: StorageRelease,
    *,
    cache: BoundedArtifactCache | None = None,
    max_jsonl_bytes: int | None = None,
) -> tuple[ArtifactRef, ReleaseVerification]:
    """Publish after full validation and return that operation's verification.

    This shares only the validation performed during this publication. It does
    not retain a cache or let a later read trust a previous operation's report.
    The newly published release record itself is read back and verified too.
    """
    release = StorageRelease.model_validate(release)
    reader = ReleaseReader(store, cache=cache, max_jsonl_bytes=max_jsonl_bytes)
    loaded = reader._load(release)
    reference = publish_bytes(
        store,
        record_bytes(release),
        media_type="application/json",
        path=release_key(release),
    )
    if reader._read_release(reference) != loaded.release:
        raise IntegrityError("published release differs from its validated contents")
    return reference, _verification_with_release(reference, loaded.verification)


def _verification_with_release(
    reference: ArtifactRef, verification: ReleaseVerification
) -> ReleaseVerification:
    keys = tuple(sorted({reference.path, *verification.reachable_keys}))
    return ReleaseVerification.model_validate(
        {
            **verification.model_dump(),
            "verified_artifacts": len(keys),
            "reachable_keys": keys,
        }
    )


class ReleaseReader:
    """Resolve the committed bytes, independently of writer object instances."""

    def __init__(
        self,
        store: ReadableArtifactStore,
        *,
        cache: BoundedArtifactCache | None = None,
        max_rows: int | None = None,
        max_jsonl_bytes: int | None = None,
    ) -> None:
        self.limits = runtime_limits()
        max_rows = self.limits.reader_rows if max_rows is None else max_rows
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("max_rows must be a positive integer")
        self.store = store
        self.cache = cache
        self.max_rows = max_rows
        self.max_jsonl_bytes = canonical_jsonl_limit(max_jsonl_bytes)

    @contextmanager
    def _materialize(self, reference: ArtifactRef) -> Iterator[Path]:
        if self.cache is not None:
            with self.cache.materialize(reference) as path:
                yield path
        elif isinstance(self.store, FilesystemArtifactStore):
            # POSIX objects are immutable under the cooperating-writer contract.
            # Recheck bytes for every use, including the later row-stream pass,
            # then read in place instead of copying and fsyncing disposable files.
            # Other backends and explicitly requested caches keep their leases.
            yield self.store.verified_path(reference)
        else:
            with tempfile.TemporaryDirectory(prefix="wikivector-reader-") as temporary:
                destination = Path(temporary) / "artifact"
                self.store.restore(reference, destination)
                yield destination

    def _read_release(self, reference: ArtifactRef) -> StorageRelease:
        if reference.media_type != "application/json":
            raise IntegrityError("release reference must be JSON")
        release = _parse_record(
            self.store.read_bytes(reference, max_bytes=self.limits.artifact_json_bytes),
            StorageRelease,
        )
        if reference.path != release_key(release):
            raise IntegrityError("release key differs from its content identity")
        return release

    def verify(self, reference: ArtifactRef) -> ReleaseVerification:
        loaded = self._load(self._read_release(reference))
        return _verification_with_release(reference, loaded.verification)

    def verified_rows(
        self, reference: ArtifactRef
    ) -> tuple[ReleaseVerification, Iterator[ResolvedVectorRow]]:
        """Verify once and return the report and an operation-scoped row stream.

        Full provenance and every partition are checked eagerly, before either
        the report or a row can escape. The stream keeps that validated metadata
        only for its lifetime; vector partitions are verified again as read.
        Calling this method again always validates the complete release again.
        """
        loaded = self._load(self._read_release(reference))
        return (
            _verification_with_release(reference, loaded.verification),
            self._iter_loaded_rows(loaded),
        )

    def iter_rows(self, reference: ArtifactRef) -> Iterator[ResolvedVectorRow]:
        """Validate every partition first, then yield copied, read-only row vectors.

        This two-pass pilot reader exposes no apparently successful prefix from a
        release whose later partition is corrupt. Vector memory remains bounded
        by a partition; passage/provenance metadata use the explicit row limits.
        """
        loaded = self._load(self._read_release(reference))
        yield from self._iter_loaded_rows(loaded)

    def _iter_loaded_rows(self, loaded: _LoadedRelease) -> Iterator[ResolvedVectorRow]:
        for descriptor in loaded.descriptors:
            if descriptor.manifest.kind != "embeddings":
                continue
            with self._materialize(descriptor.manifest.artifact) as path:
                vectors = read_embedding_shard(
                    path,
                    specification=loaded.release.embedding,
                    expected_rows=descriptor.manifest.row_count,
                )
                for offset, vector in enumerate(vectors):
                    index = descriptor.row_start + offset
                    passage = loaded.passages[index]
                    copied = np.array(vector, dtype=np.float32, copy=True)
                    copied.flags.writeable = False
                    yield ResolvedVectorRow(
                        global_row_index=index,
                        passage=passage,
                        source_revision=loaded.sources[passage.revision_id].revision,
                        vector=copied,
                    )

    def _load(self, release: StorageRelease) -> _LoadedRelease:
        for label, reference in (
            ("documents.jsonl", release.documents),
            ("passages.jsonl", release.traceable_passages),
        ):
            require_canonical_jsonl_size(
                reference.size_bytes, max_bytes=self.max_jsonl_bytes, label=label
            )
        references: dict[str, ArtifactRef] = {}

        def remember(reference: ArtifactRef) -> None:
            previous = references.get(reference.path)
            if previous is not None:
                if previous != reference:
                    raise IntegrityError("one release path has conflicting checksums or metadata")
                return
            self.store.verify(reference)
            # Only this load shares duplicate inventory checks. Actual JSON
            # reads and partition materializations still verify their bytes,
            # and a later verification starts with an empty inventory.
            references[reference.path] = reference

        receipts: list[StageReceipt] = []
        covered: dict[str, ArtifactRef] = {}
        accepted_outputs: dict[str, ArtifactRef] = {}
        receipt_ids: set[str] = set()
        for reference in release.stage_receipts:
            remember(reference)
            receipt = _parse_record(
                self.store.read_bytes(reference, max_bytes=self.limits.artifact_json_bytes),
                StageReceipt,
            )
            namespace = _namespace_from_key(reference.path)
            if reference.path != stage_key(receipt, namespace=namespace):
                raise IntegrityError("accepted stage key does not match its logical identity")
            if receipt.receipt_id in receipt_ids:
                raise IntegrityError("duplicate accepted receipt identity in release")
            receipt_ids.add(receipt.receipt_id)
            _unique_references(receipt.inputs, "accepted stage inputs")
            _unique_references(receipt.outputs, "accepted stage outputs")
            for item in (*receipt.inputs, *receipt.outputs):
                if _is_temporary(item.path):
                    raise IntegrityError("accepted receipt references a temporary artifact")
                previous = covered.setdefault(item.path, item)
                if previous != item:
                    raise IntegrityError("accepted stages disagree about artifact bytes")
                remember(item)
            if receipt.configuration_sha256 == release.configuration_sha256:
                for item in receipt.outputs:
                    accepted_outputs[item.path] = item
            receipts.append(receipt)

        for reference in (
            release.documents,
            release.traceable_passages,
            release.source_receipt,
            *(binding.artifact for binding in release.sources),
            *release.shards,
        ):
            remember(reference)
            if covered.get(reference.path) != reference:
                raise IntegrityError("release artifact is not covered by an accepted stage")

        build = _parse_record(
            self.store.read_bytes(
                release.source_receipt, max_bytes=self.limits.artifact_json_bytes
            ),
            PassageBuildReceipt,
        )
        binding = release.sources[0]
        if binding.snapshot != build.source_snapshot:
            raise IntegrityError("release source snapshot differs from Phase 2 build receipt")
        original = {item.path: item for item in build.artifacts}
        moved = {
            "source/" + binding.snapshot.dump.path: binding.artifact,
            "documents.jsonl": release.documents,
            "passages.jsonl": release.traceable_passages,
        }
        for original_path, reference in moved.items():
            expected = original[original_path]
            if (reference.sha256, reference.size_bytes, reference.media_type) != (
                expected.sha256,
                expected.size_bytes,
                expected.media_type,
            ):
                raise IntegrityError("relocated Phase 2 artifact differs from its build receipt")
        snapshot_original = original["source-snapshot.json"]
        snapshot_reference = ArtifactRef(
            path=content_key(snapshot_original.sha256),
            sha256=snapshot_original.sha256,
            size_bytes=snapshot_original.size_bytes,
            media_type=snapshot_original.media_type,
        )
        remember(snapshot_reference)
        if covered.get(snapshot_reference.path) != snapshot_reference:
            raise IntegrityError("archived source snapshot is not covered by accepted stage")
        if (
            _parse_record(
                self.store.read_bytes(
                    snapshot_reference, max_bytes=self.limits.artifact_json_bytes
                ),
                SourceSnapshot,
            )
            != binding.snapshot
        ):
            raise IntegrityError("archived source snapshot content differs")
        if release.embedding.input != build.input_policy.specification:
            raise IntegrityError("release embedding input differs from the Phase 2 input policy")
        if (
            release.embedding.tokenizer_repository != build.tokenizer_spec.repository
            or release.embedding.tokenizer_revision != build.tokenizer_spec.revision
        ):
            raise IntegrityError("release embedding tokenizer differs from Phase 2 tokenizer")

        source_records = _json_lines(
            self.store.read_bytes(binding.artifact, max_bytes=self.limits.source_jsonl_bytes),
            JsonlSourceRecord,
            max_rows=min(self.limits.source_revisions, self.max_rows),
            max_line_bytes=self.limits.source_line_bytes,
        )
        sources: dict[str, JsonlSourceRecord] = {}
        source_pages: set[str] = set()
        for record in source_records:
            if record.revision.wiki != binding.snapshot.wiki:
                raise IntegrityError("source record belongs to a different wiki")
            if record.revision.document_id in source_pages:
                raise IntegrityError("duplicate document in source snapshot")
            source_pages.add(record.revision.document_id)
            sources[record.revision.revision_id] = record

        documents = _json_lines(
            self.store.read_bytes(release.documents, max_bytes=self.max_jsonl_bytes),
            ParsedDocument,
            max_rows=self.max_rows,
            max_line_bytes=self.limits.canonical_line_bytes,
        )
        by_revision: dict[str, ParsedDocument] = {}
        canonical: dict[str, CanonicalDocument] = {}
        for document in documents:
            revision_id = document.source.revision_id
            if revision_id in by_revision:
                raise IntegrityError("duplicate parsed source revision")
            by_revision[revision_id] = document
            source = sources.get(revision_id)
            if source is None or (document.source, document.raw_text) != (
                source.revision,
                source.text,
            ):
                raise IntegrityError("parsed document does not resolve to its exact source")
            if document.parser_spec != build.parser_spec:
                raise IntegrityError("parsed document parser differs from its build receipt")
            if document.document is not None:
                canonical[document.document.canonical_document_id] = document.document
        if set(by_revision) != set(sources):
            raise IntegrityError("source and parsed-document revision inventories differ")

        traceable = _json_lines(
            self.store.read_bytes(release.traceable_passages, max_bytes=self.max_jsonl_bytes),
            TraceablePassage,
            max_rows=self.max_rows,
            max_line_bytes=self.limits.canonical_line_bytes,
        )
        passages = tuple(item.passage for item in traceable)
        if len({item.passage_id for item in passages}) != len(passages):
            raise IntegrityError("duplicate passage ID in traceable provenance")
        grouped: dict[str, list[TraceablePassage]] = {key: [] for key in by_revision}
        for trace_item in traceable:
            if trace_item.passage.revision_id not in grouped:
                raise IntegrityError("traceable passage has an unknown source revision")
            grouped[trace_item.passage.revision_id].append(trace_item)
        for document in documents:
            ChunkedDocument(
                parsed_document=document,
                chunking_policy=build.chunking_policy,
                chunking_spec=build.chunking_spec,
                input_policy=build.input_policy,
                tokenizer_spec=build.tokenizer_spec,
                passages=tuple(grouped[document.source.revision_id]),
            )
        validate_build_counts(build, documents, traceable)

        descriptors: list[ShardDescriptor] = []
        descriptor_ids: set[str] = set()
        shard_ids: set[str] = set()
        for reference in release.shards:
            descriptor = _parse_record(
                self.store.read_bytes(reference, max_bytes=self.limits.artifact_json_bytes),
                ShardDescriptor,
            )
            if (
                descriptor.descriptor_id in descriptor_ids
                or descriptor.manifest.shard_id in shard_ids
            ):
                raise IntegrityError("duplicate shard descriptor or manifest identity")
            descriptor_ids.add(descriptor.descriptor_id)
            shard_ids.add(descriptor.manifest.shard_id)
            if descriptor.configuration_sha256 != release.configuration_sha256:
                raise IntegrityError("shard configuration differs from release configuration")
            if accepted_outputs.get(reference.path) != reference:
                raise IntegrityError("shard descriptor is not an accepted output of this config")
            for item in _descriptor_artifacts(descriptor):
                _require_object(item)
                remember(item)
                if accepted_outputs.get(item.path) != item:
                    raise IntegrityError("shard payload is not an accepted output of this config")
            descriptors.append(descriptor)

        counts: dict[str, int] = {"documents": 0, "passages": 0, "embeddings": 0}
        positions: dict[str, int] = {"documents": 0, "passages": 0, "embeddings": 0}
        document_ids: set[str] = set()
        passage_ids: set[str] = set()
        mapped_ids: set[str] = set()
        for descriptor in descriptors:
            manifest = descriptor.manifest
            kind = manifest.kind
            if descriptor.row_start != positions[kind]:
                raise IntegrityError(f"{kind} partitions must form contiguous ordered rows")
            positions[kind] += manifest.row_count
            if positions[kind] > self.max_rows:
                raise IntegrityError("release exceeds the explicit reader row limit")
            counts[kind] += 1
            if kind == "documents":
                with self._materialize(manifest.artifact) as path:
                    rows = read_document_shard(
                        path, expected_count=manifest.row_count, row_start=descriptor.row_start
                    )
                for row in rows:
                    if row.canonical_document_id in document_ids:
                        raise IntegrityError("duplicate canonical document across partitions")
                    document_ids.add(row.canonical_document_id)
                    if canonical.get(row.canonical_document_id) != row:
                        raise IntegrityError("Parquet canonical document differs from provenance")
            elif kind == "passages":
                with self._materialize(manifest.artifact) as path:
                    passage_rows = read_passage_shard(
                        path, expected_count=manifest.row_count, row_start=descriptor.row_start
                    )
                for offset, passage in enumerate(passage_rows):
                    index = descriptor.row_start + offset
                    if index >= len(passages) or passages[index] != passage:
                        raise IntegrityError("Parquet passage order differs from traceable records")
                    if passage.passage_id in passage_ids:
                        raise IntegrityError("duplicate passage ID across partitions")
                    passage_ids.add(passage.passage_id)
                    canonical_document = canonical.get(passage.canonical_document_id)
                    if canonical_document is None:
                        raise IntegrityError("passage has no canonical document")
                    validate_passage_document(passage, canonical_document)
            else:
                if (
                    manifest.embedding_space_id != release.embedding.embedding_space_id
                    or manifest.dimension != release.embedding.dimension
                    or manifest.vector_dtype != release.embedding.vector_dtype
                ):
                    raise IntegrityError("vector shard is incompatible with release embedding")
                assert manifest.passage_ids is not None
                with self._materialize(manifest.passage_ids) as path:
                    mappings = read_mapping(
                        path, expected_count=manifest.row_count, row_start=descriptor.row_start
                    )
                for mapping in mappings:
                    index = mapping.global_row_index
                    if index >= len(passages):
                        raise IntegrityError("vector mapping extends beyond canonical passages")
                    passage = passages[index]
                    if (
                        mapping.passage_id != passage.passage_id
                        or mapping.document_id != passage.document_id
                        or mapping.revision_id != passage.revision_id
                        or mapping.canonical_document_id != passage.canonical_document_id
                        or mapping.text_sha256 != passage.text_sha256
                    ):
                        raise IntegrityError("vector row mapping does not resolve to its passage")
                    if mapping.passage_id in mapped_ids:
                        raise IntegrityError("duplicate vector passage ID across partitions")
                    mapped_ids.add(mapping.passage_id)
                with self._materialize(manifest.artifact) as path:
                    read_embedding_shard(
                        path, specification=release.embedding, expected_rows=manifest.row_count
                    )
        if not counts["passages"] or not counts["embeddings"]:
            raise IntegrityError("release requires passage and embedding shards")
        if positions["passages"] != len(passages) or positions["embeddings"] != len(passages):
            raise IntegrityError("passage and vector inventories do not have identical row counts")
        if passage_ids != mapped_ids:
            raise IntegrityError("passage and vector inventories do not contain the same IDs")
        if counts["documents"] and document_ids != set(canonical):
            raise IntegrityError("canonical document Parquet inventory differs from provenance")
        verification = ReleaseVerification(
            release_id=release.release_id,
            source_snapshots=len(release.sources),
            source_revisions=len(sources),
            documents=len(documents),
            empty_documents=sum(document.document is None for document in documents),
            passages=len(passages),
            vector_rows=positions["embeddings"],
            document_shards=counts["documents"],
            passage_shards=counts["passages"],
            embedding_shards=counts["embeddings"],
            accepted_stages=len(receipts),
            verified_artifacts=len(references),
            reachable_keys=tuple(sorted(references)),
        )
        return _LoadedRelease(
            release, sources, documents, passages, tuple(descriptors), verification
        )


def validate_build_counts(
    build: PassageBuildReceipt,
    documents: Sequence[ParsedDocument],
    passages: Sequence[TraceablePassage],
) -> None:
    """Reconcile a Phase 2 receipt's totals and audit flags before publication."""
    eligible = sum(block.eligible for document in documents for block in document.blocks)
    excluded = sum(not block.eligible for document in documents for block in document.blocks)
    flags: Counter[str] = Counter()
    for document in documents:
        flags.update(flag.code for flag in document.quality_flags)
    for passage in passages:
        flags.update(passage.quality_flags)
    actual = (
        len(documents),
        sum(document.document is None for document in documents),
        len(passages),
        eligible,
        eligible,
        excluded,
        sum(len(document.exclusions) for document in documents),
        max((passage.embedding_input.token_count for passage in passages), default=0),
    )
    declared = (
        build.documents,
        build.empty_documents,
        build.passages,
        build.eligible_blocks,
        build.covered_blocks,
        build.excluded_blocks,
        build.raw_exclusions,
        build.maximum_input_tokens,
    )
    if actual != declared or dict(flags) != {flag.code: flag.count for flag in build.quality_flags}:
        raise IntegrityError("Phase 2 build receipt counts or audit flags do not reconcile")


def _descriptor_artifacts(descriptor: ShardDescriptor) -> tuple[ArtifactRef, ...]:
    manifest = descriptor.manifest
    if manifest.passage_ids is None:
        return (manifest.artifact,)
    return (manifest.artifact, manifest.passage_ids)


def _is_temporary(key: str) -> bool:
    return any(part.startswith(".wv-") for part in key.split("/"))


def _reference_for_key(store: ReadableArtifactStore, key: str) -> tuple[ArtifactRef, bytes]:
    data = store.read_key(key, max_bytes=runtime_limits().artifact_json_bytes)
    return (
        ArtifactRef(
            path=key,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            media_type="application/json",
        ),
        data,
    )


def reconcile_inventory(store: ReadableArtifactStore) -> InventoryReport:
    """Reconcile guarded roots and reachable bytes without mutating any file."""
    limits = runtime_limits()
    all_keys = set(store.list_keys())
    temporary = {key for key in all_keys if _is_temporary(key)}
    reachable: set[str] = set()
    missing: set[str] = set()
    corrupt: set[str] = set()
    problems: list[InventoryProblem] = []
    references: dict[str, ArtifactRef] = {}
    validity: dict[str, bool] = {}
    accepted_stages = 0
    releases = 0

    def problem(key: str, error: Exception) -> None:
        problems.append(InventoryProblem(key=key, message=f"{type(error).__name__}: {error}"))
        if key not in all_keys or isinstance(error, FileNotFoundError):
            missing.add(key)
        else:
            corrupt.add(key)

    def visit(reference: ArtifactRef, depth: int = 0) -> bool:
        reachable.add(reference.path)
        previous = references.get(reference.path)
        if previous is not None:
            if previous != reference:
                problem(reference.path, IntegrityError("conflicting artifact references"))
                return False
            return validity.get(reference.path, False)
        references[reference.path] = reference
        validity[reference.path] = False
        try:
            if depth > 64:
                raise IntegrityError("manifest graph exceeds the traversal depth limit")
            if _is_temporary(reference.path):
                raise IntegrityError("accepted manifest references a temporary file")
            store.verify(reference)
            if reference.media_type != "application/json":
                validity[reference.path] = True
                return True
            raw = store.read_bytes(reference, max_bytes=limits.artifact_json_bytes)
            value = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
            if not isinstance(value, dict):
                validity[reference.path] = True
                return True
            kind = value.get("record_type")
            valid = True
            if kind == "storage_shard":
                descriptor = _parse_record(raw, ShardDescriptor)
                for child in _descriptor_artifacts(descriptor):
                    child_valid = visit(child, depth + 1)
                    valid = valid and child_valid
            elif kind == "stage_receipt":
                receipt = _parse_record(raw, StageReceipt)
                for child in (*receipt.inputs, *receipt.outputs):
                    child_valid = visit(child, depth + 1)
                    valid = valid and child_valid
            elif kind == "storage_release":
                release = _parse_record(raw, StorageRelease)
                for child in (
                    release.documents,
                    release.traceable_passages,
                    release.source_receipt,
                    *(binding.artifact for binding in release.sources),
                    *release.shards,
                    *release.stage_receipts,
                ):
                    child_valid = visit(child, depth + 1)
                    valid = valid and child_valid
            validity[reference.path] = valid
            return valid
        except (OSError, ValueError, TypeError, RecursionError) as error:
            problem(reference.path, error)
            return False

    stage_roots = sorted(
        key
        for key in all_keys - temporary
        if key.startswith(("namespaces/dev/stages/", "namespaces/prod/stages/"))
    )
    for key in stage_roots:
        try:
            namespace = _namespace_from_key(key)
            reference, raw = _reference_for_key(store, key)
            receipt = _parse_record(raw, StageReceipt)
            if key != stage_key(receipt, namespace=namespace):
                raise IntegrityError("stage receipt is stored under the wrong logical key")
            _unique_references(receipt.inputs, "stage inputs")
            _unique_references(receipt.outputs, "stage outputs")
            if visit(reference):
                accepted_stages += 1
        except (OSError, ValueError, TypeError, RecursionError) as error:
            reachable.add(key)
            problem(key, error)
    for key in sorted(key for key in all_keys - temporary if key.startswith("releases/")):
        try:
            reference, _ = _reference_for_key(store, key)
            visit(reference)
            report = ReleaseReader(store).verify(reference)
            reachable.update(report.reachable_keys)
            releases += 1
        except (OSError, ValueError, TypeError, RecursionError) as error:
            reachable.add(key)
            problem(key, error)
    # Phase 6 journals are separate roots, including prepared/encoded work that
    # can be resumed after interruption. Merely residing under dump-runs does
    # not confer reachability: a bounded independent verifier checks each named
    # run's receipt chain and the one unaccepted head batch before yielding refs.
    # Keep this import lazy: storage.importer imports the Phase 2 pipeline API.
    from wikivector.dump_pipeline import iter_verified_dump_artifacts
    from wikivector.storage.fs import FilesystemArtifactStore

    dump_prefixes = sorted(
        {
            "/".join(key.split("/")[:4])
            for key in all_keys - temporary
            if key.startswith(("namespaces/dev/dump-runs/", "namespaces/prod/dump-runs/"))
            and len(key.split("/")) >= 5
        }
    )
    for prefix in dump_prefixes:
        configuration_key = f"{prefix}/configuration.json"
        claimed: set[str] = set()
        try:
            if not isinstance(store, FilesystemArtifactStore):
                raise IntegrityError(
                    "dump journal qualification currently requires the POSIX backend"
                )
            parts = prefix.split("/")
            dump_namespace: Namespace = "dev" if parts[1] == "dev" else "prod"
            with tempfile.TemporaryDirectory(prefix="wikivector-dump-inventory-") as state:
                for reference in iter_verified_dump_artifacts(
                    store, run_name=parts[3], namespace=dump_namespace, state_root=state
                ):
                    if reference.path.startswith(prefix + "/"):
                        claimed.add(reference.path)
                    visit(reference)
            for key in all_keys - temporary:
                if not key.startswith(prefix + "/"):
                    continue
                relative = key[len(prefix) + 1 :]
                control = relative in {"configuration.json", "manifest.json"} or relative.split(
                    "/", 1
                )[0] in {"prepared", "encoded", "receipts", "checkpoints"}
                if control and key not in claimed:
                    problem(
                        key,
                        IntegrityError(
                            "journal key is not part of the verified receipt prefix or resumable head"
                        ),
                    )
        except (OSError, ValueError, TypeError, RuntimeError, RecursionError) as error:
            problem(configuration_key, error)

    return InventoryReport(
        ok=not problems,
        accepted_stages=accepted_stages,
        releases=releases,
        total_files=len(all_keys),
        reachable=tuple(sorted(reachable)),
        unreferenced=tuple(sorted(all_keys - reachable - temporary)),
        temporary=tuple(sorted(temporary)),
        missing=tuple(sorted(missing)),
        corrupt=tuple(sorted(corrupt)),
        problems=tuple(problems),
    )
