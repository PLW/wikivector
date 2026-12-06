"""A bounded verified corpus view shared by index import and HTTP source hydration.

The canonical files stay authoritative. Multiple snapshot rows for an unchanged
passage become one Qdrant point, retaining every source occurrence in its payload
and hydrated response. No model or external service is needed to open this view.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from wikivector.catalog.records import CatalogRelease, record_reference
from wikivector.config import require_embedding_compatibility
from wikivector.contracts import Passage
from wikivector.identity import canonical_document_id, canonical_json
from wikivector.resources import runtime_limits
from wikivector.selection.records import SourceOccurrence, validate_occurrence
from wikivector.source.records import ParsedDocument
from wikivector.storage.base import IntegrityError, ReadableArtifactStore
from wikivector.storage.manifests import (
    ReleaseReader,
    StorageRelease,
    record_bytes,
)

POINT_NAMESPACE = uuid.UUID("75ae2c5b-eae5-5311-8f2c-9bbda21a7d43")


def point_id(passage_id: str) -> str:
    """Qdrant accepts UUIDs, while the full passage ID stays in the checked payload."""
    return str(uuid.uuid5(POINT_NAMESPACE, passage_id))


@dataclass(frozen=True, slots=True)
class CorpusPoint:
    passage: Passage
    occurrences: tuple[SourceOccurrence, ...]
    vector: npt.NDArray[np.float32]

    @property
    def point_id(self) -> str:
        return point_id(self.passage.passage_id)

    def payload(self, release: CatalogRelease) -> dict[str, object]:
        return {
            **self.passage.filter_metadata(),
            "payload_schema_version": 1,
            "release_id": release.release_id,
            "embedding_space_id": release.embedding.embedding_space_id,
            "canonical_document_id": self.passage.canonical_document_id,
            "passage_text_sha256": self.passage.text_sha256,
            "vector_sha256": hashlib.sha256(
                self.vector.astype("<f4", copy=False).tobytes()
            ).hexdigest(),
            "occurrences": [
                {
                    "source_id": item.source_id,
                    "snapshot_id": item.snapshot_id,
                    "row_index": item.row_index,
                    "revision_id": item.revision.revision_id,
                    "source_url": item.revision.source_url,
                }
                for item in self.occurrences
            ],
        }


@dataclass(frozen=True, slots=True)
class CommittedCorpus:
    release: CatalogRelease
    points: tuple[CorpusPoint, ...]
    by_passage_id: Mapping[str, CorpusPoint]
    documents: Mapping[str, ParsedDocument]
    source_rows: int
    inventory_sha256: str

    @classmethod
    def load(
        cls,
        store: ReadableArtifactStore,
        release: CatalogRelease,
        *,
        maximum_rows: int | None = None,
        max_jsonl_bytes: int | None = None,
    ) -> CommittedCorpus:
        release = CatalogRelease.model_validate(release)
        limit = runtime_limits().reader_rows
        maximum_rows = limit if maximum_rows is None else maximum_rows
        if type(maximum_rows) is not int or not 1 <= maximum_rows <= limit:
            raise ValueError("maximum_rows exceeds the bounded committed corpus policy")
        if release.vector_rows > maximum_rows:
            raise ValueError("catalog release exceeds the explicit corpus row limit")
        # A catalog row contains metadata, not durable artifact publication.
        # Require the same canonical corpus descriptor that a selection worker
        # will read, before accepting its downstream storage-release graph.
        if store.read_bytes(record_reference(release)) != record_bytes(release):
            raise IntegrityError("saved catalog release descriptor differs from the pinned corpus")
        reader = ReleaseReader(store, max_rows=maximum_rows, max_jsonl_bytes=max_jsonl_bytes)
        passages: dict[str, tuple[Passage, bytes, list[SourceOccurrence]]] = {}
        documents: dict[str, ParsedDocument] = {}
        source_rows = 0
        release_ids: set[str] = set()
        for reference in release.sources:
            verification = reader.verify(reference)
            source_rows += verification.vector_rows
            if source_rows > maximum_rows:
                raise ValueError("actual corpus rows exceed the explicit combined row limit")
            storage = StorageRelease.model_validate_json(store.read_bytes(reference))
            if storage.release_id in release_ids:
                raise IntegrityError("duplicate source release identity")
            release_ids.add(storage.release_id)
            require_embedding_compatibility(
                storage.embedding, release.embedding, label="Qdrant source/catalog release"
            )
            raw_documents = store.read_bytes(storage.documents, max_bytes=reader.max_jsonl_bytes)
            for line in raw_documents.splitlines():
                parsed = ParsedDocument.model_validate_json(line)
                document_id = canonical_document_id(
                    parsed.source.revision_id, parsed.parser_spec.parser_spec_id
                )
                previous = documents.setdefault(document_id, parsed)
                if previous != parsed:
                    raise IntegrityError("one canonical document has conflicting source content")
            for row in reader.iter_rows(reference):
                occurrence = SourceOccurrence(
                    source_id=storage.release_id,
                    snapshot_id=storage.sources[0].snapshot.snapshot_id,
                    row_index=row.global_row_index,
                    revision=row.source_revision,
                )
                validate_occurrence(row.passage, occurrence)
                vector_bytes = row.vector.astype("<f4", copy=False).tobytes()
                value = passages.setdefault(row.passage.passage_id, (row.passage, vector_bytes, []))
                if value[:2] != (row.passage, vector_bytes):
                    raise IntegrityError("one passage ID has conflicting content or vectors")
                value[2].append(occurrence)
        if source_rows != release.vector_rows:
            raise IntegrityError("catalog declared row count differs from committed source rows")
        points: list[CorpusPoint] = []
        uuids: dict[str, str] = {}
        digest = hashlib.sha256()
        for passage_id in sorted(passages):
            passage, vector_bytes, occurrences = passages[passage_id]
            ordered = tuple(sorted(occurrences, key=lambda item: item.key))
            if len({item.key for item in ordered}) != len(ordered):
                raise IntegrityError("duplicate source occurrence while indexing")
            point = CorpusPoint(passage, ordered, np.frombuffer(vector_bytes, dtype="<f4"))
            if point.point_id in uuids and uuids[point.point_id] != passage_id:
                raise IntegrityError("Qdrant UUID collision between different passage identities")
            uuids[point.point_id] = passage_id
            points.append(point)
            digest.update(
                canonical_json({"id": point.point_id, "payload": point.payload(release)}).encode()
            )
            digest.update(b"\n")
            digest.update(vector_bytes)
        return cls(
            release=release,
            points=tuple(points),
            by_passage_id=MappingProxyType({item.passage.passage_id: item for item in points}),
            documents=MappingProxyType(documents),
            source_rows=source_rows,
            inventory_sha256=digest.hexdigest(),
        )
