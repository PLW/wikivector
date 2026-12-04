"""Versioned declarations for the derived float32/cosine search index."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from wikivector.catalog.records import CatalogReleaseId
from wikivector.contracts import (
    ContentRecord,
    EmbeddingSpaceId,
    NonBlank,
    PassageId,
    Record,
    Sha256,
)


class IndexSpecification(Record):
    """One physical collection policy, recorded before import and never retuned in place.

    Thresholds are Qdrant's kibibyte units. Small correctness fixtures may remain
    below the HNSW build threshold; their successful searches do not qualify ANN
    recall. The separate benchmark explicitly requires an indexed large corpus.
    """

    record_type: Literal["qdrant_index_specification"] = "qdrant_index_specification"
    collection_prefix: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")] = "wv"
    distance: Literal["Cosine"] = "Cosine"
    vector_dtype: Literal["float32"] = "float32"
    quantization: Literal["none"] = "none"
    vectors_on_disk: bool = True
    hnsw_on_disk: bool = True
    hnsw_m: int = Field(default=16, ge=4, le=128)
    hnsw_ef_construct: int = Field(default=128, ge=16, le=1024)
    indexing_threshold_kb: int = Field(default=1, ge=1, le=1_000_000)
    full_scan_threshold_kb: int = Field(default=10_000, ge=10, le=1_000_000)
    import_batch_rows: int = Field(default=256, ge=1, le=4096)
    payload_schema_version: Literal[1] = 1


class QdrantValidation(ContentRecord):
    """Full source/payload/vector reconciliation; publishing this precedes activation."""

    record_type: Literal["qdrant_validation"] = "qdrant_validation"
    validation_id: Annotated[str, StringConstraints(pattern=r"^qdrant-validation:v1:[0-9a-f]{64}$")]
    release_id: CatalogReleaseId
    embedding_space_id: EmbeddingSpaceId
    collection_name: NonBlank
    index_spec: IndexSpecification
    dimension: int = Field(ge=1)
    source_rows: int = Field(ge=0)
    point_count: int = Field(ge=0)
    inventory_sha256: Sha256
    server_version: NonBlank
    payload_fields: tuple[NonBlank, ...]
    state: Literal["validated"] = "validated"
    vector_comparison: Literal["qdrant-cosine-f32-normalized-atol2e-6-rtol2e-6-v1"] = (
        "qdrant-cosine-f32-normalized-atol2e-6-rtol2e-6-v1"
    )
    _id_field = "validation_id"
    _id_kind = "qdrant-validation"

    @model_validator(mode="after")
    def coherent_inventory(self) -> Self:
        if self.point_count > self.source_rows:
            raise ValueError("index unique point count exceeds source occurrence count")
        if self.collection_name != collection_name(self.release_id, self.index_spec):
            raise ValueError("physical collection name does not bind the release")
        if self.payload_fields != tuple(sorted(set(self.payload_fields))):
            raise ValueError("payload fields must be unique and sorted")
        return self


class AnnHit(Record):
    passage_id: PassageId
    # Qdrant's independently rounded float32 dot product can stray slightly
    # outside [-1,1]. We reject material violations, then clamp in the adapter.
    score: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


def collection_name(release_id: str, spec: IndexSpecification | None = None) -> str:
    """A full digest avoids truncation collisions and keeps each release isolated."""
    if not release_id.startswith("catalog-release:v1:"):
        raise ValueError("collection requires a catalog release identity")
    digest = release_id.removeprefix("catalog-release:v1:")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("invalid catalog release digest")
    policy = IndexSpecification.model_validate(spec or IndexSpecification())
    return f"{policy.collection_prefix}_{digest}"
