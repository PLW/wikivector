"""Small immutable catalog metadata; corpus bodies and vectors stay in artifacts."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from wikivector.contracts import ArtifactRef, ContentRecord, EmbeddingSpec, Record
from wikivector.storage.base import content_key
from wikivector.storage.manifests import record_bytes

CatalogReleaseId = Annotated[str, StringConstraints(pattern=r"^catalog-release:v1:[0-9a-f]{64}$")]
CatalogLabel = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
type CatalogNamespace = Literal["dev", "prod"]


class CatalogRelease(ContentRecord):
    record_type: Literal["catalog_release"] = "catalog_release"
    release_id: CatalogReleaseId
    embedding: EmbeddingSpec
    sources: tuple[ArtifactRef, ...] = Field(min_length=1, max_length=10_000)
    vector_rows: int = Field(ge=0, le=2**63 - 1)
    _id_field = "release_id"
    _id_kind = "catalog-release"

    @model_validator(mode="after")
    def unique_sources(self) -> Self:
        if len({item.path for item in self.sources}) != len(self.sources):
            raise ValueError("catalog source release paths must be unique")
        if any(item.media_type != "application/json" for item in self.sources):
            raise ValueError("catalog source releases must reference JSON manifests")
        if self.embedding.vector_dtype != "float32":
            raise ValueError("catalog selection requires float32 embeddings")
        return self


def record_reference(record: Record) -> ArtifactRef:
    payload = record_bytes(record)
    digest = hashlib.sha256(payload).hexdigest()
    return ArtifactRef(
        path=content_key(digest),
        sha256=digest,
        size_bytes=len(payload),
        media_type="application/json",
    )


def validate_record_reference(record: Record, artifact: ArtifactRef) -> None:
    if artifact != record_reference(record):
        raise ValueError("artifact must reference the exact canonical JSON content object")


class RegisteredRelease(Record):
    release: CatalogRelease
    artifact: ArtifactRef

    @model_validator(mode="after")
    def exact_reference(self) -> Self:
        validate_record_reference(self.release, self.artifact)
        return self


class ActiveRelease(Record):
    namespace: CatalogNamespace
    label: CatalogLabel
    release_id: CatalogReleaseId
    generation: int = Field(ge=1)
    updated_at: AwareDatetime


class CatalogSchemaStatus(Record):
    expected_version: Literal[1] = 1
    actual_version: Literal[1] = 1
    migration_sha256: str
    server_version: int = Field(ge=160000)
    schema_name: str
    compatible: Literal[True] = True


class CatalogMigration(Record):
    version: int = Field(ge=1)
    sha256: str


class CatalogSchemaStatusV2(Record):
    """New report type; the Phase 7 schema-status example remains readable."""

    record_type: Literal["catalog_schema_status_v2"] = "catalog_schema_status_v2"
    expected_version: Literal[2] = 2
    actual_version: Literal[2] = 2
    migrations: tuple[CatalogMigration, ...]
    server_version: int = Field(ge=160000)
    schema_name: str
    compatible: Literal[True] = True
