"""Additive serving records; existing corpus and job schemas remain unchanged."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import StringConstraints, model_validator

from wikivector.api.encoding import QueryExecutionProfile
from wikivector.catalog.records import CatalogRelease, validate_record_reference
from wikivector.config import require_embedding_compatibility
from wikivector.contracts import ArtifactRef, ContentRecord, Record
from wikivector.index.records import QdrantValidation


class ServingRelease(ContentRecord):
    record_type: Literal["serving_release"] = "serving_release"
    serving_release_id: Annotated[
        str, StringConstraints(pattern=r"^serving-release:v1:[0-9a-f]{64}$")
    ]
    release: CatalogRelease
    query_profile: QueryExecutionProfile
    validation: QdrantValidation
    validation_artifact: ArtifactRef
    _id_field = "serving_release_id"
    _id_kind = "serving-release"

    @model_validator(mode="after")
    def coherent_binding(self) -> Self:
        require_embedding_compatibility(
            self.release.embedding, self.query_profile.embedding, label="serving/query profile"
        )
        validation = self.validation
        if (
            validation.release_id != self.release.release_id
            or validation.embedding_space_id != self.release.embedding.embedding_space_id
            or validation.dimension != self.release.embedding.dimension
            or validation.source_rows != self.release.vector_rows
        ):
            raise ValueError("index validation does not match its committed corpus release")
        validate_record_reference(validation, self.validation_artifact)
        return self


class RegisteredServingRelease(Record):
    binding: ServingRelease
    artifact: ArtifactRef

    @model_validator(mode="after")
    def exact_reference(self) -> Self:
        validate_record_reference(self.binding, self.artifact)
        return self
