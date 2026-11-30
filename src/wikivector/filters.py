"""Versioned, deliberately small metadata filters shared by CPU and Qdrant.

Qdrant receives ordinary REST JSON; importing this module does not import its
client or contact a service. The supported language is an AND of exact equality
and inclusion conditions over a fixed flat metadata field registry.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

type MetadataField = Literal[
    "document_id",
    "revision_id",
    "passage_id",
    "language",
    "namespace",
    "title",
    "section_path",
    "categories",
    "is_redirect",
]
type FilterValue = str | int | bool

FIELD_TYPES: Mapping[MetadataField, type[str] | type[int] | type[bool]] = MappingProxyType(
    {
        "document_id": str,
        "revision_id": str,
        "passage_id": str,
        "language": str,
        "namespace": int,
        "title": str,
        "section_path": str,
        "categories": str,
        "is_redirect": bool,
    }
)


class _FilterModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )


def _validate_value(field: MetadataField, value: object) -> None:
    expected = FIELD_TYPES[field]
    if type(value) is not expected:
        raise ValueError(f"{field} requires {expected.__name__} values without coercion")
    if isinstance(value, int) and not isinstance(value, bool) and not -(2**63) <= value < 2**63:
        raise ValueError("integer filter values must fit Qdrant's signed 64-bit range")
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("filter strings must be valid UTF-8") from error


class EqFilter(_FilterModel):
    op: Literal["eq"]
    field: MetadataField
    value: FilterValue

    @model_validator(mode="after")
    def valid_value(self) -> Self:
        _validate_value(self.field, self.value)
        return self


class InFilter(_FilterModel):
    op: Literal["in"]
    field: MetadataField
    values: tuple[str | int, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_values(self) -> Self:
        if FIELD_TYPES[self.field] is bool:
            raise ValueError("boolean inclusion is unsupported; use an eq condition")
        for value in self.values:
            _validate_value(self.field, value)
        return self


type FilterClause = Annotated[EqFilter | InFilter, Field(discriminator="op")]


class FilterSpec(_FilterModel):
    """All clauses must match. An empty tuple is the explicit match-all filter."""

    schema_version: Literal[1] = 1
    all: tuple[FilterClause, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def integer_schema_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value


def _same_value(actual: object, expected: FilterValue) -> bool:
    # bool is an int subclass in Python; Qdrant treats them as different types.
    return type(actual) is type(expected) and actual == expected


def _matches_clause(clause: EqFilter | InFilter, metadata: Mapping[str, object]) -> bool:
    stored = metadata.get(clause.field)
    candidates = stored if isinstance(stored, (list, tuple)) else (stored,)
    expected = (clause.value,) if isinstance(clause, EqFilter) else clause.values
    return any(_same_value(actual, value) for actual in candidates for value in expected)


def matches_filter(spec: FilterSpec, metadata: Mapping[str, object]) -> bool:
    """Evaluate exact, typed scalar-or-array matches over flat metadata.

    Missing, null, empty arrays and incompatible types do not match a clause.
    Strings are case-sensitive; no whitespace or Unicode normalization occurs.
    Array elements are independent candidates, not a nested-path traversal.
    """
    return all(_matches_clause(clause, metadata) for clause in spec.all)


def to_qdrant_filter(spec: FilterSpec) -> dict[str, object]:
    """Return the REST filter object, ready to place under a request's filter key."""
    if not spec.all:
        return {}
    conditions: list[dict[str, object]] = []
    for clause in spec.all:
        match = (
            {"value": clause.value}
            if isinstance(clause, EqFilter)
            else {"any": list(clause.values)}
        )
        conditions.append({"key": clause.field, "match": match})
    return {"must": conditions}
