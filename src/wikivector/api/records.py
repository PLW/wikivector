"""Strict HTTP inputs; no caller may choose a different server namespace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Self

from pydantic import Field, model_validator

from wikivector.contracts import NonBlank, QuerySpec, Record
from wikivector.jobs.records import JobOptions, ReleaseSelector


def _bounded_query(query: QuerySpec) -> None:
    if len(query.phrases) > 256:
        raise ValueError(
            "HTTP queries support at most 256 phrases; split larger requests explicitly"
        )
    if any(len(phrase.text) > 16_384 for phrase in query.phrases):
        raise ValueError("HTTP query phrase exceeds 16384 characters; split it explicitly")
    if len(query.filters.all) > 64:
        raise ValueError("HTTP queries support at most 64 filter clauses")


class SearchRequest(Record):
    query: QuerySpec
    # Omitted/null means the server's configured active label. A literal
    # "default" here would silently ignore deployments using another label.
    release: ReleaseSelector | None = None
    candidate_limit_per_phrase: int = Field(default=100, ge=1, le=1000)
    result_limit: int = Field(default=20, ge=1, le=1000)
    hnsw_ef: int = Field(default=128, ge=16, le=4096)

    @model_validator(mode="after")
    def bounded_query(self) -> Self:
        _bounded_query(self.query)
        return self


class SelectionCreateRequest(Record):
    query: QuerySpec
    release: ReleaseSelector | None = None
    idempotency_key: NonBlank = Field(max_length=256)
    options: JobOptions = JobOptions()

    @model_validator(mode="after")
    def bounded_request(self) -> Self:
        _bounded_query(self.query)
        if any(ord(char) < 32 or ord(char) == 127 for char in self.idempotency_key):
            raise ValueError("idempotency key must not contain control characters")
        return self


@dataclass(frozen=True)
class ExportDownload:
    """Verified bytes of one committed export part, selected by numeric part."""

    data: bytes
    media_type: Literal[
        "application/x-ndjson", "application/vnd.apache.parquet", "application/x-parquet"
    ]
    filename: str

    def __post_init__(self) -> None:
        if type(self.data) is not bytes:
            raise ValueError("export download data must be verified bytes")
        if self.media_type not in {
            "application/x-ndjson",
            "application/vnd.apache.parquet",
            "application/x-parquet",
        }:
            raise ValueError("unsupported export download media type")
        if (
            not self.filename
            or any(
                character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
                for character in self.filename
            )
            or self.filename.startswith(".")
        ):
            raise ValueError("download filename must be a safe ASCII basename")
