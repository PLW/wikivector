"""Prepare immutable, threshold-free query banks and bind explicit cutoffs later.

CSV rows are independent queries; group IDs are reporting metadata. Preparation
uses only the supplied query encoder. Loading and binding never load a model or
encode passages. A manifest is published last, after all payloads are durable.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, TypeAdapter, model_validator

from wikivector.config import load_record, require_embedding_compatibility
from wikivector.contracts import (
    ArtifactRef,
    CosineScore,
    EmbeddingSpec,
    NonBlank,
    QueryPhrase,
    QuerySpec,
    Record,
    Sha256,
)
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, RenderedInput
from wikivector.embedding.tokenization import TokenizerSpec
from wikivector.identity import canonical_json, sha256_text, stable_id
from wikivector.protocols import VectorBatch, validate_encoder_output
from wikivector.resources import runtime_limits
from wikivector.selection.source import QueryVectorIds
from wikivector.storage.base import (
    ArtifactConflictError,
    IntegrityError,
    check_no_symlink_components,
    open_regular,
    publish_bytes,
)
from wikivector.storage.fs import FilesystemArtifactStore
from wikivector.storage.shards import read_embedding_shard

MANIFEST_NAME = "manifest.json"
MAX_PHRASES = 256
_COLUMNS = ("phrase_id", "group_id", "text")
_SCORE = TypeAdapter(CosineScore)


class QueryBankEncoder(Protocol):
    """The existing prepared-input E5 boundary; tests can supply a fake."""

    @property
    def specification(self) -> EmbeddingSpec: ...

    @property
    def builder(self) -> EmbeddingInputBuilder: ...

    def encode_prepared(self, inputs: Sequence[RenderedInput], /) -> VectorBatch: ...


class BankPhrase(Record):
    phrase_id: NonBlank
    group_id: NonBlank
    text: NonBlank


class PreparedBankPhrase(BankPhrase):
    text_sha256: Sha256
    rendered_sha256: Sha256
    token_count: int = Field(ge=1)

    @model_validator(mode="after")
    def text_identity(self) -> Self:
        if sha256_text(self.text) != self.text_sha256:
            raise ValueError("prepared phrase text differs from its SHA-256")
        return self


class PreparedQueryBank(Record):
    record_type: Literal["prepared_query_bank"] = "prepared_query_bank"
    implementation_version: Literal["wikivector.campaign-queries.v1"] = (
        "wikivector.campaign-queries.v1"
    )
    embedding: EmbeddingSpec
    input_policy: InputPolicy
    tokenizer_spec: TokenizerSpec
    phrases: tuple[PreparedBankPhrase, ...] = Field(min_length=1, max_length=MAX_PHRASES)
    bank: ArtifactRef
    vectors: ArtifactRef
    vector_ids: ArtifactRef

    @model_validator(mode="after")
    def complete_binding(self) -> Self:
        if len(self.phrase_ids) != len(set(self.phrase_ids)):
            raise ValueError("query bank phrase IDs must be unique")
        if self.embedding.vector_dtype != "float32":
            raise ValueError("prepared query banks require float32 vectors")
        if self.input_policy.specification != self.embedding.input:
            raise ValueError("query bank input policy differs from its embedding space")
        if (
            self.tokenizer_spec.repository != self.embedding.tokenizer_repository
            or self.tokenizer_spec.revision != self.embedding.tokenizer_revision
            or self.input_policy.max_tokens > self.tokenizer_spec.model_max_length
        ):
            raise ValueError("query bank tokenizer differs from its embedding space or capacity")
        for phrase in self.phrases:
            rendered = self.input_policy.query_prefix + phrase.text
            if sha256_text(rendered) != phrase.rendered_sha256:
                raise ValueError("prepared phrase rendered text differs from its SHA-256")
            if phrase.token_count > self.input_policy.max_tokens:
                raise ValueError("prepared phrase exceeds the declared query token limit")
        for ref, path, media in (
            (self.bank, "query-bank.csv", "text/csv"),
            (self.vectors, "query-vectors.npy", "application/x-npy"),
            (self.vector_ids, "query-vector-ids.json", "application/json"),
        ):
            if ref.path != path or ref.media_type != media:
                raise ValueError("query bank payload has an unexpected path or media type")
        return self

    @property
    def phrase_ids(self) -> tuple[str, ...]:
        return tuple(item.phrase_id for item in self.phrases)

    @property
    def bank_id(self) -> str:
        """Logical text/group/order identity, independent of thresholds and encoder."""
        return stable_id(
            "query-bank",
            [
                {"phrase_id": item.phrase_id, "group_id": item.group_id, "text": item.text}
                for item in self.phrases
            ],
        )

    @property
    def prepared_id(self) -> str:
        return stable_id("prepared-query-bank", self.model_dump(mode="json"))


class _Thresholds(Record):
    default: CosineScore | None = None
    groups: dict[NonBlank, CosineScore] = Field(default_factory=dict)
    phrases: dict[NonBlank, CosineScore] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def supplied_default_is_numeric(cls, value: object) -> object:
        if isinstance(value, dict) and "default" in value and value["default"] is None:
            raise ValueError("an explicit default threshold must be a finite number")
        return value


def _record_bytes(record: Record) -> bytes:
    return (canonical_json(record.model_dump(mode="json")) + "\n").encode("utf-8")


def _read_bytes(path: Path, limit: int) -> bytes:
    with open_regular(path) as stream:
        if os.fstat(stream.fileno()).st_size > limit:
            raise ValueError("query bank input exceeds its configured byte limit")
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("query bank input exceeds its configured byte limit")
    return payload


def _parse_bank(raw: bytes) -> tuple[BankPhrase, ...]:
    try:
        return _parse_bank_rows(raw)
    except csv.Error as error:
        raise ValueError(f"malformed query bank CSV: {error}") from error


def _parse_bank_rows(raw: bytes) -> tuple[BankPhrase, ...]:
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(reader, None) != list(_COLUMNS):
        raise ValueError("query bank CSV requires exactly phrase_id,group_id,text columns in order")
    phrases: list[BankPhrase] = []
    for row in reader:
        if len(row) != len(_COLUMNS):
            raise ValueError(f"query bank CSV row {reader.line_num} must have exactly three cells")
        phrases.append(BankPhrase(phrase_id=row[0], group_id=row[1], text=row[2]))
        if len(phrases) > MAX_PHRASES:
            raise ValueError(f"query bank cannot contain more than {MAX_PHRASES} phrases")
    if not phrases:
        raise ValueError("query bank must contain at least one phrase")
    if len({item.phrase_id for item in phrases}) != len(phrases):
        raise ValueError("query bank phrase IDs must be unique")
    return tuple(phrases)


def prepare_query_bank(bank: Path, output: Path, *, encoder: QueryBankEncoder) -> PreparedQueryBank:
    """Encode each CSV row once and publish a verified, threshold-free bundle.

    A completed identical output is verified and reused without encoder calls.
    Conflicting or incomplete outputs are rejected instead of overwritten.
    Invalid banks and overlong queries fail before inference or output creation.
    """
    limits = runtime_limits()
    bank = Path(os.path.abspath(bank))
    output = Path(os.path.abspath(output))
    check_no_symlink_components(output)
    if bank.is_relative_to(output):
        raise ValueError("source query bank must be outside its prepared output directory")
    raw = _read_bytes(bank, limits.configuration_json_bytes)
    phrases = _parse_bank(raw)
    specification = EmbeddingSpec.model_validate(encoder.specification)
    if specification.vector_dtype != "float32":
        raise ValueError("prepared query banks require float32 vectors")
    builder = encoder.builder
    builder.validate_encoder(specification)
    rendered = tuple(builder.render_query(item.text) for item in phrases)
    prepared_phrases = tuple(
        PreparedBankPhrase(
            phrase_id=phrase.phrase_id,
            group_id=phrase.group_id,
            text=phrase.text,
            text_sha256=sha256_text(phrase.text),
            rendered_sha256=sha256_text(prepared.text),
            token_count=prepared.token_count,
        )
        for phrase, prepared in zip(phrases, rendered, strict=True)
    )
    if output.exists():
        if not (output / MANIFEST_NAME).is_file():
            raise ArtifactConflictError("prepared query output is incomplete; choose a fresh path")
        existing, _ = load_prepared_bank(output)
        require_embedding_compatibility(existing.embedding, specification, label="prepared/encoder")
        if (
            existing.bank.sha256 != hashlib.sha256(raw).hexdigest()
            or existing.input_policy != builder.policy
            or existing.tokenizer_spec != builder.tokenizer_spec
            or existing.phrases != prepared_phrases
        ):
            raise ArtifactConflictError("prepared output already binds a different query bank")
        return existing
    vectors = validate_encoder_output(
        encoder.encode_prepared(rendered), specification=specification, expected_rows=len(phrases)
    )
    require_embedding_compatibility(encoder.specification, specification, label="query encoder")
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(vectors, dtype="<f4", order="C"), allow_pickle=False)
    payload = buffer.getvalue()
    if len(payload) > limits.query_vectors_bytes:
        raise ValueError("query vector array exceeds the configured query_vectors_bytes limit")
    ids = QueryVectorIds(embedding=specification, phrase_ids=tuple(p.phrase_id for p in phrases))
    # Payload publication supplies no-replace writes and fsync. Only the final
    # manifest accepts the completed bundle; an orphan payload is not completion.
    store = FilesystemArtifactStore(output)
    bank_ref = publish_bytes(store, raw, path="query-bank.csv", media_type="text/csv")
    vector_ref = publish_bytes(
        store, payload, path="query-vectors.npy", media_type="application/x-npy"
    )
    ids_ref = publish_bytes(store, _record_bytes(ids), path="query-vector-ids.json")
    manifest = PreparedQueryBank(
        embedding=specification,
        input_policy=builder.policy,
        tokenizer_spec=builder.tokenizer_spec,
        phrases=prepared_phrases,
        bank=bank_ref,
        vectors=vector_ref,
        vector_ids=ids_ref,
    )
    publish_bytes(store, _record_bytes(manifest), path=MANIFEST_NAME)
    verified, _ = load_prepared_bank(output)
    return verified


def load_prepared_bank(output: Path) -> tuple[PreparedQueryBank, npt.NDArray[np.float32]]:
    """Verify text/order/policy and every payload; return read-only query vectors."""
    output = Path(os.path.abspath(output))
    check_no_symlink_components(output)
    if not output.is_dir():
        raise ValueError("prepared query directory does not exist")
    limits = runtime_limits()
    manifest_path = output / MANIFEST_NAME
    check_no_symlink_components(manifest_path)
    manifest = load_record(manifest_path, PreparedQueryBank, max_bytes=limits.artifact_json_bytes)
    store = FilesystemArtifactStore(output)
    raw = store.read_bytes(manifest.bank, max_bytes=limits.configuration_json_bytes)
    phrases = _parse_bank(raw)
    expected = tuple(
        BankPhrase(phrase_id=p.phrase_id, group_id=p.group_id, text=p.text)
        for p in manifest.phrases
    )
    if phrases != expected:
        raise IntegrityError("prepared manifest text/group/order differs from its query bank")
    ids_path = store.verified_path(manifest.vector_ids)
    ids = load_record(ids_path, QueryVectorIds, max_bytes=limits.artifact_json_bytes)
    require_embedding_compatibility(ids.embedding, manifest.embedding, label="query IDs/manifest")
    if ids.phrase_ids != manifest.phrase_ids:
        raise IntegrityError("prepared vector IDs differ from exact query bank row order")
    if manifest.vectors.size_bytes > limits.query_vectors_bytes:
        raise ValueError("prepared vectors exceed the configured query_vectors_bytes limit")
    vectors = read_embedding_shard(
        store.verified_path(manifest.vectors),
        specification=manifest.embedding,
        expected_rows=len(manifest.phrases),
        artifact=manifest.vectors,
    )
    return manifest, vectors


def bind_query(
    prepared: PreparedQueryBank,
    *,
    threshold: float | None = None,
    thresholds: Path | None = None,
) -> QuerySpec:
    """Bind exactly one explicit threshold source without changing prepared bytes.

    JSON has optional ``default``, ``groups`` and ``phrases`` mappings. Precedence
    is phrase > group > default. Every supplied value must be a finite cosine
    threshold; unknown IDs and unresolved phrases fail even if a default exists.
    """
    prepared = PreparedQueryBank.model_validate(prepared)
    if (threshold is None) == (thresholds is None):
        raise ValueError("supply exactly one common threshold or thresholds JSON file")
    values: list[float] = []
    if thresholds is None:
        common = _SCORE.validate_python(threshold)
        values = [common] * len(prepared.phrases)
    else:
        check_no_symlink_components(thresholds)
        overrides = load_record(thresholds, _Thresholds)
        unknown_phrases = set(overrides.phrases) - set(prepared.phrase_ids)
        unknown_groups = set(overrides.groups) - {item.group_id for item in prepared.phrases}
        if unknown_phrases or unknown_groups:
            raise ValueError(
                f"thresholds contain unknown phrase IDs {sorted(unknown_phrases)} "
                f"or group IDs {sorted(unknown_groups)}"
            )
        for phrase in prepared.phrases:
            value = overrides.phrases.get(
                phrase.phrase_id, overrides.groups.get(phrase.group_id, overrides.default)
            )
            if value is None:
                raise ValueError(f"no threshold supplied for phrase {phrase.phrase_id!r}")
            values.append(value)
    return QuerySpec(
        query_id=prepared.bank_id,
        embedding=prepared.embedding,
        phrases=tuple(
            QueryPhrase(phrase_id=item.phrase_id, text=item.text, threshold=value)
            for item, value in zip(prepared.phrases, values, strict=True)
        ),
    )
