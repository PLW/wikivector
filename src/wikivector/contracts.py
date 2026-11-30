"""Versioned, immutable records exchanged by WikiVector pipeline stages.

These records perform no I/O and import no encoder or database client. JSON
readers use ``model_validate_json`` so arrays can become immutable tuples while
scalar validation remains strict. Spec identity properties are deliberately
ordinary properties: their values are not duplicated in the serialized spec.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Any, ClassVar, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

from wikivector import identity
from wikivector.filters import FilterSpec


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must contain a non-whitespace character")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise ValueError("must be valid Unicode without lone surrogates") from error
    return value


def _finite_score(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("cosine threshold must be a number, not a string or boolean")
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError as error:
        raise ValueError("cosine threshold must be finite") from error
    if not math.isfinite(number) or not -1.0 <= number <= 1.0:
        raise ValueError("cosine threshold must be finite and in [-1, 1]")
    return number


def _repository(value: str) -> str:
    _nonblank(value)
    if (
        ":" in value
        or "\\" in value
        or any(character.isspace() for character in value)
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or len(value.split("/")) > 2
    ):
        raise ValueError("must be a repository identifier, not a URL or filesystem path")
    return value


NonBlank = Annotated[str, Field(min_length=1), AfterValidator(_nonblank)]
Repository = Annotated[str, Field(min_length=1), AfterValidator(_repository)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PinnedRevision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
CosineScore = Annotated[
    float,
    BeforeValidator(_finite_score),
    Field(ge=-1.0, le=1.0, allow_inf_nan=False),
]
DocumentId = Annotated[str, StringConstraints(pattern=r"^document:v1:[0-9a-f]{64}$")]
RevisionId = Annotated[str, StringConstraints(pattern=r"^revision:v1:[0-9a-f]{64}$")]
CanonicalDocumentId = Annotated[
    str, StringConstraints(pattern=r"^canonical-document:v1:[0-9a-f]{64}$")
]
PassageId = Annotated[str, StringConstraints(pattern=r"^passage:v1:[0-9a-f]{64}$")]
SnapshotId = Annotated[str, StringConstraints(pattern=r"^snapshot:v1:[0-9a-f]{64}$")]
ParserSpecId = Annotated[str, StringConstraints(pattern=r"^parser-spec:v1:[0-9a-f]{64}$")]
ChunkingSpecId = Annotated[str, StringConstraints(pattern=r"^chunking-spec:v1:[0-9a-f]{64}$")]
EmbeddingSpaceId = Annotated[str, StringConstraints(pattern=r"^embedding-space:v1:[0-9a-f]{64}$")]
QuerySpecId = Annotated[str, StringConstraints(pattern=r"^query-spec:v1:[0-9a-f]{64}$")]
ResolvedQueryId = Annotated[str, StringConstraints(pattern=r"^resolved-query:v1:[0-9a-f]{64}$")]
StageReceiptId = Annotated[str, StringConstraints(pattern=r"^stage-receipt:v1:[0-9a-f]{64}$")]
ReleaseId = Annotated[str, StringConstraints(pattern=r"^release:v1:[0-9a-f]{64}$")]
ShardManifestId = Annotated[str, StringConstraints(pattern=r"^shard-manifest:v1:[0-9a-f]{64}$")]
_DERIVE_IDENTITY = object()


class Record(BaseModel):
    """Strict schema v1; tuple children make nested records immutable too."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        validate_default=True,
        revalidate_instances="always",
    )
    schema_version: Literal[1] = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def exact_schema_version(cls, value: object) -> object:
        if type(value) is not int or value != 1:
            raise ValueError("schema_version must be the integer 1")
        return value


class ContentRecord(Record):
    """Records with a content identity and a validated creation helper."""

    _id_field: ClassVar[str]
    _id_kind: ClassVar[str]

    def identity_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={self._id_field})

    @model_validator(mode="after")
    def check_content_identity(self, info: ValidationInfo) -> Self:
        if info.context is _DERIVE_IDENTITY:
            return self
        expected = identity.stable_id(self._id_kind, self.identity_payload())
        if getattr(self, self._id_field) != expected:
            raise ValueError(f"{self._id_field} does not match the record content")
        return self

    @classmethod
    def create(cls, **values: Any) -> Self:
        """Validate defaults and fields before deriving the content identity.

        The temporary valid-shaped identifier lets Pydantic validate the full
        object. Validation of the identity itself is deferred until the second
        pass; no invalid object is returned to callers.
        """
        if cls._id_field in values:
            raise ValueError(f"create derives {cls._id_field}; do not supply it")
        # Keep child/default validation active in the initial normal pass.
        temporary = f"{cls._id_kind}:v1:" + "0" * 64
        record = cls.model_validate({**values, cls._id_field: temporary}, context=_DERIVE_IDENTITY)
        payload = record.model_dump()
        payload[cls._id_field] = identity.stable_id(cls._id_kind, record.identity_payload())
        return cls.model_validate(payload)


class ArtifactRef(Record):
    """Content-addressed reference within a release, independent of its root URI."""

    path: NonBlank
    sha256: Sha256
    size_bytes: int = Field(ge=0)
    media_type: NonBlank = "application/octet-stream"

    @field_validator("path")
    @classmethod
    def safe_relative_path(cls, value: str) -> str:
        if (
            value.startswith("/")
            or "\\" in value
            or ":" in value
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or any(ord(character) < 32 for character in value)
        ):
            raise ValueError("artifact path must be a clean relative POSIX path")
        return value


class ShardReference(ArtifactRef):
    """Bind serialized manifest bytes and the identity of the parsed manifest."""

    shard_id: ShardManifestId
    media_type: Literal["application/json"] = "application/json"


class SourceSnapshot(ContentRecord):
    record_type: Literal["source_snapshot"] = "source_snapshot"
    snapshot_id: SnapshotId
    wiki: NonBlank
    name: NonBlank
    dump: ArtifactRef
    _id_field = "snapshot_id"
    _id_kind = "snapshot"


class SourceRevision(Record):
    record_type: Literal["source_revision"] = "source_revision"
    document_id: DocumentId
    revision_id: RevisionId
    wiki: NonBlank
    page_id: int = Field(gt=0)
    source_revision_id: int = Field(gt=0)
    content_sha256: Sha256
    timestamp: AwareDatetime
    source_url: NonBlank
    title: NonBlank
    language: NonBlank
    namespace: int = Field(ge=0, le=2**63 - 1)
    is_redirect: bool = False

    @field_validator("source_url")
    @classmethod
    def absolute_source_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("source_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ValueError("source_url must not contain credentials")
        return value

    @model_validator(mode="after")
    def check_source_identity(self) -> Self:
        expected_document = identity.document_id(self.wiki, self.page_id)
        if self.document_id != expected_document:
            raise ValueError("document_id does not match wiki and page_id")
        expected_revision = identity.revision_id(
            self.document_id, self.source_revision_id, self.content_sha256
        )
        if self.revision_id != expected_revision:
            raise ValueError("revision_id does not match the source revision")
        return self


class SnapshotMembership(Record):
    record_type: Literal["snapshot_membership"] = "snapshot_membership"
    snapshot_id: SnapshotId
    document_id: DocumentId
    revision_id: RevisionId


class ParserSpec(Record):
    implementation: NonBlank = "wikivector-wikitext"
    implementation_version: NonBlank = "1"
    preserve_math: bool = True
    strip_templates: bool = True
    text_normalization: Literal["unicode-nfc-lf", "verbatim"] = "unicode-nfc-lf"

    @property
    def parser_spec_id(self) -> str:
        return identity.stable_id("parser-spec", self.model_dump(mode="json"))


class ChunkingSpec(Record):
    implementation: NonBlank = "sliding-window"
    implementation_version: NonBlank = "1"
    unit: Literal["unicode-codepoints", "tokens"] = "unicode-codepoints"
    target_size: int = Field(default=1200, gt=0)
    overlap: int = Field(default=150, ge=0)
    respect_section_boundaries: bool = True
    tokenizer_repository: Repository | None = None
    tokenizer_revision: PinnedRevision | None = None

    @model_validator(mode="after")
    def check_chunking(self) -> Self:
        if self.overlap >= self.target_size:
            raise ValueError("overlap must be smaller than target_size")
        pinned = self.tokenizer_repository is not None and self.tokenizer_revision is not None
        if self.unit == "tokens" and not pinned:
            raise ValueError("token chunking requires a pinned tokenizer repository and revision")
        if self.unit != "tokens" and (
            self.tokenizer_repository is not None or self.tokenizer_revision is not None
        ):
            raise ValueError("codepoint chunking must not specify an unused tokenizer")
        return self

    @property
    def chunking_spec_id(self) -> str:
        return identity.stable_id("chunking-spec", self.model_dump(mode="json"))


class EmbeddingInputSpec(Record):
    implementation_version: NonBlank = "1"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    include_title: bool = False
    include_section_path: bool = False
    separator: str = "\n"
    max_tokens: int = Field(default=512, gt=0)
    truncation: Literal["right", "reject"] = "right"

    @field_validator("query_prefix", "passage_prefix", "separator")
    @classmethod
    def valid_unicode(cls, value: str) -> str:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ValueError("must be valid Unicode without lone surrogates") from error
        return value

    @property
    def input_spec_id(self) -> str:
        return identity.stable_id("input-spec", self.model_dump(mode="json"))


class EmbeddingSpec(Record):
    """Full compatibility boundary; device and batch size are execution details."""

    model_repository: Repository
    model_revision: PinnedRevision
    tokenizer_repository: Repository
    tokenizer_revision: PinnedRevision
    encoder_kind: Literal["huggingface", "test-fake"] = "huggingface"
    implementation_version: NonBlank = "wikivector.encoder.v1"
    dimension: int = Field(gt=0)
    pooling: Literal["mean", "cls", "last-token", "none"]
    normalize: Literal[True] = True
    compute_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    vector_dtype: Literal["float32", "float16"] = "float32"
    metric: Literal["cosine"] = "cosine"
    cosine_min: float = Field(default=-1.0, ge=-1.0, le=-1.0)
    cosine_max: float = Field(default=1.0, ge=1.0, le=1.0)
    input: EmbeddingInputSpec = EmbeddingInputSpec()

    @field_validator("normalize", mode="before")
    @classmethod
    def normalized_only(cls, value: object) -> object:
        if type(value) is not bool or value is not True:
            raise ValueError("schema v1 requires normalize=true")
        return value

    @field_validator("cosine_min", "cosine_max", mode="before")
    @classmethod
    def numeric_cosine_bounds(cls, value: object) -> float:
        return _finite_score(value)

    @model_validator(mode="after")
    def encoder_pooling(self) -> Self:
        if self.encoder_kind == "test-fake" and self.pooling != "none":
            raise ValueError("the deterministic test encoder requires pooling='none'")
        if self.encoder_kind == "huggingface" and self.pooling == "none":
            raise ValueError("a real encoder must declare its pooling operation")
        return self

    @property
    def embedding_space_id(self) -> str:
        return identity.stable_id("embedding-space", self.model_dump(mode="json"))


class CanonicalDocument(Record):
    record_type: Literal["canonical_document"] = "canonical_document"
    canonical_document_id: CanonicalDocumentId
    document_id: DocumentId
    revision_id: RevisionId
    parser_spec_id: ParserSpecId
    text: NonBlank
    text_sha256: Sha256
    title: NonBlank
    language: NonBlank
    namespace: int = Field(ge=0, le=2**63 - 1)
    is_redirect: bool = False
    categories: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def check_canonical_identity(self) -> Self:
        if self.text_sha256 != identity.sha256_text(self.text):
            raise ValueError("text_sha256 does not match canonical text")
        expected = identity.canonical_document_id(self.revision_id, self.parser_spec_id)
        if self.canonical_document_id != expected:
            raise ValueError("canonical_document_id does not match revision and parser")
        return self


class Passage(Record):
    record_type: Literal["passage"] = "passage"
    passage_id: PassageId
    canonical_document_id: CanonicalDocumentId
    document_id: DocumentId
    revision_id: RevisionId
    chunking_spec_id: ChunkingSpecId
    ordinal: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    text: NonBlank
    text_sha256: Sha256
    title: NonBlank
    language: NonBlank
    namespace: int = Field(ge=0, le=2**63 - 1)
    is_redirect: bool = False
    section_path: tuple[NonBlank, ...] = ()
    categories: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def check_passage_identity(self) -> Self:
        if self.char_end <= self.char_start or self.char_end - self.char_start != len(self.text):
            raise ValueError("passage span must equal text length in Unicode codepoints")
        if self.text_sha256 != identity.sha256_text(self.text):
            raise ValueError("text_sha256 does not match passage text")
        expected = identity.passage_id(
            self.canonical_document_id,
            self.chunking_spec_id,
            self.ordinal,
            self.char_start,
            self.char_end,
            self.text_sha256,
        )
        if self.passage_id != expected:
            raise ValueError("passage_id does not match its occurrence and chunking specification")
        return self

    def filter_metadata(self) -> dict[str, object]:
        """Flat Qdrant payload shared with the CPU predicate."""
        return {
            "document_id": self.document_id,
            "revision_id": self.revision_id,
            "passage_id": self.passage_id,
            "title": self.title,
            "language": self.language,
            "namespace": self.namespace,
            "is_redirect": self.is_redirect,
            "section_path": list(self.section_path),
            "categories": list(self.categories),
        }


def validate_document_source(document: CanonicalDocument, source: SourceRevision) -> None:
    """Check a loaded document against its source record, without fetching either."""
    for name in ("document_id", "revision_id", "title", "language", "namespace", "is_redirect"):
        if getattr(document, name) != getattr(source, name):
            raise ValueError(f"canonical document/source mismatch: {name}")


def validate_passage_document(passage: Passage, document: CanonicalDocument) -> None:
    """Verify linkage, inherited metadata and the exact canonical text slice."""
    for name in (
        "canonical_document_id",
        "document_id",
        "revision_id",
        "title",
        "language",
        "namespace",
        "is_redirect",
        "categories",
    ):
        if getattr(passage, name) != getattr(document, name):
            raise ValueError(f"passage/document mismatch: {name}")
    if passage.char_end > len(document.text):
        raise ValueError("passage extends beyond the canonical document")
    if document.text[passage.char_start : passage.char_end] != passage.text:
        raise ValueError("passage text does not match the canonical document slice")


class ShardManifest(ContentRecord):
    record_type: Literal["shard_manifest"] = "shard_manifest"
    shard_id: ShardManifestId
    kind: Literal["documents", "passages", "embeddings"]
    artifact: ArtifactRef
    row_count: int = Field(gt=0)
    embedding_space_id: EmbeddingSpaceId | None = None
    dimension: int | None = Field(default=None, gt=0)
    vector_dtype: Literal["float32", "float16"] | None = None
    passage_ids: ArtifactRef | None = None
    _id_field = "shard_id"
    _id_kind = "shard-manifest"

    @model_validator(mode="after")
    def vector_metadata(self) -> Self:
        vector_fields = (
            self.embedding_space_id,
            self.dimension,
            self.vector_dtype,
            self.passage_ids,
        )
        if self.kind == "embeddings" and any(value is None for value in vector_fields):
            raise ValueError("embedding shards require space, dimension, dtype and passage row IDs")
        if self.kind != "embeddings" and any(value is not None for value in vector_fields):
            raise ValueError("non-embedding shards must not declare vector metadata")
        return self


class ThresholdPolicyRef(Record):
    policy_id: NonBlank
    version: int = Field(ge=1)


class ThresholdPolicy(Record):
    policy_id: NonBlank
    version: int = Field(ge=1)
    embedding_space_id: EmbeddingSpaceId
    threshold: CosineScore

    @property
    def ref(self) -> ThresholdPolicyRef:
        return ThresholdPolicyRef(policy_id=self.policy_id, version=self.version)


class QueryPhrase(Record):
    phrase_id: NonBlank
    text: NonBlank
    threshold: CosineScore | None = None
    policy: ThresholdPolicyRef | None = None

    @model_validator(mode="after")
    def threshold_or_policy(self) -> Self:
        if (self.threshold is None) == (self.policy is None):
            raise ValueError(
                "each phrase requires exactly one explicit threshold or versioned policy"
            )
        return self


class QuerySpec(Record):
    record_type: Literal["query_spec"] = "query_spec"
    query_id: NonBlank
    embedding: EmbeddingSpec
    phrases: tuple[QueryPhrase, ...] = Field(min_length=1)
    filters: FilterSpec = FilterSpec()
    combination: Literal["any"] = "any"
    score_comparison: Literal["gte"] = "gte"

    @model_validator(mode="after")
    def unique_phrase_ids(self) -> Self:
        phrase_ids = [phrase.phrase_id for phrase in self.phrases]
        if len(phrase_ids) != len(set(phrase_ids)):
            raise ValueError("phrase IDs must be unique within a query")
        return self

    @property
    def embedding_space_id(self) -> str:
        return self.embedding.embedding_space_id

    @property
    def query_spec_id(self) -> str:
        return identity.stable_id("query-spec", self.model_dump(mode="json"))


class ResolvedThreshold(Record):
    phrase_id: NonBlank
    threshold: CosineScore
    policy: ThresholdPolicyRef | None = None


class ResolvedQuery(Record):
    record_type: Literal["resolved_query"] = "resolved_query"
    query: QuerySpec
    resolved_thresholds: tuple[ResolvedThreshold, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def thresholds_match_phrases(self) -> Self:
        if tuple(item.phrase_id for item in self.resolved_thresholds) != tuple(
            phrase.phrase_id for phrase in self.query.phrases
        ):
            raise ValueError("resolved thresholds must match query phrase IDs exactly and in order")
        for phrase, threshold in zip(self.query.phrases, self.resolved_thresholds, strict=True):
            if threshold.policy != phrase.policy:
                raise ValueError("resolved threshold policy reference differs from the query")
            if phrase.threshold is not None and threshold.threshold != phrase.threshold:
                raise ValueError("resolved explicit threshold differs from the query")
        return self

    @property
    def resolved_query_id(self) -> str:
        return identity.stable_id("resolved-query", self.model_dump(mode="json"))


class StageReceipt(ContentRecord):
    record_type: Literal["stage_receipt"] = "stage_receipt"
    receipt_id: StageReceiptId
    stage: Literal["ingest", "parse", "chunk", "embed", "select", "export"]
    implementation: NonBlank
    implementation_version: NonBlank
    configuration_sha256: Sha256
    inputs: tuple[ArtifactRef, ...] = Field(min_length=1)
    outputs: tuple[ArtifactRef, ...] = Field(min_length=1)
    _id_field = "receipt_id"
    _id_kind = "stage-receipt"


class Release(ContentRecord):
    record_type: Literal["release"] = "release"
    release_id: ReleaseId
    snapshot_ids: tuple[SnapshotId, ...] = Field(min_length=1)
    embedding: EmbeddingSpec
    canonical_shards: tuple[ShardReference, ...] = Field(
        min_length=1, description="References to documents/passages ShardManifest JSON files"
    )
    embedding_shards: tuple[ShardReference, ...] = Field(
        min_length=1, description="References to embeddings ShardManifest JSON files"
    )
    stage_receipt_ids: tuple[StageReceiptId, ...] = Field(min_length=1)
    _id_field = "release_id"
    _id_kind = "release"

    @model_validator(mode="after")
    def unique_members(self) -> Self:
        if len(self.snapshot_ids) != len(set(self.snapshot_ids)):
            raise ValueError("release snapshot IDs must be unique")
        if len(self.stage_receipt_ids) != len(set(self.stage_receipt_ids)):
            raise ValueError("release stage receipt IDs must be unique")
        paths = [item.path for item in (*self.canonical_shards, *self.embedding_shards)]
        if len(paths) != len(set(paths)):
            raise ValueError("release artifact paths must be unique")
        shard_ids = [item.shard_id for item in (*self.canonical_shards, *self.embedding_shards)]
        if len(shard_ids) != len(set(shard_ids)):
            raise ValueError("release shard IDs must be unique")
        return self

    @property
    def embedding_space_id(self) -> str:
        return self.embedding.embedding_space_id


def validate_release_shards(
    release: Release,
    canonical_shards: Sequence[ShardManifest],
    embedding_shards: Sequence[ShardManifest],
) -> None:
    """Validate metadata after manifest bytes have been verified against refs.

    Sequences follow the corresponding release reference order. This function
    does not fetch artifacts, verify serialized bytes, or inspect row IDs.
    Those are separate artifact/source responsibilities.
    """
    if len(canonical_shards) != len(release.canonical_shards):
        raise ValueError("canonical shard manifest count does not match release references")
    if len(embedding_shards) != len(release.embedding_shards):
        raise ValueError("embedding shard manifest count does not match release references")
    identifiers = [shard.shard_id for shard in (*canonical_shards, *embedding_shards)]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("release shard manifest IDs must be unique")
    if tuple(shard.shard_id for shard in canonical_shards) != tuple(
        reference.shard_id for reference in release.canonical_shards
    ):
        raise ValueError("canonical shard IDs do not match ordered release references")
    if tuple(shard.shard_id for shard in embedding_shards) != tuple(
        reference.shard_id for reference in release.embedding_shards
    ):
        raise ValueError("embedding shard IDs do not match ordered release references")
    if any(shard.kind not in {"documents", "passages"} for shard in canonical_shards):
        raise ValueError("canonical shards must contain documents or passages")
    passage_shards = [shard for shard in canonical_shards if shard.kind == "passages"]
    if not passage_shards:
        raise ValueError("release requires at least one passage shard")
    for shard in embedding_shards:
        if shard.kind != "embeddings":
            raise ValueError("embedding shard references must identify embedding manifests")
        if (
            shard.embedding_space_id != release.embedding_space_id
            or shard.dimension != release.embedding.dimension
            or shard.vector_dtype != release.embedding.vector_dtype
        ):
            raise ValueError("embedding shard space, dimension or dtype differs from release")
    if sum(shard.row_count for shard in embedding_shards) != sum(
        shard.row_count for shard in passage_shards
    ):
        raise ValueError("total embedding row count must equal total canonical passage row count")


class SelectionManifest(ContentRecord):
    record_type: Literal["selection_manifest"] = "selection_manifest"
    selection_id: Annotated[str, StringConstraints(pattern=r"^selection:v1:[0-9a-f]{64}$")]
    release_id: ReleaseId
    query_spec_id: QuerySpecId
    resolved_query_id: ResolvedQueryId
    embedding_space_id: EmbeddingSpaceId
    resolved_thresholds: tuple[ResolvedThreshold, ...] = Field(min_length=1)
    selection_mode: Literal["exact", "ann"]
    completeness: Literal["exhaustive-for-release", "candidate-only"]
    total_passages: int = Field(ge=0)
    scanned_passages: int = Field(ge=0)
    selected_passages: int = Field(ge=0)
    outputs: tuple[ArtifactRef, ...] = Field(min_length=1)
    _id_field = "selection_id"
    _id_kind = "selection"

    @model_validator(mode="after")
    def truthful_scope(self) -> Self:
        phrase_ids = [item.phrase_id for item in self.resolved_thresholds]
        if len(phrase_ids) != len(set(phrase_ids)):
            raise ValueError("resolved threshold phrase IDs must be unique")
        if not self.selected_passages <= self.scanned_passages <= self.total_passages:
            raise ValueError("counts must satisfy selected <= scanned <= total eligible passages")
        if self.selection_mode == "exact":
            if self.completeness != "exhaustive-for-release":
                raise ValueError("exact selections must declare exhaustive-for-release coverage")
            if self.scanned_passages != self.total_passages:
                raise ValueError("exhaustive selections must scan every eligible passage")
        elif self.completeness != "candidate-only":
            raise ValueError("ANN selection cannot claim exhaustive coverage")
        return self


def validate_selection_context(
    selection: SelectionManifest, release: Release, query: ResolvedQuery
) -> None:
    """Check persisted selection references against the records they identify."""
    if selection.release_id != release.release_id:
        raise ValueError("selection release does not match")
    if selection.query_spec_id != query.query.query_spec_id:
        raise ValueError("selection query specification does not match")
    if selection.resolved_query_id != query.resolved_query_id:
        raise ValueError("selection resolved query does not match")
    if not (
        selection.embedding_space_id == release.embedding_space_id == query.query.embedding_space_id
    ):
        raise ValueError("selection, release and query embedding spaces must match")
    if selection.resolved_thresholds != query.resolved_thresholds:
        raise ValueError("selection thresholds do not match the resolved query")
