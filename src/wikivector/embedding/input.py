"""One versioned renderer shared by chunking and future encoder adapters.

Only metadata may be shortened. Passage and query content is preserved exactly,
and the complete rendered string is tokenized again with special tokens before
it is admitted. Token counts are deliberately never assumed to be additive.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from wikivector.contracts import EmbeddingInputSpec, EmbeddingSpec, Record
from wikivector.embedding.tokenization import (
    TokenizationError,
    Tokenizer,
    TokenizerSpec,
    tokenizer_specification,
    validate_offsets,
    validate_token_ids,
)
from wikivector.identity import stable_id, validate_identifier


def _unicode(value: str) -> str:
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise ValueError(
            "input text must contain Unicode scalar values, not lone surrogates"
        ) from error
    return value


class InputPolicy(Record):
    """The entire rendering policy, separately versioned from Phase 1 records.

    Metadata includes its labels and trailing separator, but excludes the role
    prefix. Its budget is enforced using the same tokenizer as the content.
    The algorithm takes a Unicode prefix ending at a token offset and rechecks
    it with the trailing separator; it never decodes token IDs into source text.
    """

    implementation_version: Literal["wikivector.input.v2"] = "wikivector.input.v2"
    metadata_policy: Literal["unicode-token-prefix.v1"] = "unicode-token-prefix.v1"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    include_title: bool = True
    include_section_path: bool = True
    title_label: str = "Title: "
    section_label: str = "Section: "
    section_separator: str = " > "
    separator: str = "\n"
    metadata_max_tokens: int = Field(default=96, ge=0)
    max_tokens: int = Field(default=512, gt=0, le=2**31 - 1)
    truncation: Literal["reject"] = "reject"

    @field_validator(
        "query_prefix",
        "passage_prefix",
        "title_label",
        "section_label",
        "section_separator",
        "separator",
    )
    @classmethod
    def unicode_strings(cls, value: str) -> str:
        return _unicode(value)

    @model_validator(mode="after")
    def metadata_budget_fits_policy(self) -> Self:
        if self.metadata_max_tokens > self.max_tokens:
            raise ValueError("metadata_max_tokens cannot exceed max_tokens")
        return self

    @property
    def policy_id(self) -> str:
        return stable_id("input-policy", self.model_dump(mode="json"))

    @property
    def specification(self) -> EmbeddingInputSpec:
        """Bind all policy choices without changing the frozen Phase 1 schema."""
        return EmbeddingInputSpec(
            implementation_version=f"{self.implementation_version}:{self.policy_id}",
            query_prefix=self.query_prefix,
            passage_prefix=self.passage_prefix,
            include_title=self.include_title,
            include_section_path=self.include_section_path,
            separator=self.separator,
            max_tokens=self.max_tokens,
            truncation=self.truncation,
        )


class RenderedInput(Record):
    """Exact prepared text and its tokenizer audit, ready for an encoder."""

    role: Literal["query", "passage"]
    text: str
    content: str
    title: str
    section_path: tuple[str, ...]
    metadata: str
    metadata_truncated: bool
    input_ids: tuple[int, ...]
    content_tokens: int = Field(ge=0)
    metadata_tokens: int = Field(ge=0)
    token_count: int = Field(ge=0)
    special_tokens: int = Field(ge=0)
    input_spec_id: str
    policy_id: str
    tokenizer_spec: TokenizerSpec

    @field_validator("text", "content", "title", "metadata")
    @classmethod
    def unicode_strings(cls, value: str) -> str:
        return _unicode(value)

    @field_validator("section_path")
    @classmethod
    def unicode_path(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            _unicode(item)
        return value

    @field_validator("input_ids")
    @classmethod
    def valid_ids(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        return validate_token_ids(value)

    @field_validator("input_spec_id")
    @classmethod
    def valid_spec_id(cls, value: str) -> str:
        return validate_identifier(value, "input-spec")

    @field_validator("policy_id")
    @classmethod
    def valid_policy_id(cls, value: str) -> str:
        return validate_identifier(value, "input-policy")

    @model_validator(mode="after")
    def consistent_counts(self) -> Self:
        if not self.content.strip():
            raise ValueError("embedding content must not be empty or whitespace-only")
        if self.token_count != len(self.input_ids):
            raise ValueError("token_count does not match input_ids")
        if self.special_tokens > self.token_count:
            raise ValueError("special_tokens exceeds the complete token count")
        if self.token_count > self.tokenizer_spec.model_max_length:
            raise ValueError("prepared input exceeds the tokenizer/model capacity")
        if self.role == "query" and (self.title or self.section_path or self.metadata):
            raise ValueError("query inputs do not have article metadata")
        return self

    @property
    def attention_mask(self) -> tuple[int, ...]:
        """There is no padding at this boundary."""
        return (1,) * self.token_count

    @property
    def tokenizer_spec_id(self) -> str:
        return self.tokenizer_spec.tokenizer_spec_id


class InputTooLongError(ValueError):
    """A complete input does not fit; no content has been silently removed."""

    def __init__(self, *, role: Literal["query", "passage"], actual: int, maximum: int):
        self.role = role
        self.actual = actual
        self.maximum = maximum
        advice = (
            "Split query phrases explicitly and submit them separately."
            if role == "query"
            else "Rechunk the passage using the shared input builder."
        )
        super().__init__(
            f"Complete {role} input uses {actual} tokens including prefixes and special tokens; "
            f"the limit is {maximum}. {advice}"
        )


class EmbeddingInputBuilder:
    """Construct and verify inputs using a single declared tokenizer space."""

    def __init__(self, tokenizer: Tokenizer, policy: InputPolicy | None = None):
        self._tokenizer = tokenizer
        self._policy = InputPolicy.model_validate(policy if policy is not None else InputPolicy())
        self._tokenizer_spec = tokenizer_specification(tokenizer)
        if self.policy.max_tokens > self.tokenizer_spec.model_max_length:
            raise ValueError("input policy max_tokens exceeds the tokenizer/model capacity")

    @property
    def tokenizer(self) -> Tokenizer:
        return self._tokenizer

    @property
    def policy(self) -> InputPolicy:
        return self._policy

    @property
    def tokenizer_spec(self) -> TokenizerSpec:
        return self._tokenizer_spec

    @property
    def specification(self) -> EmbeddingInputSpec:
        return self.policy.specification

    def _tokens(self, text: str, *, special: bool = False) -> tuple[int, ...]:
        return validate_token_ids(self.tokenizer.encode(text, add_special_tokens=special))

    def _metadata(self, title: str, section_path: tuple[str, ...]) -> tuple[str, bool]:
        fields = []
        if self.policy.include_title and title:
            fields.append(self.policy.title_label + title)
        if self.policy.include_section_path and section_path:
            fields.append(
                self.policy.section_label + self.policy.section_separator.join(section_path)
            )
        if not fields:
            return "", False
        body = self.policy.separator.join(fields)
        full = body + self.policy.separator
        if len(self._tokens(full)) <= self.policy.metadata_max_tokens:
            return full, False
        if not self.policy.metadata_max_tokens:
            return "", True
        offsets = validate_offsets(full, self.tokenizer.offsets(full))
        if len(offsets) != len(self._tokens(full)):
            raise TokenizationError("tokenizer offsets and non-special token IDs disagree")
        # Token ends are Unicode indices into the original formatted metadata.
        # Recheck each candidate because adding the trailing separator can
        # change token boundaries. No monotonic/additive count assumption.
        ends = sorted(
            {min(end, len(body)) for _, end in offsets[: self.policy.metadata_max_tokens]},
            reverse=True,
        )
        for end in ends:
            prefix = body[:end].rstrip()
            if not prefix:
                continue
            candidate = prefix + self.policy.separator
            if len(self._tokens(candidate)) <= self.policy.metadata_max_tokens:
                return candidate, True
        return "", True

    def _render(
        self,
        text: str,
        *,
        role: Literal["query", "passage"],
        title: str,
        section_path: tuple[str, ...],
    ) -> RenderedInput:
        if tokenizer_specification(self.tokenizer) != self.tokenizer_spec:
            raise TokenizationError("tokenizer identity or capacity changed after builder creation")
        if type(text) is not str or not text.strip():
            raise ValueError("embedding content must be a nonempty string")
        _unicode(text)
        if type(title) is not str:
            raise ValueError("title must be a string")
        _unicode(title)
        if type(section_path) is not tuple or any(type(item) is not str for item in section_path):
            raise ValueError("section_path must be an immutable tuple of strings")
        for item in section_path:
            _unicode(item)
        metadata, metadata_truncated = (
            self._metadata(title, section_path) if role == "passage" else ("", False)
        )
        prefix = self.policy.query_prefix if role == "query" else self.policy.passage_prefix
        full = prefix + metadata + text
        full_ids = self._tokens(full, special=True)
        if len(full_ids) > self.policy.max_tokens:
            raise InputTooLongError(role=role, actual=len(full_ids), maximum=self.policy.max_tokens)
        special_count = len(full_ids) - len(self._tokens(full))
        if special_count < 0:
            raise TokenizationError("adding special tokens unexpectedly shortened the input")
        return RenderedInput(
            role=role,
            text=full,
            content=text,
            title=title,
            section_path=section_path,
            metadata=metadata,
            metadata_truncated=metadata_truncated,
            input_ids=full_ids,
            content_tokens=len(self._tokens(text)),
            metadata_tokens=len(self._tokens(metadata)),
            token_count=len(full_ids),
            special_tokens=special_count,
            input_spec_id=self.specification.input_spec_id,
            policy_id=self.policy.policy_id,
            tokenizer_spec=self.tokenizer_spec,
        )

    def render_passage(
        self, text: str, *, title: str, section_path: tuple[str, ...] = ()
    ) -> RenderedInput:
        return self._render(text, role="passage", title=title, section_path=section_path)

    def render_query(self, text: str) -> RenderedInput:
        return self._render(text, role="query", title="", section_path=())

    def validate_prepared(self, prepared: RenderedInput) -> RenderedInput:
        """Recheck cached input bytes/counts without prepending another prefix.

        Future encoders consume the returned ``input_ids`` directly or encode
        its exact ``text`` without truncation. They must not call render_query
        or render_passage on the already rendered text.
        """
        expected = self._render(
            prepared.content,
            role=prepared.role,
            title=prepared.title,
            section_path=prepared.section_path,
        )
        if prepared != expected:
            raise ValueError("prepared input does not match this input policy and tokenizer")
        return expected

    def validate_encoder(self, specification: EmbeddingSpec) -> None:
        """Reject an encoder whose advertised input or tokenizer is different."""
        if specification.input != self.specification:
            raise ValueError("encoder input specification does not match the shared input builder")
        if (
            specification.tokenizer_repository != self.tokenizer_spec.repository
            or specification.tokenizer_revision != self.tokenizer_spec.revision
        ):
            raise ValueError(
                "encoder tokenizer repository/revision does not match the input builder"
            )
