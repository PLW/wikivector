"""Token-bounded passage windows with executable canonical/source provenance.

The target counts content tokens, while admission always checks the complete
shared embedding input. Sentence and token boundaries are proposals, never a
claim that token counts are additive or monotone. Every eligible character is
covered; a budget that cannot admit progress raises rather than dropping text.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal, Self

from pydantic import Field, model_validator

from wikivector.contracts import (
    ChunkingSpec,
    NonBlank,
    Passage,
    PassageId,
    Record,
    validate_passage_document,
)
from wikivector.embedding.input import (
    EmbeddingInputBuilder,
    InputPolicy,
    InputTooLongError,
    RenderedInput,
)
from wikivector.embedding.tokenization import (
    TokenizationError,
    TokenizerSpec,
    validate_offsets,
)
from wikivector.identity import config_hash, passage_id, sha256_text
from wikivector.source.records import (
    CanonicalBlock,
    CanonicalSpan,
    Exclusion,
    ParsedDocument,
    SourceSpan,
    validate_traceability,
)

# This deliberately small, deterministic sentence rule is part of the policy
# identity. It is not a linguistic sentence segmenter. Paragraph/block ends
# are also eligible boundaries; retained whitespace belongs to a window.
_SENTENCE_END = re.compile(r"[.!?。！？][\"'”’»\])}]*\s+|\n{2,}")


class ChunkingError(ValueError):
    """A document cannot be covered under the declared chunk/input policies."""


class ChunkingPolicy(Record):
    algorithm: Literal["sentence-token-windows.v1"] = "sentence-token-windows.v1"
    target_tokens: int = Field(default=384, gt=0)
    overlap_tokens: int = Field(default=48, ge=0)
    respect_section_boundaries: Literal[True] = True

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        return self


def declared_chunking_spec(
    policy: ChunkingPolicy, input_policy: InputPolicy, tokenizer_spec: TokenizerSpec
) -> ChunkingSpec:
    """Reconstruct a declared identity binding without loading a tokenizer."""
    policy = ChunkingPolicy.model_validate(policy)
    input_policy = InputPolicy.model_validate(input_policy)
    tokenizer_spec = TokenizerSpec.model_validate(tokenizer_spec)
    if input_policy.max_tokens > tokenizer_spec.model_max_length:
        raise ValueError("input capacity exceeds the declared tokenizer capacity")
    binding = config_hash(
        {
            "chunking_policy": policy.model_dump(mode="json"),
            "input_policy": input_policy.model_dump(mode="json"),
            "input_specification": input_policy.specification.model_dump(mode="json"),
            "tokenizer": tokenizer_spec.model_dump(mode="json"),
        }
    )
    return ChunkingSpec(
        implementation="wikivector-sentence-token-windows",
        implementation_version=f"{policy.algorithm}:{binding}",
        unit="tokens",
        target_size=policy.target_tokens,
        overlap=policy.overlap_tokens,
        respect_section_boundaries=True,
        tokenizer_repository=tokenizer_spec.repository,
        tokenizer_revision=tokenizer_spec.revision,
    )


def effective_chunking_spec(
    builder: EmbeddingInputBuilder, policy: ChunkingPolicy | None = None
) -> ChunkingSpec:
    """Bind the chunk algorithm to the input policy and actual tokenizer space.

    The frozen Phase 1 ChunkingSpec is unchanged. Its implementation version
    carries the additional binding so changing metadata, prefixes or capacity
    changes occurrence IDs even when the resulting text happens to be equal.
    """
    actual = ChunkingPolicy.model_validate(policy if policy is not None else ChunkingPolicy())
    return declared_chunking_spec(actual, builder.policy, builder.tokenizer_spec)


class BlockFragment(Record):
    """A canonical intersection and its originating raw block references.

    Raw source spans reconstruct the source block, not a character-aligned
    translation of the canonical fragment. Wikitext cleaning is not bijective.
    """

    block_id: NonBlank
    span: CanonicalSpan
    source_spans: tuple[SourceSpan, ...] = Field(min_length=1)


class TraceablePassage(Record):
    passage: Passage
    source_url: NonBlank
    embedding_input: RenderedInput
    block_fragments: tuple[BlockFragment, ...] = Field(min_length=1)
    previous_passage_id: PassageId | None = None
    next_passage_id: PassageId | None = None
    overlap_with_previous_tokens: int = Field(default=0, ge=0)
    quality_flags: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def check_input(self) -> Self:
        prepared = self.embedding_input
        if prepared.role != "passage" or prepared.content != self.passage.text:
            raise ValueError("prepared passage content/role does not match the passage")
        if (
            prepared.title != self.passage.title
            or prepared.section_path != self.passage.section_path
        ):
            raise ValueError(
                "prepared input must retain the complete passage title and section path"
            )
        if len(set(self.quality_flags)) != len(self.quality_flags):
            raise ValueError("passage quality flags must be unique")
        return self


class ChunkedDocument(Record):
    record_type: Literal["chunked_document"] = "chunked_document"
    parsed_document: ParsedDocument
    chunking_policy: ChunkingPolicy
    chunking_spec: ChunkingSpec
    input_policy: InputPolicy
    tokenizer_spec: TokenizerSpec
    passages: tuple[TraceablePassage, ...]

    @model_validator(mode="after")
    def check_traceability(self) -> Self:
        validate_chunked_document(self)
        return self

    @property
    def covered_block_ids(self) -> tuple[str, ...]:
        return tuple(block.block_id for block in self.parsed_document.blocks if block.eligible)

    @property
    def exclusions(self) -> tuple[Exclusion, ...]:
        return self.parsed_document.exclusions


@dataclass(frozen=True)
class _Run:
    blocks: tuple[CanonicalBlock, ...]

    @property
    def start(self) -> int:
        return self.blocks[0].span.start

    @property
    def end(self) -> int:
        return self.blocks[-1].span.end

    @property
    def section_path(self) -> tuple[str, ...]:
        return self.blocks[0].section_path


def _eligible_runs(blocks: tuple[CanonicalBlock, ...]) -> tuple[_Run, ...]:
    runs: list[_Run] = []
    pending: list[CanonicalBlock] = []
    for block in blocks:
        if pending and (not block.eligible or pending[-1].section_id != block.section_id):
            runs.append(_Run(tuple(pending)))
            pending = []
        if block.eligible:
            pending.append(block)
    if pending:
        runs.append(_Run(tuple(pending)))
    return tuple(runs)


def _intersections(
    blocks: tuple[CanonicalBlock, ...], block_ends: tuple[int, ...], start: int, end: int
) -> tuple[CanonicalBlock, ...]:
    index = bisect_right(block_ends, start)
    found = []
    while index < len(blocks) and blocks[index].span.start < end:
        found.append(blocks[index])
        index += 1
    return tuple(found)


def _fragments(
    blocks: tuple[CanonicalBlock, ...], text: str, start: int, end: int
) -> tuple[BlockFragment, ...]:
    fragments = []
    for block in blocks:
        left, right = max(start, block.span.start), min(end, block.span.end)
        if left < right:
            fragments.append(
                BlockFragment(
                    block_id=block.block_id,
                    span=CanonicalSpan(start=left, end=right, text=text[left:right]),
                    source_spans=block.source_spans,
                )
            )
    return tuple(fragments)


def validate_chunked_document(
    result: ChunkedDocument, builder: EmbeddingInputBuilder | None = None
) -> None:
    """Check linkage, exact spans, neighbors and complete eligible-block coverage.

    Without a tokenizer this checks the persisted structural evidence. Passing
    the declared builder additionally re-tokenizes every full prepared input
    and verifies the actual overlap count. Neither mode downloads anything.
    """
    parsed = result.parsed_document
    validate_traceability(parsed)
    expected_spec = declared_chunking_spec(
        result.chunking_policy, result.input_policy, result.tokenizer_spec
    )
    if result.chunking_spec != expected_spec:
        raise ValueError(
            "chunking specification is not bound to the declared input/tokenizer policy"
        )
    if result.input_policy.max_tokens > result.tokenizer_spec.model_max_length:
        raise ValueError("input capacity exceeds the declared tokenizer capacity")
    if builder is not None and (
        builder.policy != result.input_policy or builder.tokenizer_spec != result.tokenizer_spec
    ):
        raise ValueError("validation builder does not match the declared input/tokenizer policy")

    runs = _eligible_runs(parsed.blocks)
    run_for_block = {block.block_id: run for run in runs for block in run.blocks}
    coverage: dict[str, list[tuple[int, int]]] = {key: [] for key in run_for_block}
    document = parsed.document
    if document is None:
        if result.passages:
            raise ValueError("an empty canonical document cannot have passages")
        return
    block_ends = tuple(block.span.end for block in parsed.blocks)
    previous: TraceablePassage | None = None
    for index, traced in enumerate(result.passages):
        passage, prepared = traced.passage, traced.embedding_input
        validate_passage_document(passage, document)
        if passage.ordinal != index or passage.chunking_spec_id != expected_spec.chunking_spec_id:
            raise ValueError("passage ordinal or chunking specification mismatch")
        if traced.source_url != parsed.source.source_url:
            raise ValueError("passage source URL does not match its revision")
        before = previous.passage.passage_id if previous is not None else None
        after = (
            result.passages[index + 1].passage.passage_id
            if index + 1 < len(result.passages)
            else None
        )
        if traced.previous_passage_id != before or traced.next_passage_id != after:
            raise ValueError("passage neighbor links are not reciprocal and ordered")
        if previous is not None and (
            passage.char_start <= previous.passage.char_start
            or passage.char_end <= previous.passage.char_end
        ):
            raise ValueError("passages must make strict forward progress")

        blocks = _intersections(parsed.blocks, block_ends, passage.char_start, passage.char_end)
        if not blocks or any(not block.eligible for block in blocks):
            raise ValueError("a passage must contain eligible blocks and no excluded blocks")
        run = run_for_block[blocks[0].block_id]
        if (
            any(run_for_block[block.block_id] is not run for block in blocks)
            or passage.char_start < run.start
            or passage.char_end > run.end
            or passage.section_path != run.section_path
        ):
            raise ValueError("passage crosses an excluded block or a section boundary")
        expected_fragments = _fragments(blocks, document.text, passage.char_start, passage.char_end)
        if traced.block_fragments != expected_fragments:
            raise ValueError(
                "block fragments must be exact canonical intersections and raw references"
            )
        for fragment in traced.block_fragments:
            coverage[fragment.block_id].append((fragment.span.start, fragment.span.end))

        policy = result.input_policy
        if (
            prepared.input_spec_id != policy.specification.input_spec_id
            or prepared.policy_id != policy.policy_id
            or prepared.tokenizer_spec != result.tokenizer_spec
        ):
            raise ValueError(
                "prepared input specification does not match the chunking input policy"
            )
        if prepared.text != policy.passage_prefix + prepared.metadata + passage.text:
            raise ValueError(
                "prepared input must contain one added role prefix and unchanged content"
            )
        if prepared.token_count > policy.max_tokens:
            raise ValueError("prepared passage exceeds its full input token limit")
        if prepared.metadata_tokens > policy.metadata_max_tokens:
            raise ValueError("prepared metadata exceeds its declared token budget")
        if prepared.content_tokens > result.chunking_policy.target_tokens:
            raise ValueError("prepared passage exceeds the content token target")
        overlap_text = (
            document.text[passage.char_start : previous.passage.char_end]
            if previous is not None and passage.char_start < previous.passage.char_end
            else ""
        )
        if not overlap_text and traced.overlap_with_previous_tokens != 0:
            raise ValueError("disjoint passages must have zero overlap tokens")
        if traced.overlap_with_previous_tokens > result.chunking_policy.overlap_tokens:
            raise ValueError("passage overlap exceeds its declared target")
        if builder is not None:
            builder.validate_prepared(prepared)
            if len(builder.tokenizer.encode(overlap_text)) != traced.overlap_with_previous_tokens:
                raise ValueError("recorded overlap token count does not match the actual overlap")
        previous = traced

    for block in parsed.blocks:
        if not block.eligible:
            continue
        frontier = block.span.start
        for start, end in sorted(coverage[block.block_id]):
            if start > frontier:
                raise ValueError("eligible canonical block contains an uncovered span")
            frontier = max(frontier, end)
        if frontier != block.span.end:
            raise ValueError("eligible canonical block is not completely covered")


@dataclass(frozen=True)
class _Window:
    start: int
    end: int
    prepared: RenderedInput
    flags: tuple[str, ...]


def _extend_whitespace(text: str, end: int) -> int:
    while end < len(text) and text[end].isspace():
        end += 1
    return end


def _pick_window(
    text: str,
    start: int,
    frontier: int,
    token_ends: tuple[int, ...],
    sentence_ends: tuple[int, ...],
    builder: EmbeddingInputBuilder,
    title: str,
    section_path: tuple[str, ...],
    policy: ChunkingPolicy,
) -> _Window:
    first_token = bisect_right(token_ends, start)
    last_token = first_token + policy.target_tokens - 1
    proposed = len(text) if last_token >= len(token_ends) else token_ends[last_token]
    proposed = _extend_whitespace(text, proposed)
    tried: set[int] = set()

    def admit(
        end: int, *, codepoint_fallback: bool = False, expanded_search: bool = False
    ) -> _Window | None:
        if end in tried or end <= frontier or end <= start:
            return None
        tried.add(end)
        content = text[start:end]
        if not content.strip():
            return None
        if expanded_search and len(builder.tokenizer.encode(content)) > policy.target_tokens:
            # Large exceptional candidates often exceed the content budget;
            # avoid rendering their metadata/full input in that case. This is
            # a measurement of this candidate, not a bound on other lengths.
            return None
        try:
            prepared = builder.render_passage(content, title=title, section_path=section_path)
        except InputTooLongError:
            return None
        if prepared.content_tokens > policy.target_tokens:
            return None
        flags = []
        boundary_index = bisect_left(sentence_ends, end)
        if end < len(text) and (
            boundary_index == len(sentence_ends) or sentence_ends[boundary_index] != end
        ):
            flags.append("sentence_split")
        if codepoint_fallback:
            flags.append("codepoint_boundary_fallback")
        if expanded_search:
            flags.append("nonmonotone_window_fallback")
        if prepared.metadata_truncated:
            flags.append("metadata_truncated")
        return _Window(start, end, prepared, tuple(flags))

    # Prefer complete remaining content, then descending sentence/block ends.
    # Every candidate is measured independently; no binary-search assumption.
    if proposed == len(text) and (window := admit(proposed)) is not None:
        return window
    lo, hi = bisect_right(sentence_ends, frontier), bisect_right(sentence_ends, proposed)
    for end in reversed(sentence_ends[lo:hi]):
        if (window := admit(end)) is not None:
            return window
    if (window := admit(proposed)) is not None:
        return window
    lo, hi = bisect_right(token_ends, frontier), bisect_right(token_ends, proposed)
    for end in reversed(token_ends[lo:hi]):
        if (window := admit(_extend_whitespace(text, end))) is not None:
            return window
        # Whitespace can itself consume tokens, so test the exact boundary too.
        if (window := admit(end)) is not None:
            return window
    # A boundary inside a long token may be the only admissible Unicode slice.
    # This is explicit and audited, and never decodes/replaces the source text.
    for end in range(proposed, frontier, -1):
        if (window := admit(end, codepoint_fallback=True)) is not None:
            return window
    # Global token offsets do not bound the tokens in a newly sliced input.
    # A later endpoint can merge pieces (including with the role prefix) and
    # fit even when every shorter candidate fails. Only on that exceptional
    # path, examine every remaining Unicode endpoint, longest first. Character
    # endpoints, rather than only global token ends, are necessary here.
    #
    # This is local progress recovery, not global partition backtracking. It
    # can tokenize O(R**2) characters over O(R) candidates in an adversarial
    # remaining run of R characters; ordinary admitted windows do no extra
    # work. The explicit flag makes this exceptional path auditable.
    for end in range(len(text), max(proposed, frontier), -1):
        token_index = bisect_left(token_ends, end)
        inside_token = token_index == len(token_ends) or token_ends[token_index] != end
        if (
            window := admit(end, codepoint_fallback=inside_token, expanded_search=True)
        ) is not None:
            return window
    raise ChunkingError(
        "No nonempty passage can make progress within the declared content/full-input budgets "
        f"at canonical run offset {frontier}. Increase the input capacity or reduce metadata."
    )


def _next_start(
    text: str,
    window: _Window,
    sentence_ends: tuple[int, ...],
    builder: EmbeddingInputBuilder,
    overlap_tokens: int,
) -> tuple[int, tuple[str, ...]]:
    if not overlap_tokens:
        return window.end, ()
    lo, hi = bisect_right(sentence_ends, window.start), bisect_left(sentence_ends, window.end)
    choices = []
    for start in sentence_ends[lo:hi]:
        suffix = text[start : window.end]
        count = len(builder.tokenizer.encode(suffix))
        if suffix.strip() and 0 < count <= overlap_tokens:
            choices.append((-count, start))
    if choices:
        return min(choices)[1], ()

    content = text[window.start : window.end]
    offsets = validate_offsets(content, builder.tokenizer.offsets(content))
    # The approximation is only a proposal; verify every retained suffix.
    first = max(0, len(offsets) - overlap_tokens)
    for offset, _ in offsets[first:]:
        start = window.start + offset
        suffix = text[start : window.end]
        if start <= window.start or not suffix.strip():
            continue
        if len(builder.tokenizer.encode(suffix)) <= overlap_tokens:
            return start, ("overlap_token_fallback",)
    return window.end, ("overlap_unavailable",)


def chunk_document(
    parsed: ParsedDocument,
    builder: EmbeddingInputBuilder,
    policy: ChunkingPolicy | None = None,
) -> ChunkedDocument:
    """Cover eligible canonical blocks with deterministic, traceable passages."""
    parsed = ParsedDocument.model_validate(parsed)
    actual_policy = ChunkingPolicy.model_validate(
        policy if policy is not None else ChunkingPolicy()
    )
    specification = effective_chunking_spec(builder, actual_policy)
    document = parsed.document
    windows: list[tuple[_Window, tuple[str, ...]]] = []
    if document is not None:
        # Repeated candidate/overlap strings and article metadata share exact
        # tokenization only within this document. Candidate order and admission
        # rules remain unchanged; subsequent encoder/audit checks are independent.
        builder = builder.for_operation()
        for run in _eligible_runs(parsed.blocks):
            text = document.text[run.start : run.end]
            offsets = validate_offsets(text, builder.tokenizer.offsets(text))
            if len(offsets) != len(builder.tokenizer.encode(text)):
                raise TokenizationError("tokenizer offsets and non-special token IDs disagree")
            # Some real normalizers omit combining marks/whitespace from token
            # offsets. Attach that intervening source text to the preceding
            # token; offsets are cut hints, never a reconstruction mechanism.
            token_ends = tuple(
                max(end, offsets[index + 1][0]) if index + 1 < len(offsets) else len(text)
                for index, (_, end) in enumerate(offsets)
            )
            boundaries = {match.end() for match in _SENTENCE_END.finditer(text)}
            boundaries.update(block.span.end - run.start for block in run.blocks)
            sentence_ends = tuple(sorted(boundaries))
            run_block_ends = tuple(block.span.end for block in run.blocks)
            start = frontier = 0
            pending_flags: tuple[str, ...] = ()
            while frontier < len(text):
                try:
                    window = _pick_window(
                        text,
                        start,
                        frontier,
                        token_ends,
                        sentence_ends,
                        builder,
                        document.title,
                        run.section_path,
                        actual_policy,
                    )
                except ChunkingError:
                    if start == frontier:
                        raise
                    start = frontier
                    pending_flags += ("overlap_reduced_for_progress",)
                    window = _pick_window(
                        text,
                        start,
                        frontier,
                        token_ends,
                        sentence_ends,
                        builder,
                        document.title,
                        run.section_path,
                        actual_policy,
                    )
                flags = set(window.flags + pending_flags)
                for block in _intersections(
                    run.blocks, run_block_ends, run.start + window.start, run.start + window.end
                ):
                    if block.kind in {"math", "table-row", "list-item", "definition", "raw"} and (
                        block.span.start < run.start + window.start < block.span.end
                        or block.span.start < run.start + window.end < block.span.end
                    ):
                        flags.add("split_atomic_block")
                windows.append(
                    (
                        _Window(
                            run.start + window.start,
                            run.start + window.end,
                            window.prepared,
                            tuple(sorted(flags)),
                        ),
                        run.section_path,
                    )
                )
                frontier = window.end
                if frontier == len(text):
                    break
                start, pending_flags = _next_start(
                    text, window, sentence_ends, builder, actual_policy.overlap_tokens
                )

    records: list[Passage] = []
    if document is not None:
        for ordinal, (window, section_path) in enumerate(windows):
            content = document.text[window.start : window.end]
            digest = sha256_text(content)
            records.append(
                Passage(
                    passage_id=passage_id(
                        document.canonical_document_id,
                        specification.chunking_spec_id,
                        ordinal,
                        window.start,
                        window.end,
                        digest,
                    ),
                    canonical_document_id=document.canonical_document_id,
                    document_id=document.document_id,
                    revision_id=document.revision_id,
                    chunking_spec_id=specification.chunking_spec_id,
                    ordinal=ordinal,
                    char_start=window.start,
                    char_end=window.end,
                    text=content,
                    text_sha256=digest,
                    title=document.title,
                    language=document.language,
                    namespace=document.namespace,
                    is_redirect=document.is_redirect,
                    section_path=section_path,
                    categories=document.categories,
                )
            )
    traced = []
    block_ends = tuple(block.span.end for block in parsed.blocks)
    for index, (record, (window, _)) in enumerate(zip(records, windows, strict=True)):
        assert document is not None
        overlap = (
            document.text[record.char_start : records[index - 1].char_end]
            if index and record.char_start < records[index - 1].char_end
            else ""
        )
        touched = _intersections(parsed.blocks, block_ends, record.char_start, record.char_end)
        traced.append(
            TraceablePassage(
                passage=record,
                source_url=parsed.source.source_url,
                embedding_input=window.prepared,
                block_fragments=_fragments(
                    touched, document.text, record.char_start, record.char_end
                ),
                previous_passage_id=records[index - 1].passage_id if index else None,
                next_passage_id=records[index + 1].passage_id if index + 1 < len(records) else None,
                overlap_with_previous_tokens=len(builder.tokenizer.encode(overlap)),
                quality_flags=window.flags,
            )
        )
    return ChunkedDocument(
        parsed_document=parsed,
        chunking_policy=actual_policy,
        chunking_spec=specification,
        input_policy=builder.policy,
        tokenizer_spec=builder.tokenizer_spec,
        passages=tuple(traced),
    )
