"""Chunking mechanics and traceability, without semantic-model assumptions."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from tests.tokenization_fakes import BoundaryTokenizer, CodepointTokenizer
from wikivector.contracts import SnapshotMembership, SourceRevision
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.embedding.tokenization import TokenizationError
from wikivector.identity import document_id, revision_id, sha256_text, stable_id
from wikivector.protocols import SourceItem
from wikivector.source.chunk import (
    ChunkedDocument,
    ChunkingError,
    ChunkingPolicy,
    chunk_document,
    declared_chunking_spec,
    effective_chunking_spec,
    validate_chunked_document,
)
from wikivector.source.parse import parse_source
from wikivector.source.records import ParsedDocument


@dataclass(frozen=True)
class WordTokenizer:
    """One token per non-whitespace group: only an offline plumbing oracle."""

    repository: str = "wikivector/test-words"
    revision: str = "3" * 40
    model_max_length: int = 512

    def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
        ids = tuple(
            int.from_bytes(hashlib.sha256(match.group().encode()).digest()[:4], "big") + 3
            for match in re.finditer(r"\S+", text)
        )
        return (1, *ids, 2) if add_special_tokens else ids

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
        return tuple(match.span() for match in re.finditer(r"\S+", text))


def _parsed(
    text: str, *, title: str = "Example", page: int = 42, revision: int = 7
) -> ParsedDocument:
    document = document_id("enwiki", page)
    digest = sha256_text(text)
    source = SourceRevision(
        document_id=document,
        revision_id=revision_id(document, revision, digest),
        wiki="enwiki",
        page_id=page,
        source_revision_id=revision,
        content_sha256=digest,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        source_url=f"https://en.wikipedia.org/w/index.php?oldid={revision}",
        title=title,
        language="en",
        namespace=0,
    )
    return parse_source(SourceItem(revision=source, text=text))


def _builder(max_tokens: int = 512) -> EmbeddingInputBuilder:
    return EmbeddingInputBuilder(
        CodepointTokenizer(),
        InputPolicy(
            passage_prefix="",
            query_prefix="",
            include_title=False,
            include_section_path=False,
            metadata_max_tokens=0,
            max_tokens=max_tokens,
        ),
    )


def _assert_coverage(result: ChunkedDocument) -> None:
    parsed = result.parsed_document
    if parsed.document is None:
        assert result.passages == ()
        return
    # This intentionally uses an independent character-set oracle, not the
    # production interval sweep. The tiny fixtures make it inexpensive.
    covered = set()
    for traced in result.passages:
        passage = traced.passage
        assert parsed.document.text[passage.char_start : passage.char_end] == passage.text
        covered.update(range(passage.char_start, passage.char_end))
        for fragment in traced.block_fragments:
            assert (
                parsed.document.text[fragment.span.start : fragment.span.end] == fragment.span.text
            )
            for raw in fragment.source_spans:
                assert parsed.raw_text[raw.start : raw.end] == raw.text
    for block in parsed.blocks:
        positions = set(range(block.span.start, block.span.end))
        if block.eligible:
            assert positions <= covered
        else:
            assert positions.isdisjoint(covered)


def test_defaults_bind_real_input_policy_and_tokenizer_identity() -> None:
    builder = EmbeddingInputBuilder(WordTokenizer())
    spec = effective_chunking_spec(builder)
    assert spec.unit == "tokens"
    assert spec.target_size == 384
    assert spec.overlap == 48
    assert spec.respect_section_boundaries is True
    assert spec.tokenizer_repository == builder.tokenizer.repository
    assert spec.tokenizer_revision == builder.tokenizer.revision
    assert spec == effective_chunking_spec(builder, ChunkingPolicy())
    assert spec == declared_chunking_spec(ChunkingPolicy(), builder.policy, builder.tokenizer_spec)


def test_short_definitions_are_retained_with_source_url_and_exact_input() -> None:
    parsed = _parsed("A tensor is a multidimensional array.", title="Tensor")
    builder = EmbeddingInputBuilder(WordTokenizer())
    result = chunk_document(parsed, builder)
    assert len(result.passages) == 1
    traced = result.passages[0]
    assert traced.passage.text == "A tensor is a multidimensional array."
    assert traced.source_url == "https://en.wikipedia.org/w/index.php?oldid=7"
    assert traced.embedding_input.title == "Tensor"
    assert (
        traced.embedding_input.text
        == "passage: Title: Tensor\nA tensor is a multidimensional array."
    )
    assert traced.previous_passage_id is None
    assert traced.next_passage_id is None
    _assert_coverage(result)
    validate_chunked_document(result, builder)


@pytest.mark.parametrize("text", ["", " \n\t", "<!-- comment only -->", "== Heading only =="])
def test_empty_and_all_excluded_documents_produce_no_passages(text: str) -> None:
    parsed = _parsed(text)
    result = chunk_document(parsed, _builder())
    assert result.passages == ()
    assert result.exclusions == parsed.exclusions
    _assert_coverage(result)


def test_sections_and_excluded_headings_remain_explicit_boundaries() -> None:
    parsed = _parsed(
        "Lead definition.\n\n== Model ==\nUseful model text.\n\n== Harbor ==\nUnrelated ships."
    )
    result = chunk_document(parsed, EmbeddingInputBuilder(WordTokenizer()))
    assert [item.passage.section_path for item in result.passages] == [(), ("Model",), ("Harbor",)]
    assert [item.passage.text for item in result.passages] == [
        "Lead definition.",
        "Useful model text.",
        "Unrelated ships.",
    ]
    assert sum(item.reason == "structural-heading" for item in result.exclusions) == 2
    assert all(item.overlap_with_previous_tokens == 0 for item in result.passages)
    _assert_coverage(result)


def test_default_target_and_sentence_aligned_overlap_have_exact_word_counts() -> None:
    # Each sentence has twelve tokens, so 384/48 admit 32/4 whole sentences.
    sentences = [f"s{i} one two three four five six seven eight nine ten end." for i in range(100)]
    builder = EmbeddingInputBuilder(WordTokenizer())
    result = chunk_document(_parsed(" ".join(sentences)), builder)
    assert len(result.passages) == 4
    assert result.passages[0].embedding_input.content_tokens == 384
    assert all(item.overlap_with_previous_tokens == 48 for item in result.passages[1:])
    assert result.passages[1].passage.text.startswith("s28 ")
    assert all("sentence_split" not in item.quality_flags for item in result.passages)
    assert all("overlap_token_fallback" not in item.quality_flags for item in result.passages)
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_pinned_token_memoization_preserves_every_chunk_record(tmp_path, monkeypatch) -> None:
    from tests.unit.test_tokenization import _cache, _load

    _cache(tmp_path)
    builder = EmbeddingInputBuilder(_load(tmp_path), InputPolicy(metadata_max_tokens=12))
    parsed = _parsed(
        "a café β. " * 80 + "\n\n== Other section ==\n" + "β café a. " * 60,
        title="a " * 30,
    )
    policy = ChunkingPolicy(target_tokens=32, overlap_tokens=8)
    scoped = chunk_document(parsed, builder, policy)
    monkeypatch.setattr(EmbeddingInputBuilder, "for_operation", lambda self: self)
    independent = chunk_document(parsed, builder, policy)
    assert scoped.model_dump_json() == independent.model_dump_json()
    validate_chunked_document(scoped, builder)
    _assert_coverage(scoped)


def test_long_unpunctuated_material_uses_flagged_fallback_without_losing_unicode() -> None:
    text = "λ界🙂é " * 140
    parsed = _parsed(text)
    builder = _builder(128)
    result = chunk_document(parsed, builder, ChunkingPolicy(target_tokens=64, overlap_tokens=8))
    assert len(result.passages) > 5
    assert all(item.embedding_input.content_tokens <= 64 for item in result.passages)
    assert any("sentence_split" in item.quality_flags for item in result.passages)
    assert any("overlap_token_fallback" in item.quality_flags for item in result.passages)
    assert any("🙂" in item.passage.text for item in result.passages)
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_internal_whitespace_and_canonical_paragraph_separators_are_not_dropped() -> None:
    parsed = _parsed(
        "alpha  beta gamma delta epsilon.\n\nsecond paragraph with   spacing.\n\nω τέλος."
    )
    result = chunk_document(
        parsed, _builder(36), ChunkingPolicy(target_tokens=23, overlap_tokens=5)
    )
    _assert_coverage(result)
    assert any("  " in item.passage.text for item in result.passages)
    assert result.covered_block_ids == tuple(
        block.block_id for block in parsed.blocks if block.eligible
    )


def test_neighbor_links_are_reciprocal_across_sections() -> None:
    parsed = _parsed("A " * 150 + "\n\n== Second ==\n" + "B " * 150)
    result = chunk_document(
        parsed, _builder(48), ChunkingPolicy(target_tokens=32, overlap_tokens=8)
    )
    ids = [item.passage.passage_id for item in result.passages]
    assert len(ids) > 5
    for index, item in enumerate(result.passages):
        assert item.passage.ordinal == index
        assert item.previous_passage_id == (ids[index - 1] if index else None)
        assert item.next_passage_id == (ids[index + 1] if index + 1 < len(ids) else None)
    first_in_second = next(
        item for item in result.passages if item.passage.section_path == ("Second",)
    )
    assert first_in_second.overlap_with_previous_tokens == 0
    _assert_coverage(result)


def test_full_input_limit_rechunks_and_preserves_the_complete_metadata() -> None:
    parsed = _parsed("Alpha beta gamma delta epsilon zeta.", title="A title that cannot all fit")
    builder = EmbeddingInputBuilder(
        CodepointTokenizer(), InputPolicy(max_tokens=24, metadata_max_tokens=6)
    )
    result = chunk_document(parsed, builder, ChunkingPolicy(target_tokens=20, overlap_tokens=4))
    assert len(result.passages) > 1
    for item in result.passages:
        prepared = item.embedding_input
        assert prepared.token_count <= 24
        assert prepared.content_tokens <= 7  # nine role + six metadata + two specials
        assert prepared.title == parsed.source.title
        assert prepared.metadata_tokens <= 6
        assert prepared.metadata_truncated
        assert "metadata_truncated" in item.quality_flags
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_nonadditive_prefix_boundary_uses_the_complete_measured_input() -> None:
    builder = EmbeddingInputBuilder(
        BoundaryTokenizer(),
        InputPolicy(
            passage_prefix="a",
            include_title=False,
            include_section_path=False,
            metadata_max_tokens=0,
            max_tokens=5,
        ),
    )
    result = chunk_document(
        _parsed("bcdxyz"), builder, ChunkingPolicy(target_tokens=3, overlap_tokens=0)
    )
    first = result.passages[0].embedding_input
    assert first.content == "bcd"
    assert first.token_count == 5
    assert len(builder.tokenizer.encode("a")) + first.content_tokens + first.special_tokens == 6
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_longer_candidate_can_fit_when_a_shorter_candidate_does_not() -> None:
    class NonmonotoneTokenizer(CodepointTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
            if text == "pabcd":
                return (1, 1000, 2) if add_special_tokens else (1000,)
            return super().encode(text, add_special_tokens=add_special_tokens)

        def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
            return ((0, 5),) if text == "pabcd" else super().offsets(text)

    builder = EmbeddingInputBuilder(
        NonmonotoneTokenizer(),
        InputPolicy(
            passage_prefix="p",
            include_title=False,
            include_section_path=False,
            metadata_max_tokens=0,
            max_tokens=5,
        ),
    )
    assert len(builder.tokenizer.encode("pabc", add_special_tokens=True)) > 5
    result = chunk_document(
        _parsed("abcdefgh"), builder, ChunkingPolicy(target_tokens=4, overlap_tokens=0)
    )
    assert result.passages[0].passage.text == "abcd"
    assert result.passages[0].embedding_input.token_count == 3
    _assert_coverage(result)
    validate_chunked_document(result, builder)


@pytest.mark.parametrize("wide_global_token", [False, True])
def test_candidate_beyond_global_token_proposal_can_recover_local_progress(
    wide_global_token: bool,
) -> None:
    # Both variants are valid tokenizer protocols. The second additionally
    # requires a later Unicode endpoint that is not a global token boundary.
    class NonmonotoneTokenizer(CodepointTokenizer):
        merged = (
            frozenset({"abc", "defgh", "pabc", "pdefgh"})
            if wide_global_token
            else frozenset({"abc", "def", "gh", "pabc", "pdef", "pgh"})
        )

        def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
            if text in self.merged:
                ids = (1000,)
            elif wide_global_token and text == "abcdefgh":
                ids = (2000, 2001, 2002)
            else:
                ids = super().encode(text)
            return (1, *ids, 2) if add_special_tokens else ids

        def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
            if text in self.merged:
                return ((0, len(text)),)
            if wide_global_token and text == "abcdefgh":
                return ((0, 1), (1, 2), (2, 8))
            return super().offsets(text)

    tokenizer = NonmonotoneTokenizer(repository="wikivector/nonmonotone-window", revision="e" * 40)
    builder = EmbeddingInputBuilder(
        tokenizer,
        InputPolicy(
            passage_prefix="p",
            include_title=False,
            include_section_path=False,
            metadata_max_tokens=0,
            max_tokens=3,
        ),
    )
    expected = ["abc", "defgh"] if wide_global_token else ["abc", "def", "gh"]
    for content in expected:
        prepared = builder.render_passage(content, title="Example")
        assert (prepared.content_tokens, prepared.token_count) == (1, 3)
    result = chunk_document(
        _parsed("abcdefgh"), builder, ChunkingPolicy(target_tokens=2, overlap_tokens=0)
    )
    assert [item.passage.text for item in result.passages] == expected
    assert "nonmonotone_window_fallback" in result.passages[0].quality_flags
    if wide_global_token:
        assert 3 not in {end for _, end in tokenizer.offsets("abcdefgh")}
        assert "codepoint_boundary_fallback" in result.passages[0].quality_flags
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_codepoint_fallback_is_explicit_when_prefix_changes_a_whole_token() -> None:
    class WholeTokenTokenizer(CodepointTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
            if text == "abcdefghij":
                return (1, 1000, 2) if add_special_tokens else (1000,)
            return super().encode(text, add_special_tokens=add_special_tokens)

        def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
            return ((0, 10),) if text == "abcdefghij" else super().offsets(text)

    builder = EmbeddingInputBuilder(
        WholeTokenTokenizer(),
        InputPolicy(
            passage_prefix="p",
            include_title=False,
            include_section_path=False,
            metadata_max_tokens=0,
            max_tokens=7,
        ),
    )
    result = chunk_document(
        _parsed("abcdefghij"), builder, ChunkingPolicy(target_tokens=20, overlap_tokens=0)
    )
    assert [item.passage.text for item in result.passages] == ["abcd", "efgh", "ij"]
    assert "codepoint_boundary_fallback" in result.passages[0].quality_flags
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_characters_omitted_by_tokenizer_offsets_stay_attached_to_source_text() -> None:
    # The selected combining mark does not NFC-compose with x. Normalizers in
    # real tokenizers may omit its offset while the source must still retain it.
    class IgnoredMarkTokenizer(CodepointTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
            return super().encode(text.replace("\u035c", ""), add_special_tokens=add_special_tokens)

        def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
            return tuple((i, i + 1) for i, char in enumerate(text) if char != "\u035c")

    builder = EmbeddingInputBuilder(IgnoredMarkTokenizer(), _builder().policy)
    result = chunk_document(
        _parsed("x\u035c" * 30), builder, ChunkingPolicy(target_tokens=10, overlap_tokens=2)
    )
    assert len(result.passages) == 4
    assert result.passages[0].passage.text == "x\u035c" * 10
    assert all(item.passage.text.endswith("\u035c") for item in result.passages)
    _assert_coverage(result)
    validate_chunked_document(result, builder)


def test_math_tables_lists_and_template_audits_survive_fragmentation() -> None:
    parsed = _parsed(
        "== Support ==\n<math>y = W x + b</math>\n\n"
        "* One explanation with Unicode α.\n* Another useful line.\n\n"
        '{| class="wikitable"\n! Name !! Meaning\n|-\n| Q || Query representation\n|}\n\n'
        "Retained text {{unknown-template|important formula}} and definition."
    )
    result = chunk_document(
        parsed, _builder(36), ChunkingPolicy(target_tokens=24, overlap_tokens=4)
    )
    assert any(block.kind == "math" for block in parsed.blocks)
    assert any(block.kind == "table-row" for block in parsed.blocks)
    assert parsed.quality_flags
    assert any("split_atomic_block" in item.quality_flags for item in result.passages)
    assert result.parsed_document.quality_flags == parsed.quality_flags
    assert result.exclusions == parsed.exclusions
    _assert_coverage(result)


def test_same_revision_in_different_snapshots_preserves_occurrence_ids() -> None:
    parsed = _parsed("A definition and explanatory details." * 8)
    observations = [
        SnapshotMembership(
            snapshot_id=stable_id("snapshot", {"label": label}),
            document_id=parsed.source.document_id,
            revision_id=parsed.source.revision_id,
        )
        for label in ("2026-01", "2026-02")
    ]
    results = [chunk_document(parsed, _builder()) for _ in observations]
    assert observations[0].snapshot_id != observations[1].snapshot_id
    assert results[0] == results[1]


def test_revision_document_chunk_and_input_changes_change_the_appropriate_ids() -> None:
    parsed = _parsed("Short definition.")
    builder = _builder()
    original = chunk_document(parsed, builder)
    changed = [
        chunk_document(_parsed("Short definition.", revision=8), builder),
        chunk_document(_parsed("Short definition.", page=43), builder),
        chunk_document(parsed, builder, ChunkingPolicy(target_tokens=383)),
        chunk_document(parsed, builder, ChunkingPolicy(overlap_tokens=47)),
        chunk_document(parsed, _builder(511)),
        chunk_document(
            parsed, EmbeddingInputBuilder(CodepointTokenizer(revision="4" * 40), builder.policy)
        ),
        chunk_document(
            parsed, EmbeddingInputBuilder(CodepointTokenizer(model_max_length=513), builder.policy)
        ),
        chunk_document(
            parsed, EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=95))
        ),
    ]
    assert all(
        item.passages[0].passage.passage_id != original.passages[0].passage.passage_id
        for item in changed
    )
    assert changed[0].passages[0].passage.document_id == original.passages[0].passage.document_id
    assert changed[1].passages[0].passage.document_id != original.passages[0].passage.document_id
    assert all(item.parsed_document.document == parsed.document for item in changed[2:])


def test_trace_sidecars_round_trip_as_strict_json_records() -> None:
    builder = EmbeddingInputBuilder(WordTokenizer())
    result = chunk_document(_parsed("Definition.\n\n== Detail ==\nUseful detail."), builder)
    reloaded = ChunkedDocument.model_validate_json(result.model_dump_json())
    assert reloaded == result
    validate_chunked_document(reloaded, builder)


@pytest.mark.parametrize("field", ["neighbors", "fragments", "coverage", "spec", "source_url"])
def test_inconsistent_provenance_links_and_coverage_are_rejected(field: str) -> None:
    result = chunk_document(
        _parsed("one two three four five six " * 10),
        _builder(32),
        ChunkingPolicy(target_tokens=24, overlap_tokens=4),
    )
    raw = result.model_dump(mode="json")
    if field == "neighbors":
        raw["passages"][0]["next_passage_id"] = None
    elif field == "fragments":
        span = raw["passages"][0]["block_fragments"][0]["span"]
        span["start"] += 1
        span["text"] = span["text"][1:]
    elif field == "coverage":
        raw["passages"] = []
    elif field == "spec":
        raw["chunking_spec"]["implementation_version"] = "unbound"
    else:
        raw["passages"][0]["source_url"] = "https://example.com/another-source"
    with pytest.raises(ValidationError):
        ChunkedDocument.model_validate_json(json.dumps(raw))


def test_actual_token_counts_are_rechecked_when_a_builder_is_supplied() -> None:
    builder = _builder()
    result = chunk_document(_parsed("A definition."), builder)
    raw = result.model_dump(mode="json")
    raw["passages"][0]["embedding_input"]["content_tokens"] -= 1
    loaded = ChunkedDocument.model_validate_json(json.dumps(raw))
    with pytest.raises(ValueError, match="prepared|audit|token|match"):
        validate_chunked_document(loaded, builder)


def test_builder_mismatch_is_rejected_before_validation() -> None:
    result = chunk_document(_parsed("Some text."), _builder())
    with pytest.raises(ValueError, match="validation builder"):
        validate_chunked_document(result, _builder(511))


def test_impossible_full_input_capacity_raises_instead_of_dropping_content() -> None:
    builder = EmbeddingInputBuilder(
        CodepointTokenizer(),
        InputPolicy(
            max_tokens=10, metadata_max_tokens=0, include_title=False, include_section_path=False
        ),
    )
    with pytest.raises(ChunkingError, match="progress.*budgets"):
        chunk_document(_parsed("Important definition."), builder)


def test_invalid_token_offsets_fail_instead_of_corrupting_spans() -> None:
    class BrokenOffsets(CodepointTokenizer):
        def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
            return ((0, len(text) + 1),)

    builder = EmbeddingInputBuilder(BrokenOffsets(), _builder().policy)
    with pytest.raises(TokenizationError, match="Unicode"):
        chunk_document(_parsed("Important text."), builder)


def test_offset_count_mismatch_is_rejected() -> None:
    class MissingOffsets(CodepointTokenizer):
        def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
            return ((0, len(text)),)

    builder = EmbeddingInputBuilder(MissingOffsets(), _builder().policy)
    with pytest.raises(TokenizationError, match="disagree"):
        chunk_document(_parsed("Important text."), builder)


@pytest.mark.parametrize(
    "values",
    [
        {"target_tokens": 0},
        {"overlap_tokens": -1},
        {"target_tokens": 48},
        {"target_tokens": 10, "overlap_tokens": 10},
        {"respect_section_boundaries": False},
        {"algorithm": "unknown"},
        {"target_tokens": True},
    ],
)
def test_chunk_policy_rejects_unsupported_or_inconsistent_settings(
    values: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        ChunkingPolicy.model_validate(values)
