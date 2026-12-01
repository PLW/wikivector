"""Cached actual-tokenizer passage gate; no model weights or downloads."""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from wikivector.contracts import SourceRevision
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.embedding.tokenization import PinnedTokenizer
from wikivector.identity import document_id, revision_id, sha256_text
from wikivector.protocols import SourceItem
from wikivector.source.chunk import ChunkingPolicy, chunk_document, validate_chunked_document
from wikivector.source.parse import parse_source
from wikivector.source.records import ParsedDocument

pytestmark = [pytest.mark.integration, pytest.mark.model]


@pytest.fixture(scope="module")
def actual_tokenizer() -> PinnedTokenizer:
    cache = os.environ.get("WV_TOKENIZER_CACHE")
    if not cache:
        pytest.fail(
            "The tokenizer gate requires WV_TOKENIZER_CACHE; run tokenizer-fetch explicitly first."
        )
    return PinnedTokenizer.from_cache(Path(cache))


def parsed_article(text: str, title: str = "Transformer") -> ParsedDocument:
    document = document_id("enwiki", 42)
    digest = sha256_text(text)
    source = SourceRevision(
        document_id=document,
        revision_id=revision_id(document, 7, digest),
        wiki="enwiki",
        page_id=42,
        source_revision_id=7,
        content_sha256=digest,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        source_url="https://en.wikipedia.org/w/index.php?oldid=7",
        title=title,
        language="en",
        namespace=0,
    )
    return parse_source(SourceItem(source, text))


def test_real_default_windows_fit_and_keep_exactly_one_role_prefix(actual_tokenizer):
    parsed = parsed_article("value " * 900, title="attention " * 150)
    builder = EmbeddingInputBuilder(actual_tokenizer)
    result = chunk_document(parsed, builder)
    assert [item.embedding_input.content_tokens for item in result.passages] == [384, 384, 228]
    assert [item.overlap_with_previous_tokens for item in result.passages] == [0, 48, 48]
    assert result.passages[0].embedding_input.token_count == 484
    for item in result.passages:
        prepared = item.embedding_input
        assert prepared.metadata_tokens == 96
        assert prepared.metadata_truncated
        assert prepared.title == parsed.source.title
        assert prepared.token_count <= 512
        assert prepared.special_tokens == 2
        assert prepared.input_ids == actual_tokenizer.encode(prepared.text, add_special_tokens=True)
        assert prepared.text.count("passage: ") == 1
        assert prepared.content == item.passage.text
        assert "nonmonotone_window_fallback" not in item.quality_flags
    validate_chunked_document(result, builder)


def test_real_full_input_boundary_rechunks_before_admission(actual_tokenizer):
    parsed = parsed_article("value " * 800, title="attention " * 150)
    builder = EmbeddingInputBuilder(actual_tokenizer, InputPolicy(max_tokens=480))
    result = chunk_document(parsed, builder)
    assert [item.embedding_input.content_tokens for item in result.passages] == [380, 380, 136]
    assert result.passages[0].embedding_input.token_count == 480
    assert all(item.embedding_input.token_count <= 480 for item in result.passages)
    assert all(item.embedding_input.metadata_tokens == 96 for item in result.passages)
    validate_chunked_document(result, builder)


def test_real_nonmonotone_later_endpoint_recovers_a_feasible_partition(actual_tokenizer):
    # Global WordPiece cuts are nets|ection. With this deliberately tiny custom
    # policy, net -> internet and section -> intersection both fit in one model
    # token plus CLS/SEP. After net, the global next endpoint admits only s;
    # inters is two model tokens, whereas the later intersection is one.
    builder = EmbeddingInputBuilder(
        actual_tokenizer,
        InputPolicy(
            passage_prefix="inter",
            include_title=False,
            include_section_path=False,
            metadata_max_tokens=0,
            max_tokens=3,
        ),
    )
    assert actual_tokenizer.offsets("netsection") == ((0, 4), (4, 10))
    assert len(actual_tokenizer.encode("inters", add_special_tokens=True)) == 4
    for content in ("net", "section"):
        admitted = builder.render_passage(content, title="Transformer")
        assert (admitted.content_tokens, admitted.token_count) == (1, 3)
    result = chunk_document(
        parsed_article("netsection"), builder, ChunkingPolicy(target_tokens=1, overlap_tokens=0)
    )
    assert [item.passage.text for item in result.passages] == ["net", "section"]
    assert [item.embedding_input.input_ids for item in result.passages] == [
        (101, 4274, 102),
        (101, 6840, 102),
    ]
    assert "nonmonotone_window_fallback" in result.passages[1].quality_flags
    validate_chunked_document(result, builder)


def test_real_ignored_combining_marks_and_unicode_offsets_remain_reconstructible(actual_tokenizer):
    # E5's normalizer strips this mark. It must still be present in every exact
    # source/canonical slice; reconstructing text by decoding token IDs is wrong.
    parsed = parsed_article("x\u035c " * 600)
    builder = EmbeddingInputBuilder(actual_tokenizer)
    result = chunk_document(parsed, builder)
    assert len(result.passages) == 2
    assert result.passages[0].passage.text.count("\u035c") == 384
    assert all(item.passage.text.rstrip().endswith("\u035c") for item in result.passages)
    assert parsed.document is not None
    covered = set()
    for item in result.passages:
        passage = item.passage
        assert parsed.document.text[passage.char_start : passage.char_end] == passage.text
        covered.update(range(passage.char_start, passage.char_end))
    assert covered == set(range(len(parsed.document.text)))
    validate_chunked_document(result, builder)


def test_real_reviewed_short_definition_has_exact_spans_and_counts(actual_tokenizer):
    parsed = parsed_article("Attention combines values.")
    builder = EmbeddingInputBuilder(actual_tokenizer)
    result = chunk_document(parsed, builder, ChunkingPolicy())
    assert len(result.passages) == 1
    item = result.passages[0]
    assert (item.passage.char_start, item.passage.char_end) == (0, 26)
    assert item.passage.text == "Attention combines values."
    assert item.embedding_input.text == "passage: Title: Transformer\nAttention combines values."
    assert (
        item.embedding_input.content_tokens,
        item.embedding_input.metadata_tokens,
        item.embedding_input.special_tokens,
        item.embedding_input.token_count,
    ) == (4, 4, 2, 12)
    assert item.embedding_input.input_ids == (
        101,
        6019,
        1024,
        2516,
        1024,
        10938,
        2121,
        3086,
        13585,
        5300,
        1012,
        102,
    )
    assert item.source_url == "https://en.wikipedia.org/w/index.php?oldid=7"
    validate_chunked_document(result, builder)
