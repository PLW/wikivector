"""Actual pinned E5 tokenizer gate; fetch files explicitly before selecting it.

Run with WV_TOKENIZER_CACHE=/absolute/huggingface/hub and both integration/model
markers selected. Missing cache is a gate failure, never an implicit download or
a successful skip. No model weights, GPU, API, or database are involved.
"""

import os
from pathlib import Path

import pytest

from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy, InputTooLongError
from wikivector.embedding.tokenization import E5_REPOSITORY, E5_REVISION, PinnedTokenizer

pytestmark = [pytest.mark.integration, pytest.mark.model]


@pytest.fixture(scope="module")
def real_tokenizer():
    cache = os.environ.get("WV_TOKENIZER_CACHE")
    if not cache:
        pytest.fail(
            "This explicit tokenizer gate requires WV_TOKENIZER_CACHE. Run tokenizer-fetch first; "
            "tests never download files."
        )
    return PinnedTokenizer.from_cache(Path(cache))


def test_real_pin_capacity_and_reviewed_short_input(real_tokenizer):
    assert real_tokenizer.repository == E5_REPOSITORY
    assert real_tokenizer.revision == E5_REVISION
    assert real_tokenizer.model_max_length == 512
    assert real_tokenizer.tokenizer_max_length == 512
    assert real_tokenizer.model_position_capacity == 512
    builder = EmbeddingInputBuilder(real_tokenizer)
    result = builder.render_passage(
        "Attention combines values.", title="Transformer", section_path=("Model", "Attention")
    )
    assert result.text == (
        "passage: Title: Transformer\nSection: Model > Attention\nAttention combines values."
    )
    assert (
        result.content_tokens,
        result.metadata_tokens,
        result.special_tokens,
        result.token_count,
    ) == (
        4,
        9,
        2,
        17,
    )
    assert result.input_ids == (
        101,
        6019,
        1024,
        2516,
        1024,
        10938,
        2121,
        2930,
        1024,
        2944,
        1028,
        3086,
        3086,
        13585,
        5300,
        1012,
        102,
    )


def test_real_unicode_offsets_use_source_codepoints(real_tokenizer):
    # BERT normalization strips accents and can omit a combining mark. Source
    # spans therefore always slice original text; decoding token IDs is unsafe.
    text = "Café β 😀 e\u0301 汉字"
    assert real_tokenizer.offsets(text) == ((0, 4), (5, 6), (7, 8), (9, 10), (12, 13), (13, 14))
    assert tuple(text[start:end] for start, end in real_tokenizer.offsets(text)) == (
        "Café",
        "β",
        "😀",
        "e",
        "汉",
        "字",
    )
    result = EmbeddingInputBuilder(real_tokenizer).render_query(text)
    assert result.content == text
    assert result.text == "query: " + text
    assert result.token_count == 10


def test_real_token_counts_are_not_additive_across_boundaries(real_tokenizer):
    policy = InputPolicy(query_prefix="a", max_tokens=3, metadata_max_tokens=0)
    builder = EmbeddingInputBuilder(real_tokenizer, policy)
    # In the pinned WordPiece vocabulary, a and b are each one token, while ab
    # is also one. Full input tokenization, including CLS/SEP, determines fit.
    assert len(real_tokenizer.encode("a")) + len(real_tokenizer.encode("b")) == 2
    result = builder.render_query("b")
    assert result.text == "ab" and result.input_ids == (101, 11113, 102)
    assert result.token_count == 3
    with pytest.raises(InputTooLongError):
        builder.render_query("b attention")


def test_real_query_limit_has_no_truncation_and_explicit_split_error(real_tokenizer):
    builder = EmbeddingInputBuilder(real_tokenizer)
    text = "attention " * 508
    result = builder.render_query(text)
    assert result.token_count == 512
    assert result.content_tokens == 508 and result.content == text
    assert result.input_ids == real_tokenizer.encode(result.text, add_special_tokens=True)
    with pytest.raises(InputTooLongError, match="Split query phrases explicitly") as error:
        builder.render_query(text + "attention")
    assert error.value.actual == 513
    # The adapter itself does not truncate; admission belongs to the builder.
    assert (
        len(real_tokenizer.encode("query: " + text + "attention", add_special_tokens=True)) == 513
    )


def test_real_metadata_budget_and_complete_input_are_both_checked(real_tokenizer):
    builder = EmbeddingInputBuilder(real_tokenizer)
    title = "attention " * 150
    path = ("A very long article title is bounded", "Its full path remains in the sidecar")
    content = "value " * 384
    result = builder.render_passage(content, title=title, section_path=path)
    assert result.title == title and result.section_path == path
    assert result.metadata_truncated and result.metadata_tokens == 96
    assert result.content == content and result.content_tokens == 384
    assert result.token_count == 484 <= 512
    assert result.input_ids == real_tokenizer.encode(result.text, add_special_tokens=True)
    with pytest.raises(InputTooLongError, match="Rechunk"):
        builder.render_passage("value " * 420, title=title, section_path=path)


def test_real_prepared_input_prefix_is_applied_once(real_tokenizer):
    builder = EmbeddingInputBuilder(real_tokenizer)
    result = builder.render_query("attention")
    assert result.input_ids == (101, 23032, 1024, 3086, 102)
    prepared = builder.validate_prepared(result)
    assert prepared.text == "query: attention"
    assert prepared.text.count("query: ") == 1
    assert prepared.input_ids == result.input_ids
