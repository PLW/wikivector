"""Assert exact rendering and admission boundaries, without encoder weights."""

import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from tests.tokenization_fakes import BoundaryTokenizer, CodepointTokenizer
from wikivector.contracts import EmbeddingInputSpec, EmbeddingSpec
from wikivector.embedding.input import (
    EmbeddingInputBuilder,
    InputPolicy,
    InputTooLongError,
    RenderedInput,
)


def test_passage_rendering_preserves_content_and_full_metadata():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    content = "An attention layer combines weighted values.\nα + β = γ. "
    result = builder.render_passage(
        content, title="Transformer", section_path=("Model", "Attention")
    )
    assert result.text == ("passage: Title: Transformer\nSection: Model > Attention\n" + content)
    assert result.content == content
    assert result.title == "Transformer"
    assert result.section_path == ("Model", "Attention")
    assert result.content_tokens == len(content)
    assert result.metadata_tokens == len(result.metadata)
    assert result.token_count == len(result.text) + 2 == len(result.input_ids)
    assert result.special_tokens == 2
    assert not result.metadata_truncated
    assert result.attention_mask == (1,) * result.token_count
    assert result == RenderedInput.model_validate_json(result.model_dump_json())


def test_metadata_budget_includes_labels_path_and_trailing_separator():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    title = "α😀 " * 200
    path = ("Definition", "Examples")
    result = builder.render_passage("A short definition.", title=title, section_path=path)
    assert result.title == title and result.section_path == path
    assert result.metadata_truncated
    assert result.metadata_tokens <= 96
    assert result.metadata.startswith("Title: ")
    assert result.metadata.endswith("\n")
    assert result.content == "A short definition."
    assert result.token_count == len(result.input_ids)


def test_metadata_can_be_omitted_without_losing_its_sidecar():
    policy = InputPolicy(metadata_max_tokens=0)
    builder = EmbeddingInputBuilder(CodepointTokenizer(), policy)
    result = builder.render_passage("Definition.", title="Source", section_path=("Section",))
    assert result.text == "passage: Definition."
    assert result.title == "Source" and result.section_path == ("Section",)
    assert result.metadata == "" and result.metadata_tokens == 0
    assert result.metadata_truncated


@pytest.mark.parametrize("budget", [0, 1, 6, 7, 8, 9, 10])
def test_tiny_metadata_budget_is_checked_with_separator(budget):
    policy = InputPolicy(metadata_max_tokens=budget)
    builder = EmbeddingInputBuilder(CodepointTokenizer(), policy)
    result = builder.render_passage("A.", title="Long title", section_path=("Path",))
    assert result.metadata_tokens <= budget
    assert len(result.metadata) == result.metadata_tokens
    assert result.title == "Long title" and result.content == "A."
    assert not result.metadata or result.metadata.endswith("\n")


def test_metadata_fallback_rechecks_nonadditive_boundaries():
    policy = InputPolicy(
        title_label="",
        separator="b",
        passage_prefix="",
        metadata_max_tokens=1,
        include_section_path=False,
    )
    builder = EmbeddingInputBuilder(BoundaryTokenizer(), policy)
    result = builder.render_passage("content", title="aab")
    # The first source token is a. Appending the separator b yields ab, one
    # token; separately adding one-token counts would incorrectly reject it.
    assert result.metadata == "ab"
    assert result.metadata_tokens == 1 and result.metadata_truncated
    assert result.content == "content" and result.title == "aab"


def test_omitted_metadata_fields_remain_in_full_sidecar():
    builder = EmbeddingInputBuilder(
        CodepointTokenizer(), InputPolicy(include_title=False, include_section_path=False)
    )
    result = builder.render_passage("Definition.", title="Article", section_path=("Definitions",))
    assert result.metadata == "" and not result.metadata_truncated
    assert result.title == "Article" and result.section_path == ("Definitions",)


def test_query_has_no_article_metadata_and_prefix_is_applied_once():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    result = builder.render_query("attention mechanism")
    assert result.text == "query: attention mechanism"
    assert result.title == "" and result.section_path == () and result.metadata == ""
    assert result.role == "query"
    assert builder.validate_prepared(result) == result
    assert builder.validate_prepared(result).text.count("query: ") == 1


def test_literal_prefix_in_content_is_preserved():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    result = builder.render_passage("passage: is an example label.", title="")
    assert result.content == "passage: is an example label."
    assert result.text == "passage: passage: is an example label."


def test_complete_input_is_counted_instead_of_summing_components():
    policy = InputPolicy(query_prefix="a", max_tokens=3, metadata_max_tokens=0)
    tokenizer = BoundaryTokenizer()
    builder = EmbeddingInputBuilder(tokenizer, policy)
    result = builder.render_query("b")
    assert result.text == "ab"
    assert len(tokenizer.encode("a")) + result.content_tokens + result.special_tokens == 4
    assert result.token_count == 3
    with pytest.raises(InputTooLongError, match="Split query phrases explicitly"):
        builder.render_query("bb")


def test_query_boundary_includes_prefix_and_special_tokens():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    exact = "x" * (512 - len("query: ") - 2)
    admitted = builder.render_query(exact)
    assert admitted.content == exact and admitted.token_count == 512
    with pytest.raises(InputTooLongError, match="Split query phrases explicitly") as raised:
        builder.render_query(exact + "x")
    assert raised.value.actual == 513
    assert raised.value.maximum == 512 and raised.value.role == "query"


def test_passage_boundary_raises_for_rechunking_without_truncating_content():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    exact = "x" * (512 - len("passage: Title: T\n") - 2)
    admitted = builder.render_passage(exact, title="T")
    assert admitted.content == exact and admitted.token_count == 512
    with pytest.raises(InputTooLongError, match="Rechunk"):
        builder.render_passage(exact + "x", title="T")


@pytest.mark.parametrize(
    "field,value",
    [
        ("metadata_max_tokens", 95),
        ("section_separator", " / "),
        ("title_label", "Article: "),
        ("include_section_path", False),
        ("query_prefix", "ask: "),
        ("max_tokens", 511),
    ],
)
def test_every_rendering_policy_change_alters_effective_input_identity(field, value):
    baseline = InputPolicy()
    changed = InputPolicy(**{field: value})
    assert changed.policy_id != baseline.policy_id
    assert changed.specification.input_spec_id != baseline.specification.input_spec_id
    assert changed.specification.truncation == "reject"
    assert baseline.policy_id in baseline.specification.implementation_version


def test_new_policy_does_not_change_frozen_phase1_defaults():
    assert EmbeddingInputSpec().truncation == "right"
    assert EmbeddingInputSpec().implementation_version == "1"
    payload = json.loads(InputPolicy().model_dump_json())
    reordered = dict(reversed(list(payload.items())))
    assert InputPolicy.model_validate_json(json.dumps(reordered)) == InputPolicy()


@pytest.mark.parametrize(
    "values",
    [
        {"truncation": "right"},
        {"max_tokens": True},
        {"metadata_max_tokens": -1},
        {"max_tokens": 32, "metadata_max_tokens": 33},
        {"section_separator": "\ud800"},
        {"surprise": 1},
    ],
)
def test_invalid_policy_is_rejected(values):
    with pytest.raises(ValidationError):
        InputPolicy(**values)


def test_policy_cannot_claim_more_capacity_than_tokenizer():
    with pytest.raises(ValueError, match="capacity"):
        EmbeddingInputBuilder(CodepointTokenizer(model_max_length=128))


def test_builder_rejects_a_tokenizer_that_changes_its_advertised_capacity():
    class MutableTokenizer:
        repository = "wikivector/mutable-test"
        revision = "9" * 40
        model_max_length = 512

        def encode(self, text, *, add_special_tokens=False):
            return CodepointTokenizer().encode(text, add_special_tokens=add_special_tokens)

        def offsets(self, text):
            return CodepointTokenizer().offsets(text)

    tokenizer = MutableTokenizer()
    builder = EmbeddingInputBuilder(tokenizer)
    tokenizer.model_max_length = 256
    with pytest.raises(ValueError, match="changed after builder creation"):
        builder.render_query("attention")


def test_prepared_input_rejects_tampering_or_changed_policy():
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    result = builder.render_query("definition")
    with pytest.raises(ValueError, match="does not match"):
        builder.validate_prepared(result.model_copy(update={"text": "different"}))
    different = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(query_prefix="ask: "))
    with pytest.raises(ValueError, match="does not match"):
        different.validate_prepared(result)


def test_encoder_must_advertise_same_input_policy_and_tokenizer():
    tokenizer = CodepointTokenizer()
    builder = EmbeddingInputBuilder(tokenizer)
    specification = EmbeddingSpec(
        model_repository="wikivector/fake",
        model_revision="3" * 40,
        tokenizer_repository=tokenizer.repository,
        tokenizer_revision=tokenizer.revision,
        encoder_kind="test-fake",
        dimension=3,
        pooling="none",
        input=builder.specification,
    )
    builder.validate_encoder(specification)
    with pytest.raises(ValueError, match="input specification"):
        builder.validate_encoder(specification.model_copy(update={"input": EmbeddingInputSpec()}))
    with pytest.raises(ValueError, match="tokenizer repository/revision"):
        builder.validate_encoder(specification.model_copy(update={"tokenizer_revision": "4" * 40}))


@pytest.mark.parametrize("text", ["", " \n", "\ud800"])
def test_empty_or_invalid_unicode_content_is_rejected(text):
    builder = EmbeddingInputBuilder(CodepointTokenizer())
    with pytest.raises(ValueError):
        builder.render_query(text)


def test_core_input_imports_do_not_load_tokenizer_backend_model_or_database():
    script = (
        "import sys; from wikivector.embedding.input import InputPolicy; "
        "assert InputPolicy().max_tokens == 512; "
        "assert not {'torch', 'transformers', 'tokenizers', 'qdrant_client', 'psycopg'} "
        ".intersection(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def pinned_builder(tmp_path):
    from tests.unit.test_tokenization import _cache, _load

    _cache(tmp_path)
    return EmbeddingInputBuilder(_load(tmp_path))


def test_operation_cache_reuses_exact_tokens_without_changing_rendered_bytes(
    pinned_builder, monkeypatch
):
    builder = pinned_builder
    text, title, path = "a café β", "β " * 200, ("Section",)
    expected = builder.render_passage(text, title=title, section_path=path)
    calls = []
    original = type(builder.tokenizer).encode

    def counted(self, text, *, add_special_tokens=False):
        calls.append((text, add_special_tokens))
        return original(self, text, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(type(builder.tokenizer), "encode", counted)
    scoped = builder.for_operation()
    first = scoped.render_passage(text, title=title, section_path=path)
    first_calls = len(calls)
    assert first_calls > 0
    assert scoped.render_passage(text, title=title, section_path=path) == first == expected
    assert len(calls) == first_calls
    assert first.model_dump_json() == expected.model_dump_json()
    # Auditing with the original builder and starting another operation both
    # independently retokenize instead of trusting this operation's entries.
    builder.validate_prepared(first)
    after_audit = len(calls)
    assert after_audit > first_calls
    assert builder.for_operation().render_passage(text, title=title, section_path=path) == first
    assert len(calls) > after_audit


@pytest.mark.parametrize("setting", ["padding", "truncation"])
def test_operation_cache_hits_still_reject_changed_backend_state(pinned_builder, setting):
    builder = pinned_builder
    scoped = builder.for_operation()
    scoped.render_query("a café β")
    scoped.tokenizer.offsets("a café β")
    if setting == "padding":
        builder.tokenizer._backend.enable_padding(length=16)
    else:
        builder.tokenizer._backend.enable_truncation(max_length=4)
    with pytest.raises(ValueError, match="must remain disabled"):
        scoped.render_query("a café β")
    with pytest.raises(ValueError, match="must remain disabled"):
        scoped.tokenizer.offsets("a café β")


def test_operation_cache_keeps_original_advertised_identity_guard(pinned_builder):
    scoped = pinned_builder.for_operation()
    scoped.render_query("a")
    object.__setattr__(pinned_builder.tokenizer, "model_max_length", 256)
    with pytest.raises(ValueError, match="changed after builder creation"):
        scoped.render_query("a")


def test_operation_cache_is_bounded_and_bypasses_oversized_strings(pinned_builder):
    scoped = pinned_builder.for_operation(max_cache_bytes=4096)
    for index in range(100):
        text = f"a café β {index}"
        assert scoped.tokenizer.encode(text) == pinned_builder.tokenizer.encode(text)
        assert scoped.tokenizer.offsets(text) == pinned_builder.tokenizer.offsets(text)
        assert scoped.tokenizer._cache_bytes <= 4096
    retained = len(scoped.tokenizer._cache)
    long_text = "a " * 10000
    assert scoped.tokenizer.encode(long_text) == pinned_builder.tokenizer.encode(long_text)
    assert scoped.tokenizer.offsets(long_text) == pinned_builder.tokenizer.offsets(long_text)
    assert len(scoped.tokenizer._cache) == retained
    assert scoped.tokenizer._cache_bytes <= 4096


def test_operation_cache_leaves_custom_tokenizers_and_builders_unchanged(pinned_builder):
    class CustomBuilder(EmbeddingInputBuilder):
        pass

    builder = EmbeddingInputBuilder(CodepointTokenizer())
    assert builder.for_operation() is builder
    assert builder.for_operation(max_cache_bytes=0) is builder
    custom = CustomBuilder(pinned_builder.tokenizer)
    assert custom.for_operation() is custom
    for invalid in (-1, True, "1024"):
        with pytest.raises(ValueError, match="nonnegative integer"):
            builder.for_operation(max_cache_bytes=invalid)
