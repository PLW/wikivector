"""Exercise Harmony tracing with real tokenizer metadata, without model weights."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from experiments.lecture_qa import harmony_diagnostics as diagnostics
from experiments.lecture_qa import train

FAMILIES = (
    {
        "start": "<|start|>",
        "end": "<|end|>",
        "message": "<|message|>",
        "channel": "<|channel|>",
        "return": "<|return|>",
        "call": "<|call|>",
    },
    {
        "start": "<|im_start|>",
        "end": "<|im_end|>",
        "message": "<|im_sep|>",
        "channel": "<|meta_sep|>",
        "return": "<|fim_suffix|>",
        "call": "<|ghissue|>",
    },
)


@pytest.fixture(params=FAMILIES, ids=("native", "hf"))
def real_tokenizer(request):
    family = request.param
    # Byte-level encoding preserves text and whitespace exactly, with arbitrary
    # local IDs. Both families exist to ensure the template selects the controls.
    vocabulary = {"<unk>": 0}
    vocabulary.update(
        {
            character: index
            for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()), 1)
        }
    )
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    markers = ["<bos>", "<pad>", "<|constrain|>"]
    markers.extend(marker for candidate in FAMILIES for marker in candidate.values())
    backend.add_special_tokens([AddedToken(marker, special=True) for marker in markers])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token=family["return"],
        pad_token="<pad>",
        unk_token="<unk>",
        clean_up_tokenization_spaces=False,
    )
    header = family["start"] + "assistant" + family["channel"] + "final" + family["message"]
    tokenizer.chat_template = (
        "{%- for message in messages -%}"
        "{%- if message['role'] == 'assistant' -%}"
        "{{- " + repr(header) + " + message['content'] + " + repr(family["return"]) + " -}}"
        "{%- else -%}"
        "{{- "
        + repr(family["start"])
        + " + message['role'] + "
        + repr(family["message"])
        + " + message['content'] + "
        + repr(family["end"])
        + " -}}"
        "{%- endif -%}"
        "{%- endfor -%}"
    )
    return tokenizer, family, header


def controls_for(tokenizer, family, header):
    return diagnostics._control_tokens(tokenizer, final_header=header, ending=family["return"])


def test_real_backend_special_tokens_outside_attribute_map_are_recognized(real_tokenizer):
    tokenizer, family, header = real_tokenizer
    for name in ("start", "end", "message", "channel", "call"):
        token_id = tokenizer.convert_tokens_to_ids(family[name])
        assert tokenizer.encode(family[name], add_special_tokens=False) == [token_id]
        assert tokenizer.added_tokens_decoder[token_id].special
        assert token_id not in tokenizer.all_special_ids
        assert tokenizer.decode([token_id], skip_special_tokens=True) == ""

    controls = controls_for(tokenizer, family, header)
    assert controls == {
        name: tokenizer.convert_tokens_to_ids(marker) for name, marker in family.items()
    }
    result = diagnostics.parse_continuation(
        tokenizer,
        tokenizer.encode("A complete answer." + family["return"], add_special_tokens=False),
        controls=controls,
    )
    assert result["final_answer"] == "A complete answer."
    assert result["protocol"]["final_answer_terminated"]
    assert result["protocol"]["single_final_structure"]
    assert result["protocol"]["flags"] == []


def test_real_added_tokens_delimit_channels_and_keep_nonfinal_text_in_trace(real_tokenizer):
    tokenizer, family, header = real_tokenizer
    text = (
        family["end"]
        + family["start"]
        + "assistant"
        + family["channel"]
        + "analysis"
        + family["message"]
        + "Nonfinal diagnostic text."
        + family["end"]
        + header
        + "The final response."
        + family["return"]
    )
    result = diagnostics.parse_continuation(
        tokenizer,
        tokenizer.encode(text, add_special_tokens=False),
        controls=controls_for(tokenizer, family, header),
    )
    assert result["final_answer"] == "The final response."
    assert result["protocol"]["final_answer_terminated"]
    assert result["protocol"]["channels_observed"] == ["final", "analysis"]
    assert result["protocol"]["control_token_counts"] == {
        "channel": 2,
        "end": 2,
        "message": 2,
        "return": 1,
        "start": 2,
    }
    assert "Nonfinal diagnostic text." in result["raw_trace"]["decoded_with_special_tokens"]
    assert "Nonfinal diagnostic text." not in result["final_answer"]


@pytest.mark.parametrize("location", ("body", "header"))
def test_unknown_backend_special_marker_is_flagged_even_outside_attribute_map(
    real_tokenizer, location
):
    tokenizer, family, header = real_tokenizer
    marker = "<|constrain|>"
    marker_id = tokenizer.convert_tokens_to_ids(marker)
    assert tokenizer.added_tokens_decoder[marker_id].special
    assert marker_id not in tokenizer.all_special_ids
    if location == "body":
        text = "Answer " + marker + "json" + family["return"]
        expected_flag = "unsupported_special_token"
    else:
        text = (
            family["end"]
            + family["start"]
            + "assistant"
            + marker
            + family["channel"]
            + "final"
            + family["message"]
            + "An invalid answer."
            + family["return"]
        )
        expected_flag = "unsupported_header_marker"
    result = diagnostics.parse_continuation(
        tokenizer,
        tokenizer.encode(text, add_special_tokens=False),
        controls=controls_for(tokenizer, family, header),
    )
    assert expected_flag in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]
    assert not result["protocol"]["final_answer_terminated"]
    assert result["final_answer"] == ""
    assert marker in result["raw_trace"]["decoded_with_special_tokens"]


def test_trace_uses_real_template_family_without_mutating_tokenizer_or_messages(
    real_tokenizer, monkeypatch
):
    tokenizer, family, header = real_tokenizer
    settings = {"loader": {"template_date": "2026-12-07", "reasoning_effort": "low"}}
    runtime = train.Runtime(SimpleNamespace(), tokenizer, settings)
    messages = [
        {"role": "system", "content": "Use supplied evidence."},
        {"role": "user", "content": "What is the answer?"},
    ]
    original_messages = copy.deepcopy(messages)
    original_special_ids = list(tokenizer.all_special_ids)
    original_template = tokenizer.chat_template
    expected_prefix = train.generation_prefix(tokenizer, messages, settings)
    assert expected_prefix.endswith(header)
    continuation = tokenizer.encode("Observed answer." + family["return"], add_special_tokens=False)
    calls = []

    def generate(loaded, passed_messages, max_new_tokens, *, disable_adapter=False):
        assert loaded is runtime
        assert loaded.tokenizer is not tokenizer
        assert passed_messages == original_messages
        assert (
            train.generation_prefix(loaded.tokenizer, passed_messages, settings) == expected_prefix
        )
        assert disable_adapter is False
        calls.append(max_new_tokens)
        loaded.last_generation_metrics = {"generated_tokens": len(continuation)}
        return loaded.tokenizer.decode(continuation, skip_special_tokens=True).strip()

    monkeypatch.setattr(train, "generate_answer", generate)
    result = diagnostics.trace_answer(runtime, messages, 64)
    assert calls == [64]
    assert runtime.tokenizer is tokenizer
    assert tokenizer.chat_template == original_template
    assert tokenizer.all_special_ids == original_special_ids
    assert messages == original_messages
    assert result["final_answer"] == result["legacy_decoded_answer"] == "Observed answer."
    assert result["protocol"]["single_final_structure"]
    assert result["raw_trace"]["token_ids"] == continuation
    assert result["raw_trace"]["control_tokens"] == controls_for(tokenizer, family, header)
    assert result["metrics"] == {"generated_tokens": len(continuation)}
