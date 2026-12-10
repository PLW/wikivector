"""Observe native text generation without altering decoding or exposing other channels."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import harmony_diagnostics as diagnostics
from experiments.lecture_qa import train
from tests.unit.test_lecture_qa_train import HarmonyTokenizer, config, qa


class TraceTokenizer(HarmonyTokenizer):
    """Native markers have deliberately tiny IDs, unlike the real checkpoint."""

    markers = [*HarmonyTokenizer.markers, "<|call|>", "<|constrain|>"]
    all_special_ids = list(range(1, 8))
    unk_token_id = 99

    def decode(self, ids, *, skip_special_tokens=False, **kwargs):
        pieces = []
        for token in ids:
            if token in self.all_special_ids:
                if not skip_special_tokens:
                    pieces.append(self.markers[token - 1])
            else:
                pieces.append(chr(token - 100))
        return "".join(pieces)


def parse(text, tokenizer=None, *, family=0, ending=None):
    tokenizer = tokenizer or TraceTokenizer()
    ids = tokenizer.encode(text, add_special_tokens=False)
    controls = diagnostics._control_tokens(
        tokenizer,
        final_header=train.FINAL_HEADERS[family],
        ending=ending or train.TURN_ENDINGS[family],
    )
    return diagnostics.parse_continuation(tokenizer, ids, controls=controls)


def test_plain_final_uses_the_actual_native_token_and_terminates():
    result = parse("A concise answer.<|return|>")
    assert result["final_answer"] == "A concise answer."
    assert result["raw_trace"]["token_ids"][-1] == 4
    assert result["raw_trace"]["decoded_with_special_tokens"].endswith("<|return|>")
    protocol = result["protocol"]
    assert protocol["channels_observed"] == ["final"]
    assert protocol["final_segments"] == 1
    assert protocol["nonempty_final_segments"] == 1
    assert protocol["ended_with_turn_token"]
    assert protocol["final_answer_terminated"]
    assert protocol["single_final_structure"]
    assert protocol["flags"] == []


def test_hf_marker_aliases_are_resolved_without_native_numeric_constants():
    tokenizer = TraceTokenizer()
    tokenizer.markers = [
        "<|im_start|>",
        "<|meta_sep|>",
        "<|im_sep|>",
        "<|fim_suffix|>",
        "<|im_end|>",
        "<|ghissue|>",
        "<|meta_start|>",
    ]
    result = parse("The answer.<|fim_suffix|>", tokenizer, family=1)
    assert result["final_answer"] == "The answer."
    assert result["protocol"]["single_final_structure"]
    assert result["raw_trace"]["token_ids"][-1] == 4


def test_final_analysis_final_is_parsed_and_not_silently_qualified():
    text = (
        "Initial answer fragment.<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>Private reasoning sample.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>The final response.<|return|>"
    )
    result = parse(text)
    assert result["final_answer"] == "The final response."
    protocol = result["protocol"]
    assert protocol["channels_observed"] == ["final", "analysis"]
    assert protocol["final_segments"] == 2
    assert protocol["nonempty_final_segments"] == 2
    assert protocol["final_answer_terminated"]
    assert "multiple_final_segments" in protocol["flags"]
    assert not protocol["single_final_structure"]
    assert "Private reasoning sample" not in json.dumps(protocol)
    assert "Private reasoning sample" not in result["final_answer"]
    assert "Private reasoning sample" in result["raw_trace"]["decoded_with_special_tokens"]


def test_literal_role_and_channel_words_are_not_regex_deleted():
    content = "The literal word assistantanalysis can appear in an explanation."
    result = parse(content + "<|return|>")
    assert result["final_answer"] == content
    assert result["protocol"]["channels_observed"] == ["final"]
    assert result["protocol"]["single_final_structure"]


def test_truncated_header_is_recorded_without_inventing_a_final_message():
    result = parse("First fragment.<|end|><|start|>assistant<|channel|>fi")
    assert result["final_answer"] == "First fragment."
    protocol = result["protocol"]
    assert protocol["truncated_header"]
    assert "truncated_header" in protocol["flags"]
    assert not protocol["final_answer_terminated"]
    assert not protocol["single_final_structure"]


def test_return_in_analysis_is_not_a_completed_final_answer():
    result = parse(
        "<|end|><|start|>assistant<|channel|>analysis<|message|>Private reasoning.<|return|>"
    )
    assert result["final_answer"] == ""
    protocol = result["protocol"]
    assert protocol["ended_with_turn_token"]
    assert not protocol["final_answer_terminated"]
    assert not protocol["final_answer_found"]
    assert "nonfinal_return" in protocol["flags"]
    assert not protocol["single_final_structure"]


def test_unknown_role_cannot_be_returned_as_assistant_final():
    result = parse(
        "<|end|><|start|>user<|channel|>final<|message|>An invented user answer.<|return|>"
    )
    assert result["final_answer"] == ""
    assert "unexpected_role" in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]


def test_tool_call_is_recorded_and_not_presented_as_final_text():
    result = parse(
        "<|end|><|start|>assistant to=functions.search<|channel|>commentary<|message|>"
        '{"query":"example"}<|call|>'
    )
    assert result["final_answer"] == ""
    assert result["protocol"]["tool_call_observed"]
    assert "tool_call" in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]


def test_unexpected_header_marker_in_body_fails_closed():
    result = parse("Some text.<|channel|>analysis<|message|>Ambiguous text.<|return|>")
    assert result["final_answer"] == ""
    assert "unexpected_header_marker" in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]


def test_unsupported_special_token_does_not_disappear_without_a_flag():
    result = parse("Some text.<|constrain|>json<|return|>")
    assert result["final_answer"] == ""
    assert "unsupported_special_token" in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]


def test_unterminated_final_fragment_is_an_observation_not_a_pass():
    result = parse("A final answer that has not finished")
    assert result["final_answer"] == "A final answer that has not finished"
    assert not result["protocol"]["final_answer_terminated"]
    assert "unterminated_final" in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]


def test_tokens_after_response_end_are_not_accepted_as_one_clean_final():
    result = parse("Completed answer.<|return|>Unexpected trailing text")
    assert "trailing_tokens" in result["protocol"]["flags"]
    assert not result["protocol"]["single_final_structure"]


def test_trace_calls_unchanged_helper_with_identical_inputs_and_decode(tmp_path, monkeypatch):
    tokenizer = TraceTokenizer()
    runtime = train.Runtime(SimpleNamespace(), tokenizer, config(tmp_path))
    messages = qa()["messages"][:-1]
    original_messages = copy.deepcopy(messages)
    original_prefix = train.generation_prefix(tokenizer, messages, runtime.config)
    continuation = tokenizer.encode("Observed answer.<|return|>", add_special_tokens=False)
    expected_legacy = tokenizer.decode(continuation, skip_special_tokens=True).strip()
    calls = []

    def generate(loaded, passed_messages, max_new_tokens, *, disable_adapter=False):
        assert loaded is runtime
        assert loaded.tokenizer is not tokenizer
        assert passed_messages == original_messages
        assert (
            train.generation_prefix(loaded.tokenizer, passed_messages, runtime.config)
            == original_prefix
        )
        assert disable_adapter is False
        calls.append(max_new_tokens)
        runtime.last_generation_metrics = {"generated_tokens": len(continuation), "test_metric": 17}
        return loaded.tokenizer.decode(continuation, skip_special_tokens=True).strip()

    monkeypatch.setattr(train, "generate_answer", generate)
    result = diagnostics.trace_answer(runtime, messages, 123)
    assert calls == [123]
    assert runtime.tokenizer is tokenizer
    assert messages == original_messages
    assert result["legacy_decoded_answer"] == expected_legacy
    assert result["final_answer"] == "Observed answer."
    assert result["raw_trace"]["token_ids"] == continuation
    assert result["metrics"] == runtime.last_generation_metrics


def test_trace_restores_original_tokenizer_when_generation_raises(tmp_path, monkeypatch):
    tokenizer = TraceTokenizer()
    runtime = train.Runtime(SimpleNamespace(), tokenizer, config(tmp_path))

    def generate(loaded, messages, max_new_tokens, **kwargs):
        assert loaded.tokenizer is not tokenizer
        raise RuntimeError("simulated GPU failure")

    monkeypatch.setattr(train, "generate_answer", generate)
    with pytest.raises(RuntimeError, match="simulated GPU failure"):
        diagnostics.trace_answer(runtime, qa()["messages"][:-1], 64)
    assert runtime.tokenizer is tokenizer


def test_unrecognized_native_ending_is_rejected():
    tokenizer = TraceTokenizer()
    tokenizer.all_special_ids = [1, 2, 3, 5, 6, 7]
    with pytest.raises(ValueError):
        parse("Answer.<|return|>", tokenizer)


@pytest.mark.parametrize("bad_ids", [[99], [1, 1], [1001]])
def test_native_unknown_split_or_ordinary_tokens_fail_with_diagnostics(monkeypatch, bad_ids):
    tokenizer = TraceTokenizer()
    original_encode = tokenizer.encode

    def encode(text, **kwargs):
        return bad_ids if text == "<|start|>" else original_encode(text, **kwargs)

    monkeypatch.setattr(tokenizer, "encode", encode)
    with pytest.raises(ValueError, match="Invalid native start token") as failure:
        parse("Answer.<|return|>", tokenizer)
    assert f"encoded_ids={bad_ids!r}" in str(failure.value)
    assert "unk_token_id=99" in str(failure.value)


def test_native_marker_must_round_trip_exactly(monkeypatch):
    tokenizer = TraceTokenizer()
    original_decode = tokenizer.decode

    def decode(ids, **kwargs):
        return "<|different|>" if ids == [1] else original_decode(ids, **kwargs)

    monkeypatch.setattr(tokenizer, "decode", decode)
    with pytest.raises(ValueError, match="Invalid native start token"):
        parse("Answer.<|return|>", tokenizer)


def test_rendered_return_spelling_is_independent_of_header_family():
    tokenizer = TraceTokenizer()
    tokenizer.markers = [*tokenizer.markers, "<|fim_suffix|>"]
    tokenizer.all_special_ids = [*tokenizer.all_special_ids, 8]
    result = parse("Answer.<|fim_suffix|>", tokenizer, ending="<|fim_suffix|>")
    assert result["protocol"]["single_final_structure"]
    assert result["raw_trace"]["control_tokens"]["return"] == 8
    assert result["raw_trace"]["control_token_spellings"]["start"] == "<|start|>"
    assert result["raw_trace"]["control_token_spellings"]["return"] == "<|fim_suffix|>"


def test_inconsistent_prompt_boundary_stops_before_generation(tmp_path, monkeypatch):
    tokenizer = TraceTokenizer()
    runtime = train.Runtime(SimpleNamespace(), tokenizer, config(tmp_path))
    messages = qa()["messages"][:-1]
    full, _, _ = train.render_harmony(
        tokenizer, [*messages, {"role": "assistant", "content": ""}], runtime.config
    )
    original_encode = tokenizer.encode

    def encode(text, **kwargs):
        ids = original_encode(text, **kwargs)
        return [*ids, 100] if text == full else ids

    def generate(*args, **kwargs):
        pytest.fail("Invalid native grammar must be rejected before GPU generation")

    monkeypatch.setattr(tokenizer, "encode", encode)
    monkeypatch.setattr(train, "generate_answer", generate)
    with pytest.raises(ValueError, match="do not match rendered prompt boundaries"):
        diagnostics.trace_answer(runtime, messages, 64)
    assert runtime.tokenizer is tokenizer
