"""No-GPU checks for the dangerous boundaries in the isolated training experiment."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa.train import (
    FINAL_HEADERS,
    IGNORE_INDEX,
    MODEL_ID,
    adapter_placement_report,
    encode_example,
    generation_prefix,
    inspect_quantization,
    padded_batch,
    preflight,
    prepare_rows,
    read_config,
    read_rows,
    resolve_target_modules,
    validate_split,
)


class HarmonyTokenizer:
    """Character tokenizer with atomic special tokens; models no GPU behavior."""

    all_special_ids = [1, 2, 3, 4, 5, 6]
    markers = ["<|start|>", "<|channel|>", "<|message|>", "<|return|>", "<|end|>"]
    chat_template = "fake native Harmony template for boundary tests"
    pad_token_id = 4  # Intentionally also the answer terminator.

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        result = []
        while text:
            for token_id, marker in enumerate(self.markers, 1):
                if text.startswith(marker):
                    result.append(token_id)
                    text = text[len(marker) :]
                    break
            else:
                result.append(ord(text[0]) + 100)
                text = text[1:]
        return result

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        assert kwargs["tokenize"] is False
        assert kwargs["add_generation_prompt"] is False
        frozen_date = kwargs["strftime_now"]("%Y-%m-%d")
        text = f"<|start|>system<|message|>{frozen_date}<|end|>"
        for message in messages:
            if message["role"] == "assistant":
                text += FINAL_HEADERS[0] + message["content"] + "<|return|>"
            else:
                text += f"<|start|>{message['role']}<|message|>{message['content']}<|end|>"
        return text


def config(tmp_path: Path) -> dict:
    return read_config(
        {
            "model": MODEL_ID,
            "model_revision": "a" * 40,
            "loader": {"max_seq_length": 2048, "template_date": "2026-12-07"},
            "data": {
                "train_jsonl": str(tmp_path / "train.jsonl"),
                "validation_jsonl": str(tmp_path / "validation.jsonl"),
            },
            "outputdir": str(tmp_path / "output"),
        }
    )


def qa(identifier: str = "a", source: str = "article-a", answer: str = "The final answer.") -> dict:
    return {
        "id": identifier,
        "question": f"What is {identifier}?",
        "source_ids": [source + "-passage"],
        "document_id": source,
        "messages": [
            {"role": "system", "content": "Use supplied evidence."},
            {"role": "user", "content": f"What is {identifier}? Evidence text."},
            {"role": "assistant", "content": answer},
        ],
    }


def write_rows(path: str, rows: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_only_answer_and_native_terminator_receive_loss(tmp_path: Path) -> None:
    tokenizer = HarmonyTokenizer()
    row = qa()
    result = encode_example(tokenizer, row, config(tmp_path))
    start = result["answer_start"]
    expected = tokenizer.encode(
        row["messages"][-1]["content"] + "<|return|>", add_special_tokens=False
    )
    assert all(label == IGNORE_INDEX for label in result["labels"][:start])
    assert result["labels"][start:] == expected
    assert result["labels"][-1] == 4
    assert result["answer_tokens"] == len(expected) - 1


def test_padding_equal_to_eos_does_not_mask_real_answer_ending(tmp_path: Path) -> None:
    tokenizer = HarmonyTokenizer()
    settings = config(tmp_path)
    short = encode_example(tokenizer, qa(), settings)
    long = encode_example(tokenizer, qa("b", answer="A much longer final answer."), settings)
    batch = padded_batch([short, long], tokenizer.pad_token_id)
    final_position = len(short["input_ids"]) - 1
    assert batch["labels"][0][final_position] == tokenizer.pad_token_id
    assert all(value == IGNORE_INDEX for value in batch["labels"][0][final_position + 1 :])
    assert all(value == 0 for value in batch["attention_mask"][0][final_position + 1 :])


def test_overlength_drops_whole_example_without_destroying_answer(tmp_path: Path) -> None:
    tokenizer = HarmonyTokenizer()
    settings = config(tmp_path)
    short = qa()
    long = qa("b", answer="long answer " * 300)
    settings["loader"]["max_seq_length"] = len(
        encode_example(tokenizer, short, settings)["input_ids"]
    )
    encoded, report = prepare_rows(tokenizer, [short, long], settings)
    assert [row["id"] for row in encoded] == ["a"]
    assert report["dropped_overlength"] == 1
    assert report["dropped_examples"][0]["id"] == "b"
    assert report["truncated_examples"] == 0
    assert encoded[0]["labels"][-1] == 4


def test_preflight_records_failure_for_empty_fit_and_excessive_drops(tmp_path: Path) -> None:
    settings = config(tmp_path)
    settings["loader"]["max_seq_length"] = 1
    write_rows(settings["data"]["train_jsonl"], [qa()])
    write_rows(settings["data"]["validation_jsonl"], [qa("b", "article-b")])
    train, validation, report = preflight(HarmonyTokenizer(), settings)
    assert train == validation == []
    assert report["status"] == "failed"
    assert any("no examples" in error for error in report["errors"])
    assert report["train"]["dropped_overlength"] == 1


def test_validation_rejects_source_and_normalized_question_leakage() -> None:
    same_article = qa("b", "article-a")
    same_article["source_ids"] = ["different-passage-of-same-article"]
    with pytest.raises(ValueError, match="source articles"):
        validate_split([qa()], [same_article])
    train = qa()
    heldout = qa("b", "article-b")
    heldout["question"] = " WHAT  IS A? "
    with pytest.raises(ValueError, match="questions"):
        validate_split([train], [heldout])


def test_question_duplication_with_different_evidence_is_rejected(tmp_path: Path) -> None:
    first, second = qa(), qa("b", "article-b")
    second["question"] = first["question"]
    path = tmp_path / "duplicate.jsonl"
    write_rows(str(path), [first, second])
    with pytest.raises(ValueError, match="duplicate"):
        read_rows(path)


@pytest.mark.parametrize("mutation", ["thinking", "special-token", "empty-answer"])
def test_invalid_answers_fail_before_tokenization(tmp_path: Path, mutation: str) -> None:
    row = qa()
    if mutation == "thinking":
        row["messages"][-1]["thinking"] = "Synthetic hidden reasoning"
    elif mutation == "special-token":
        row["messages"][-1]["content"] += "<|return|>"
    else:
        row["messages"][-1]["content"] = " "
    with pytest.raises(ValueError):
        encode_example(HarmonyTokenizer(), row, config(tmp_path))


def test_token_boundary_mismatch_is_not_silently_masked(tmp_path: Path) -> None:
    class BrokenTokenizer(HarmonyTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            ids = super().encode(text, add_special_tokens=add_special_tokens)
            if text.endswith("<|return|>") and not text.startswith("<|return|>"):
                ids[0] += 1
            return ids

    with pytest.raises(ValueError, match="token boundary"):
        encode_example(BrokenTokenizer(), qa(), config(tmp_path))


def test_generation_has_final_header_and_no_reference_answer(tmp_path: Path) -> None:
    tokenizer = HarmonyTokenizer()
    settings = config(tmp_path)
    row = qa()
    prefix = generation_prefix(tokenizer, row["messages"][:-1], settings)
    assert prefix.endswith(FINAL_HEADERS[0])
    assert row["messages"][-1]["content"] not in prefix
    assert "2026-12-07" in prefix
    with pytest.raises(ValueError, match="no reference answer"):
        generation_prefix(tokenizer, row["messages"], settings)


def test_config_requires_immutable_model_revision_and_physical_targets(
    tmp_path: Path,
) -> None:
    settings = config(tmp_path)
    bad = copy.deepcopy(settings)
    bad["model_revision"] = "main"
    with pytest.raises(ValueError, match="immutable"):
        read_config(bad)
    bad = copy.deepcopy(settings)
    bad["adapter"]["target_modules"] = ["gate_proj"]
    with pytest.raises(ValueError, match="fused expert"):
        read_config(bad)


def test_empty_or_unsupervised_batches_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        padded_batch([], 0)
    with pytest.raises(ValueError, match="no supervised"):
        padded_batch([{"input_ids": [1], "attention_mask": [1], "labels": [-100]}], 0)


def test_bank_qa_id_is_accepted_and_article_id_is_required(tmp_path: Path) -> None:
    row = qa()
    row["qa_id"] = row.pop("id")
    assert encode_example(HarmonyTokenizer(), row, config(tmp_path))["id"] == "a"
    row.pop("document_id")
    with pytest.raises(ValueError, match="document_id"):
        encode_example(HarmonyTokenizer(), row, config(tmp_path))


def test_generation_accepts_fixed_demonstrations_without_test_answer(tmp_path: Path) -> None:
    demo = qa()["messages"]
    current = {"role": "user", "content": "A new question?"}
    prefix = generation_prefix(HarmonyTokenizer(), [*demo, current], config(tmp_path))
    assert demo[-1]["content"] in prefix
    assert "A new question?" in prefix
    assert prefix.endswith(FINAL_HEADERS[0])


def test_quantization_is_verified_without_reinterpreting_stored_weights(tmp_path: Path) -> None:
    stored = SimpleNamespace(
        model_type="gpt_oss",
        quantization_config={
            "quant_method": "bitsandbytes",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
        },
    )
    settings = config(tmp_path)
    assert inspect_quantization(stored, settings)["requantized"] is False
    settings["quantization"]["expected_bnb_4bit_quant_type"] = "fp4"
    with pytest.raises(ValueError, match="changing a flag cannot"):
        inspect_quantization(stored, settings)
    stored.quantization_config = {"quant_method": "mxfp4"}
    with pytest.raises(ValueError, match="not prequantized bitsandbytes"):
        inspect_quantization(stored, settings)


def fake_linear() -> SimpleNamespace:
    return SimpleNamespace(in_features=10, out_features=20, weight=object())


def test_target_resolution_keeps_all_attention_and_only_last_expert_layers() -> None:
    modules = []
    for layer in range(4):
        modules.append((f"model.layers.{layer}.self_attn.q_proj", fake_linear()))
        for expert in range(2):
            for projection in ("gate_up_projs", "down_projs"):
                modules.append(
                    (f"model.layers.{layer}.mlp.experts.{projection}.{expert}", fake_linear())
                )
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=4), named_modules=lambda: modules
    )
    result = resolve_target_modules(model, ["q_proj", "gate_up_proj", "down_proj"], 2)
    assert len(result["q_proj"]) == 4
    assert len(result["gate_up_proj"]) == len(result["down_proj"]) == 4
    assert all("layers.2." in path or "layers.3." in path for path in result["gate_up_proj"])
    with pytest.raises(ValueError, match="matched no actual"):
        resolve_target_modules(model, ["k_proj"])
    with pytest.raises(ValueError, match="exceeds"):
        resolve_target_modules(model, ["gate_up_proj"], 5)


def test_actual_lora_shapes_counts_and_frozen_base_are_verified() -> None:
    def parameter(shape: tuple[int, int], trainable: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            shape=shape, numel=lambda: shape[0] * shape[1], requires_grad=trainable
        )

    a, b = parameter((8, 10)), parameter((20, 8))
    module = SimpleNamespace(
        lora_A={"default": SimpleNamespace(weight=a)}, lora_B={"default": SimpleNamespace(weight=b)}
    )
    base = parameter((20, 10), False)
    parameters = [
        ("projection.lora_A.default.weight", a),
        ("projection.lora_B.default.weight", b),
        ("projection.base_layer.weight", base),
    ]
    model = SimpleNamespace(
        named_modules=lambda: [("base_model.model.model.layers.0.self_attn.q_proj", module)],
        named_parameters=lambda: parameters,
    )
    resolved = {"q_proj": ["model.layers.0.self_attn.q_proj"]}
    report = adapter_placement_report(model, resolved, 8)
    assert report["trainable_parameters"] == 240
    assert report["modules"][0]["A_shape"] == [8, 10]
    assert report["modules"][0]["B_shape"] == [20, 8]
    assert report["base_frozen"] is True
    base.requires_grad = True
    with pytest.raises(ValueError, match="base must be frozen"):
        adapter_placement_report(model, resolved, 8)
