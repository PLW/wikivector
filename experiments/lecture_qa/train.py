"""Explicitly masked, single-GPU gpt-oss QLoRA experiment.

CPU preflight imports no training dependencies. GPU modes use the separately
pinned Unsloth / Transformers-v4 recipe. Nothing installs packages, publishes
weights, or merges the 120B checkpoint. A successful smoke report is evidence
from the machine that ran it; this source file is not a hardware qualification.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .model_snapshot import local_adapter_view, resolve_model_snapshot

MODEL_ID = "unsloth/gpt-oss-120b-unsloth-bnb-4bit"
IGNORE_INDEX = -100
ATTENTION_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
EXPERT_TARGETS = ["gate_up_proj", "down_proj"]
RECIPE_VERSIONS = {
    "torch": "2.9.1",
    "transformers": "4.57.6",
    "tokenizers": "0.22.2",
    "trl": "0.22.2",
    "peft": "0.18.1",
    "bitsandbytes": "0.48.2",
    "triton": "3.5.1",
}
RECIPE_COMMITS = {
    "unsloth": "29edef68a8815979bafbc864ac94372de4650c05",
    "unsloth-zoo": "2a80d543b9e22f68e051e32029c8a47005102895",
    "triton-kernels": "0add68262ab0a2e33b84524346cb27cbb2787356",
}
FINAL_HEADERS = (
    "<|start|>assistant<|channel|>final<|message|>",
    "<|im_start|>assistant<|meta_sep|>final<|im_sep|>",
)
TURN_ENDINGS = ("<|return|>", "<|fim_suffix|>")


def read_config(path: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Read config; relative paths are relative to the config file's directory."""
    if isinstance(path, dict):
        config = copy.deepcopy(path)
        base = Path.cwd()
    else:
        config_path = Path(path).expanduser().resolve()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        base = config_path.parent
    if not isinstance(config.get("model"), str) or not re.fullmatch(
        r"[\w.-]+/[\w.-]+", config["model"]
    ):
        raise ValueError("model must name a pinned Hugging Face model repository")
    if not re.fullmatch(r"[0-9a-f]{40}", str(config.get("model_revision", ""))):
        raise ValueError("model_revision must be the model's immutable 40-character commit SHA")
    loader = config.setdefault("loader", {})
    loader.setdefault("max_seq_length", 2048)
    loader.setdefault("load_in_4bit", True)
    loader.setdefault("dtype", "bfloat16")
    loader.setdefault("trust_remote_code", False)
    loader.setdefault("reasoning_effort", "low")
    loader.setdefault("template_date", "2026-12-07")
    date.fromisoformat(loader["template_date"])
    if loader["load_in_4bit"] is not True or loader["dtype"] != "bfloat16":
        raise ValueError("This H100 recipe requires load_in_4bit=true and dtype=bfloat16")
    if loader["trust_remote_code"] is not False:
        raise ValueError("This native Transformers model requires no remote Python code")
    if loader["reasoning_effort"] not in ("low", "medium", "high"):
        raise ValueError("reasoning_effort must be low, medium, or high")
    _positive_int(loader["max_seq_length"], "loader.max_seq_length")
    quantization = config.setdefault("quantization", {})
    quantization.setdefault("method", "bitsandbytes")
    quantization.setdefault("expected_bnb_4bit_quant_type", "nf4")
    if quantization["method"] != "bitsandbytes" or quantization[
        "expected_bnb_4bit_quant_type"
    ] not in ("nf4", "fp4"):
        raise ValueError("This recipe requires a prequantized bitsandbytes nf4 or fp4 checkpoint")
    adapter = config.setdefault("adapter", {})
    for key, default in {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ATTENTION_TARGETS,
        "lora_dropout": 0.0,
        "bias": "none",
    }.items():
        adapter.setdefault(key, default)
    _positive_int(adapter["r"], "adapter.r")
    _positive_int(adapter["lora_alpha"], "adapter.lora_alpha")
    targets = adapter["target_modules"]
    if (
        not isinstance(targets, list)
        or not targets
        or not set(targets) <= set(ATTENTION_TARGETS + EXPERT_TARGETS)
        or len(targets) != len(set(targets))
    ):
        raise ValueError(
            "Use unique attention targets and/or fused expert gate_up_proj and down_proj; "
            "gpt-oss has no separate gate_proj and up_proj matrices"
        )
    if adapter["bias"] != "none" or adapter["lora_dropout"] != 0:
        raise ValueError("The initial qualification recipe requires bias=none and lora_dropout=0")
    uses_experts = bool(set(targets) & set(EXPERT_TARGETS))
    adapter.setdefault("expert_last_n_layers", 4 if uses_experts else None)
    if adapter["expert_last_n_layers"] is not None:
        _positive_int(adapter["expert_last_n_layers"], "adapter.expert_last_n_layers")
        if not uses_experts:
            raise ValueError("expert_last_n_layers requires an expert adapter target")
    training = config.setdefault("training", {})
    for key, default in {
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 1e-4,
        "num_train_epochs": 1.0,
        "max_steps": -1,
        "seed": 3407,
        "logging_steps": 1,
        "save_steps": 50,
        "eval_steps": 50,
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
    }.items():
        training.setdefault(key, default)
    for key in (
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "logging_steps",
        "save_steps",
        "eval_steps",
    ):
        _positive_int(training[key], f"training.{key}")
    if training["max_steps"] != -1:
        _positive_int(training["max_steps"], "training.max_steps")
    for key in ("learning_rate", "num_train_epochs", "max_grad_norm"):
        if (
            not isinstance(training[key], (int, float))
            or not math.isfinite(training[key])
            or training[key] <= 0
        ):
            raise ValueError(f"training.{key} must be positive and finite")
    data = config.setdefault("data", {})
    data.setdefault("max_drop_fraction", 0.1)
    if not 0 <= data["max_drop_fraction"] < 1:
        raise ValueError("data.max_drop_fraction must be in [0, 1)")
    for key in ("train_jsonl", "validation_jsonl"):
        if not data.get(key):
            raise ValueError(f"data.{key} is required")
        data[key] = str(_resolve_path(base, data[key]))
    if not config.get("outputdir"):
        raise ValueError("outputdir is required")
    config["outputdir"] = str(_resolve_path(base, config["outputdir"]))
    return config


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _normal_question(row: dict[str, Any]) -> str:
    # Prefer the explicit question: the user message may also contain retrieved context.
    question = row.get("question", row["messages"][1]["content"])
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty text")
    return " ".join(
        re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", question).casefold()).split()
    )


def _row_id(row: dict[str, Any]) -> str:
    identifier = row.get("qa_id", row.get("id"))
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Every QA row needs a nonempty qa_id (or id)")
    if "qa_id" in row and "id" in row and row["qa_id"] != row["id"]:
        raise ValueError("Conflicting qa_id and id in a QA row")
    return identifier


def validate_row(row: dict[str, Any]) -> None:
    if not isinstance(row, dict):
        raise ValueError("Every QA row must be an object")
    identifier = _row_id(row)
    messages = row.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 3
        or any(not isinstance(message, dict) for message in messages)
    ):
        raise ValueError(f"{identifier}: expected exactly system, user, assistant messages")
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"{identifier}: expected exactly system, user, assistant messages")
    for message in messages:
        if set(message) != {"role", "content"}:
            raise ValueError(
                f"{identifier}: messages may only contain role and content; no reasoning"
            )
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{identifier}: empty message content")
        if re.search(r"<\|[^\r\n]*?\|>", content):
            raise ValueError(
                f"{identifier}: literal Harmony/special-token markers in message content"
            )
    sources = row.get("source_ids")
    if (
        not isinstance(sources, list)
        or not sources
        or any(not isinstance(source, str) or not source for source in sources)
    ):
        raise ValueError(f"{identifier}: source_ids must identify the source passages")
    if not isinstance(row.get("document_id"), str) or not row["document_id"]:
        raise ValueError(f"{identifier}: document_id is required for article-level splitting")
    _normal_question(row)


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    questions: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_row(row)
            row["id"] = _row_id(row)
            question = _normal_question(row)
            if row["id"] in seen or question in questions:
                raise ValueError(f"{path}:{line_number}: duplicate QA id or normalized question")
            seen.add(row["id"])
            questions.add(question)
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty QA dataset: {path}")
    return rows


def validate_split(train: list[dict[str, Any]], validation: list[dict[str, Any]]) -> None:
    for rows in (train, validation):
        for row in rows:
            validate_row(row)
    for description, left, right in (
        ("QA ids", {_row_id(row) for row in train}, {_row_id(row) for row in validation}),
        (
            "questions",
            {_normal_question(row) for row in train},
            {_normal_question(row) for row in validation},
        ),
        (
            "source passages",
            {s for row in train for s in row["source_ids"]},
            {s for row in validation for s in row["source_ids"]},
        ),
        (
            "source articles",
            {row["document_id"] for row in train},
            {row["document_id"] for row in validation},
        ),
    ):
        overlap = left & right
        if overlap:
            raise ValueError(f"Training/validation overlap in {description}: {sorted(overlap)[:5]}")


def _template_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    fixed_date = datetime.fromisoformat(config["loader"]["template_date"])
    return {
        "reasoning_effort": config["loader"]["reasoning_effort"],
        # Overrides the Jinja global used by the upstream native Harmony template.
        "strftime_now": fixed_date.strftime,
    }


def render_harmony(
    tokenizer: Any, messages: list[dict[str, str]], config: dict[str, Any]
) -> tuple[str, str, str]:
    """Return full text, exact assistant-answer prefix, and native turn terminator."""
    kwargs = _template_kwargs(config)
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=False, **kwargs
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, **kwargs
    )
    answer = messages[-1]["content"]
    for header in FINAL_HEADERS:
        prefix = prompt + header
        for ending in TURN_ENDINGS:
            if full == prefix + answer + ending:
                return full, prefix, ending
    raise ValueError(
        "Pinned tokenizer did not render the expected native Harmony final-answer structure; "
        "inspect its template instead of guessing an answer mask"
    )


def encode_example(tokenizer: Any, row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    validate_row(row)
    identifier = _row_id(row)
    full, prefix, ending = render_harmony(tokenizer, row["messages"], config)
    ids = list(tokenizer.encode(full, add_special_tokens=False))
    prefix_ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    ending_ids = list(tokenizer.encode(ending, add_special_tokens=False))
    if (
        len(ending_ids) != 1
        or ending_ids[0] not in tokenizer.all_special_ids
        or ending_ids[0] == getattr(tokenizer, "unk_token_id", None)
    ):
        raise ValueError("Harmony turn-ending marker must be one recognized special token")
    if ids[: len(prefix_ids)] != prefix_ids or ids[-1:] != ending_ids:
        raise ValueError(f"{identifier}: tokenizer changed the prompt/answer token boundary")
    answer_tokens = len(ids) - len(prefix_ids) - len(ending_ids)
    if answer_tokens < 1:
        raise ValueError(f"{identifier}: no assistant-answer tokens to train")
    return {
        "id": identifier,
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [IGNORE_INDEX] * len(prefix_ids) + ids[len(prefix_ids) :],
        "answer_start": len(prefix_ids),
        "answer_tokens": answer_tokens,
        "ending_token_id": ending_ids[0],
    }


def prepare_rows(
    tokenizer: Any, rows: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    limit = config["loader"]["max_seq_length"]
    for row in rows:
        item = encode_example(tokenizer, row, config)
        if len(item["input_ids"]) > limit:
            dropped.append(
                {
                    "id": _row_id(row),
                    "tokens": len(item["input_ids"]),
                    "answer_tokens": item["answer_tokens"],
                }
            )
        else:
            encoded.append(item)
    report = {
        "rows": len(rows),
        "accepted": len(encoded),
        "dropped_overlength": len(dropped),
        "dropped_examples": dropped,
        "max_seq_length": limit,
        "input_tokens": sum(len(row["input_ids"]) for row in encoded),
        "answer_tokens": sum(row["answer_tokens"] for row in encoded),
        "supervised_tokens": sum(row["answer_tokens"] + 1 for row in encoded),
        "max_accepted_tokens": max((len(row["input_ids"]) for row in encoded), default=0),
        "truncated_examples": 0,
        "samples": [
            {
                "id": row["id"],
                "tokens": len(row["input_ids"]),
                "answer_start": row["answer_start"],
                "answer_tokens": row["answer_tokens"],
                "ending_token_id": row["ending_token_id"],
            }
            for row in encoded[:3]
        ],
    }
    return encoded, report


def preflight(
    tokenizer: Any, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    train = read_rows(config["data"]["train_jsonl"])
    validation = read_rows(config["data"]["validation_jsonl"])
    validate_split(train, validation)
    train_encoded, train_report = prepare_rows(tokenizer, train, config)
    val_encoded, val_report = prepare_rows(tokenizer, validation, config)
    errors = []
    for name, report in (("train", train_report), ("validation", val_report)):
        if not report["accepted"]:
            errors.append(f"{name}: no examples fit the sequence limit")
        if report["dropped_overlength"] / report["rows"] > config["data"]["max_drop_fraction"]:
            errors.append(f"{name}: dropped fraction exceeds data.max_drop_fraction")
    report = {
        "status": "failed" if errors else "passed",
        "errors": errors,
        "model": config["model"],
        "model_revision": config["model_revision"],
        "chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode("utf-8")
        ).hexdigest(),
        "template_date": config["loader"]["template_date"],
        "train_sha256": file_sha256(config["data"]["train_jsonl"]),
        "validation_sha256": file_sha256(config["data"]["validation_jsonl"]),
        "train": train_report,
        "validation": val_report,
        "loss": "assistant final answer and native end-of-turn token; prompt and padding masked",
        "packing": False,
    }
    return train_encoded, val_encoded, report


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(target)


def padded_batch(features: list[dict[str, Any]], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Right padding preserves the answer mask, even when padding equals EOS."""
    if not features:
        raise ValueError("Cannot collate an empty batch")
    if any(not any(label != IGNORE_INDEX for label in row["labels"]) for row in features):
        raise ValueError("A training example has no supervised tokens")
    width = max(len(row["input_ids"]) for row in features)
    result: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in features:
        length = len(row["input_ids"])
        if not length or len(row["labels"]) != length or len(row["attention_mask"]) != length:
            raise ValueError("Mismatched input, mask, or label lengths")
        pad = width - length
        result["input_ids"].append(row["input_ids"] + [pad_token_id] * pad)
        result["attention_mask"].append(row["attention_mask"] + [0] * pad)
        result["labels"].append(row["labels"] + [IGNORE_INDEX] * pad)
    return result


def environment_snapshot() -> dict[str, Any]:
    packages: dict[str, Any] = {}
    for name in [*RECIPE_VERSIONS, *RECIPE_COMMITS, "accelerate", "datasets", "torchao"]:
        try:
            distribution = importlib.metadata.distribution(name)
            direct_url = distribution.read_text("direct_url.json")
            packages[name] = {
                "version": distribution.version,
                "direct_url": json.loads(direct_url) if direct_url else None,
            }
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "packages": packages}


def check_recipe() -> dict[str, Any]:
    environment = environment_snapshot()
    errors = []
    for name, expected in RECIPE_VERSIONS.items():
        installed = environment["packages"][name]
        if not installed or installed["version"].split("+")[0] != expected:
            errors.append(f"{name} must be {expected}")
    for name, expected in RECIPE_COMMITS.items():
        installed = environment["packages"][name]
        direct = (installed or {}).get("direct_url") or {}
        if direct.get("vcs_info", {}).get("commit_id") != expected:
            errors.append(f"{name} must be installed from immutable commit {expected}")
    if errors:
        raise RuntimeError("Unqualified recipe environment: " + "; ".join(errors))
    return environment


def inspect_quantization(model_config: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Verify the stored checkpoint representation; never reinterpret/requantize it."""
    if getattr(model_config, "model_type", None) != "gpt_oss":
        raise ValueError("The training recipe requires a gpt_oss checkpoint")
    stored = getattr(model_config, "quantization_config", None)
    as_dict = getattr(stored, "to_dict", None)
    if callable(as_dict):
        stored = as_dict()
    if not isinstance(stored, dict):
        raise ValueError("Checkpoint must already contain a bitsandbytes 4-bit quantization_config")
    method = stored.get("quant_method", "")
    actual = str(getattr(method, "value", method)).lower()
    if actual != "bitsandbytes" or not stored.get(
        "load_in_4bit", stored.get("_load_in_4bit", False)
    ):
        raise ValueError(
            "Checkpoint is not prequantized bitsandbytes 4-bit; no automatic conversion"
        )
    expected = config["quantization"]["expected_bnb_4bit_quant_type"]
    actual_type = stored.get("bnb_4bit_quant_type")
    if actual_type != expected:
        raise ValueError(
            f"Checkpoint stores {actual_type!r}, requested {expected!r}; changing a flag cannot "
            "convert prequantized weights. Supply a compatible pinned checkpoint."
        )
    return {
        "method": actual,
        "bnb_4bit_quant_type": actual_type,
        "checkpoint_quantization_config": copy.deepcopy(stored),
        "requantized": False,
    }


def resolve_target_modules(
    model: Any, requested: list[str], expert_last_n_layers: int | None = None
) -> dict[str, list[str]]:
    """Resolve observed linear modules; gate/up are one physical gpt-oss expert matrix."""
    layers = _positive_int(
        getattr(model.config, "num_hidden_layers", None), "model.config.num_hidden_layers"
    )
    if expert_last_n_layers is not None:
        _positive_int(expert_last_n_layers, "adapter.expert_last_n_layers")
        if expert_last_n_layers > layers:
            raise ValueError("expert_last_n_layers exceeds the model's layer count")
    first_expert_layer = 0 if expert_last_n_layers is None else layers - expert_last_n_layers
    matches: dict[str, list[str]] = {target: [] for target in requested}
    for path, module in model.named_modules():
        if not all(hasattr(module, name) for name in ("in_features", "out_features", "weight")):
            continue
        for target in requested:
            if target in ATTENTION_TARGETS:
                matched = path.endswith("." + target) or path == target
            else:
                group = "gate_up_projs" if target == "gate_up_proj" else "down_projs"
                expert = re.search(
                    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\." + group + r"\.\d+$", path
                )
                matched = expert is not None and first_expert_layer <= int(expert[1]) < layers
            if matched:
                matches[target].append(path)
    missing = [target for target, paths in matches.items() if not paths]
    if missing:
        raise ValueError(
            "Requested adapter targets matched no actual linear modules: "
            + ", ".join(missing)
            + ". Check the pinned gpt-oss linearization; do not silently train a different placement."
        )
    expected_expert_layers = set(range(first_expert_layer, layers))
    for target in set(requested) & set(EXPERT_TARGETS):
        observed_layers = set()
        for path in matches[target]:
            layer_match = re.search(r"(?:^|\.)layers\.(\d+)\.", path)
            if layer_match is None:
                raise ValueError(f"Resolved expert module has no layer index: {path}")
            observed_layers.add(int(layer_match[1]))
        if observed_layers != expected_expert_layers:
            raise ValueError(f"Incomplete requested expert-layer coverage for {target}")
    return matches


def adapter_placement_report(
    model: Any, resolved: dict[str, list[str]], expected_rank: int
) -> dict[str, Any]:
    modules = []
    observed: set[str] = set()
    for path, module in model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        original = next(
            (
                name
                for names in resolved.values()
                for name in names
                if path == name or path.endswith("." + name)
            ),
            None,
        )
        if original is None:
            raise ValueError(f"Unexpected LoRA placement: {path}")
        logical = next(target for target, names in resolved.items() if original in names)
        observed.add(original)
        for adapter_name in module.lora_A:
            a = module.lora_A[adapter_name].weight
            b = module.lora_B[adapter_name].weight
            a_shape, b_shape = list(a.shape), list(b.shape)
            if (
                len(a_shape) != 2
                or len(b_shape) != 2
                or a_shape[0] != b_shape[1]
                or a_shape[0] != expected_rank
            ):
                raise ValueError(
                    f"Unexpected LoRA matrix shapes/rank at {path}: {a_shape}, {b_shape}"
                )
            modules.append(
                {
                    "module_path": path,
                    "logical_target": logical,
                    "adapter": adapter_name,
                    "A_shape": a_shape,
                    "B_shape": b_shape,
                    "rank": a_shape[0],
                    "input_features": a_shape[1],
                    "output_features": b_shape[0],
                    "trainable_parameters": a.numel() + b.numel(),
                }
            )
    expected = {name for names in resolved.values() for name in names}
    if observed != expected:
        raise ValueError("Some resolved target modules did not receive LoRA adapters")
    trainable = [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise ValueError(
            "Expected only LoRA adapter parameters to be trainable; base must be frozen"
        )
    return {
        "requested_targets": list(resolved),
        "matched_module_counts": {target: len(paths) for target, paths in resolved.items()},
        "modules": modules,
        "trainable_parameters": sum(parameter.numel() for _, parameter in trainable),
        "base_frozen": True,
        "matrix_orientation": "A=[rank,in], B=[out,rank]; delta W=B@A",
    }


def _training_imports() -> tuple[Any, Any]:
    check_recipe()
    # Unsloth must patch Transformers before Transformers / PEFT are imported.
    # GPT-OSS uses FastModel. FastLanguageModel dispatches loading to it, but
    # inherits Llama mode helpers, which mishandle forwarded PEFT attributes.
    from unsloth import FastModel  # type: ignore[import-not-found]

    # isort: split
    import torch  # type: ignore[import-not-found]

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This initial recipe supports one training process / one GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe requires native bfloat16 support")
    return FastModel, torch


@dataclass
class Runtime:
    model: Any
    tokenizer: Any
    config: dict[str, Any]
    adapter_path: str | None = None
    last_generation_metrics: dict[str, Any] = field(default_factory=dict)
    quantization: dict[str, Any] = field(default_factory=dict)


def load_runtime(
    config: str | Path | dict[str, Any],
    adapter_path: str | Path | None = None,
    *,
    training: bool = False,
) -> Runtime:
    """Load for inference, or defer training mode until adapters are attached."""
    config = read_config(config)
    snapshot = resolve_model_snapshot(config)
    if adapter_path is not None:
        adapter_path = Path(adapter_path).resolve()
        manifest = json.loads((adapter_path / "runtime_manifest.json").read_text(encoding="utf-8"))
        if (manifest["model"], manifest["model_revision"]) != (
            config["model"],
            config["model_revision"],
        ):
            raise ValueError("Adapter was trained against a different pinned base checkpoint")
        if manifest["config"]["adapter"] != config["adapter"]:
            raise ValueError(
                "Adapter placement/rank differs from this trial's training configuration"
            )
        adapter_config = json.loads(
            (adapter_path / "adapter_config.json").read_text(encoding="utf-8")
        )
        if adapter_config.get("revision") != config["model_revision"]:
            raise ValueError("Saved adapter must pin the exact base model revision")
        if adapter_config.get("base_model_name_or_path") != config["model"]:
            raise ValueError("Saved adapter must name the configured base model repository")
    fast_model, torch = _training_imports()
    from transformers import AutoConfig

    quantization = inspect_quantization(
        AutoConfig.from_pretrained(
            str(snapshot),
            revision=config["model_revision"],
            trust_remote_code=False,
            local_files_only=True,
        ),
        config,
    )
    # Pinned Unsloth performs a Hub listing for repository IDs even in offline
    # mode. Its adapter path also drops the base revision. Use the actual cached
    # snapshot throughout, with a private adapter view to preserve the portable
    # saved metadata and Unsloth's native adapter post-patching behavior.
    with (
        local_adapter_view(adapter_path, snapshot)
        if adapter_path is not None
        else contextlib.nullcontext(snapshot)
    ) as model_path:
        model, tokenizer = fast_model.from_pretrained(
            model_name=str(model_path),
            revision=config["model_revision"],
            max_seq_length=config["loader"]["max_seq_length"],
            dtype=torch.bfloat16,
            load_in_4bit=True,
            full_finetuning=False,
            trust_remote_code=False,
            local_files_only=True,
            use_exact_model_name=True,
            device_map={"": 0},
            fast_inference=False,
            use_gradient_checkpointing="unsloth",
        )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Pinned tokenizer has no padding or EOS token")
    if (
        adapter_path is not None
        and hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest()
        != manifest["chat_template_sha256"]
    ):
        raise ValueError("Reloaded adapter tokenizer differs from the training tokenizer")
    inspect_quantization(model.config, config)
    if not training:
        fast_model.for_inference(model)
    return Runtime(
        model,
        tokenizer,
        config,
        str(adapter_path) if adapter_path else None,
        quantization=quantization,
    )


def generation_prefix(
    tokenizer: Any, messages: list[dict[str, str]], config: dict[str, Any]
) -> str:
    roles = [m.get("role") for m in messages]
    expected_roles = ["system"] + [
        "user" if i % 2 == 0 else "assistant" for i in range(len(messages) - 1)
    ]
    if len(messages) < 2 or len(messages) % 2 or roles != expected_roles:
        raise ValueError(
            "Generation requires system, optional user/assistant demonstrations, then user; "
            "no reference answer for the current question"
        )
    for message in messages:
        if set(message) != {"role", "content"} or not isinstance(message["content"], str):
            raise ValueError("Generation messages require only role and string content")
        if re.search(r"<\|[^\r\n]*?\|>", message["content"]):
            raise ValueError("Literal Harmony control tokens in generation message content")
    _, prefix, _ = render_harmony(
        tokenizer, [*messages, {"role": "assistant", "content": ""}], config
    )
    return prefix


def generate_answer(
    runtime: Runtime,
    messages: list[dict[str, str]],
    max_new_tokens: int = 256,
    *,
    disable_adapter: bool = False,
) -> str:
    """Generate a final answer only, with identical deterministic settings across arms."""
    import torch

    _positive_int(max_new_tokens, "max_new_tokens")
    prefix = generation_prefix(runtime.tokenizer, messages, runtime.config)
    ids = runtime.tokenizer.encode(prefix, add_special_tokens=False)
    if len(ids) + max_new_tokens > runtime.config["loader"]["max_seq_length"]:
        raise ValueError("Prompt plus answer budget exceeds max_seq_length; no silent truncation")
    _, _, ending = render_harmony(
        runtime.tokenizer, [*messages, {"role": "assistant", "content": ""}], runtime.config
    )
    stops = runtime.tokenizer.encode(ending, add_special_tokens=False)
    if (
        len(stops) != 1
        or stops[0] not in runtime.tokenizer.all_special_ids
        or stops[0] == getattr(runtime.tokenizer, "unk_token_id", None)
    ):
        raise ValueError("Tokenizer has no native Harmony turn-ending token")
    inputs = torch.tensor([ids], dtype=torch.long, device=runtime.model.device)
    context = contextlib.nullcontext()
    if disable_adapter and runtime.adapter_path:
        context = runtime.model.disable_adapter()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with context, torch.inference_mode():
        output = runtime.model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=stops,
            pad_token_id=runtime.tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    continuation = output[0, len(ids) :].tolist()
    decoded = runtime.tokenizer.decode(continuation, skip_special_tokens=True)
    if not isinstance(decoded, str):
        raise TypeError("Tokenizer.decode must return an answer string")
    answer = decoded.strip()
    runtime.last_generation_metrics = {
        "prompt_tokens": len(ids),
        "generated_tokens": len(continuation),
        "elapsed_seconds": duration,
        "tokens_per_second": len(continuation) / duration,
        "ended_with_turn_token": bool(continuation and continuation[-1] in stops),
        "generation_limit_reached": len(continuation) == max_new_tokens,
    }
    return answer


def run_training(config: dict[str, Any], mode: str, max_steps: int | None = None) -> dict[str, Any]:
    snapshot = resolve_model_snapshot(config)
    fast_model, torch = _training_imports()
    from transformers import AutoConfig, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    target = Path(config["outputdir"]) / mode
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing run: {target}; choose a new outputdir"
        )
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        str(snapshot),
        revision=config["model_revision"],
        trust_remote_code=False,
        local_files_only=True,
    )
    train_rows, val_rows, inspection = preflight(tokenizer, config)
    inspection["quantization"] = inspect_quantization(
        AutoConfig.from_pretrained(
            str(snapshot),
            revision=config["model_revision"],
            trust_remote_code=False,
            local_files_only=True,
        ),
        config,
    )
    write_json(target / "preflight.json", inspection)
    if inspection["errors"]:
        raise ValueError("Preflight failed: " + "; ".join(inspection["errors"]))
    if mode == "smoke":
        # Include long real examples to exercise memory; this is not a quality benchmark.
        train_rows = sorted(train_rows, key=lambda row: len(row["input_ids"]), reverse=True)[:128]
        val_rows = sorted(val_rows, key=lambda row: len(row["input_ids"]), reverse=True)[:32]
    runtime = load_runtime(config, training=True)
    # Unsloth may fix the native tokenizer. Require the same template and token IDs
    # as preflight so the measured loss mask belongs to the model's actual tokenizer.
    if str(runtime.tokenizer.chat_template) != str(tokenizer.chat_template):
        raise ValueError(
            "Unsloth changed the pinned chat template; requalify the tokenizer before training"
        )
    tokenizer_probe = read_rows(config["data"]["train_jsonl"])[0]
    if encode_example(runtime.tokenizer, tokenizer_probe, config) != encode_example(
        tokenizer, tokenizer_probe, config
    ):
        raise ValueError("Loaded tokenizer changed token IDs or answer labels after preflight")
    resolved = resolve_target_modules(
        runtime.model,
        config["adapter"]["target_modules"],
        config["adapter"]["expert_last_n_layers"],
    )
    model = fast_model.get_peft_model(
        runtime.model,
        r=config["adapter"]["r"],
        lora_alpha=config["adapter"]["lora_alpha"],
        target_modules=sorted({name for names in resolved.values() for name in names}),
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config["training"]["seed"],
        use_rslora=False,
        loftq_config=None,
    )
    fast_model.for_training(model, use_gradient_checkpointing="unsloth")
    model.config.use_cache = False
    for adapter_config in model.peft_config.values():
        adapter_config.revision = config["model_revision"]
        adapter_config.base_model_name_or_path = config["model"]
    trainable = [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise ValueError("Expected only LoRA adapter parameters to be trainable")
    placement = adapter_placement_report(model, resolved, config["adapter"]["r"])
    placement["expert_last_n_layers"] = config["adapter"]["expert_last_n_layers"]
    write_json(target / "adapter_placement.json", placement)
    print(
        json.dumps(
            {
                "event": "adapter_placement",
                "trainable_parameters": placement["trainable_parameters"],
                "matched_module_counts": placement["matched_module_counts"],
                "expert_last_n_layers": placement["expert_last_n_layers"],
            }
        ),
        flush=True,
    )
    measurements: dict[str, Any] = {
        "input_tokens": 0,
        "supervised_tokens": 0,
        "microbatches": 0,
        "observed_nonzero_lora_gradient": False,
        "finite_training_loss": True,
    }

    class MeasuredTrainer(Trainer):
        def training_step(
            self, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any
        ) -> Any:
            measurements["input_tokens"] += int(inputs["attention_mask"].sum().item())
            measurements["supervised_tokens"] += int(
                (inputs["labels"][:, 1:] != IGNORE_INDEX).sum().item()
            )
            measurements["microbatches"] += 1
            loss = super().training_step(model, inputs, *args, **kwargs)
            if not bool(torch.isfinite(loss).all().item()):
                measurements["finite_training_loss"] = False
                raise FloatingPointError("Training loss became non-finite")
            return loss

    class GradientCheck(TrainerCallback):
        def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if measurements["observed_nonzero_lora_gradient"]:
                return
            norms = [
                parameter.grad.detach().float().norm()
                for _, parameter in trainable
                if parameter.grad is not None
            ]
            if not norms:
                raise RuntimeError("No adapter gradients reached the optimizer")
            norms_tensor = torch.stack(norms)
            if not bool(torch.isfinite(norms_tensor).all().item()):
                raise FloatingPointError("Non-finite LoRA gradients")
            measurements["observed_nonzero_lora_gradient"] = bool((norms_tensor > 0).any().item())
            if not measurements["observed_nonzero_lora_gradient"]:
                raise RuntimeError("Every LoRA gradient is zero")

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        batch = padded_batch(features, runtime.tokenizer.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

    training = config["training"]
    steps = (
        max_steps if max_steps is not None else (20 if mode == "smoke" else training["max_steps"])
    )
    if steps != -1:
        _positive_int(steps, "max_steps")
    args = TrainingArguments(
        output_dir=str(target / "checkpoints"),
        per_device_train_batch_size=training["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        learning_rate=training["learning_rate"],
        num_train_epochs=training["num_train_epochs"],
        max_steps=steps,
        warmup_ratio=training["warmup_ratio"],
        weight_decay=training["weight_decay"],
        max_grad_norm=training["max_grad_norm"],
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        logging_steps=training["logging_steps"],
        save_strategy="steps",
        save_steps=training["save_steps"],
        save_total_limit=2,
        eval_strategy="no" if mode == "smoke" else "steps",
        eval_steps=training["eval_steps"],
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to=[],
        dataloader_num_workers=0,
        seed=training["seed"],
        data_seed=training["seed"],
    )
    trainer = MeasuredTrainer(
        model=model,
        processing_class=runtime.tokenizer,
        args=args,
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=collate,
        callbacks=[GradientCheck()],
    )
    environment = environment_snapshot()
    environment["cuda"] = torch.version.cuda
    environment["device"] = torch.cuda.get_device_name(0)
    environment["device_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    write_json(target / "config.json", config)
    write_json(target / "environment.json", environment)
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, check=True
    )
    (target / "requirements-observed.lock").write_text(freeze.stdout, encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    measurements.update(
        {
            "elapsed_seconds": elapsed,
            "input_tokens_per_second": measurements["input_tokens"] / elapsed,
            "supervised_tokens_per_second": measurements["supervised_tokens"] / elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "optimizer_steps": trainer.state.global_step,
            "trainable_parameters": sum(parameter.numel() for _, parameter in trainable),
            "trainable_parameter_names": [name for name, _ in trainable],
            "train_metrics": result.metrics,
            "adapter_placement": placement,
            "quantization": runtime.quantization,
        }
    )
    if not measurements["observed_nonzero_lora_gradient"]:
        raise RuntimeError("No optimizer step with a nonzero LoRA gradient was observed")
    measurements["validation"] = trainer.evaluate()
    if not math.isfinite(measurements["validation"]["eval_loss"]):
        raise FloatingPointError("Validation loss became non-finite")
    adapter_dir = target / "adapter"
    trainer.save_model(str(adapter_dir))
    runtime.tokenizer.save_pretrained(str(adapter_dir))
    write_json(
        adapter_dir / "runtime_manifest.json",
        {
            "model": config["model"],
            "model_revision": config["model_revision"],
            "chat_template_sha256": inspection["chat_template_sha256"],
            "train_sha256": inspection["train_sha256"],
            "validation_sha256": inspection["validation_sha256"],
            "config": config,
            "environment": environment,
            "quantization": runtime.quantization,
            "adapter_placement": placement,
        },
    )
    measurements.update(
        {
            "status": "training_completed_reload_required",
            "mode": mode,
            "adapter_path": str(adapter_dir),
            "preflight": inspection,
        }
    )
    write_json(target / "training_report.json", measurements)
    return measurements


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("inspect", "smoke", "train", "reload"), required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--adapter", help="Saved adapter directory for reload mode")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    arguments = parser.parse_args(argv)
    config = read_config(arguments.config)
    if arguments.mode == "inspect":
        snapshot = resolve_model_snapshot(config, require_weights=False)
        from transformers import AutoConfig, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            str(snapshot),
            revision=config["model_revision"],
            trust_remote_code=False,
            local_files_only=True,
        )
        _, _, report = preflight(tokenizer, config)
        report["quantization"] = inspect_quantization(
            AutoConfig.from_pretrained(
                str(snapshot),
                revision=config["model_revision"],
                trust_remote_code=False,
                local_files_only=True,
            ),
            config,
        )
        write_json(Path(config["outputdir"]) / "preflight.json", report)
        print(json.dumps(report, indent=2))
        return 1 if report["errors"] else 0
    if arguments.mode == "reload":
        if not arguments.adapter:
            parser.error("--adapter is required for reload mode")
        runtime = load_runtime(config, arguments.adapter)
        candidates = read_rows(config["data"]["validation_jsonl"])
        row = next(
            (
                candidate
                for candidate in candidates
                if len(
                    runtime.tokenizer.encode(
                        generation_prefix(runtime.tokenizer, candidate["messages"][:-1], config),
                        add_special_tokens=False,
                    )
                )
                + arguments.max_new_tokens
                <= config["loader"]["max_seq_length"]
            ),
            None,
        )
        if row is None:
            raise ValueError("No validation prompt fits the requested reload answer budget")
        answer = generate_answer(runtime, row["messages"][:-1], arguments.max_new_tokens)
        passed = bool(answer and runtime.last_generation_metrics["ended_with_turn_token"])
        report = {
            "status": "passed" if passed else "failed",
            "id": row["id"],
            "answer": answer,
            **runtime.last_generation_metrics,
        }
        write_json(Path(arguments.adapter).parent / "reload_report.json", report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if passed else 1
    try:
        report = run_training(config, arguments.mode, arguments.max_steps)
    except RuntimeError as error:
        if (
            error.__class__.__name__ != "OutOfMemoryError"
            and "out of memory" not in str(error).lower()
        ):
            raise
        failure = {
            "status": "failed_out_of_memory",
            "error": str(error),
            "config": config,
            "retry": "Use a new output directory and reduce rank, expert layers, batch, or sequence length; rerun smoke.",
        }
        write_json(Path(config["outputdir"]) / arguments.mode / "failure_report.json", failure)
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 2
    summary = {
        key: report[key]
        for key in (
            "status",
            "mode",
            "adapter_path",
            "optimizer_steps",
            "elapsed_seconds",
            "input_tokens_per_second",
            "supervised_tokens_per_second",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "trainable_parameters",
            "validation",
        )
    }
    summary["report"] = str(Path(config["outputdir"]) / arguments.mode / "training_report.json")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
