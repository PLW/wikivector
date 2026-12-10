"""Bounded base/adapter comparisons of an existing smoke checkpoint.

This command never trains or qualifies an adapter. It preserves the failed reload
report and uses the same generation helper as reload and evaluation. Its shorter
answer budget is useful for diagnosis, not a replacement acceptance threshold.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import generation_panel, harmony_diagnostics, train
from .common import file_sha256, fingerprint, read_json, write_bytes, write_json

VERSION = "lecture-qa-generation-diagnostics.v2"
CORE_TOPIC = re.compile(
    r"\b(?:neural networks?|transformers?|large language models?|language models?|"
    r"self.attention|backpropagation|fine.tuning|tokenization|reinforcement learning|"
    r"deep learning|diffusion models?|retrieval.augmented|quantization|"
    r"knowledge distillation|gradient descent|LoRA|BERT|GPT)\b",
    re.IGNORECASE,
)


def progress(event: str, **fields: Any) -> None:
    print(
        "[generation-diagnostics] " + json.dumps({"event": event, **fields}),
        file=sys.stderr,
        flush=True,
    )


@contextlib.contextmanager
def heartbeat(interval: float, **fields: Any):
    """Keep long model loads and decoding visible without touching the GPU."""
    stopped = threading.Event()
    started = time.monotonic()

    def emit() -> None:
        while not stopped.wait(interval):
            progress("heartbeat", elapsed_seconds=round(time.monotonic() - started, 1), **fields)

    thread = threading.Thread(target=emit, name="generation-diagnostics-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def _artifact_hashes(adapter: Path) -> dict[str, str]:
    paths = [path for path in adapter.rglob("*") if path.is_file()]
    paths += [
        path
        for path in (adapter.parent / "reload_report.json", adapter.parent / "training_report.json")
        if path.is_file()
    ]
    return {str(path.resolve()): file_sha256(path) for path in sorted(paths)}


def _adapter_state(model: Any) -> dict[str, Any]:
    layers = []
    for name, layer in model.named_modules():
        if hasattr(layer, "lora_A") and hasattr(layer, "lora_B"):
            layers.append(
                {
                    "name": name,
                    "enabled": not bool(layer.disable_adapters),
                    "merged": bool(layer.merged),
                    "active_adapters": list(layer.active_adapters),
                }
            )
    if not layers:
        raise ValueError("No LoRA layers were found in the saved adapter runtime")
    status = None
    if callable(getattr(model, "get_model_status", None)):
        value = model.get_model_status()
        status = dataclasses.asdict(value) if dataclasses.is_dataclass(value) else dict(value)
    return {"layers": layers, "model_status": status}


def _require_adapter_state(state: dict[str, Any], *, enabled: bool) -> None:
    if any(layer["merged"] or layer["enabled"] is not enabled for layer in state["layers"]):
        raise ValueError("LoRA layers are merged or have inconsistent adapter enablement")
    active = {tuple(layer["active_adapters"]) for layer in state["layers"]}
    if len(active) != 1 or not next(iter(active)):
        raise ValueError("LoRA layers have irregular active adapters")
    status = state["model_status"] or {}
    for key in ("enabled", "active_adapters", "merged_adapters"):
        if status.get(key) == "irregular":
            raise ValueError("PEFT reports irregular adapter state")
    if "enabled" in status and status["enabled"] is not enabled:
        raise ValueError("PEFT model and LoRA layer enablement disagree")


def _callable_name(method: Any) -> str:
    if isinstance(method, functools.partial):
        return "functools.partial(" + _callable_name(method.func) + ")"
    function = getattr(method, "__func__", method)
    return (
        str(getattr(function, "__module__", "unknown"))
        + "."
        + str(getattr(function, "__qualname__", type(function).__qualname__))
    )


def _runtime_details(runtime: train.Runtime) -> dict[str, Any]:
    model = runtime.model
    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    return {
        "model_class": type(model).__module__ + "." + type(model).__qualname__,
        "base_class": type(base).__module__ + "." + type(base).__qualname__,
        "generate_callable": _callable_name(model.generate),
        "base_generate_callable": _callable_name(base.generate),
        "generation_config_cache_implementation": getattr(
            model.generation_config, "cache_implementation", None
        ),
        "cache_observation": "Configuration only; the generation wrapper may override it. "
        "A null default does not mean caching is disabled.",
        "model_config_use_cache": getattr(model.config, "use_cache", None),
        "generation_helper_use_cache": True,
        "quantization": runtime.quantization,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "UNSLOTH_DISABLE_FAST_GENERATION",
                "UNSLOTH_DISABLE_STATIC_GENERATION",
            )
        },
    }


def _prompt_case(
    tokenizer: Any,
    config: dict[str, Any],
    row: dict[str, Any],
    *,
    name: str,
    selection: dict[str, Any],
    budget: int,
) -> dict[str, Any]:
    messages = row["messages"][:-1]
    prefix = train.generation_prefix(tokenizer, messages, config)
    ids = tokenizer.encode(prefix, add_special_tokens=False)
    if len(ids) + budget > config["loader"]["max_seq_length"]:
        raise ValueError(f"Diagnostic prompt {name} does not fit the requested answer budget")
    encoded = train.encode_example(tokenizer, row, config)
    return {
        "name": name,
        "id": row["id"],
        "selection": selection,
        "document_id": row.get("document_id"),
        "source_ids": row.get("source_ids", []),
        "title": row.get("title"),
        "question": row.get("question", messages[-1]["content"]),
        "reference_answer": row["messages"][-1]["content"],
        "reference_answer_tokens": encoded["answer_tokens"],
        "messages": messages,
        "rendered_prefix": prefix,
        "prompt_token_ids": ids,
        "prompt_tokens": len(ids),
        "prompt_sha256": fingerprint(prefix),
        "ending_token_id": encoded["ending_token_id"],
        "ending_is_supervised": encoded["labels"][-1] == encoded["ending_token_id"],
        "answer_start": encoded["answer_start"],
        "reference_is_not_model_input": True,
    }


def select_cases(
    runtime: train.Runtime, reload_report: dict[str, Any], max_new_tokens: int
) -> list[dict[str, Any]]:
    """Use the original reload row and a smoke-subset member, deterministically."""
    config, tokenizer = runtime.config, runtime.tokenizer
    training = train.read_rows(config["data"]["train_jsonl"])
    validation = train.read_rows(config["data"]["validation_jsonl"])
    train.validate_split(training, validation)
    matching = [row for row in validation if row["id"] == reload_report.get("id")]
    if len(matching) != 1:
        raise ValueError("Saved reload ID does not uniquely identify a validation example")
    encoded, _ = train.prepare_rows(tokenizer, training, config)
    subset = sorted(encoded, key=lambda row: len(row["input_ids"]), reverse=True)[:128]
    lookup = {row["id"]: row for row in training}
    if len(lookup) != len(training):
        raise ValueError("Training example IDs are not unique")
    eligible = [
        row
        for row in subset
        if row["answer_start"] + max_new_tokens <= config["loader"]["max_seq_length"]
    ]
    if not eligible:
        raise ValueError("No original smoke-training prompt fits the diagnostic answer budget")

    def is_core(row: dict[str, Any]) -> bool:
        source = lookup[row["id"]]
        return bool(
            CORE_TOPIC.search(
                str(source.get("question", "")) + " " + source["messages"][-1]["content"]
            )
        )

    # IDs break ties rather than selecting a favorable generated answer.
    selected = min(eligible, key=lambda row: (not is_core(row), row["id"]))
    return [
        _prompt_case(
            tokenizer,
            config,
            matching[0],
            name="failed_reload",
            selection={"method": "exact ID from saved reload report", "split": "validation"},
            budget=max_new_tokens,
        ),
        _prompt_case(
            tokenizer,
            config,
            lookup[selected["id"]],
            name="smoke_training",
            selection={
                "method": "core-term preference then ID within longest 128 accepted rows",
                "split": "train",
                "smoke_subset_size": len(subset),
                "smoke_subset_ids_sha256": fingerprint([r["id"] for r in subset]),
                "core_term_preference_matched": is_core(selected),
                "not_a_relevance_judgment": True,
            },
            budget=max_new_tokens,
        ),
    ]


def repetition_observation(answer: str) -> dict[str, Any]:
    """Describe repetition without treating a lexical heuristic as a quality verdict."""
    sentences = [
        " ".join(part.lower().split()) for part in re.split(r"(?<=[.!?])\s+", answer.strip())
    ]
    counts = Counter(part for part in sentences if len(part.split()) >= 5)
    largest = max(counts.values(), default=0)
    return {
        "repeated_sentence_observed": largest >= 3,
        "max_identical_sentence_count": largest,
        "scope": "Exact normalized sentences of at least five words; descriptive only.",
    }


def _configure_backend() -> None:
    if os.environ.get("UNSLOTH_DISABLE_FAST_GENERATION") not in (None, "0"):
        raise ValueError("This diagnostic requires the existing default generation backend")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _state_summary(state: dict[str, Any]) -> dict[str, Any]:
    layers = state["layers"]
    return {
        "layers": len(layers),
        "enabled": sum(layer["enabled"] for layer in layers),
        "merged": sum(layer["merged"] for layer in layers),
        "sha256": fingerprint(state),
    }


def run_diagnostics(
    config: str | Path | dict[str, Any],
    adapter: str | Path,
    output: str | Path,
    *,
    max_new_tokens: int = 128,
    progress_interval_seconds: float = 30,
    dev_panel_policy: str | Path | None = None,
) -> dict[str, Any]:
    settings = train.read_config(config)
    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or not 1 <= max_new_tokens <= 384
    ):
        raise ValueError("Diagnostic max_new_tokens must be between 1 and 384")
    if not math.isfinite(progress_interval_seconds) or progress_interval_seconds <= 0:
        raise ValueError("Heartbeat interval must be positive and finite")
    adapter, output = Path(adapter).expanduser().resolve(), Path(output).expanduser().resolve()
    if output == adapter or adapter in output.parents:
        raise ValueError("Diagnostic output must be outside the saved adapter directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Diagnostic output must be a new or empty directory; no overwrite")
    manifest = read_json(adapter / "runtime_manifest.json")
    if train.read_config(manifest["config"]) != settings:
        raise ValueError("Diagnostic configuration differs from the saved adapter configuration")
    hashes = {
        key: file_sha256(settings["data"][path])
        for key, path in (
            ("train_sha256", "train_jsonl"),
            ("validation_sha256", "validation_jsonl"),
        )
    }
    if any(manifest.get(key) != value for key, value in hashes.items()):
        raise ValueError("Training or validation data changed since the adapter was saved")
    training_path = adapter.parent / "training_report.json"
    training_report = read_json(training_path)
    steps = training_report.get("optimizer_steps")
    if (
        training_report.get("mode") != "smoke"
        or training_report.get("status") != "training_completed_reload_required"
        or not isinstance(steps, int)
        or isinstance(steps, bool)
        or steps <= 0
    ):
        raise ValueError("This diagnostic requires a completed smoke-training adapter")
    reload_path = adapter.parent / "reload_report.json"
    reload_report = read_json(reload_path)
    artifacts = _artifact_hashes(adapter)
    policy_path = Path(dev_panel_policy).expanduser().resolve() if dev_panel_policy else None
    policy_bytes = policy_path.read_bytes() if policy_path else None
    identity_spec = {
        "version": VERSION,
        "configuration_sha256": fingerprint(settings),
        "adapter_artifacts": artifacts,
        "data_hashes": hashes,
        "max_new_tokens": max_new_tokens,
        "backend": "existing",
        "diagnostic_implementation_sha256": file_sha256(__file__),
        "generation_implementation_sha256": file_sha256(train.__file__),
        "harmony_diagnostics_implementation_sha256": file_sha256(harmony_diagnostics.__file__),
        "dev_panel_implementation_sha256": file_sha256(generation_panel.__file__),
        "dev_panel_policy_sha256": hashlib.sha256(policy_bytes).hexdigest()
        if policy_bytes is not None
        else None,
    }
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    frozen_policy = output / "dev-panel-policy.json"
    if policy_bytes is not None:
        write_bytes(frozen_policy, policy_bytes)
    report: dict[str, Any] = {
        "operation": "diagnose-generation",
        "identity": fingerprint(identity_spec),
        **identity_spec,
        "output": str(output),
        "status": "running",
        "complete": False,
        "qualification_granted": False,
        "training_started": False,
        "original_reload": {
            "path": str(reload_path),
            **{
                key: reload_report.get(key)
                for key in ("id", "status", "ended_with_turn_token", "generation_limit_reached")
            },
        },
        "smoke_training": {
            "path": str(training_path),
            "mode": training_report["mode"],
            "status": training_report["status"],
            "optimizer_steps": steps,
            "control_scope": "The development panel uses validation examples with the existing smoke weights."
            if policy_path
            else "Member of the longest-128 smoke subset; this alone does not prove "
            "the optimizer visited that row in a short run.",
        },
        "cases": [],
        "results": [],
        "errors": [],
        "note": "Bounded generations compare base and saved adapter on identical prompts. "
        "The case plan is saved before generation. Truncation alone is inconclusive. "
        "This does not qualify an adapter or start training. References are not model inputs. "
        "Displayed answers are parsed final-channel text; inspect protocol flags separately.",
        "raw_generated_token_ids_recorded": True,
        "raw_trace_scope": "Raw token IDs, complete decoded output and non-final channels are "
        "kept in separate trace files for diagnosis, not included as answers in this report.",
    }
    report_path = output / "report.json"

    def save() -> None:
        write_json(report_path, report, replace=True)

    save()
    started = time.monotonic()
    try:
        _configure_backend()
        progress("runtime_loading", backend="existing", output=str(output))
        with heartbeat(progress_interval_seconds, phase="load"):
            runtime = train.load_runtime(settings, adapter_path=adapter)
        actual_template_hash = hashlib.sha256(
            str(runtime.tokenizer.chat_template).encode()
        ).hexdigest()
        if actual_template_hash != manifest.get("chat_template_sha256"):
            raise ValueError("Runtime chat template differs from the saved adapter template")
        report["runtime"] = _runtime_details(runtime)
        initial_state = _adapter_state(runtime.model)
        _require_adapter_state(initial_state, enabled=True)
        write_json(output / "initial-adapter-state.json", initial_state)
        report["initial_adapter_state"] = _state_summary(initial_state)
        if policy_path:
            panel = generation_panel.select_dev_panel(
                runtime, reload_report, frozen_policy, max_new_tokens
            )
            if (
                file_sha256(frozen_policy) != identity_spec["dev_panel_policy_sha256"]
                or panel["policy"]["sha256"] != identity_spec["dev_panel_policy_sha256"]
            ):
                raise ValueError("Development panel policy changed during diagnosis")
            report["dev_panel"] = {key: value for key, value in panel.items() if key != "cases"}
            cases = [
                _prompt_case(
                    runtime.tokenizer,
                    settings,
                    item["row"],
                    name=item["name"],
                    selection=item["selection"],
                    budget=max_new_tokens,
                )
                for item in panel["cases"]
            ]
        else:
            cases = select_cases(runtime, reload_report, max_new_tokens)
        for case in cases:
            case_path = output / "cases" / (case["name"] + ".json")
            write_json(case_path, case)
            report["cases"].append(
                {
                    key: case[key]
                    for key in (
                        "name",
                        "id",
                        "document_id",
                        "source_ids",
                        "title",
                        "selection",
                        "question",
                        "reference_answer",
                        "prompt_tokens",
                        "reference_answer_tokens",
                        "ending_token_id",
                        "ending_is_supervised",
                    )
                }
            )
            report["cases"][-1]["details"] = str(case_path)
        case_plan = {
            "diagnostic_identity": report["identity"],
            "max_new_tokens": max_new_tokens,
            "arms": ["base", "adapter"],
            "cases": report["cases"],
            "dev_panel": report.get("dev_panel"),
        }
        write_json(output / "case-plan.json", case_plan)
        report["case_plan_sha256"] = file_sha256(output / "case-plan.json")
        report["planned_generations"] = 2 * len(cases)
        progress(
            "case_plan_saved",
            cases=len(cases),
            generations=report["planned_generations"],
            path=str(output / "case-plan.json"),
        )
        save()
        for case in cases:
            for arm in ("base", "adapter"):
                report["active_call"] = {"case": case["name"], "id": case["id"], "arm": arm}
                save()
                progress(
                    "generation_started", **report["active_call"], max_new_tokens=max_new_tokens
                )
                result: dict[str, Any] = {
                    **report["active_call"],
                    "prompt_sha256": case["prompt_sha256"],
                }
                _require_adapter_state(_adapter_state(runtime.model), enabled=True)
                try:
                    context = (
                        runtime.model.disable_adapter()
                        if arm == "base"
                        else contextlib.nullcontext()
                    )
                    with context:
                        state = _adapter_state(runtime.model)
                        _require_adapter_state(state, enabled=arm != "base")
                        result["adapter_state_during_call"] = state
                        runtime.last_generation_metrics = {}
                        with heartbeat(
                            progress_interval_seconds, phase="generate", **report["active_call"]
                        ):
                            observation = harmony_diagnostics.trace_answer(
                                runtime, case["messages"], max_new_tokens
                            )
                        trace_path = output / "traces" / f"{case['name']}-{arm}.json"
                        write_json(trace_path, observation["raw_trace"])
                        answer = observation["final_answer"]
                        result.update(
                            status="observed",
                            answer=answer,
                            generation_metrics=observation["metrics"],
                            harmony=observation["protocol"],
                            raw_trace=str(trace_path),
                            raw_trace_sha256=file_sha256(trace_path),
                            repetition=repetition_observation(answer),
                        )
                except Exception as error:
                    result.update(status="error", error_type=type(error).__name__, error=str(error))
                    report["errors"].append(
                        {key: result[key] for key in ("case", "arm", "error_type", "error")}
                    )
                finally:
                    restored = _adapter_state(runtime.model)
                    _require_adapter_state(restored, enabled=True)
                    result["adapter_state_after_call"] = restored
                result_path = output / "results" / f"{case['name']}-{arm}.json"
                write_json(result_path, result)
                summary = {
                    key: value
                    for key, value in result.items()
                    if key not in ("adapter_state_during_call", "adapter_state_after_call")
                }
                for key in ("adapter_state_during_call", "adapter_state_after_call"):
                    if key in result:
                        summary[key] = _state_summary(result[key])
                summary["details"] = str(result_path)
                report["results"].append(summary)
                report.pop("active_call", None)
                save()
                progress("generation_observed", case=case["name"], arm=arm, status=result["status"])
                if result["status"] == "error":
                    raise RuntimeError(
                        "Generation failed; preserved details in " + str(result_path)
                    )
        report["complete"] = True
        report["status"] = "completed_with_errors" if report["errors"] else "completed"
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["errors"].append({"error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["artifacts_unchanged"] = _artifact_hashes(adapter) == artifacts
        if not report["artifacts_unchanged"]:
            report["status"] = "failed"
            report["errors"].append(
                {
                    "error_type": "ArtifactChanged",
                    "error": "Saved training artifacts changed during diagnosis",
                }
            )
        save()
        paths = sorted(path for path in output.rglob("*.json") if path.name != "manifest.json")
        write_json(
            output / "manifest.json",
            {
                "identity": report["identity"],
                "files": {str(path.relative_to(output)): file_sha256(path) for path in paths},
            },
        )
    progress("diagnostic_completed", status=report["status"], output=str(output))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--dev-panel-policy", help="Fixed held-out dev panel and negative control policy"
    )
    arguments = parser.parse_args(argv)
    try:
        report = run_diagnostics(
            arguments.config,
            arguments.adapter,
            arguments.output,
            max_new_tokens=arguments.max_new_tokens,
            dev_panel_policy=arguments.dev_panel_policy,
        )
    except KeyboardInterrupt:
        print(
            "[generation-diagnostics] Interrupted; completed observations are preserved.",
            file=sys.stderr,
        )
        return 130
    except Exception as error:
        print(f"[generation-diagnostics] {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
