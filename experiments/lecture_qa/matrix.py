"""Expand a bounded QLoRA/BM25 experiment matrix without launching any jobs."""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from pathlib import Path
from typing import Any

from .common import canonical, fingerprint, read_json, write_json

ATTENTION_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj"}
EXPERT_TARGETS = {"gate_up_proj", "down_proj"}


def _load(value: dict[str, Any] | str | Path) -> tuple[dict[str, Any], Path]:
    if isinstance(value, dict):
        return copy.deepcopy(value), Path.cwd()
    path = Path(value).expanduser().resolve()
    result = read_json(path)
    if not isinstance(result, dict):
        raise ValueError("matrix inputs must be JSON configuration objects")
    return result, path.parent


def _path(base: Path, value: str) -> str:
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _choices(values: Any, name: str, *, minimum: int = 1) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a nonempty array")
    checked = [_integer(value, name, minimum=minimum) for value in values]
    if len(set(checked)) != len(checked):
        raise ValueError(f"{name} contains duplicate choices")
    return checked


def _enabled_named(values: Any, name_key: str) -> list[dict[str, Any]]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"matrix needs a nonempty {name_key} array")
    names: set[str] = set()
    enabled: list[dict[str, Any]] = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError(f"{name_key} entries must be objects")
        name = value.get(name_key)
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError(f"duplicate or invalid {name_key}")
        if type(value.get("enabled")) is not bool:
            raise ValueError(f"{name_key} needs an explicit boolean enabled setting")
        names.add(name)
        if value["enabled"]:
            enabled.append(value)
    if not enabled:
        raise ValueError(f"no enabled {name_key} entries")
    return enabled


def _planning(
    training: dict[str, Any], experiment: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    examples = _integer(settings.get("training_examples", 2000), "planning.training_examples")
    mean_tokens = _integer(
        settings.get("mean_training_tokens", 768), "planning.mean_training_tokens"
    )
    mean_supervised = _integer(
        settings.get("mean_supervised_tokens", 192), "planning.mean_supervised_tokens"
    )
    if mean_supervised > mean_tokens:
        raise ValueError("mean_supervised_tokens cannot exceed mean_training_tokens")
    train = training.get("training", {})
    batch = _integer(train.get("per_device_train_batch_size", 1), "training batch size")
    accumulation = _integer(train.get("gradient_accumulation_steps", 8), "gradient accumulation")
    steps = train.get("max_steps", -1)
    if steps == -1:
        epochs = train.get("num_train_epochs", 1.0)
        if (
            isinstance(epochs, bool)
            or not isinstance(epochs, (int, float))
            or not math.isfinite(epochs)
            or epochs <= 0
        ):
            raise ValueError("training.num_train_epochs must be positive and finite")
        presentations = math.ceil(examples * epochs)
        optimizer_steps = math.ceil(presentations / (batch * accumulation))
    else:
        optimizer_steps = _integer(steps, "training.max_steps")
        presentations = optimizer_steps * batch * accumulation
    evaluation = experiment.get("evaluation", {})
    tracks = evaluation.get("tracks", ["known_source", "heldout_article"])
    if (
        not isinstance(tracks, list)
        or not tracks
        or len(set(tracks)) != len(tracks)
        or not set(tracks) <= {"known_source", "heldout_article"}
    ):
        raise ValueError("evaluation tracks must be distinct known tracks")
    questions = _integer(
        evaluation.get("max_questions_per_track", 100), "evaluation.max_questions_per_track"
    ) * len(tracks)
    return {
        "status": "configuration_estimate_not_a_measured_runtime_or_price",
        "training_examples_assumed": examples,
        "estimated_example_presentations_per_adapter": presentations,
        "estimated_optimizer_steps_per_adapter": optimizer_steps,
        "estimated_training_tokens_per_adapter": presentations * mean_tokens,
        "estimated_supervised_tokens_per_adapter": presentations * mean_supervised,
        "evaluation_questions_per_config_upper_bound": questions,
        "base_prompt_tokens_assumed": _integer(
            settings.get("base_prompt_tokens", 256), "planning.base_prompt_tokens"
        ),
        "tokens_per_demo_assumed": _integer(
            settings.get("tokens_per_demo", 256), "planning.tokens_per_demo"
        ),
        "tokens_per_retrieved_passage_assumed": _integer(
            settings.get("tokens_per_retrieved_passage", 256),
            "planning.tokens_per_retrieved_passage",
        ),
        "generation_tokens_per_answer_upper_bound": _integer(
            evaluation.get("max_new_tokens", 384), "evaluation.max_new_tokens"
        ),
        "notes": "QA generation is shared across trials. Token estimates exclude loading, compilation, padding variation, validation, checkpoint I/O and retries. Benchmark the H100 before deriving a duration.",
    }


def expand_matrix(
    base_training_config: dict[str, Any] | str | Path,
    base_experiment_config: dict[str, Any] | str | Path,
    matrix_config: dict[str, Any] | str | Path,
    outputdir: Path,
) -> dict[str, Any]:
    """Write traceable per-trial configs; no model, GPU or API is accessed.

    Explicit inactive quantization profiles may remain unbound. Every enabled
    profile must name a checkpoint and immutable revision. Expected NF4/FP4 is a
    metadata assertion for the loader, never an instruction to relabel or
    requantize an existing checkpoint.
    """
    training, training_base = _load(base_training_config)
    experiment, experiment_base = _load(base_experiment_config)
    matrix, _ = _load(matrix_config)
    if matrix.get("schema_version") != 1:
        raise ValueError("matrix schema_version must be 1")
    output = Path(outputdir).expanduser().resolve()
    for key in ("train_jsonl", "validation_jsonl"):
        if not training.get("data", {}).get(key):
            raise ValueError(f"base training config needs data.{key}")
        training["data"][key] = _path(training_base, training["data"][key])
    evaluation = experiment.setdefault("evaluation", {})
    matrix_evaluation = matrix.get("evaluation", {})
    if not isinstance(matrix_evaluation, dict):
        raise ValueError("matrix evaluation must be an object")
    qa_split = matrix_evaluation.get("qa_split", "dev")
    tracks = matrix_evaluation.get("tracks", ["known_source", "heldout_article"])
    if qa_split not in {"dev", "test"}:
        raise ValueError("matrix evaluation.qa_split must be dev or test")
    if (
        not isinstance(tracks, list)
        or not tracks
        or any(not isinstance(track, str) for track in tracks)
        or len(set(tracks)) != len(tracks)
        or not set(tracks) <= {"known_source", "heldout_article"}
    ):
        raise ValueError("matrix evaluation.tracks must name distinct supported tracks")
    evaluation.update(qa_split=qa_split, tracks=tracks)
    evaluation["bm25"] = {**experiment.get("bm25", {}), **evaluation.get("bm25", {})}
    for key in ("qa_bank", "index_path"):
        if not evaluation.get(key):
            raise ValueError(f"base experiment config needs evaluation.{key}")
        evaluation[key] = _path(experiment_base, evaluation[key])
    if experiment.get("output_dir"):
        experiment["output_dir"] = _path(experiment_base, experiment["output_dir"])
    else:
        experiment["output_dir"] = str(output / "results")
    profiles = _enabled_named(matrix.get("quantization_profiles"), "profile_id")
    placements = _enabled_named(matrix.get("placements"), "placement_id")
    ranks = _choices(matrix.get("ranks"), "ranks")
    ratio = _integer(matrix.get("alpha_over_rank", 2), "alpha_over_rank")
    retrieval = matrix.get("retrieval", {})
    top_ks = _choices(retrieval.get("top_k"), "retrieval.top_k")
    shots = _choices(retrieval.get("few_shot_count"), "retrieval.few_shot_count", minimum=0)
    cross_adapters = retrieval.get("include_adapter_bm25", False)
    if type(cross_adapters) is not bool:
        raise ValueError("include_adapter_bm25 must be boolean")
    train_count = len(profiles) * len(placements) * len(ranks)
    eval_count = len(shots) * (
        len(profiles)
        + train_count
        + len(profiles) * len(top_ks)
        + (train_count * len(top_ks) if cross_adapters else 0)
    )
    if train_count > _integer(matrix.get("max_training_runs", 8), "max_training_runs"):
        raise ValueError(f"matrix expands to {train_count} adapters, beyond max_training_runs")
    if eval_count > _integer(matrix.get("max_eval_variants", 24), "max_eval_variants"):
        raise ValueError(
            f"matrix expands to {eval_count} evaluation configs, beyond max_eval_variants"
        )
    for profile in profiles:
        if (
            not isinstance(profile.get("model"), str)
            or not profile["model"].strip()
            or not re.fullmatch(r"[0-9a-f]{40}", str(profile.get("model_revision", "")))
        ):
            raise ValueError(
                "enabled quantization profiles need a model and immutable 40-character model_revision"
            )
        if profile.get("method") != "bitsandbytes" or profile.get("expected_quant_type") not in {
            "nf4",
            "fp4",
        }:
            raise ValueError(
                "enabled profiles require bitsandbytes and expected_quant_type=nf4 or fp4"
            )
    for placement in placements:
        targets = placement.get("target_modules")
        if (
            not isinstance(targets, list)
            or not targets
            or len(set(targets)) != len(targets)
            or not set(targets) <= ATTENTION_TARGETS | EXPERT_TARGETS
        ):
            raise ValueError(
                "placement target_modules must name supported attention or fused expert projections"
            )
        placement.setdefault("expert_last_n_layers", 4 if set(targets) & EXPERT_TARGETS else None)
        expert_scope = placement["expert_last_n_layers"]
        if expert_scope is not None:
            _integer(expert_scope, "expert_last_n_layers")
            if not set(targets) & EXPERT_TARGETS:
                raise ValueError("expert_last_n_layers requires expert projection targets")
    planning = _planning(training, experiment, matrix.get("planning", {}))
    identity = fingerprint({"training": training, "experiment": experiment, "matrix": matrix})
    payloads: dict[Path, dict[str, Any]] = {}
    trials: list[dict[str, Any]] = []
    variants: list[dict[str, Any]] = []
    for profile in profiles:
        profile_trials: list[dict[str, Any]] = []
        for placement in placements:
            for rank in ranks:
                trial_id = f"{profile['profile_id']}__{placement['placement_id']}__r{rank}"
                config = copy.deepcopy(training)
                config.update(
                    model=profile["model"],
                    model_revision=profile["model_revision"],
                    outputdir=str(output / "training-runs" / trial_id),
                )
                config["quantization"] = {
                    "method": profile["method"],
                    "expected_bnb_4bit_quant_type": profile["expected_quant_type"],
                }
                config.setdefault("loader", {}).update(load_in_4bit=True, dtype="bfloat16")
                config.setdefault("adapter", {}).update(
                    r=rank,
                    lora_alpha=rank * ratio,
                    target_modules=placement["target_modules"],
                    expert_last_n_layers=placement.get("expert_last_n_layers"),
                )
                config["matrix_trial"] = {
                    "matrix_id": identity,
                    "trial_id": trial_id,
                    "qualification_required": True,
                }
                path = output / "training-configs" / f"{trial_id}.json"
                payloads[path] = config
                trial = {
                    "trial_id": trial_id,
                    "profile_id": profile["profile_id"],
                    "placement_id": placement["placement_id"],
                    "rank": rank,
                    "lora_alpha": rank * ratio,
                    "alpha_over_rank": ratio,
                    "target_modules": placement["target_modules"],
                    "expert_last_n_layers": placement.get("expert_last_n_layers"),
                    "training_config": str(path),
                    "training_config_sha256": fingerprint(config),
                    "adapter_path": str(Path(config["outputdir"]) / "train" / "adapter"),
                    "qualification_required": True,
                    "model": config["model"],
                    "model_revision": config["model_revision"],
                    "quantization": config["quantization"],
                    "matrix_dimensions": "For each actual [d_out,d_in] weight: A=[r,d_in], B=[d_out,r], trainable parameters=r*(d_in+d_out). Fused expert gate/up uses the observed combined output dimension. Actual module paths and shapes are recorded by training preflight.",
                }
                trials.append(trial)
                profile_trials.append(trial)

        def variant(arm: str, trial: dict[str, Any], n: int, k: int | None = None) -> None:
            identifier = (
                f"{trial['trial_id'] if arm.startswith('qlora') else trial['profile_id']}__{arm}__n{n}"
                + (f"__k{k}" if k is not None else "")
            )
            config = copy.deepcopy(experiment)
            settings = config.setdefault("evaluation", {})
            settings.update(training_config=trial["training_config"], arms=[arm], few_shot_count=n)
            if arm.startswith("qlora"):
                settings["adapter_path"] = trial["adapter_path"]
            else:
                settings.pop("adapter_path", None)
            if k is not None:
                settings["top_k"] = k
                settings.setdefault("bm25", {})["top_k"] = k
            config["matrix_variant"] = {
                "matrix_id": identity,
                "variant_id": identifier,
                "qualification_required": True,
            }
            path = output / "evaluation-configs" / f"{identifier}.json"
            payloads[path] = config
            bm25 = settings.get("bm25", {})
            comparison = {
                "qa_bank": settings["qa_bank"],
                "qa_split": settings["qa_split"],
                "index_path": settings["index_path"],
                "seed": settings.get("seed", 3407),
                "few_shot_count": n,
                "model": trial["model"],
                "model_revision": trial["model_revision"],
                "quantization": trial["quantization"],
                "reasoning_effort": training.get("loader", {}).get("reasoning_effort", "low"),
                "decode": settings.get("decode", "greedy"),
                "max_new_tokens": settings.get("max_new_tokens", 384),
                "max_context_tokens": bm25.get("max_context_tokens", 1400),
                "max_context_chars": bm25.get("max_context_chars", 12000),
                "max_passages_per_document": bm25.get("max_passages_per_document", 2),
                "retrieval_scope": bm25.get("corpus_scope", "training_qa_sources"),
                "retrieval_partitions_by_track": settings.get(
                    "retrieval_partitions_by_track",
                    {track: ["train"] for track in settings["tracks"]},
                ),
                "tracks": settings.get("tracks", ["known_source", "heldout_article"]),
            }
            retrieval_tokens = min(
                (k or 0) * planning["tokens_per_retrieved_passage_assumed"],
                comparison["max_context_tokens"],
            )
            prompt_tokens = (
                planning["base_prompt_tokens_assumed"]
                + n * planning["tokens_per_demo_assumed"]
                + retrieval_tokens
            )
            variants.append(
                {
                    "variant_id": identifier,
                    "arm": arm,
                    "training_trial_id": trial["trial_id"] if arm.startswith("qlora") else None,
                    "profile_id": trial["profile_id"],
                    "retrieval_top_k": k,
                    "few_shot_count": n,
                    "config": str(path),
                    "config_sha256": fingerprint(config),
                    "comparison_settings": comparison,
                    "comparison_id": fingerprint(comparison),
                    "estimated_prompt_tokens": prompt_tokens
                    * planning["evaluation_questions_per_config_upper_bound"],
                    "generation_token_upper_bound": planning[
                        "generation_tokens_per_answer_upper_bound"
                    ]
                    * planning["evaluation_questions_per_config_upper_bound"],
                    "qualification_required": True,
                }
            )

        for n in shots:
            variant("base", profile_trials[0], n)
            for k in top_ks:
                variant("bm25", profile_trials[0], n, k)
            for trial in profile_trials:
                variant("qlora", trial, n)
                if cross_adapters:
                    for k in top_ks:
                        variant("qlora_bm25", trial, n, k)
    planning.update(
        estimated_total_training_tokens=train_count
        * planning["estimated_training_tokens_per_adapter"],
        estimated_total_supervised_tokens=train_count
        * planning["estimated_supervised_tokens_per_adapter"],
        evaluation_requests_upper_bound=eval_count
        * planning["evaluation_questions_per_config_upper_bound"],
        estimated_total_evaluation_prompt_tokens=sum(
            item["estimated_prompt_tokens"] for item in variants
        ),
        evaluation_generation_token_upper_bound=sum(
            item["generation_token_upper_bound"] for item in variants
        ),
    )
    manifest = {
        "schema_version": 1,
        "operation": "expand-lecture-qa-matrix",
        "matrix_id": identity,
        "status": "expanded_only_no_jobs_launched",
        "qualification_required": True,
        "training_runs": len(trials),
        "evaluation_variants": len(variants),
        "evaluation_split": qa_split,
        "training_trials": trials,
        "evaluation_trials": variants,
        "disabled_quantization_profiles": [
            item for item in matrix["quantization_profiles"] if not item["enabled"]
        ],
        "disabled_placements": [item for item in matrix["placements"] if not item["enabled"]],
        "matrix_configuration": matrix,
        "planning": planning,
        "fairness": "Use the same frozen QA bank, reasoning/decode settings and demo-selection seed. Compare retrieval effects within the same few_shot_count and quantization profile. Select settings on dev; evaluate locked test questions after selection. Actual token fit, trainable matrix shapes and memory need runtime qualification.",
    }
    manifest_path = output / "matrix-manifest.json"
    payloads[manifest_path] = manifest
    for path, value in payloads.items():
        if path.exists() and path.read_bytes() != canonical(value):
            raise ValueError(f"refusing to change an existing matrix artifact: {path}")
    for path, value in payloads.items():
        write_json(path, value)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--matrix-config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = expand_matrix(
        args.training_config, args.experiment_config, args.matrix_config, args.output
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
