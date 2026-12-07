from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from experiments.lecture_qa.matrix import expand_matrix


def defaults():
    path = Path(__file__).parents[2] / "configs/lecture-qa-matrix-v1.json"
    return json.loads(path.read_text())


def training():
    return {
        "model": "unused-template-model",
        "model_revision": "a" * 40,
        "data": {"train_jsonl": "data/train.jsonl", "validation_jsonl": "data/dev.jsonl"},
        "outputdir": "unused-template-output",
        "loader": {"max_seq_length": 2048, "reasoning_effort": "low"},
        "adapter": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "bias": "none"},
        "training": {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "num_train_epochs": 1,
            "max_steps": -1,
        },
    }


def experiment():
    return {
        "schema_version": 1,
        "output_dir": "results",
        "evaluation": {
            "qa_bank": "bank",
            "index_path": "corpus.sqlite3",
            "tracks": ["known_source", "heldout_article"],
            "max_questions_per_track": 100,
            "max_new_tokens": 384,
            "seed": 3407,
            "bm25": {
                "max_context_tokens": 1400,
                "max_context_chars": 12000,
                "max_passages_per_document": 2,
            },
        },
    }


def test_default_matrix_has_four_training_runs_and_sixteen_matched_eval_controls(tmp_path):
    base, bench, matrix = training(), experiment(), defaults()
    original = copy.deepcopy((base, bench, matrix))
    report = expand_matrix(base, bench, matrix, tmp_path / "matrix")
    assert (base, bench, matrix) == original
    assert report["status"] == "expanded_only_no_jobs_launched"
    assert report["qualification_required"]
    assert report["training_runs"] == 4 and report["evaluation_variants"] == 16
    assert report["evaluation_split"] == "dev"
    assert {row["profile_id"] for row in report["training_trials"]} == {"nf4"}
    assert {row["rank"] for row in report["training_trials"]} == {8, 16}
    assert {row["few_shot_count"] for row in report["evaluation_trials"]} == {0, 2}
    assert len([row for row in report["evaluation_trials"] if row["arm"] == "base"]) == 2
    assert len([row for row in report["evaluation_trials"] if row["arm"] == "qlora"]) == 8
    assert len([row for row in report["evaluation_trials"] if row["arm"] == "bm25"]) == 6
    for trial in report["training_trials"]:
        config = json.loads(Path(trial["training_config"]).read_text())
        assert config["adapter"]["lora_alpha"] == 2 * config["adapter"]["r"]
        assert config["quantization"] == {
            "method": "bitsandbytes",
            "expected_bnb_4bit_quant_type": "nf4",
        }
        assert Path(config["data"]["train_jsonl"]).is_absolute()
        assert Path(trial["adapter_path"]) == Path(config["outputdir"]) / "train/adapter"
        if trial["placement_id"] != "attention":
            assert config["adapter"]["expert_last_n_layers"] == 4
            assert {"gate_up_proj", "down_proj"} <= set(config["adapter"]["target_modules"])
            assert "gate_proj" not in config["adapter"]["target_modules"]
    for variant in report["evaluation_trials"]:
        config = json.loads(Path(variant["config"]).read_text())
        assert config["evaluation"]["arms"] == [variant["arm"]]
        assert config["evaluation"]["qa_split"] == "dev"
        assert config["evaluation"]["tracks"] == ["known_source", "heldout_article"]
        assert variant["comparison_settings"]["qa_split"] == "dev"
        assert config["evaluation"]["few_shot_count"] == variant["few_shot_count"]
        if variant["arm"] == "bm25":
            assert (
                config["evaluation"]["top_k"]
                == config["evaluation"]["bm25"]["top_k"]
                == variant["retrieval_top_k"]
            )
            assert "adapter_path" not in config["evaluation"]
            control = next(
                row
                for row in report["evaluation_trials"]
                if row["arm"] == "base" and row["few_shot_count"] == variant["few_shot_count"]
            )
            assert control["comparison_id"] == variant["comparison_id"]
    assert report["planning"]["estimated_total_training_tokens"] == 4 * 2000 * 768
    assert report["planning"]["evaluation_requests_upper_bound"] == 16 * 200
    assert "not_a_measured_runtime" in report["planning"]["status"]
    assert report["disabled_quantization_profiles"][0]["profile_id"] == "fp4"


def test_same_matrix_is_idempotent_and_changed_matrix_cannot_replace_it(tmp_path):
    target = tmp_path / "matrix"
    first = expand_matrix(training(), experiment(), defaults(), target)
    before = {path.relative_to(target): path.read_bytes() for path in target.rglob("*.json")}
    assert expand_matrix(training(), experiment(), defaults(), target) == first
    assert before == {
        path.relative_to(target): path.read_bytes() for path in target.rglob("*.json")
    }
    changed = defaults()
    changed["planning"]["training_examples"] += 1
    with pytest.raises(ValueError, match="existing matrix artifact"):
        expand_matrix(training(), experiment(), changed, target)
    assert before == {
        path.relative_to(target): path.read_bytes() for path in target.rglob("*.json")
    }


def test_matrix_records_effective_root_and_override_context_settings(tmp_path):
    bench = experiment()
    bench["bm25"] = {
        "corpus_scope": "all_train_articles",
        "max_context_tokens": 500,
        "max_context_chars": 2000,
        "max_passages_per_document": 3,
    }
    bench["evaluation"]["bm25"] = {"max_context_chars": 1000}
    report = expand_matrix(training(), bench, defaults(), tmp_path / "matrix")
    for variant in report["evaluation_trials"]:
        comparison = variant["comparison_settings"]
        assert comparison["max_context_tokens"] == 500
        assert comparison["max_context_chars"] == 1000
        assert comparison["max_passages_per_document"] == 3
        assert comparison["retrieval_scope"] == "all_train_articles"
        assert comparison["retrieval_partitions_by_track"] == {
            "known_source": ["train"],
            "heldout_article": ["train"],
        }


def test_cross_product_cannot_exceed_explicit_caps_or_launch_jobs(tmp_path):
    grid = defaults()
    grid["retrieval"]["include_adapter_bm25"] = True
    with pytest.raises(ValueError, match="40 evaluation configs"):
        expand_matrix(training(), experiment(), grid, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()
    grid["max_eval_variants"] = 40
    result = expand_matrix(training(), experiment(), grid, tmp_path / "allowed")
    assert result["evaluation_variants"] == 40
    assert len([row for row in result["evaluation_trials"] if row["arm"] == "qlora_bm25"]) == 24
    grid["max_training_runs"] = 3
    with pytest.raises(ValueError, match="4 adapters"):
        expand_matrix(training(), experiment(), grid, tmp_path / "training-blocked")


def test_fp4_needs_its_own_explicit_checkpoint_and_matching_baselines(tmp_path):
    grid = defaults()
    profile = grid["quantization_profiles"][1]
    profile["enabled"] = True
    grid["max_eval_variants"] = 40
    with pytest.raises(ValueError, match="immutable 40-character"):
        expand_matrix(training(), experiment(), grid, tmp_path / "missing")
    profile.update(model="owner/provided-compatible-checkpoint", model_revision="b" * 40)
    result = expand_matrix(training(), experiment(), grid, tmp_path / "provided")
    assert result["training_runs"] == 8 and result["evaluation_variants"] == 32
    fp4 = [row for row in result["training_trials"] if row["profile_id"] == "fp4"]
    assert len(fp4) == 4
    for row in fp4:
        assert row["quantization"]["expected_bnb_4bit_quant_type"] == "fp4"
        assert row["model_revision"] == "b" * 40
        assert row["qualification_required"]
    baseline_ids = {
        row["comparison_id"] for row in result["evaluation_trials"] if row["arm"] == "base"
    }
    assert len(baseline_ids) == 4  # one baseline per quantization profile and demo count


@pytest.mark.parametrize(
    "change",
    [
        {"ranks": [8, 8]},
        {"ranks": [0]},
        {"ranks": [True]},
        {"alpha_over_rank": 0},
        {"max_eval_variants": 0},
        {"evaluation": {"qa_split": "train"}},
        {"evaluation": {"tracks": ["fresh_knowledge"]}},
    ],
)
def test_invalid_matrix_axes_fail_before_writing(tmp_path, change):
    with pytest.raises(ValueError):
        expand_matrix(training(), experiment(), {**defaults(), **change}, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_fused_expert_targets_are_explicit_and_step_budget_is_only_an_estimate(tmp_path):
    grid = defaults()
    grid["placements"][1]["target_modules"].append("gate_proj")
    with pytest.raises(ValueError, match="fused expert projections"):
        expand_matrix(training(), experiment(), grid, tmp_path / "bad")
    config = training()
    config["training"]["max_steps"] = 20
    report = expand_matrix(config, experiment(), defaults(), tmp_path / "steps")
    assert report["planning"]["estimated_example_presentations_per_adapter"] == 160
    assert report["planning"]["estimated_optimizer_steps_per_adapter"] == 20
    assert report["planning"]["estimated_total_training_tokens"] == 4 * 160 * 768


def test_omitted_expert_scope_keeps_safe_last_four_default_but_explicit_null_means_all(tmp_path):
    grid = defaults()
    del grid["placements"][1]["expert_last_n_layers"]
    safe = expand_matrix(training(), experiment(), grid, tmp_path / "safe")
    assert all(
        row["expert_last_n_layers"] == 4
        for row in safe["training_trials"]
        if row["placement_id"] != "attention"
    )
    grid["placements"][1]["expert_last_n_layers"] = None
    all_layers = expand_matrix(training(), experiment(), grid, tmp_path / "all")
    assert all(row["expert_last_n_layers"] is None for row in all_layers["training_trials"])
