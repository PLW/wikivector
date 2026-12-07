"""CPU checks for comparison fairness, leakage boundaries, budgets, and resumption."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa.bm25 import build_index
from experiments.lecture_qa.common import file_sha256, read_json, write_json, write_jsonl
from experiments.lecture_qa.evaluate import (
    budget_prompt,
    lexical_metrics,
    run_evaluation,
    select_demonstrations,
    summarize_review,
)
from experiments.lecture_qa.train import MODEL_ID, Runtime, read_config
from tests.unit.test_lecture_bm25 import passage
from tests.unit.test_lecture_qa_train import HarmonyTokenizer


def qa(identifier, article, split="train", source_partition="train", question=None):
    return {
        "qa_id": identifier,
        "question": question or f"What does {identifier} explain about attention?",
        "answer": ("TRAIN_RESPONSE_" if split == "train" else "SECRET_REFERENCE_") + identifier,
        "evidence_quotes": ["SECRET_EVIDENCE_" + identifier],
        "source_ids": [article + "-passage"],
        "document_id": article,
        "source_partition": source_partition,
        "qa_split": split,
        "eval_track": "known_source" if source_partition == "train" else "heldout_article",
    }


def refresh_bank(bank):
    write_json(
        bank / "manifest.json",
        {
            "files": {
                split: file_sha256(bank / f"{split}.jsonl") for split in ("train", "dev", "test")
            }
        },
        replace=True,
    )


@pytest.fixture
def experiment(tmp_path):
    bank = tmp_path / "qa-bank"
    train = [qa("train-a", "a"), qa("train-b", "b"), qa("train-e", "e")]
    dev = [qa("dev-a", "a", "dev"), qa("dev-d", "d", "dev", "dev")]
    test = [qa("test-a", "a", "test"), qa("test-c", "c", "test", "test")]
    for split, rows in (("train", train), ("dev", dev), ("test", test)):
        write_jsonl(bank / f"{split}.jsonl", rows)
    write_jsonl(bank / "validation.jsonl", [dev[1]])
    refresh_bank(bank)
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(
        corpus,
        [
            passage(
                "a-passage",
                "Attention uses queries keys and values.",
                article="a",
                title="Attention",
            ),
            passage(
                "b-passage",
                "Attention complements convolution and recurrence.",
                article="b",
                title="Models",
            ),
            passage(
                "e-passage",
                "Optimization minimizes the training loss.",
                article="e",
                title="Training",
            ),
            passage("c-passage", "Held-out attention article.", "test", article="c"),
        ],
    )
    index = tmp_path / "bm25.sqlite"
    build_index(corpus, index)
    training = read_config(
        {
            "model": MODEL_ID,
            "model_revision": "a" * 40,
            "loader": {"max_seq_length": 2048, "template_date": "2026-12-07"},
            "data": {
                "train_jsonl": str(bank / "train.jsonl"),
                "validation_jsonl": str(bank / "validation.jsonl"),
            },
            "outputdir": str(tmp_path / "training"),
        }
    )
    training_path = tmp_path / "training.json"
    write_json(training_path, training)
    adapter = tmp_path / "training" / "train" / "adapter"
    write_json(
        adapter / "runtime_manifest.json",
        {
            "model": training["model"],
            "model_revision": training["model_revision"],
            "config": training,
            "train_sha256": file_sha256(bank / "train.jsonl"),
            "validation_sha256": file_sha256(bank / "validation.jsonl"),
        },
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"fake adapter for CPU boundary tests")
    config = {
        "schema_version": 1,
        "output_dir": str(tmp_path / "output"),
        "qa": {"system_prompt": "Answer the question accurately."},
        "evaluation": {
            "training_config": str(training_path),
            "qa_bank": str(bank),
            "index_path": str(index),
            "adapter_path": str(adapter),
            "arms": ["base", "bm25", "qlora"],
            "tracks": ["known_source", "heldout_article"],
            "max_questions_per_track": 2,
            "max_new_tokens": 64,
            "seed": 3407,
            "few_shot_count": 2,
            "review_questions_per_track": 1,
            "max_errors": 2,
            "bm25": {
                "top_k": 2,
                "max_context_tokens": 150,
                "max_context_chars": 500,
                "max_passages_per_document": 2,
            },
        },
    }
    runtime = Runtime(
        object(), HarmonyTokenizer(), training, str(adapter), quantization={"test_double": True}
    )
    calls = []

    def predict(runtime, messages, max_new_tokens, *, disable_adapter):
        calls.append(
            {
                "messages": copy.deepcopy(messages),
                "disable_adapter": disable_adapter,
                "max_new_tokens": max_new_tokens,
            }
        )
        runtime.last_generation_metrics = {"generated_tokens": 12, "test_double": True}
        return "An answer about attention."

    return SimpleNamespace(
        config=config,
        runtime=runtime,
        predictor=predict,
        calls=calls,
        bank=bank,
        train=train,
        dev=dev,
        test=test,
        adapter=adapter,
    )


def predictions(report):
    return [read_json(path) for path in (Path(report["output"]) / "predictions").glob("*.json")]


def test_three_arms_share_questions_and_demos_without_gold_leakage(experiment):
    case = experiment
    report = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert (
        report["complete"]
        and report["expected_predictions"] == report["completed_predictions"] == 6
    )
    assert [row["disable_adapter"] for row in case.calls] == [True, True, False] * 2
    for call in case.calls:
        content = json.dumps(call["messages"])
        assert "SECRET_REFERENCE_" not in content and "SECRET_EVIDENCE_" not in content
        assert [row["role"] for row in call["messages"]] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
    rows = predictions(report)
    for question in case.test:
        selected = [row for row in rows if row["qa_id"] == question["qa_id"]]
        assert len({tuple(row["demonstration_ids"]) for row in selected}) == 1
        assert all(row["few_shot_count"] == 2 for row in selected)
        if question["document_id"] == "a":
            assert set(selected[0]["demonstration_ids"]) == {"train-b", "train-e"}
    bm25 = next(row for row in rows if row["qa_id"] == "test-a" and row["arm"] == "bm25")
    assert bm25["known_support_hit_at_k"] == 1
    assert bm25["prompt_tokens"] + 64 <= 2048 and bm25["context_tokens"] <= 150
    unavailable = next(
        row
        for row in report["aggregates"]
        if row["eval_track"] == "heldout_article" and row["arm"] == "bm25"
    )
    assert unavailable["known_support_available_questions"] == 0
    assert unavailable["known_support_unavailable_questions"] == 1
    assert (
        unavailable["known_support_hit_at_k"] is None and unavailable["known_support_mrr"] is None
    )
    frozen = read_json(Path(report["output"]) / "frozen-evaluation.json")
    assert frozen["execution_backend"] == "injected-predictor"
    assert {row["qa_id"] for row in frozen["questions"]} == {"test-a", "test-c"}


def test_dev_grid_uses_dev_bank_and_allows_trainer_validation_questions(experiment):
    case = experiment
    case.config["evaluation"]["qa_split"] = "dev"
    report = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert report["complete"] and report["qa_split"] == "dev"
    assert {row["qa_id"] for row in predictions(report)} == {"dev-a", "dev-d"}


def test_root_bm25_settings_and_top_k_alias_are_effective(experiment):
    case = experiment
    case.config["evaluation"].pop("bm25")
    case.config["bm25"] = {
        "top_k": 1,
        "max_context_tokens": 35,
        "max_context_chars": 50,
        "max_passages_per_document": 1,
        "k1": 1.2,
        "b": 0.75,
    }
    first = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    rag = [row for row in predictions(first) if row["arm"] == "bm25"]
    assert all(len(row["retrieved_passages"]) <= 1 and row["context_tokens"] <= 35 for row in rag)
    frozen = read_json(Path(first["output"]) / "frozen-evaluation.json")
    assert frozen["evaluation"]["bm25"]["max_context_chars"] == 50
    assert first["index_metadata"]["k1"] == 1.2
    case.config["evaluation"]["top_k"] = 2
    second = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert any(
        len(row["retrieved_passages"]) == 2 for row in predictions(second) if row["arm"] == "bm25"
    )
    case.config["evaluation"]["bm25"] = {"top_k": 1}
    with pytest.raises(ValueError, match="disagree"):
        run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)


def test_base_and_bm25_work_before_any_adapter_has_been_trained(experiment):
    case = experiment
    case.config["evaluation"]["arms"] = ["base", "bm25"]
    case.config["evaluation"]["adapter_path"] = str(case.adapter / "does-not-exist")
    case.runtime.adapter_path = None
    report = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert report["complete"] and len(case.calls) == 4
    assert all(call["disable_adapter"] for call in case.calls)
    frozen = read_json(Path(report["output"]) / "frozen-evaluation.json")
    assert frozen["adapter_files"] is None
    with pytest.raises(ValueError, match="empty or missing"):
        run_evaluation(
            case.config,
            adapter_path=case.adapter / "does-not-exist",
            runtime=case.runtime,
            predictor=case.predictor,
        )


def test_index_parameter_drift_requires_rebuild(experiment):
    experiment.config["bm25"] = {"k1": 1.8}
    with pytest.raises(ValueError, match="rebuild"):
        run_evaluation(
            experiment.config, runtime=experiment.runtime, predictor=experiment.predictor
        )


def test_context_budget_preserves_demos_and_uses_actual_rendered_tokens(experiment):
    runtime = experiment.runtime
    runtime.config = copy.deepcopy(runtime.config)
    runtime.config["loader"]["max_seq_length"] = 460
    hits = [{**passage("long", "attention " * 1000), "score": 1.0}]
    prepared = budget_prompt(
        runtime,
        "Explain attention",
        experiment.train[:2],
        hits,
        system="Answer accurately.",
        max_new_tokens=64,
        bm25={"max_context_tokens": 80, "max_context_chars": 10000},
    )
    assert prepared["prompt_tokens"] + 64 <= 460
    assert 0 < prepared["context_tokens"] <= 80
    assert prepared["context"]["sources"][0]["truncated"]
    assert len(prepared["messages"]) == 6
    assert [row["content"] for row in prepared["messages"] if row["role"] == "assistant"] == [
        row["answer"] for row in experiment.train[:2]
    ]
    runtime.config["loader"]["max_seq_length"] = 70
    with pytest.raises(ValueError, match="fixed demonstrations"):
        budget_prompt(
            runtime,
            "Explain attention",
            experiment.train[:2],
            hits,
            system="Answer accurately.",
            max_new_tokens=64,
            bm25={},
        )


def test_shot_count_never_silently_reduced(experiment):
    with pytest.raises(ValueError, match="insufficient"):
        select_demonstrations(experiment.test[0], experiment.train, count=3, seed=42)
    experiment.config["evaluation"]["few_shot_count"] = 3
    report = run_evaluation(
        experiment.config, runtime=experiment.runtime, predictor=experiment.predictor
    )
    assert not report["complete"] and not experiment.calls
    assert len(report["errors_this_invocation"]) == 2
    assert all(row["missing_questions"] > 0 for row in report["aggregates"])


def test_resume_loads_cached_success_without_loading_model(experiment, monkeypatch):
    case = experiment
    first = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    monkeypatch.setattr(
        "experiments.lecture_qa.evaluate.load_runtime",
        lambda *args, **kwargs: pytest.fail("cached run loaded a model"),
    )
    second = run_evaluation(case.config, predictor=case.predictor)
    assert second["identity"] == first["identity"] and len(case.calls) == 6
    assert second["complete"]


def test_progress_streams_load_and_prediction_events_without_answers(
    experiment, monkeypatch, capsys
):
    case = experiment
    monkeypatch.setattr(
        "experiments.lecture_qa.evaluate.load_runtime", lambda *args, **kwargs: case.runtime
    )
    report = run_evaluation(case.config, predictor=case.predictor)
    captured = capsys.readouterr()
    assert captured.out == ""
    events = [json.loads(line) for line in captured.err.splitlines()]
    names = [row["event"] for row in events]
    assert names[0] == "evaluation_started" and names[-1] == "evaluation_finished"
    assert names.count("runtime_loading") == names.count("runtime_loaded") == 1
    assert names.index("runtime_loaded") < names.index("prediction_started")
    completed = [row for row in events if row["event"] == "prediction_completed"]
    assert [row["completed_predictions"] for row in completed] == list(range(1, 7))
    assert all(row["expected_predictions"] == 6 and row["elapsed_seconds"] >= 0 for row in events)
    assert all(row["prediction_seconds"] >= row["generation_seconds"] for row in completed)
    assert "An answer about attention" not in captured.err
    assert "SECRET_REFERENCE_" not in captured.err and "SECRET_EVIDENCE_" not in captured.err
    assert "Attention uses queries" not in captured.err and "TRAIN_RESPONSE_" not in captured.err
    assert report["complete"] and events[-1]["new_predictions"] == 6


def test_cached_progress_and_quiet_mode_keep_the_same_prediction_identity(experiment, capsys):
    case = experiment
    first = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    capsys.readouterr()
    second = run_evaluation(case.config, predictor=case.predictor)
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert sum(row["event"] == "prediction_cached" for row in events) == 6
    assert all(
        row["event"] not in {"runtime_loading", "runtime_loaded", "prediction_started"}
        for row in events
    )
    assert events[-1]["cached_predictions"] == 6 and events[-1]["new_predictions"] == 0
    case.config["evaluation"]["log_progress"] = False
    third = run_evaluation(case.config, predictor=case.predictor)
    assert capsys.readouterr().err == ""
    assert first["identity"] == second["identity"] == third["identity"] and len(case.calls) == 6


def test_failure_progress_logs_type_without_exception_text(experiment, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("SECRET_EXCEPTION_TEXT and a private model answer")

    report = run_evaluation(experiment.config, runtime=experiment.runtime, predictor=fail)
    output = capsys.readouterr().err
    assert "SECRET_EXCEPTION_TEXT" not in output and "private model answer" not in output
    events = [json.loads(line) for line in output.splitlines()]
    failures = [row for row in events if row["event"] == "prediction_failed"]
    assert len(failures) == 2 and failures[-1]["halted"]
    assert all(row["error_type"] == "RuntimeError" for row in failures)
    assert not report["complete"] and events[-1]["errors"] == 2


def test_interruption_retains_successes_and_resumes_missing_predictions(experiment):
    case = experiment
    count = 0

    def interrupt(runtime, messages, max_new_tokens, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt
        return case.predictor(runtime, messages, max_new_tokens, **kwargs)

    with pytest.raises(KeyboardInterrupt):
        run_evaluation(case.config, runtime=case.runtime, predictor=interrupt)
    root = Path(case.config["output_dir"]) / "evaluations"
    assert len(list(root.glob("*/predictions/*.json"))) == 1
    result = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert result["complete"] and len(case.calls) == 6


def test_per_call_error_is_reported_and_retry_does_not_regenerate_success(experiment):
    case = experiment
    failed = False

    def flaky(runtime, messages, max_new_tokens, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("deliberate predictor failure")
        return case.predictor(runtime, messages, max_new_tokens, **kwargs)

    first = run_evaluation(case.config, runtime=case.runtime, predictor=flaky)
    assert not first["complete"] and first["missing_predictions"] == 1
    assert first["errors_this_invocation"][0]["error_type"] == "RuntimeError"
    second = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert second["complete"] and len(case.calls) == 6


@pytest.mark.parametrize("change", ["question", "heldout_article", "unknown_source", "manifest"])
def test_data_leakage_and_manifest_drift_fail_before_prediction(experiment, change):
    case = experiment
    rows = copy.deepcopy(case.test)
    if change == "question":
        rows[0]["question"] = "  " + case.train[0]["question"].upper() + "  "
    elif change == "heldout_article":
        rows[1]["document_id"] = "b"
    elif change == "unknown_source":
        rows[0]["source_ids"] = ["never used in training"]
    else:
        rows[0]["question"] += " changed"
    (case.bank / "test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if change != "manifest":
        refresh_bank(case.bank)
    with pytest.raises(ValueError):
        run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert case.calls == []


def test_wrong_adapter_training_hash_and_wrong_runtime_are_rejected(experiment):
    case = experiment
    path = case.adapter / "runtime_manifest.json"
    original = read_json(path)
    write_json(path, {**original, "train_sha256": "0" * 64}, replace=True)
    with pytest.raises(ValueError, match="training/validation"):
        run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    write_json(path, original, replace=True)
    case.runtime.config = copy.deepcopy(case.runtime.config)
    case.runtime.config["model_revision"] = "b" * 40
    with pytest.raises(ValueError, match="injected runtime"):
        run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)


def test_cache_identity_changes_for_adapter_and_retrieval_parameters(experiment):
    case = experiment
    first = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    (case.adapter / "adapter_model.safetensors").write_bytes(b"different fake adapter")
    second = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    case.config["evaluation"]["bm25"]["top_k"] = 1
    third = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert len({first["identity"], second["identity"], third["identity"]}) == 3
    assert len(case.calls) == 18


def test_review_hides_arm_labels_and_preserves_manual_scores(experiment):
    case = experiment
    first = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    path = Path(first["review_csv"])
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    assert "arm" not in fields and len(rows) == 6
    with Path(first["review_key"]).open(newline="") as handle:
        key = list(csv.DictReader(handle))
    assert {row["document_id"] for row in key} == {"a", "c"}
    assert {row["qa_split"] for row in key} == {"test"}
    assert first["review_key_sha256"] == file_sha256(first["review_key"])
    assert first["review_template_sha256"] == file_sha256(path)
    rows[0]["correctness_0_4"] = "3"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    scored_sha = file_sha256(path)
    second = run_evaluation(case.config, runtime=case.runtime, predictor=case.predictor)
    assert second["review_template_sha256"] == first["review_template_sha256"]
    assert scored_sha == file_sha256(path) != first["review_template_sha256"]
    summary = summarize_review(path, second["review_key"])
    assert summary["mapping_verified"] and not summary["complete"]
    assert summary["coverage"]["partially_scored_rows"] == 1
    assert summary["coverage"]["submitted_unscored_rows"] == 5


def test_lexical_overlap_is_an_explicit_secondary_proxy():
    assert lexical_metrics("Alpha beta beta", "alpha beta")["lexical_f1"] == pytest.approx(0.8)
    assert lexical_metrics("Alpha!", "alpha") == {"lexical_exact_match": 1.0, "lexical_f1": 1.0}
