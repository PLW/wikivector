"""Evaluation preparation uses accepted evidence and never mutates a running trial."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import evaluate, train
from experiments.lecture_qa import prepare_evaluation as prepare
from experiments.lecture_qa.bm25 import BM25Index, build_index
from experiments.lecture_qa.common import read_json, read_jsonl, write_json, write_jsonl
from tests.unit.test_lecture_qa_bank_revision import _revise, _snapshot, revision_case


@pytest.fixture
def prepared_trial(tmp_path):
    case = revision_case(tmp_path / "source")
    revised = _revise(case)
    bank = Path(revised["output"])
    original = Path(case.config["output_dir"])
    run = tmp_path / "active-run"
    training_path = run / "training.json"
    training = train.read_config(
        {
            "model": train.MODEL_ID,
            "model_revision": "a" * 40,
            "data": {
                "train_jsonl": str(bank / "train.jsonl"),
                "validation_jsonl": str(bank / "validation.jsonl"),
            },
            "outputdir": str(run / "training"),
        }
    )
    write_json(training_path, training)
    config = copy.deepcopy(case.config)
    config["output_dir"] = str(run)
    config["evaluation"].update(
        training_config=str(training_path),
        qa_bank=str(bank),
        index_path=str(tmp_path / "old-training-index.sqlite"),
        adapter_path=str(run / "training/train/adapter"),
        qa_split="dev",
        tracks=["known_source", "heldout_article"],
        few_shot_count=2,
    )
    config_path = run / "experiment.json"
    write_json(config_path, config)
    original_config = tmp_path / "source-experiment.json"
    write_json(original_config, case.config)
    write_json(
        run / "exploratory-plan.json",
        {
            "operation": "bounded-exploratory-finetuning",
            "created_at": "2026-12-10T18:00:00+00:00",
            "source_experiment_config": str(original_config),
        },
    )
    return SimpleNamespace(
        case=case,
        bank=bank,
        original=original,
        run=run,
        config=config_path,
        training=training,
        training_path=training_path,
        corpus=original / "corpus/corpus.jsonl",
    )


def test_preparation_uses_reviewed_original_passages_and_preserves_training(
    prepared_trial, tmp_path, monkeypatch
):
    trial = prepared_trial
    protected = {
        path: path.read_bytes() for path in (trial.config, trial.training_path, trial.corpus)
    }
    bank_before = _snapshot(trial.bank)
    run_before = _snapshot(trial.run)

    def no_gpu(*args, **kwargs):
        pytest.fail("Preparing evaluation must not load or train a model")

    monkeypatch.setattr(train, "_training_imports", no_gpu)
    monkeypatch.setattr(train, "load_runtime", no_gpu)
    monkeypatch.setattr(train, "run_training", no_gpu)
    output = tmp_path / "evaluation"
    report = prepare.prepare_evaluation(
        trial.config, output=output, original_root=trial.original, max_questions=1
    )

    assert report["status"] == "prepared"
    assert report["training_started"] is report["generation_started"] is False
    assert report["qualification_granted"] is False
    assert report["selected_questions"] == 1
    assert report["planned_generations"] == 3
    assert not Path(report["expected_adapter"]).exists()
    assert report["expected_adapter"] == str(trial.run / "training/train/adapter")
    config = read_json(report["experiment_config"])
    settings = config["evaluation"]
    assert settings["arms"] == ["base", "qlora", "bm25"]
    assert settings["tracks"] == ["heldout_article"]
    assert settings["few_shot_count"] == 0
    assert settings["qa_split"] == "dev"
    assert settings["answer_format"] == "harmony_final"
    assert settings["retrieval_partitions_by_track"] == {
        "heldout_article": ["train", "dev", "test"]
    }
    assert settings["training_config"] == str(trial.training_path)
    assert settings["retrieval_scope"] == "original_sources_open_book"
    cohort = read_json(settings["accepted_cohort"])
    plan = read_jsonl(report["case_plan"])
    assert [row["qa_id"] for row in plan] == [row["qa_id"] for row in cohort["questions"]]
    assert all(row["qa_split"] == row["source_partition"] == "dev" for row in plan)
    assert all(row["qa_id"] in trial.case.proposals for row in plan)
    assert not {row["qa_id"] for row in plan} & trial.case.excluded_ids

    passages = {row["passage_id"]: row for row in read_jsonl(trial.corpus)}
    with BM25Index(report["index"]) as index:
        assert set(index.partitions) == {"train", "dev", "test"}
        assert index.metadata["document_count"] == len(passages)
        source_ids = plan[0]["source_ids"]
        assert index.available_sources(source_ids) == set(source_ids)
        assert index.available_sources(source_ids, allowed_partitions=["train"]) == set()
        source = passages[source_ids[0]]
        hits = index.search(source["text"], top_k=1)
        assert hits[0]["passage_id"] == source_ids[0]
        assert hits[0]["text"] == source["text"]
        for (serialized,) in index.connection.execute("SELECT record_json FROM documents"):
            stored = json.loads(serialized)
            assert stored["text"] == passages[stored["passage_id"]]["text"]
            assert not {"question", "answer", "reference_answer", "messages"} & stored.keys()

    assert {path: path.read_bytes() for path in protected} == protected
    assert _snapshot(trial.bank) == bank_before
    assert _snapshot(trial.run) == run_before
    repeated = prepare.prepare_evaluation(
        trial.config,
        output=tmp_path / "second-evaluation",
        original_root=trial.original,
        max_questions=1,
    )
    assert read_json(repeated["accepted_cohort"]) == cohort


def test_changed_corpus_and_existing_destination_fail_without_mutation(prepared_trial, tmp_path):
    trial = prepared_trial
    existing = tmp_path / "existing-evaluation"
    existing.mkdir()
    (existing / "sentinel.txt").write_text("Keep the prior experiment")
    before = _snapshot(existing)
    with pytest.raises(FileExistsError, match="already exists"):
        prepare.prepare_evaluation(trial.config, output=existing, original_root=trial.original)
    assert _snapshot(existing) == before

    changed = tmp_path / "changed-corpus.jsonl"
    changed.write_bytes(trial.corpus.read_bytes() + b"\n")
    target = tmp_path / "bad-corpus-evaluation"
    with pytest.raises(ValueError, match="corpus differs"):
        prepare.prepare_evaluation(
            trial.config,
            output=target,
            original_root=trial.original,
            corpus_path=changed,
        )
    assert not target.exists()


def test_run_directory_cli_resolves_original_corpus_from_launcher_plan(prepared_trial, capsys):
    trial = prepared_trial
    assert prepare.main(["--run-dir", str(trial.run), "--max-questions", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["output"] == str(trial.run / "accepted-evaluation")
    assert report["source_corpus"] == str(trial.corpus)
    assert report["training_config"] == str(trial.training_path)
    assert report["selected_questions"] == 1


def test_latest_resolver_uses_saved_run_time_and_ignores_unprepared_directories(tmp_path):
    def save_run(name, created, *, complete=True):
        root = tmp_path / name
        write_json(
            root / "exploratory-plan.json",
            {"operation": "bounded-exploratory-finetuning", "created_at": created},
        )
        write_json(root / "training.json", {})
        if complete:
            write_json(root / "experiment.json", {})
        return root

    save_run("exploratory-finetune.Z", "2026-12-10T16:00:00+00:00")
    expected = save_run("exploratory-finetune.A", "2026-12-10T18:00:00+00:00")
    save_run("exploratory-finetune.incomplete", "2026-12-10T19:00:00+00:00", complete=False)
    assert prepare.latest_exploratory_run(tmp_path) == expected
    with pytest.raises(ValueError, match="No exploratory run"):
        prepare.latest_exploratory_run(tmp_path / "absent")


@pytest.mark.parametrize("complete, expected", [(False, 1), (True, 0)])
def test_evaluation_cli_exit_status_reflects_missing_predictions(
    tmp_path, monkeypatch, complete, expected
):
    from experiments.lecture_qa import __main__ as cli
    from experiments.lecture_qa import evaluate

    monkeypatch.setattr(
        cli, "experiment_config", lambda path: {"output_dir": str(tmp_path), "evaluation": {}}
    )
    monkeypatch.setattr(
        evaluate,
        "run_evaluation",
        lambda *args, **kwargs: {"complete": complete, "errors_this_invocation": []},
    )
    assert cli.main(["evaluate", "--config", "unused.json"]) == expected


@pytest.mark.parametrize("mismatch", ["source", "index_partitions", "retrieval_partitions"])
def test_original_source_evaluation_rejects_wrong_index_before_loading_model(
    prepared_trial, tmp_path, monkeypatch, mismatch
):
    trial = prepared_trial
    report = prepare.prepare_evaluation(
        trial.config,
        output=tmp_path / "prepared-evaluation",
        original_root=trial.original,
        max_questions=1,
    )
    config = read_json(report["experiment_config"])
    config["evaluation"]["arms"] = ["base"]

    def no_model(*args, **kwargs):
        pytest.fail("Invalid retrieval inputs must fail before loading a model")

    monkeypatch.setattr(evaluate, "load_runtime", no_model)
    if mismatch == "source":
        rows = read_jsonl(trial.corpus)
        rows[0]["title"] += " unrelated corpus variant"
        alternate = tmp_path / "other-corpus.jsonl"
        write_jsonl(alternate, rows)
        index = tmp_path / "other-source.sqlite"
        build_index(alternate, index, partitions=["train", "dev", "test"])
        config["evaluation"]["index_path"] = str(index)
        expected = "index source differs"
    elif mismatch == "index_partitions":
        index = tmp_path / "training-only.sqlite"
        build_index(trial.corpus, index, partitions=["train"])
        config["evaluation"]["index_path"] = str(index)
        expected = "index must include all source partitions"
    else:
        config["evaluation"]["retrieval_partitions_by_track"]["heldout_article"] = ["train"]
        expected = "retrieval must allow all source partitions"
    with pytest.raises(ValueError, match=expected):
        evaluate.run_evaluation(config)
    assert not (Path(report["output"]) / "evaluations").exists()


def test_prebuilt_original_index_is_copied_and_mismatches_are_rejected(
    prepared_trial, tmp_path, monkeypatch
):
    trial = prepared_trial
    prebuilt = tmp_path / "a10-original.sqlite"
    build_index(trial.corpus, prebuilt, partitions=["train", "dev", "test"])
    original_bytes = prebuilt.read_bytes()
    protected = _snapshot(trial.run)

    def no_rebuild(*args, **kwargs):
        pytest.fail("A valid transferred index should not be rebuilt on the H100")

    monkeypatch.setattr(prepare, "build_index", no_rebuild)
    result = prepare.prepare_evaluation(
        trial.config,
        output=tmp_path / "copied-index-evaluation",
        original_root=trial.original,
        max_questions=1,
        prebuilt_index=prebuilt,
    )
    assert Path(result["index"]).read_bytes() == original_bytes
    assert prebuilt.read_bytes() == original_bytes
    assert _snapshot(trial.run) == protected

    restricted = tmp_path / "a10-training-only.sqlite"
    build_index(trial.corpus, restricted, partitions=["train"])
    restricted_bytes = restricted.read_bytes()
    rejected = tmp_path / "bad-prebuilt-evaluation"
    with pytest.raises(ValueError, match="Prebuilt BM25 index differs"):
        prepare.prepare_evaluation(
            trial.config,
            output=rejected,
            original_root=trial.original,
            prebuilt_index=restricted,
        )
    assert not rejected.exists()
    assert restricted.read_bytes() == restricted_bytes
    assert prebuilt.read_bytes() == original_bytes
    assert _snapshot(trial.run) == protected
