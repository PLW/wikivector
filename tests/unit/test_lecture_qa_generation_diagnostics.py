"""Generation diagnosis preserves artifacts and compares identical inputs without a GPU."""

from __future__ import annotations

import contextlib
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import generation_diagnostics as diagnostics
from experiments.lecture_qa import train
from experiments.lecture_qa.common import file_sha256, read_json, write_json
from tests.unit.test_lecture_qa_model_loading import publish_adapter, saved_files
from tests.unit.test_lecture_qa_train import HarmonyTokenizer, config, qa, write_rows


@pytest.fixture
def setup(tmp_path, monkeypatch):
    settings = config(tmp_path)
    training = [
        qa(f"row{i:03}", f"article{i}", "A long reference answer. " * 15) for i in range(129)
    ]
    training[17]["question"] = "How does transformer self-attention work?"
    training[17]["messages"][1]["content"] = training[17]["question"]
    training.append(qa("000-outside-smoke", "short-article", "GPT."))
    write_rows(settings["data"]["train_jsonl"], training)
    validation = qa("original-reload", "validation-article", "A short guard theory reference.")
    write_rows(settings["data"]["validation_jsonl"], [validation])
    adapter = publish_adapter(tmp_path / "smoke/adapter", settings)
    reload_report = {
        "id": "original-reload",
        "status": "failed",
        "answer": "Preserve this original failed response.",
        "ended_with_turn_token": False,
        "generation_limit_reached": True,
    }
    write_json(adapter.parent / "reload_report.json", reload_report)
    write_json(
        adapter.parent / "training_report.json",
        {"mode": "smoke", "status": "training_completed_reload_required", "optimizer_steps": 20},
    )
    layers = [
        SimpleNamespace(
            lora_A={}, lora_B={}, disable_adapters=False, merged=False, active_adapters=["default"]
        )
        for _ in range(2)
    ]

    class Model:
        config = SimpleNamespace(use_cache=True)
        generation_config = SimpleNamespace(cache_implementation=None)

        def named_modules(self):
            return [(f"layer{i}", layer) for i, layer in enumerate(layers)]

        def get_base_model(self):
            return self

        def generate(self):
            raise AssertionError("Only the injected generation helper should run in CPU tests")

        @contextlib.contextmanager
        def disable_adapter(self):
            for layer in layers:
                layer.disable_adapters = True
            try:
                yield
            finally:
                for layer in layers:
                    layer.disable_adapters = False

    runtime = train.Runtime(Model(), HarmonyTokenizer(), settings, str(adapter))
    calls, loads, events = [], [], []
    output = tmp_path / "diagnostic"
    fixture = SimpleNamespace(
        settings=settings,
        adapter=adapter,
        runtime=runtime,
        calls=calls,
        loads=loads,
        events=events,
        layers=layers,
        output=output,
        fail_call=None,
    )

    def load(configuration, adapter_path):
        assert configuration == settings
        assert adapter_path == adapter
        loads.append(configuration)
        return runtime

    def generate(loaded, messages, max_new_tokens, *, disable_adapter):
        assert loaded is runtime and disable_adapter is False
        active = read_json(output / "report.json")["active_call"]
        calls.append(
            {
                "messages": copy.deepcopy(messages),
                "budget": max_new_tokens,
                "enabled": not layers[0].disable_adapters,
                "active": active,
            }
        )
        assert read_json(adapter.parent / "reload_report.json") == reload_report
        if fixture.fail_call == len(calls):
            raise RuntimeError("simulated GPU generation failure")
        runtime.last_generation_metrics = {
            "prompt_tokens": 42,
            "generated_tokens": max_new_tokens,
            "ended_with_turn_token": False,
            "generation_limit_reached": True,
        }
        return "The guards can sense changes in their environment. " * 4

    monkeypatch.setattr(train, "load_runtime", load)
    monkeypatch.setattr(train, "generate_answer", generate)
    monkeypatch.setattr(
        diagnostics, "progress", lambda event, **fields: events.append((event, fields))
    )
    monkeypatch.delenv("UNSLOTH_DISABLE_FAST_GENERATION", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return fixture


def run(setup, **kwargs):
    return diagnostics.run_diagnostics(setup.settings, setup.adapter, setup.output, **kwargs)


def test_four_calls_use_one_runtime_exact_prompts_and_restore_adapter(setup):
    saved = saved_files(setup.adapter.parent)
    report = run(setup)
    assert len(setup.loads) == 1 and len(setup.calls) == 4
    assert [call["enabled"] for call in setup.calls] == [False, True, False, True]
    assert [call["budget"] for call in setup.calls] == [128] * 4
    assert setup.calls[0]["messages"] == setup.calls[1]["messages"]
    assert setup.calls[2]["messages"] == setup.calls[3]["messages"]
    assert all(
        message["role"] != "assistant" for call in setup.calls for message in call["messages"]
    )
    assert [case["id"] for case in report["cases"]] == ["original-reload", "row017"]
    assert report["cases"][1]["selection"]["smoke_subset_size"] == 128
    assert "000-outside-smoke" not in [case["id"] for case in report["cases"]]
    assert report["status"] == "completed" and report["complete"]
    assert report["qualification_granted"] is False
    assert all(
        result["generation_metrics"]["generation_limit_reached"] for result in report["results"]
    )
    assert report["artifacts_unchanged"] and saved_files(setup.adapter.parent) == saved
    assert all(not layer.disable_adapters for layer in setup.layers)
    assert report["cases"][0]["ending_is_supervised"] is True
    detail = read_json(report["cases"][0]["details"])
    assert detail["prompt_token_ids"]
    assert detail["rendered_prefix"].endswith(train.FINAL_HEADERS[0])
    assert detail["reference_answer"] not in detail["rendered_prefix"]
    assert "prompt_token_ids" not in report["cases"][0]
    assert isinstance(report["results"][0]["adapter_state_during_call"]["layers"], int)
    assert report["results"][0]["repetition"]["repeated_sentence_observed"]
    result = read_json(report["results"][0]["details"])
    assert len(result["adapter_state_during_call"]["layers"]) == 2
    manifest = read_json(setup.output / "manifest.json")
    for name, expected in manifest["files"].items():
        assert file_sha256(setup.output / name) == expected


def test_refuses_overwrite_before_loading_model(setup):
    run(setup)
    saved = saved_files(setup.output)
    with pytest.raises(ValueError, match="no overwrite"):
        run(setup)
    assert len(setup.loads) == 1
    assert saved_files(setup.output) == saved


@pytest.mark.parametrize("part", ["train", "validation"])
def test_changed_corpus_is_rejected_before_gpu_load(setup, part):
    path = Path(setup.settings["data"][part + "_jsonl"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="data changed"):
        run(setup)
    assert not setup.loads


def test_changed_configuration_is_rejected_before_gpu_load(setup):
    settings = copy.deepcopy(setup.settings)
    settings["loader"]["reasoning_effort"] = "high"
    with pytest.raises(ValueError, match="configuration differs"):
        diagnostics.run_diagnostics(settings, setup.adapter, setup.output)
    assert not setup.loads


@pytest.mark.parametrize(
    "updates",
    [{"mode": "train"}, {"status": "running"}, {"optimizer_steps": 0}, {"optimizer_steps": True}],
)
def test_only_completed_smoke_adapters_are_diagnosed(setup, updates):
    path = setup.adapter.parent / "training_report.json"
    report = read_json(path)
    report.update(updates)
    write_json(path, report, replace=True)
    with pytest.raises(ValueError, match="completed smoke-training"):
        run(setup)
    assert not setup.loads


def test_chat_template_mismatch_cannot_generate(setup):
    setup.runtime.tokenizer.chat_template = "changed"
    with pytest.raises(ValueError, match="chat template"):
        run(setup)
    assert not setup.calls
    assert read_json(setup.output / "report.json")["status"] == "failed"


def test_merged_adapter_refused_without_unmerging_saved_model(setup):
    setup.layers[0].merged = True
    with pytest.raises(ValueError, match="merged"):
        run(setup)
    assert not setup.calls
    assert setup.layers[0].merged


def test_generation_error_preserves_partial_observations_and_stops(setup):
    setup.fail_call = 2
    with pytest.raises(RuntimeError, match="preserved details"):
        run(setup)
    report = read_json(setup.output / "report.json")
    assert report["status"] == "failed" and report["complete"] is False
    assert len(setup.calls) == 2
    assert [row["status"] for row in report["results"]] == ["observed", "error"]
    assert all(not layer.disable_adapters for layer in setup.layers)
    assert report["artifacts_unchanged"]


def test_nondefault_backend_requires_separate_investigation(setup, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_FAST_GENERATION", "1")
    with pytest.raises(ValueError, match="default generation backend"):
        run(setup)
    assert not setup.loads


@pytest.mark.parametrize("interval", [float("nan"), float("inf"), 0, -1])
def test_invalid_heartbeat_does_not_start_work(setup, interval):
    with pytest.raises(ValueError, match="positive and finite"):
        run(setup, progress_interval_seconds=interval)
    assert not setup.loads


def test_heartbeat_runs_until_context_finishes(monkeypatch):
    events = []
    fired = diagnostics.threading.Event()

    def progress(event, **fields):
        events.append((event, fields))
        fired.set()

    monkeypatch.setattr(diagnostics, "progress", progress)
    with diagnostics.heartbeat(0.01, phase="generate", arm="base"):
        assert fired.wait(1)
    assert events[0][0] == "heartbeat"
    assert events[0][1]["phase"] == "generate"
    assert events[0][1]["arm"] == "base"


def test_diagnostic_output_cannot_modify_adapter_directory(setup):
    with pytest.raises(ValueError, match="outside the saved adapter"):
        diagnostics.run_diagnostics(setup.settings, setup.adapter, setup.adapter / "diagnostic")
    assert not setup.loads
