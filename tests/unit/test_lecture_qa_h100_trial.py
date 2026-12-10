"""First-trial control flow is tested without a GPU, model download, or teacher call."""

from __future__ import annotations

import copy
import shutil
import subprocess
import types
from pathlib import Path

import pytest

from experiments.lecture_qa import train
from experiments.lecture_qa.common import file_sha256, fingerprint, read_json, write_json
from tests.unit.test_lecture_qa_bank_revision import revision_case

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/lecture_qa_h100_trial.sh"


@pytest.fixture
def launcher():
    source = SCRIPT.read_text().split("<<'WV_H100_PYTHON'\n", 1)[1]
    source = source.rsplit("\nWV_H100_PYTHON", 1)[0]
    module = types.ModuleType("h100_trial_under_test")
    exec(compile(source, str(SCRIPT), "exec"), module.__dict__)
    return module


def transferred_bank(tmp_path, *, threshold=0.76, channels="both"):
    case = revision_case(tmp_path)
    case.config["bm25"].update(k1=1.2, b=0.75, include_title=True, stopwords=[])
    case.config["evaluation"].update(qa_split="test", max_questions_per_track=100)
    config_path = tmp_path / "experiment.json"
    write_json(config_path, case.config)
    policy = {
        "exclude_unusable_sources": True,
        "orphan_policy": "exclude",
        "semantic_selection": {
            "threshold": threshold,
            "channels": channels,
            "comparison": ">=",
            "scope": "retained_train_dev_qa",
            "audit_identity": "a" * 64,
            "audit_manifest_sha256": "b" * 64,
        },
    }
    spec = {
        "version": "lecture-qa-bank-revision.v1",
        "parent_bank_identity": "c" * 64,
        "policy": policy,
    }
    identity = fingerprint(spec)
    root = Path(case.config["output_dir"])
    bank = root / "qa-banks" / identity
    shutil.copytree(case.bank, bank)
    report = {
        "operation": "revise-qa-bank",
        **spec,
        "identity": identity,
        "output": "/A10-only/path/that/does/not/exist/" + identity,
        "published": True,
        "ready": True,
        "blockers": [],
        "source_filtering_applied": True,
        "semantic_filtering_applied": True,
    }
    write_json(bank / "revision.json", report)
    manifest = read_json(bank / "manifest.json")
    manifest.update(
        identity=identity,
        revision={
            **spec,
            "report": "revision.json",
            "report_sha256": file_sha256(bank / "revision.json"),
        },
    )
    write_json(bank / "manifest.json", manifest, replace=True)
    report_path = tmp_path / "transferred-bank-report.json"
    write_json(report_path, report)
    return types.SimpleNamespace(
        root=root, bank=bank, report=report_path, config=config_path, manifest=manifest
    )


def preflight(config):
    return {
        "status": "passed",
        "errors": [],
        "model": config["model"],
        "model_revision": config["model_revision"],
        "train_sha256": file_sha256(config["data"]["train_jsonl"]),
        "validation_sha256": file_sha256(config["data"]["validation_jsonl"]),
        "train": {"accepted": 12},
        "validation": {"accepted": 4},
    }


class FakeGPUCommands:
    def __init__(self, launcher):
        self.launcher = launcher
        self.calls = []
        self.fail_train_reload = False
        self.partial_smoke = False

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        if command[0] == "nvidia-smi":
            return types.SimpleNamespace(stdout="NVIDIA H100 80GB HBM3, 81000\n")
        assert kwargs["env"]["HF_HUB_CACHE"]
        if command[1:3] == ["-c", self.launcher.PREFETCH]:
            assert kwargs["env"]["HF_HUB_OFFLINE"] == "0"
            return types.SimpleNamespace(returncode=0)
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        if command[1:3] == ["-c", self.launcher.EVALUATE]:
            experiment = read_json(command[3])
            assert experiment["evaluation"]["qa_split"] == "dev"
            assert experiment["evaluation"]["arms"] == ["base", "bm25", "qlora"]
            output = Path(experiment["output_dir"]) / "evaluations/fake-dev"
            report = {"output": str(output), "complete": True, "qa_split": "dev"}
            write_json(output / "frozen-evaluation.json", experiment)
            write_json(output / "report.json", report)
            write_json(command[4], report, replace=True)
            return types.SimpleNamespace(returncode=0)
        assert command[:2] == ["bash", str(REPO / "scripts/lecture_qa_runbook.sh")]
        mode = command[2]
        config = train.read_config(command[4])
        output = Path(config["outputdir"])
        if mode == "inspect":
            write_json(output / "preflight.json", preflight(config))
        elif mode in {"smoke", "train"}:
            directory = output / mode
            write_json(directory / "preflight.json", preflight(config))
            if mode == "smoke" and self.partial_smoke:
                raise subprocess.CalledProcessError(1, command)
            write_json(directory / "config.json", config)
            write_json(directory / "environment.json", {"device": "fake H100"})
            write_json(directory / "adapter_placement.json", {"rank": 16})
            (directory / "requirements-observed.lock").write_text("fake==1\n")
            adapter = directory / "adapter"
            write_json(
                adapter / "runtime_manifest.json",
                {
                    "config": config,
                    "model": config["model"],
                    "model_revision": config["model_revision"],
                    "train_sha256": preflight(config)["train_sha256"],
                    "validation_sha256": preflight(config)["validation_sha256"],
                },
            )
            write_json(adapter / "adapter_config.json", {"revision": config["model_revision"]})
            (adapter / "adapter_model.safetensors").write_bytes(b"fake adapter, never loaded")
            write_json(
                directory / "training_report.json",
                {
                    "status": "training_completed_reload_required",
                    "mode": mode,
                    "observed_nonzero_lora_gradient": True,
                    "optimizer_steps": 20 if mode == "smoke" else 12,
                    "validation": {"eval_loss": 1.0},
                    "adapter_path": str(adapter),
                },
            )
        elif mode == "reload":
            adapter = Path(command[command.index("--adapter") + 1])
            if adapter.parent.name == "train" and self.fail_train_reload:
                self.fail_train_reload = False
                raise subprocess.CalledProcessError(1, command)
            write_json(
                adapter.parent / "reload_report.json",
                {"status": "passed", "answer": "A final answer.", "ended_with_turn_token": True},
            )
        else:
            raise AssertionError(f"Unexpected command: {command}")
        return types.SimpleNamespace(returncode=0)


def wire(monkeypatch, launcher, tmp_path):
    commands = FakeGPUCommands(launcher)
    monkeypatch.setattr(launcher.subprocess, "run", commands)
    # Test the sequencing and restart behavior in-process; actual launch uses flock.
    monkeypatch.setattr(launcher.fcntl, "flock", lambda *_: None)
    monkeypatch.setattr(train, "check_recipe", lambda: {})
    monkeypatch.setenv("HF_HOME", str(tmp_path / "existing-hf-home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "existing-hf-cache"))
    return commands


def arguments(case):
    return [str(REPO), "--bank-report", str(case.report), "--config", str(case.config)]


def test_transferred_report_resolves_by_identity_not_the_old_host_path(tmp_path, launcher):
    case = transferred_bank(tmp_path)
    bank, manifest = launcher.filtered_bank(case.root, case.report)
    assert bank == case.bank and manifest == case.manifest


@pytest.mark.parametrize("threshold,channels", [(0.78, "both"), (0.76, "qa")])
def test_other_threshold_policies_fail_before_any_model_or_gpu_action(
    tmp_path, monkeypatch, launcher, threshold, channels
):
    case = transferred_bank(tmp_path, threshold=threshold, channels=channels)
    commands = wire(monkeypatch, launcher, tmp_path)
    with pytest.raises(ValueError, match="0.76/both"):
        launcher.main(arguments(case))
    assert commands.calls == []


def test_wrong_bank_report_and_modified_corpus_are_rejected_before_download(
    tmp_path, monkeypatch, launcher
):
    case = transferred_bank(tmp_path)
    commands = wire(monkeypatch, launcher, tmp_path)
    report = read_json(case.report)
    changed = copy.deepcopy(report)
    changed["published"] = False
    write_json(case.report, changed, replace=True)
    with pytest.raises(ValueError, match="differs"):
        launcher.main(arguments(case))
    write_json(case.report, report, replace=True)
    corpus = case.root / "corpus/corpus.jsonl"
    corpus.write_bytes(corpus.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="corpus differ"):
        launcher.main(arguments(case))
    assert commands.calls == []


def test_pipeline_runs_smoke_then_full_training_and_dev_comparison_once(
    tmp_path, monkeypatch, launcher
):
    case = transferred_bank(tmp_path)
    commands = wire(monkeypatch, launcher, tmp_path)
    assert launcher.main(arguments(case)) == 0
    modes = [command[2] for command in commands.calls if command[0] == "bash"]
    assert modes == ["inspect", "smoke", "reload", "train", "reload"]
    smoke = next(command for command in commands.calls if command[:3][-1] == "smoke")
    assert smoke[-2:] == ["--max-steps", "20"]
    state = read_json(case.root / "h100-trials/threshold-076-v1/trial-report.json")
    assert state["status"] == "completed"
    assert state["bank_identity"] == case.manifest["identity"]
    config = read_json(state["binding"]["experiment_config"])
    assert config["evaluation"]["qa_split"] == "dev"
    assert config["bm25"]["corpus_scope"] == "training_qa_sources"
    count = len(commands.calls)
    assert launcher.main(arguments(case)) == 0
    assert len(commands.calls) == count  # no repeated download, GPU load, or training


def test_interruption_after_training_resumes_reload_without_training_again(
    tmp_path, monkeypatch, launcher
):
    case = transferred_bank(tmp_path)
    commands = wire(monkeypatch, launcher, tmp_path)
    commands.fail_train_reload = True
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main(arguments(case))
    assert launcher.main(arguments(case)) == 0
    modes = [command[2] for command in commands.calls if command[0] == "bash"]
    assert modes.count("train") == 1 and modes.count("smoke") == 1
    assert modes.count("reload") == 3  # smoke, interrupted train reload, resumed train reload


def test_partial_training_is_preserved_and_never_restarted_automatically(
    tmp_path, monkeypatch, launcher
):
    case = transferred_bank(tmp_path)
    commands = wire(monkeypatch, launcher, tmp_path)
    commands.partial_smoke = True
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main(arguments(case))
    before = sum(command[1:3] == ["-c", launcher.PREFETCH] for command in commands.calls)
    with pytest.raises(ValueError, match="Partial smoke run preserved"):
        launcher.main(arguments(case))
    assert sum(command[1:3] == ["-c", launcher.PREFETCH] for command in commands.calls) == before
    assert sum(command[0] == "bash" and command[2] == "smoke" for command in commands.calls) == 1


def test_modified_completed_adapter_cannot_be_silently_reused(tmp_path, monkeypatch, launcher):
    case = transferred_bank(tmp_path)
    commands = wire(monkeypatch, launcher, tmp_path)
    launcher.main(arguments(case))
    state = read_json(case.root / "h100-trials/threshold-076-v1/trial-report.json")
    adapter = Path(state["binding"]["training_output"]) / "train/adapter/adapter_model.safetensors"
    adapter.write_bytes(b"changed")
    count = len(commands.calls)
    with pytest.raises(ValueError, match="artifact changed"):
        launcher.main(arguments(case))
    assert len(commands.calls) == count


@pytest.mark.parametrize(
    "description,passes", [("NVIDIA A10, 23028", False), ("NVIDIA H100 80GB HBM3, 81000", True)]
)
def test_gpu_gate_prevents_accidental_a10_training(monkeypatch, launcher, description, passes):
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *_, **__: types.SimpleNamespace(stdout=description)
    )
    if passes:
        assert launcher.h100_device({})["memory_mib"] == 81000
    else:
        with pytest.raises(ValueError, match="H100 80 GB"):
            launcher.h100_device({})
