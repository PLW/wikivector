"""Offline model loading uses one pinned snapshot without a GPU or remote lookup."""

from __future__ import annotations

import copy
import hashlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import evaluate, train
from experiments.lecture_qa.common import read_json, write_json
from tests.unit.test_lecture_qa_evaluate import experiment as evaluation_experiment  # noqa: F401
from tests.unit.test_lecture_qa_train import HarmonyTokenizer, config, qa, write_rows


@pytest.fixture
def settings(tmp_path):
    result = config(tmp_path)
    write_rows(result["data"]["train_jsonl"], [qa("train", "training-article")])
    write_rows(result["data"]["validation_jsonl"], [qa("dev", "validation-article")])
    return result


@pytest.fixture
def libraries(tmp_path, monkeypatch):
    """Only model libraries are fake; the production loader and adapter view run."""
    snapshot = tmp_path / "cache/models--unsloth--gpt-oss-120b/snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    tokenizer = HarmonyTokenizer()
    quantization = {
        "quant_method": "bitsandbytes",
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
    }
    stored = SimpleNamespace(model_type="gpt_oss", quantization_config=quantization)
    write_json(snapshot / "config.json", {"model_type": "gpt_oss"})
    calls = []
    resolutions = []
    imports = []

    def resolve(configuration, **kwargs):
        resolutions.append({"config": copy.deepcopy(configuration), "kwargs": kwargs})
        return snapshot

    def configuration_loader(path, **kwargs):
        calls.append({"kind": "config", "path": str(path), "kwargs": kwargs})
        return stored

    def tokenizer_loader(path, **kwargs):
        calls.append({"kind": "tokenizer", "path": str(path), "kwargs": kwargs})
        return tokenizer

    class FastModel:
        @staticmethod
        def from_pretrained(**kwargs):
            path = Path(kwargs["model_name"])
            assert path.is_dir(), "The native loader must receive a live local directory"
            recorded = {"kind": "model", "path": str(path), "kwargs": copy.copy(kwargs)}
            if (path / "adapter_config.json").exists():
                recorded["adapter_config"] = read_json(path / "adapter_config.json")
                recorded["weights"] = (path / "adapter_model.safetensors").read_bytes()
                recorded["tokenizer"] = (path / "tokenizer_config.json").read_bytes()
            calls.append(recorded)
            return SimpleNamespace(config=stored), tokenizer

        @staticmethod
        def for_inference(model):
            calls.append({"kind": "inference", "model": model})

    def training_imports():
        imports.append("training imports")
        return FastModel, SimpleNamespace(bfloat16="test-bfloat16")

    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=configuration_loader)
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=tokenizer_loader)
    transformers.Trainer = type("Trainer", (), {})
    transformers.TrainerCallback = type("TrainerCallback", (), {})
    transformers.TrainingArguments = type("TrainingArguments", (), {})
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(train, "resolve_model_snapshot", resolve)
    monkeypatch.setattr(train, "_training_imports", training_imports)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return SimpleNamespace(
        snapshot=snapshot,
        tokenizer=tokenizer,
        calls=calls,
        resolutions=resolutions,
        imports=imports,
        fast_model=FastModel,
    )


def publish_adapter(path, settings):
    write_json(
        path / "runtime_manifest.json",
        {
            "model": settings["model"],
            "model_revision": settings["model_revision"],
            "config": settings,
            "chat_template_sha256": hashlib.sha256(
                HarmonyTokenizer.chat_template.encode()
            ).hexdigest(),
            "train_sha256": train.file_sha256(settings["data"]["train_jsonl"]),
            "validation_sha256": train.file_sha256(settings["data"]["validation_jsonl"]),
        },
        replace=True,
    )
    write_json(
        path / "adapter_config.json",
        {
            "base_model_name_or_path": settings["model"],
            "revision": settings["model_revision"],
            "peft_type": "LORA",
            "r": settings["adapter"]["r"],
            "target_modules": settings["adapter"]["target_modules"],
        },
        replace=True,
    )
    write_json(path / "tokenizer_config.json", {"chat_template": HarmonyTokenizer.chat_template})
    (path / "adapter_model.safetensors").write_bytes(b"test adapter, never interpreted as weights")
    return path


def saved_files(directory):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def assert_local_load(record, snapshot, settings):
    assert record["path"] == str(snapshot)
    assert record["kwargs"]["revision"] == settings["model_revision"]
    assert record["kwargs"]["local_files_only"] is True
    assert record["kwargs"]["trust_remote_code"] is False


def test_base_runtime_uses_local_snapshot_and_retains_portable_model_identity(settings, libraries):
    runtime = train.load_runtime(settings)
    for record in libraries.calls:
        if record["kind"] in {"config", "model"}:
            assert_local_load(record, libraries.snapshot, settings)
    loaded = next(record for record in libraries.calls if record["kind"] == "model")
    assert loaded["kwargs"]["use_exact_model_name"] is True
    assert loaded["kwargs"]["load_in_4bit"] is True
    assert runtime.config["model"] == train.MODEL_ID
    assert runtime.config["model_revision"] == "a" * 40
    assert runtime.adapter_path is None
    assert runtime.quantization["requantized"] is False
    assert libraries.resolutions[0]["config"]["model"] == settings["model"]
    assert sum(record["kind"] == "inference" for record in libraries.calls) == 1


def test_training_runtime_does_not_enter_inference_mode(settings, libraries):
    runtime = train.load_runtime(settings, training=True)
    assert runtime.adapter_path is None
    assert not any(record["kind"] == "inference" for record in libraries.calls)


def test_training_attaches_adapters_before_using_the_training_mode_helper(
    settings, libraries, monkeypatch
):
    wrapped = object()
    lifecycle = []

    class ReachedTrainingMode(Exception):
        pass

    def attach(model, **kwargs):
        lifecycle.append("attach adapter")
        assert not any(record["kind"] == "inference" for record in libraries.calls)
        return wrapped

    def enable_training(model, **kwargs):
        assert model is wrapped
        assert kwargs["use_gradient_checkpointing"] == "unsloth"
        lifecycle.append("training mode")
        raise ReachedTrainingMode

    monkeypatch.setattr(
        train, "resolve_target_modules", lambda *_: {"q_proj": ["model.attention.q_proj"]}
    )
    monkeypatch.setattr(libraries.fast_model, "get_peft_model", staticmethod(attach), raising=False)
    monkeypatch.setattr(
        libraries.fast_model, "for_training", staticmethod(enable_training), raising=False
    )
    with pytest.raises(ReachedTrainingMode):
        train.run_training(settings, "smoke")
    assert lifecycle == ["attach adapter", "training mode"]


def test_native_adapter_reload_uses_temporary_local_base_without_rewriting_saved_files(
    settings, libraries, tmp_path
):
    adapter = publish_adapter(tmp_path / "adapter", settings)
    before = saved_files(adapter)
    runtime = train.load_runtime(settings, adapter)
    loaded = next(record for record in libraries.calls if record["kind"] == "model")
    view = Path(loaded["path"])
    assert view != adapter and view != libraries.snapshot
    assert loaded["adapter_config"]["base_model_name_or_path"] == str(libraries.snapshot)
    assert loaded["adapter_config"]["revision"] == settings["model_revision"]
    assert loaded["kwargs"]["revision"] == settings["model_revision"]
    assert loaded["kwargs"]["local_files_only"] is True
    assert loaded["kwargs"]["use_exact_model_name"] is True
    assert loaded["weights"] == before["adapter_model.safetensors"]
    assert loaded["tokenizer"] == before["tokenizer_config.json"]
    assert not view.exists()
    assert runtime.adapter_path == str(adapter)
    assert sum(record["kind"] == "inference" for record in libraries.calls) == 1
    assert saved_files(adapter) == before
    assert read_json(adapter / "adapter_config.json")["base_model_name_or_path"] == train.MODEL_ID


@pytest.mark.parametrize(
    "field,value",
    [("base_model_name_or_path", "another/model"), ("revision", "b" * 40)],
)
def test_adapter_with_wrong_saved_base_or_revision_fails_before_weight_loading(
    settings, libraries, tmp_path, field, value
):
    adapter = publish_adapter(tmp_path / "adapter", settings)
    metadata = read_json(adapter / "adapter_config.json")
    metadata[field] = value
    write_json(adapter / "adapter_config.json", metadata, replace=True)
    before = saved_files(adapter)
    with pytest.raises(ValueError, match="[Aa]dapter|[Bb]ase|revision"):
        train.load_runtime(settings, adapter)
    assert libraries.imports == []
    assert not any(record["kind"] == "model" for record in libraries.calls)
    assert saved_files(adapter) == before


def test_reload_still_rejects_a_changed_native_chat_template_and_removes_view(
    settings, libraries, tmp_path
):
    adapter = publish_adapter(tmp_path / "adapter", settings)
    manifest = read_json(adapter / "runtime_manifest.json")
    manifest["chat_template_sha256"] = "0" * 64
    write_json(adapter / "runtime_manifest.json", manifest, replace=True)
    before = saved_files(adapter)
    with pytest.raises(ValueError, match="tokenizer differs"):
        train.load_runtime(settings, adapter)
    loaded = next(record for record in libraries.calls if record["kind"] == "model")
    assert not Path(loaded["path"]).exists()
    assert saved_files(adapter) == before


def test_cpu_inspect_loads_tokenizer_and_config_from_pinned_local_directory(
    settings, libraries, tmp_path
):
    path = tmp_path / "training.json"
    write_json(path, settings)
    assert train.main(["--config", str(path), "--mode", "inspect"]) == 0
    assert [record["kind"] for record in libraries.calls] == ["tokenizer", "config"]
    assert libraries.imports == []
    assert libraries.resolutions[0]["kwargs"] == {"require_weights": False}
    for record in libraries.calls:
        assert_local_load(record, libraries.snapshot, settings)
    report = read_json(Path(settings["outputdir"]) / "preflight.json")
    assert report["status"] == "passed"
    assert report["model"] == settings["model"]


def test_training_preflight_uses_local_tokenizer_and_config_before_rejecting_bad_data(
    settings, libraries
):
    settings["loader"]["max_seq_length"] = 1
    with pytest.raises(ValueError, match="Preflight failed"):
        train.run_training(settings, "smoke")
    assert [record["kind"] for record in libraries.calls] == ["tokenizer", "config"]
    for record in libraries.calls:
        assert_local_load(record, libraries.snapshot, settings)
    report = read_json(Path(settings["outputdir"]) / "smoke/preflight.json")
    assert report["status"] == "failed"
    assert report["train"]["accepted"] == 0


@pytest.mark.parametrize("mode", ["base", "adapter", "smoke"])
def test_missing_snapshot_fails_before_gpu_imports_or_model_loading(
    settings, libraries, tmp_path, monkeypatch, mode
):
    adapter = publish_adapter(tmp_path / "adapter", settings)

    def missing(configuration, **kwargs):
        raise FileNotFoundError("Pinned snapshot is absent; run the prefetch stage")

    monkeypatch.setattr(train, "resolve_model_snapshot", missing)
    with pytest.raises(FileNotFoundError, match="prefetch"):
        if mode == "smoke":
            train.run_training(settings, "smoke")
        else:
            train.load_runtime(settings, adapter if mode == "adapter" else None)
    assert libraries.imports == []
    assert libraries.calls == []


def test_evaluation_shares_the_native_offline_adapter_runtime_across_all_arms(request, libraries):
    case = request.getfixturevalue("evaluation_experiment")
    publish_adapter(case.adapter, case.runtime.config)
    before = saved_files(case.adapter)
    report = evaluate.run_evaluation(case.config, predictor=case.predictor)
    assert report["complete"] is True
    loaded = [record for record in libraries.calls if record["kind"] == "model"]
    assert len(loaded) == 1
    assert loaded[0]["adapter_config"]["base_model_name_or_path"] == str(libraries.snapshot)
    assert loaded[0]["kwargs"]["local_files_only"] is True
    assert not Path(loaded[0]["path"]).exists()
    assert {call["disable_adapter"] for call in case.calls} == {True, False}
    assert sum(record["kind"] == "inference" for record in libraries.calls) == 1
    assert saved_files(case.adapter) == before
