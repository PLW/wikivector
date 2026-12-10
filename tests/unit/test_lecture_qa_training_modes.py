"""Pinned native mode helpers handle PEFT-style attribute forwarding without a GPU."""

from __future__ import annotations

import ast
import builtins
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import train

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/unsloth_mode_helpers/methods.json"


@pytest.fixture
def native_modes():
    source = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert source["commit"] == train.RECIPE_COMMITS["unsloth"], (
        "Refresh the attributed native-mode fixture when the pinned Unsloth recipe changes"
    )
    environment = {}
    namespace = {
        "os": SimpleNamespace(environ=environment),
        "torch_compiler_set_stance": None,
    }
    methods = {}
    for owner in ("FastBaseModel", "FastLlamaModel"):
        methods[owner] = {}
        for name, body in source[owner].items():
            tree = ast.parse(body)
            tree.body[0].decorator_list = []
            exec(compile(tree, f"{owner}.{name}@{source['commit']}", "exec"), namespace)
            methods[owner][name] = namespace[name]
    return SimpleNamespace(
        general=SimpleNamespace(**methods["FastBaseModel"]),
        llama=SimpleNamespace(**methods["FastLlamaModel"]),
        environment=environment,
    )


class Model:
    """Model protocol needed by the exact mode functions, with ordinary Python ownership."""

    def __init__(self, model=None):
        if model is not None:
            self.model = model
        self.training = True
        self.gradient_checkpointing = True
        self._saved_temp_tokenizer = SimpleNamespace(padding_side="right")
        self.input_embeddings = SimpleNamespace(training=True)
        self.output_embeddings = SimpleNamespace(training=True)
        self.parameter = SimpleNamespace(_fast_lora=object())

    def parameters(self):
        return [self.parameter]

    def modules(self):
        child = vars(self).get("model")
        return [self, *(child.modules() if child is not None else [])]

    def train(self, mode=True):
        for module in self.modules():
            module.training = mode
        return self

    def eval(self):
        return self.train(False)

    def get_input_embeddings(self):
        return self.input_embeddings

    def get_output_embeddings(self):
        return self.output_embeddings


class ForwardingWrapper:
    """Like PEFT, forward missing reads while attribute deletion remains owner-local."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def modules(self):
        return [self, *self.model.modules()]

    def train(self, mode=True):
        for module in self.modules():
            module.training = mode
        return self

    def eval(self):
        return self.train(False)


def test_training_imports_selects_public_fastmodel_before_torch(native_modes, monkeypatch):
    events = []
    real_import = builtins.__import__
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            is_bf16_supported=lambda: True,
        )
    )

    def importing(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "unsloth":
            events.append("unsloth")
            assert fromlist == ("FastModel",), "The Llama facade must not supply GPT-OSS modes"
            return SimpleNamespace(FastModel=native_modes.general)
        if name == "torch":
            assert events == ["recipe", "unsloth"]
            events.append("torch")
            return torch
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(train, "check_recipe", lambda: events.append("recipe"))
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(builtins, "__import__", importing)
    model_api, actual_torch = train._training_imports()
    assert model_api is native_modes.general
    assert actual_torch is torch
    assert events == ["recipe", "unsloth", "torch"]


def test_pinned_general_mode_helper_corrects_the_delegated_flag_failure(native_modes):
    base = Model(Model())
    native_modes.general.for_inference(base)
    wrapped = ForwardingWrapper(ForwardingWrapper(base))
    assert hasattr(wrapped, "_flag_for_generation")
    assert "_flag_for_generation" not in vars(wrapped)
    with pytest.raises(AttributeError, match="_flag_for_generation"):
        native_modes.llama.for_training(wrapped, use_gradient_checkpointing="unsloth")

    assert (
        native_modes.general.for_training(wrapped, use_gradient_checkpointing="unsloth") is wrapped
    )
    assert not hasattr(wrapped, "_flag_for_generation")
    assert all(module.training for module in wrapped.modules())
    assert all(module.gradient_checkpointing == "unsloth" for module in wrapped.modules())
    assert base._saved_temp_tokenizer.padding_side == "right"
    assert native_modes.environment["UNSLOTH_RETURN_LOGITS"] == "0"
    assert not hasattr(base.parameter, "_fast_lora")


def test_native_training_loss_validation_and_generation_transitions_restore_required_state(
    native_modes,
):
    base = Model(Model())
    wrapped = ForwardingWrapper(ForwardingWrapper(base))
    # Native post-patching binds these methods on the model; Trainer loss validation
    # uses ordinary eval()/train(), whereas generated answers use inference mode.
    wrapped.for_training = partial(native_modes.general.for_training, wrapped)
    wrapped.for_inference = partial(native_modes.general.for_inference, wrapped)
    wrapped.for_training(use_gradient_checkpointing="unsloth")
    assert native_modes.environment["UNSLOTH_RETURN_LOGITS"] == "0"
    wrapped.eval()
    assert not any(module.training for module in wrapped.modules())
    assert not hasattr(wrapped, "_flag_for_generation")
    assert native_modes.environment["UNSLOTH_RETURN_LOGITS"] == "0"
    wrapped.train()
    assert all(module.training for module in wrapped.modules())
    assert all(module.gradient_checkpointing == "unsloth" for module in wrapped.modules())

    wrapped.for_inference()
    assert not any(module.training for module in wrapped.modules())
    assert all(module.gradient_checkpointing is False for module in wrapped.modules())
    assert all(module._flag_for_generation for module in wrapped.modules())
    assert base._saved_temp_tokenizer.padding_side == "left"
    assert base.input_embeddings.training is False and base.output_embeddings.training is False
    assert native_modes.environment["UNSLOTH_RETURN_LOGITS"] == "1"
    assert native_modes.environment["UNSLOTH_RETURN_HIDDEN_STATES"] == "0"

    wrapped.for_training(use_gradient_checkpointing="unsloth")
    assert all(module.training for module in wrapped.modules())
    assert all(module.gradient_checkpointing == "unsloth" for module in wrapped.modules())
    assert not hasattr(wrapped, "_flag_for_generation")
    assert base._saved_temp_tokenizer.padding_side == "right"
    assert base.input_embeddings.training is True and base.output_embeddings.training is True
    assert native_modes.environment["UNSLOTH_RETURN_LOGITS"] == "0"
