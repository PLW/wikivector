"""Pinned model resolution uses local metadata only; no GPU or network is needed."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from experiments.lecture_qa.model_snapshot import local_adapter_view, resolve_model_snapshot

MODEL = "unsloth/gpt-oss-120b-unsloth-bnb-4bit"
REVISION = "13234b7e8100cf5513ef743648c325d85facdd8c"
CONFIG = {"model": MODEL, "model_revision": REVISION}


@pytest.fixture
def cached(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    cache = tmp_path / "hub"
    snapshot = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (snapshot / name).write_text("{}\n")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"layer.0": "model-01.safetensors", "layer.1": "model-02.safetensors"}}
        )
    )
    # Real Hugging Face snapshots link to blob files outside the snapshot directory.
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir()
    for number in (1, 2):
        blob = blobs / f"blob-{number}"
        blob.write_bytes(b"placeholder weights are never deserialized")
        (snapshot / f"model-0{number}.safetensors").symlink_to(blob)
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        assert kwargs["local_files_only"] is True
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download)
    )
    return SimpleNamespace(cache=cache, snapshot=snapshot, calls=calls)


def test_resolves_pinned_snapshot_locally_and_accepts_blob_links(cached):
    assert resolve_model_snapshot(CONFIG) == cached.snapshot
    assert cached.calls == [{"repo_id": MODEL, "revision": REVISION, "local_files_only": True}]
    assert "gpt-oss-120b" in str(cached.snapshot)


def test_respects_explicit_custom_cache(cached, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(cached.cache))
    assert resolve_model_snapshot(CONFIG) == cached.snapshot
    assert cached.calls[0]["cache_dir"] == str(cached.cache)


def test_installed_hub_resolves_the_exact_revision_from_a_custom_local_cache(tmp_path, monkeypatch):
    # Exercise the real installed Hub implementation, including its canonical
    # cache layout, without importing a model or supplying any mocked Hub API.
    cache = tmp_path / "real-hub-cache"
    snapshot = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (snapshot / name).write_text("{}\n")
    (snapshot / "model.safetensors").write_bytes(b"local placeholder, never loaded")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert resolve_model_snapshot(CONFIG) == snapshot
    with pytest.raises(ValueError, match="not found locally"):
        resolve_model_snapshot({**CONFIG, "model_revision": "f" * 40})


def test_missing_cached_revision_gives_prefetch_guidance(monkeypatch):
    def missing(**kwargs):
        assert kwargs["local_files_only"] is True
        raise FileNotFoundError("not cached")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=missing))
    with pytest.raises(ValueError, match="prefetch"):
        resolve_model_snapshot(CONFIG)


@pytest.mark.parametrize(
    "name", ["config.json", "tokenizer.json", "tokenizer_config.json", "model-02.safetensors"]
)
def test_incomplete_snapshot_fails_before_loading(cached, name):
    (cached.snapshot / name).unlink()
    with pytest.raises(ValueError, match=name):
        resolve_model_snapshot(CONFIG)


def test_empty_weights_fail_without_deserializing(cached):
    (cached.snapshot / "model-02.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="missing or empty"):
        resolve_model_snapshot(CONFIG)


def test_wrong_cached_revision_is_not_silently_used(cached):
    with pytest.raises(ValueError, match="unexpected snapshot"):
        resolve_model_snapshot({**CONFIG, "model_revision": "f" * 40})


@pytest.mark.parametrize(
    "shard", ["../outside.safetensors", "/tmp/outside.safetensors", "..\\outside.safetensors"]
)
def test_weight_index_cannot_escape_snapshot_with_path_traversal(cached, shard):
    (cached.snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": shard}})
    )
    with pytest.raises(ValueError, match="unsafe shard"):
        resolve_model_snapshot(CONFIG)


@pytest.mark.parametrize("weights", [{}, [], {"layer": None}, {"": "model-01.safetensors"}])
def test_malformed_weight_map_is_rejected(cached, weights):
    (cached.snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    with pytest.raises(ValueError, match="weight map"):
        resolve_model_snapshot(CONFIG)


def test_a_complete_single_safetensors_file_is_supported(cached):
    (cached.snapshot / "model.safetensors.index.json").unlink()
    (cached.snapshot / "model.safetensors").write_bytes(b"single file, never deserialized")
    assert resolve_model_snapshot(CONFIG) == cached.snapshot


def test_metadata_only_inspection_does_not_require_weight_files(cached):
    for name in ("model.safetensors.index.json", "model-01.safetensors", "model-02.safetensors"):
        (cached.snapshot / name).unlink()
    assert resolve_model_snapshot(CONFIG, require_weights=False) == cached.snapshot
    with pytest.raises(ValueError, match="model.safetensors"):
        resolve_model_snapshot(CONFIG)


def test_adapter_view_only_changes_temporary_base_reference_and_cleans_up(cached, tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {"base_model_name_or_path": MODEL, "revision": REVISION, "r": 16}
    original = json.dumps(config, indent=4).encode()
    (adapter / "adapter_config.json").write_bytes(original)
    (adapter / "adapter_model.safetensors").write_bytes(b"saved adapter")
    (adapter / "tokenizer_config.json").write_text('{"chat_template": "original"}')
    before = {path.name: path.read_bytes() for path in adapter.iterdir()}
    with local_adapter_view(adapter, cached.snapshot) as view:
        copied = json.loads((view / "adapter_config.json").read_text())
        assert copied == {**config, "base_model_name_or_path": str(cached.snapshot)}
        assert not (view / "adapter_config.json").is_symlink()
        assert (view / "adapter_model.safetensors").is_symlink()
        assert (view / "tokenizer_config.json").read_bytes() == before["tokenizer_config.json"]
        assert (adapter / "adapter_config.json").read_bytes() == original
    assert not view.exists()
    assert {path.name: path.read_bytes() for path in adapter.iterdir()} == before


def test_adapter_view_is_removed_when_loader_raises(cached, tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL}))
    with (
        pytest.raises(RuntimeError, match="loader failed"),
        local_adapter_view(adapter, cached.snapshot) as view,
    ):
        raise RuntimeError("loader failed")
    assert not view.exists()
