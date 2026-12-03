"""Optional model downloads are explicit, pinned, and independently verifiable."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer as NativeTokenizer
from tokenizers import models, pre_tokenizers, processors

from wikivector.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "test_model_fetch_script", ROOT / "scripts/fetch_model.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(module, tmp_path, monkeypatch):
    config = load_config(
        ROOT / "configs/a10.yaml",
        environ={"WV_CACHE_ROOT": str(tmp_path)},
    )
    monkeypatch.setattr(module, "load_config", lambda path: config)
    snapshot = (
        tmp_path
        / config.model.cache_subdir
        / ("models--" + config.model.repository.replace("/", "--"))
        / "snapshots"
        / config.model.revision
    )
    snapshot.mkdir(parents=True)
    vocabulary = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3}
    backend = NativeTokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    backend.save(str(snapshot / "tokenizer.json"))
    (snapshot / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 512}))
    (snapshot / "config.json").write_text(json.dumps({"max_position_embeddings": 512}))
    (snapshot / "special_tokens_map.json").write_text(json.dumps({"unk_token": "[UNK]"}))
    (snapshot / "vocab.txt").write_text("\n".join(vocabulary))
    (snapshot / "model.safetensors").write_bytes(b"unit-test bytes; never a real model")
    return config, snapshot


def test_explicit_fetch_uses_immutable_commit_and_records_hashes(tmp_path, monkeypatch):
    module = load_script()
    config, snapshot = prepare(module, tmp_path, monkeypatch)
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_download)
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(sys, "argv", ["fetch_model.py"])
    assert module.main() == 0
    assert len(calls) == 1
    assert calls[0]["revision"] == config.model.revision
    assert calls[0]["repo_id"] == config.model.repository
    assert calls[0]["token"] is False
    assert calls[0]["allow_patterns"] == list(module.REQUIRED_FILES)
    manifest = snapshot.parents[2] / f"wikivector-{config.model.revision}.json"
    content = json.loads(manifest.read_text())
    assert len(content["files"]) == len(module.REQUIRED_FILES)
    assert all(len(item["sha256"]) == 64 for item in content["files"])


def test_verify_only_does_not_import_hub_and_detects_corruption(tmp_path, monkeypatch):
    module = load_script()
    config, snapshot = prepare(module, tmp_path, monkeypatch)
    module.record_model_cache(
        snapshot.parents[2], repository=config.model.repository, revision=config.model.revision
    )
    manifest = {
        "schema_version": 1,
        "repository": config.model.repository,
        "revision": config.model.revision,
        "files": [
            {
                "path": name,
                "size_bytes": (snapshot / name).stat().st_size,
                "sha256": module.sha256_file(snapshot / name),
            }
            for name in module.REQUIRED_FILES
        ],
    }
    (snapshot.parents[2] / f"wikivector-{config.model.revision}.json").write_text(
        json.dumps(manifest)
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(sys, "argv", ["fetch_model.py", "--verify-only"])
    assert module.main() == 0
    (snapshot / "config.json").write_bytes(b"unexpected new bytes")
    assert module.main() == 1


def test_offline_environment_blocks_explicit_download(tmp_path, monkeypatch):
    module = load_script()
    prepare(module, tmp_path, monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(sys, "argv", ["fetch_model.py"])
    assert module.main() == 1


def test_record_existing_cache_is_offline_and_creates_matching_receipts(
    tmp_path, monkeypatch, capsys
):
    module = load_script()
    config, snapshot = prepare(module, tmp_path, monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert module.main(["--record-cached"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["downloads_requested"] is False
    assert report["weights_requested"] is False
    model = json.loads(Path(report["manifest"]).read_text())
    tokenizer = json.loads(Path(report["tokenizer_manifest"]).read_text())
    assert model["repository"] == config.model.repository
    assert {item["path"]: item for item in tokenizer["files"]} == {
        item["path"]: item for item in model["files"] if item["path"] != "model.safetensors"
    }
    assert module.main(["--verify-only"]) == 0
    assert snapshot.is_dir()


def test_incomplete_cache_does_not_create_a_success_receipt(tmp_path, monkeypatch, capsys):
    module = load_script()
    config, snapshot = prepare(module, tmp_path, monkeypatch)
    (snapshot / "model.safetensors").unlink()
    assert module.main(["--record-cached"]) == 1
    assert not (snapshot.parents[2] / f"wikivector-{config.model.revision}.json").exists()
    assert "missing or empty" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["model.safetensors", "tokenizer.json", "config.json"])
def test_verify_requires_every_recorded_file(tmp_path, monkeypatch, missing):
    module = load_script()
    _, snapshot = prepare(module, tmp_path, monkeypatch)
    assert module.main(["--record-cached"]) == 0
    (snapshot / missing).unlink()
    assert module.main(["--verify-only"]) == 1


def test_download_revision_mismatch_fails_before_receipt(tmp_path, monkeypatch):
    module = load_script()
    config, snapshot = prepare(module, tmp_path, monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=lambda **_: str(snapshot.parent / ("a" * 40))),
    )
    assert module.main([]) == 1
    assert not (snapshot.parents[2] / f"wikivector-{config.model.revision}.json").exists()
