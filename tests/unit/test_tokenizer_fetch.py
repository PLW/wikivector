"""Exercise the explicit tokenizer download boundary with local synthetic files."""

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
from wikivector.embedding.tokenization import REQUIRED_TOKENIZER_FILES, tokenizer_snapshot_path

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    specification = importlib.util.spec_from_file_location(
        "test_tokenizer_fetch_script", ROOT / "scripts/fetch_tokenizer.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _prepare(module, tmp_path, monkeypatch):
    config = load_config(ROOT / "configs/a10.yaml", environ={"WV_CACHE_ROOT": str(tmp_path)})
    config = config.model_copy(
        update={
            "model": config.model.model_copy(
                update={
                    "repository": "wikivector/synthetic-fetch-test",
                    "revision": "c" * 40,
                }
            )
        }
    )
    monkeypatch.setattr(module, "load_config", lambda path: config)
    cache = config.paths.cache_root / config.model.cache_subdir
    snapshot = tokenizer_snapshot_path(cache, config.model.repository, config.model.revision)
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
    return config, cache, snapshot


def test_explicit_fetch_requests_only_five_pinned_files_and_no_weights(
    tmp_path, monkeypatch, capsys
):
    module = _load_script()
    config, cache, snapshot = _prepare(module, tmp_path, monkeypatch)
    calls = []

    def download(**arguments):
        calls.append(arguments)
        return str(snapshot)

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    assert module.main([]) == 0
    assert calls == [
        {
            "repo_id": config.model.repository,
            "revision": "c" * 40,
            "cache_dir": cache,
            "allow_patterns": [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
            ],
            "max_workers": 2,
            "local_files_only": False,
            "token": False,
        }
    ]
    report = json.loads(capsys.readouterr().out)
    assert report["downloads_requested"] is True
    assert report["weights_requested"] is False
    assert report["files"] == list(REQUIRED_TOKENIZER_FILES)
    assert sorted(path.name for path in snapshot.iterdir()) == sorted(REQUIRED_TOKENIZER_FILES)
    manifest = json.loads(Path(report["manifest"]).read_text())
    assert manifest["revision"] == config.model.revision
    assert {item["path"] for item in manifest["files"]} == set(REQUIRED_TOKENIZER_FILES)
    assert all(len(item["sha256"]) == 64 for item in manifest["files"])


def test_offline_record_and_verify_do_not_import_hub(tmp_path, monkeypatch, capsys):
    module = _load_script()
    _, _, snapshot = _prepare(module, tmp_path, monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert module.main(["--record-cached"]) == 0
    report = json.loads(capsys.readouterr().out)
    manifest = Path(report["manifest"])
    initial_receipt = manifest.read_bytes()
    assert report["downloads_requested"] is False and report["weights_requested"] is False
    assert module.main(["--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["downloads_requested"] is False
    assert manifest.read_bytes() == initial_receipt
    original = (snapshot / "vocab.txt").read_bytes()
    (snapshot / "vocab.txt").write_bytes(b"X" + original[1:])
    assert module.main(["--verify-only"]) == 1
    assert "checksum mismatch" in capsys.readouterr().err
    assert manifest.read_bytes() == initial_receipt


@pytest.mark.parametrize("offline", ["1", "true", "yes", "ON"])
def test_offline_fetch_refuses_before_importing_hub(tmp_path, monkeypatch, capsys, offline):
    module = _load_script()
    _prepare(module, tmp_path, monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", offline)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert module.main([]) == 1
    assert "HF_HUB_OFFLINE is enabled" in capsys.readouterr().err


def test_fetch_requires_immutable_revision_before_importing_hub(tmp_path, monkeypatch, capsys):
    module = _load_script()
    config, _, _ = _prepare(module, tmp_path, monkeypatch)
    unpinned = config.model_copy(
        update={"model": config.model.model_copy(update={"revision": None})}
    )
    monkeypatch.setattr(module, "load_config", lambda path: unpinned)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert module.main([]) == 1
    assert "immutable commit" in capsys.readouterr().err


def test_fetch_rejects_a_downloaded_snapshot_with_different_revision(tmp_path, monkeypatch, capsys):
    module = _load_script()
    config, cache, snapshot = _prepare(module, tmp_path, monkeypatch)
    wrong = snapshot.parent / ("d" * 40)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **_: str(wrong))
    )
    assert module.main([]) == 1
    assert "differs from the pinned revision" in capsys.readouterr().err
    assert not module.tokenizer_manifest_path(
        cache, config.model.repository, config.model.revision
    ).exists()


def test_recording_incomplete_cache_never_emits_success_or_manifest(tmp_path, monkeypatch, capsys):
    module = _load_script()
    config, cache, snapshot = _prepare(module, tmp_path, monkeypatch)
    (snapshot / "tokenizer.json").unlink()
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert module.main(["--record-cached"]) == 1
    report = capsys.readouterr()
    assert not report.out and "Tokenizer cache operation failed" in report.err
    assert not module.tokenizer_manifest_path(
        cache, config.model.repository, config.model.revision
    ).exists()
