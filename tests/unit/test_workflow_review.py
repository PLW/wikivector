"""Independent review regressions for default paths and immutable-output guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from wikivector.cli import main
from wikivector.config import load_config
from wikivector.embedding.e5 import E5Encoder

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    config = load_config(
        ROOT / "configs/a10.yaml", environ={"WV_CACHE_ROOT": str(tmp_path / "cache")}
    )
    monkeypatch.setattr("wikivector.config.load_config", lambda _: config)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid paths must be rejected before loading a model")

    monkeypatch.setattr(E5Encoder, "from_cache", forbidden)
    return config


def arguments(tmp_path, output, *extra):
    return [
        "workflow",
        "run",
        "--source-root",
        str(tmp_path / "sources"),
        "--snapshot",
        str(tmp_path / "snapshot.json"),
        "--query",
        str(tmp_path / "query.json"),
        "--output",
        str(output),
        *extra,
    ]


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("symlink", [False, True])
def test_report_cannot_replace_explicit_or_resolved_cache_bytes(
    configuration, tmp_path, monkeypatch, capsys, explicit, symlink
):
    cache = configuration.paths.cache_root / configuration.model.cache_subdir
    cache.mkdir(parents=True)
    protected = cache / "model.safetensors"
    protected.write_bytes(b"existing cache bytes")
    if symlink:
        alias = tmp_path / "cache-alias"
        alias.symlink_to(cache, target_is_directory=True)
        report = alias / protected.name
    else:
        report = protected
    extra = ["--report", str(report)]
    if explicit:
        extra.extend(("--cache-dir", str(cache)))
    assert main(arguments(tmp_path, tmp_path / "output", *extra)) == 2
    assert "outside source, cache" in capsys.readouterr().err
    assert protected.read_bytes() == b"existing cache bytes"
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("location", ["same", "parent", "child"])
@pytest.mark.parametrize("explicit", [False, True])
def test_output_and_cache_cannot_overlap_in_either_direction(
    configuration, tmp_path, capsys, location, explicit
):
    cache = configuration.paths.cache_root / configuration.model.cache_subdir
    cache.mkdir(parents=True)
    protected = cache / "tokenizer.json"
    protected.write_text("keep existing cache")
    output = {"same": cache, "parent": cache.parent, "child": cache / "workflow"}[location]
    extra = ["--cache-dir", str(cache)] if explicit else []
    assert main(arguments(tmp_path, output, *extra)) == 2
    assert "separate directories" in capsys.readouterr().err
    assert protected.read_text() == "keep existing cache"
    assert not (output / "workflow.json").exists()


def test_report_cannot_replace_environment_selected_configuration(
    configuration, tmp_path, monkeypatch, capsys
):
    config_path = tmp_path / "environment.yaml"
    config_path.write_text("protected configuration bytes")
    monkeypatch.setenv("WV_CONFIG", str(config_path))
    assert main(arguments(tmp_path, tmp_path / "output", "--report", str(config_path))) == 2
    assert "resolved configuration file" in capsys.readouterr().err
    assert config_path.read_text() == "protected configuration bytes"


@pytest.mark.parametrize(
    "kind", ["snapshot", "query", "input-policy", "chunking-policy", "parser-spec"]
)
def test_report_cannot_replace_declared_input_files(configuration, tmp_path, capsys, kind):
    path = tmp_path / (kind + ".json")
    path.write_text("protected input bytes")
    extra = ["--report", str(path)]
    if kind not in ("snapshot", "query"):
        extra.extend(("--" + kind, str(path)))
    assert main(arguments(tmp_path, tmp_path / "output", *extra)) == 2
    assert "must not replace an input/configuration file" in capsys.readouterr().err
    assert path.read_text() == "protected input bytes"
