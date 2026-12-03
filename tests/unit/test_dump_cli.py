"""Public dump commands preserve source pins and report honest completion state."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fakes import PreparedFakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from tests.unit.test_xml_reader import FOOTER, HEADER, page
from wikivector.cli import main
from wikivector.embedding.e5 import E5Encoder
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.source.inventory import DumpInventory

REPO = Path(__file__).resolve().parents[2]
TEXTS = ("A vector has coordinates.", "A boat floats on water.", "An orchard grows fruit.")


class _CliFakeEncoder(PreparedFakeEncoder):
    @property
    def model_manifest(self) -> Any:
        return SimpleNamespace(
            model_dump=lambda **_kwargs: {
                "purpose": "Controlled test vectors, no real model or download",
            }
        )


@dataclass
class _Fixture:
    root: Path
    source: Path
    inventory: Path
    encoder: _CliFakeEncoder

    @property
    def store(self) -> Path:
        return self.root / "store"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def cache(self) -> Path:
        return self.root / "absent-cache"

    def inventory_args(self, *, count: int = 5) -> list[str]:
        return [
            "dump",
            "inventory",
            "--source-root",
            str(self.source),
            "--file",
            "source.xml",
            "--wiki",
            "enwiki",
            "--language",
            "en",
            "--base-url",
            "https://en.wikipedia.org",
            "--name",
            "cli-pilot",
            "--output",
            str(self.inventory),
            "--expected-pages",
            f"source.xml={count}",
            "--json",
        ]

    def run_args(self) -> list[str]:
        return [
            "dump",
            "run",
            "--source-root",
            str(self.source),
            "--inventory",
            str(self.inventory),
            "--store-root",
            str(self.store),
            "--state-root",
            str(self.state),
            "--run-name",
            "cli-pilot",
            "--namespace",
            "dev",
            "--cache-dir",
            str(self.cache),
            "--passage-device",
            "cpu",
            "--batch-records",
            "2",
            "--encode-batch-rows",
            "1",
            "--partition-rows",
            "1",
            "--json",
        ]

    def verify_args(self) -> list[str]:
        return [
            "dump",
            "verify",
            "--store-root",
            str(self.store),
            "--state-root",
            str(self.state),
            "--run-name",
            "cli-pilot",
            "--namespace",
            "dev",
            "--json",
        ]

    def fake_encoder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            E5Encoder, "from_cache", staticmethod(lambda *_args, **_kwargs: self.encoder)
        )


@pytest.fixture
def sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> _Fixture:
    # An explicit cache makes these commands independent of checkout/config cwd.
    monkeypatch.delenv("WV_CONFIG", raising=False)
    source = tmp_path / "sources"
    source.mkdir()
    records = [
        page(index + 1, title=f"Article {index + 1}", text=text, revision_id=100 + index)
        for index, text in enumerate(TEXTS)
    ]
    records += [page(4, revision_id=104, redirect=True), page(5, revision_id=105, namespace=1)]
    (source / "source.xml").write_text(HEADER + "".join(records) + FOOTER)
    builder = EmbeddingInputBuilder(CodepointTokenizer(), InputPolicy(metadata_max_tokens=24))
    encoder = _CliFakeEncoder(
        builder,
        {text: tuple(float(row == col) for col in range(3)) for row, text in enumerate(TEXTS)},
    )
    fixture = _Fixture(tmp_path, source, source / "inventory.json", encoder)
    assert main(fixture.inventory_args()) == 0
    capsys.readouterr()
    return fixture


def test_inventory_round_trip_and_exact_replay_are_immutable(
    sample: _Fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sample.inventory.read_bytes()
    inventory = DumpInventory.model_validate_json(before)
    assert inventory.files[0].expected_page_count == 5
    assert main(sample.inventory_args()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["inventory_id"] == inventory.inventory_id
    assert payload["inventory_path"] == str(sample.inventory)
    assert payload["files"] == 1
    assert sample.inventory.read_bytes() == before
    assert not sample.store.exists() and not sample.state.exists()


def test_inventory_republication_does_not_overwrite_a_changed_source_pin(
    sample: _Fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    before = sample.inventory.read_bytes()
    source = sample.source / "source.xml"
    source.write_text(source.read_text().replace(TEXTS[0], "A changed definition."))
    assert main(sample.inventory_args()) == 2
    assert "Dump operation failed" in capsys.readouterr().err
    assert sample.inventory.read_bytes() == before


def test_inventory_output_cannot_replace_its_source_xml(
    sample: _Fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    source = sample.source / "source.xml"
    before = source.read_bytes()
    args = sample.inventory_args()
    args[args.index("--output") + 1] = str(source)
    assert main(args) == 2
    assert "must not replace a source XML file" in capsys.readouterr().err
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    "value", ["source.xml=-1", "source.xml=NaN", "source.xml=1.5", "source.xml=", "other.xml=5"]
)
def test_inventory_rejects_bad_or_unrelated_expected_page_counts(
    sample: _Fixture, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    args = sample.inventory_args()
    args[args.index("--expected-pages") + 1] = value
    args[args.index("--output") + 1] = str(sample.source / "never-written.json")
    assert main(args) == 2
    assert "Dump operation failed" in capsys.readouterr().err
    assert not (sample.source / "never-written.json").exists()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--batch-records", "0"),
        ("--batch-records", "10001"),
        ("--batch-source-bytes", "512"),
        ("--batch-artifact-bytes", "1024"),
        ("--batch-passages", "0"),
        ("--encode-batch-rows", "0"),
        ("--partition-rows", "0"),
        ("--cpu-threads", "0"),
        ("--max-batches", "0"),
    ],
)
def test_invalid_run_limits_fail_before_model_or_output(
    sample: _Fixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    value: str,
) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("invalid options must not load a model")

    monkeypatch.setattr(E5Encoder, "from_cache", staticmethod(forbidden))
    assert main(sample.run_args() + [flag, value]) == 2
    assert "Dump operation failed" in capsys.readouterr().err
    assert not sample.store.exists() and not sample.state.exists() and not sample.cache.exists()


def test_tampered_source_fails_before_cache_access_or_run_creation(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = sample.source / "source.xml"
    source.write_bytes(source.read_bytes() + b"\n")

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("source integrity must be checked before loading the encoder")

    monkeypatch.setattr(E5Encoder, "from_cache", staticmethod(forbidden))
    assert main(sample.run_args()) == 2
    assert "source artifact size differs from inventory" in capsys.readouterr().err
    assert not sample.store.exists() and not sample.state.exists()


def test_missing_model_cache_requires_explicit_fetch_without_creating_outputs(
    sample: _Fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sample.run_args()) == 2
    assert "model-fetch" in capsys.readouterr().err
    assert not sample.store.exists() and not sample.state.exists() and not sample.cache.exists()


def test_source_and_store_paths_cannot_overlap(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample.fake_encoder(monkeypatch)
    args = sample.run_args()
    args[args.index("--store-root") + 1] = str(sample.source / "unsafe-store")
    assert main(args) == 2
    assert "separate directories" in capsys.readouterr().err
    assert not (sample.source / "unsafe-store").exists()
    assert sample.encoder.calls == 0


def test_controlled_pause_is_json_incomplete_then_resumes_without_duplicate_vectors(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample.fake_encoder(monkeypatch)
    assert main(sample.run_args() + ["--max-batches", "1"]) == 0
    partial = json.loads(capsys.readouterr().out)
    assert partial["complete"] is False
    assert partial["source_exhausted"] is False
    assert partial["counts"]["successful"] == 2
    assert partial["manifest"] is None
    assert sample.encoder.encoded_rows == 2
    assert main(sample.verify_args()) == 1
    verified_partial = json.loads(capsys.readouterr().out)
    assert verified_partial["complete"] is False
    assert verified_partial["counts"]["passages"] == 2
    assert main(sample.run_args()) == 0
    complete = json.loads(capsys.readouterr().out)
    assert complete["complete"] is True
    assert complete["source_exhausted"] is True
    assert complete["counts"]["pages"] == 5
    assert complete["counts"]["successful"] == 3
    assert complete["counts"]["excluded"] == 2
    assert complete["counts"]["failed"] == 0
    assert sample.encoder.encoded_rows == 3


def test_human_pause_label_does_not_claim_a_complete_pass(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample.fake_encoder(monkeypatch)
    args = sample.run_args()
    args.remove("--json")
    assert main(args + ["--max-batches", "1"]) == 0
    output = capsys.readouterr().out
    assert "Dump run: PAUSED" in output
    assert "Dump run: PASS" not in output


def test_completed_verify_needs_no_encoder_and_report_matches_stdout(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample.fake_encoder(monkeypatch)
    assert main(sample.run_args()) == 0
    capsys.readouterr()

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("verification must not load an encoder")

    monkeypatch.setattr(E5Encoder, "from_cache", staticmethod(forbidden))
    report = sample.root / "reports/verified.json"
    assert main(sample.verify_args() + ["--report", str(report)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["complete"] is True
    assert payload["counts"]["pages"] == 5
    assert payload["counts"]["passages"] == 3
    assert json.loads(report.read_text()) == payload
    assert not sample.cache.exists()


def test_reports_cannot_replace_committed_artifacts(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample.fake_encoder(monkeypatch)
    assert main(sample.run_args()) == 0
    capsys.readouterr()
    configuration = sample.store / "namespaces/dev/dump-runs/cli-pilot/configuration.json"
    before = configuration.read_bytes()
    assert main(sample.verify_args() + ["--report", str(configuration)]) == 2
    assert "reports must be outside" in capsys.readouterr().err
    assert configuration.read_bytes() == before


def test_absent_store_verification_does_not_create_it(
    sample: _Fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(sample.verify_args()) == 2
    assert "does not exist" in capsys.readouterr().err
    assert not sample.store.exists() and not sample.state.exists()


def test_accounted_failed_source_outcomes_are_not_a_successful_gate(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = sample.source / "source.xml"
    source.write_text(HEADER + page(1, text=TEXTS[0]) + page(2, text_tag="") + FOOTER)
    # The fixture's original manifest remains immutable; choose a new pin key.
    sample.inventory = sample.source / "failed-sample-inventory.json"
    assert main(sample.inventory_args(count=2)) == 0
    capsys.readouterr()
    sample.fake_encoder(monkeypatch)
    assert main(sample.run_args()) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["pages"] == 2
    assert result["counts"]["failed"] == 1
    assert result["source_exhausted"] is True
    assert main(sample.verify_args()) == 1
    assert json.loads(capsys.readouterr().out)["counts"]["failed"] == 1


def test_help_and_actual_cpu_doctor_do_not_import_model_or_storage_libraries(
    tmp_path: Path,
) -> None:
    for name in ("artifacts", "cache", "reports"):
        (tmp_path / name).mkdir()
    code = """
import sys
from wikivector.cli import main
for args in (['--help'], ['dump', '--help'], ['dump', 'run', '--help']):
    try:
        main(args)
    except SystemExit as error:
        assert error.code == 0
main(['doctor', '--device', 'cpu', '--config', sys.argv[1], '--json'])
for name in ('torch', 'transformers', 'numpy', 'pyarrow', 'wikivector.dump_pipeline', 'wikivector.embedding.e5'):
    assert name not in sys.modules, name
"""
    environment = {
        **os.environ,
        "WV_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "WV_CACHE_ROOT": str(tmp_path / "cache"),
        "WV_REPORT_ROOT": str(tmp_path / "reports"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    subprocess.run(
        [sys.executable, "-c", code, str(REPO / "configs/a10.yaml")],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


def test_completed_verify_subprocess_does_not_import_torch_or_transformers(
    sample: _Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample.fake_encoder(monkeypatch)
    assert main(sample.run_args()) == 0
    capsys.readouterr()
    code = """
import sys
from wikivector.cli import main
assert main(sys.argv[1:]) == 0
for name in ('torch', 'transformers', 'wikivector.embedding.e5'):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-c", code, *sample.verify_args()],
        check=True,
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )
