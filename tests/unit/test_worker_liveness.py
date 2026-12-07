"""Unexpected process death fails promptly and child thread settings precede imports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests.unit.test_dump_pipeline import fixture
from wikivector import dump_pipeline
from wikivector.config import load_record
from wikivector.embedding.input import EmbeddingInputBuilder
from wikivector.pipeline_records import DumpPipelineConfiguration

_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
)
_ENV_AT_IMPORT = {name: os.environ.get(name) for name in _ENV_NAMES}


class ImportProbeBuilder(EmbeddingInputBuilder):
    """Unpickling initializer arguments imports this module before initialization."""


def _crash_worker() -> None:
    os._exit(23)


def _environment_at_import() -> dict[str, str | None]:
    return _ENV_AT_IMPORT


def _configured_sample(path: Path):
    sample = fixture(path)
    sample.run(max_batches=1)
    configuration = load_record(
        sample.store.root / "namespaces/dev/dump-runs/unit-pilot/configuration.json",
        DumpPipelineConfiguration,
    )
    return sample, configuration


def test_unexpected_worker_exit_fails_instead_of_waiting_forever(tmp_path: Path) -> None:
    # A subprocess timeout makes failure of the liveness guard a finite test
    # failure instead of hanging the suite in ApplyResult.get()/wait().
    script = """
from pathlib import Path
import sys
from tests.unit.test_worker_liveness import _configured_sample, _crash_worker
from wikivector import dump_pipeline
sample, configuration = _configured_sample(Path(sys.argv[1]))
try:
    with dump_pipeline._preparation_pool(sample.builder, configuration, 2) as pool:
        pending = pool.apply_async(_crash_worker)
        dump_pipeline._wait_prepared(pending, pool)
except RuntimeError as error:
    assert 'worker' in str(error).lower(), str(error)
else:
    raise AssertionError('an abruptly terminated worker did not abort the operation')
assert sample.verify().batches == 1
assert sample.run().complete
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        text=True,
        capture_output=True,
        timeout=25,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_worker_thread_environment_precedes_unpickling_and_parent_is_restored(
    tmp_path: Path, monkeypatch
) -> None:
    sample, configuration = _configured_sample(tmp_path)
    original = dict(zip(_ENV_NAMES, ("11", "13", "7", "true"), strict=True))
    for name, value in original.items():
        monkeypatch.setenv(name, value)
    builder = ImportProbeBuilder(sample.builder.tokenizer, sample.builder.policy)
    with dump_pipeline._preparation_pool(builder, configuration, 1) as pool:
        assert {name: os.environ.get(name) for name in _ENV_NAMES} == original
        observed = pool.apply_async(_environment_at_import).get(timeout=20)
    assert observed == dict(zip(_ENV_NAMES, ("1", "1", "1", "false"), strict=True))
    assert {name: os.environ.get(name) for name in _ENV_NAMES} == original
