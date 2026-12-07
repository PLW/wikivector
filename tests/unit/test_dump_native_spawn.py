"""The real native tokenizer survives spawn without loading model libraries."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path

from tests.fakes import PreparedFakeEncoder
from tests.unit.test_dump_pipeline import TEXTS, fixture
from tests.unit.test_tokenization import _cache, _load
from wikivector import dump_pipeline
from wikivector.config import load_record
from wikivector.embedding.input import EmbeddingInputBuilder, InputPolicy
from wikivector.pipeline_records import DumpPipelineConfiguration
from wikivector.source.xml_reader import XmlSource, XmlSourceOutcome


def _native_worker_probe(row: XmlSourceOutcome) -> tuple[dump_pipeline._Page, tuple[str, ...]]:
    result, _, _ = dump_pipeline._prepare_in_worker(row)
    forbidden = tuple(sorted({"torch", "transformers"} & set(sys.modules)))
    return result, forbidden


def test_native_pinned_tokenizer_spawn_preserves_bytes_and_loads_no_model(tmp_path: Path) -> None:
    cache = tmp_path / "native-tokenizer"
    _cache(cache)
    samples = []
    for name in ("serial", "parallel"):
        root = tmp_path / name
        root.mkdir()
        sample = fixture(root)
        sample.builder = EmbeddingInputBuilder(_load(cache), InputPolicy(metadata_max_tokens=24))
        sample.encoder = PreparedFakeEncoder(
            sample.builder,
            {text: tuple(float(i == j) for i in range(3)) for j, text in enumerate(TEXTS)},
        )
        samples.append(sample)
    serial, parallel = samples
    baseline = serial.run()
    actual = parallel.run(cpu_workers=2, cpu_prefetch=3)
    assert actual.manifest == baseline.manifest
    assert actual.counts == baseline.counts
    assert {key: serial.store.read_key(key) for key in serial.store.list_keys()} == {
        key: parallel.store.read_key(key) for key in parallel.store.list_keys()
    }

    configuration = load_record(
        serial.store.root / "namespaces/dev/dump-runs/unit-pilot/configuration.json",
        DumpPipelineConfiguration,
    )
    reader = XmlSource(
        serial.source, wiki="enwiki", language="en", base_url="https://en.wikipedia.org"
    )
    rows = reader.iter_outcomes(serial.inventory.files[0])
    try:
        first = next(rows)
    finally:
        rows.close()
    expected = dump_pipeline._prepare_content(
        first,
        builder=serial.builder,
        configuration=configuration,
        timing=dump_pipeline._Timing(),
    )
    with multiprocessing.get_context("spawn").Pool(
        1,
        initializer=dump_pipeline._initialize_preparation_worker,
        initargs=(serial.builder, configuration),
    ) as pool:
        actual_page, forbidden = pool.apply_async(_native_worker_probe, (first,)).get(timeout=30)
    assert actual_page == expected
    assert not forbidden
