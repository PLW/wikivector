"""Spawned CPU preparation preserves source order, immutable bytes, and recovery."""

from __future__ import annotations

import multiprocessing
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.unit.test_dump_pipeline import TEXTS, Fixture, fixture
from tests.unit.test_xml_reader import page
from wikivector import dump_pipeline
from wikivector.config import load_record
from wikivector.dump_pipeline import DumpBatchProgress, iter_dump_outcomes, iter_dump_receipts
from wikivector.pipeline_records import DumpPipelineConfiguration, DumpPipelineOptions
from wikivector.source.xml_reader import XmlSource


def _sample(root: Path, pages: list[str] | None = None, **kwargs) -> Fixture:
    root.mkdir()
    return fixture(root, pages, **kwargs)


def _immutable_bytes(sample: Fixture) -> dict[str, bytes]:
    return {key: sample.store.read_key(key) for key in sample.store.list_keys()}


def _many_pages(count: int) -> list[str]:
    return [
        page(
            index + 1,
            revision_id=100 + index,
            title=f"Article {index + 1}",
            text=TEXTS[index % len(TEXTS)],
        )
        for index in range(count)
    ]


def test_spawn_preparation_matches_every_serial_immutable_artifact(tmp_path: Path) -> None:
    serial = _sample(tmp_path / "serial")
    parallel = _sample(tmp_path / "parallel")
    baseline = serial.run()
    events: list[DumpBatchProgress] = []
    result = parallel.run(cpu_workers=2, cpu_prefetch=4, on_batch=events.append)

    assert result.manifest == baseline.manifest
    assert result.configuration == baseline.configuration
    assert result.counts == baseline.counts
    assert _immutable_bytes(parallel) == _immutable_bytes(serial)
    assert parallel.encoder.encoded_rows == serial.encoder.encoded_rows == 3
    assert result.report.worker_count == 1  # One acceptance/publication writer.
    assert baseline.report.worker_count == 1
    assert [event.sequence for event in events] == [0, 1]
    stages = {"preparing", "encoding", "publication", "acceptance", "recovery"}
    for event in events:
        assert event.preparation_workers == 2
        assert set(event.stage_seconds) == stages
        assert all(value >= 0 for value in event.stage_seconds.values())
        assert event.prepared_cpu_seconds >= 0
    assert all(events[1].stage_seconds[name] >= events[0].stage_seconds[name] for name in stages)
    assert events[1].prepared_cpu_seconds >= events[0].prepared_cpu_seconds
    assert parallel.verify().counts == result.counts


def test_parallel_admission_orders_failed_first_revision_duplicates_and_conflicts(
    tmp_path: Path,
) -> None:
    accepted = page(1, revision_id=100, text=TEXTS[0])
    pages = [
        page(1, revision_id=100, text=(TEXTS[0] + " ") * 20),  # Too many passages.
        accepted,  # The failed first attempt must not reserve this identity.
        accepted,
        page(1, revision_id=199, text=TEXTS[1]),  # Conflicting current revision.
        page(9, revision_id=100, text=TEXTS[1]),  # Reused native revision identity.
        page(2, revision_id=101, text=TEXTS[1], redirect=True),
        page(3, revision_id=102, text=TEXTS[2], namespace=1),
        page(4, revision_id=104, text="<!-- Deliberately empty -->"),
        page(5, revision_id=105, text_tag='<text deleted="deleted"/>'),
        page(6, revision_id=106, text=TEXTS[2]),
    ]
    serial = _sample(tmp_path / "serial", pages)
    parallel = _sample(tmp_path / "parallel", pages)
    options = DumpPipelineOptions(batch_records=3, batch_passages=1, partition_rows=1)
    baseline = serial.run(options=options)
    result = parallel.run(options=options, cpu_workers=2, cpu_prefetch=8)
    outcomes = list(iter_dump_outcomes(parallel.store, run_name="unit-pilot"))

    assert [item.ordinal for item in outcomes] == list(range(1, 11))
    assert [item.status for item in outcomes] == [
        "failed",
        "successful",
        "excluded",
        "failed",
        "failed",
        "excluded",
        "excluded",
        "successful",
        "excluded",
        "successful",
    ]
    assert outcomes[0].reason == "staging_artifact_limit"
    assert outcomes[2].reason == "duplicate_revision"
    assert outcomes[2].duplicate_of == outcomes[1].occurrence_id
    assert outcomes[3].reason == "document_conflict"
    assert outcomes[4].reason == "revision_conflict"
    assert outcomes[7].passages == 0
    assert result.counts.failed == result.counts.successful == 3
    assert result.counts.passages == parallel.encoder.encoded_rows == 2
    assert result.counts == baseline.counts
    assert result.manifest == baseline.manifest
    assert _immutable_bytes(parallel) == _immutable_bytes(serial)
    assert parallel.verify().counts == result.counts


def test_parallel_malformed_tail_preserves_incomplete_source_accounting(tmp_path: Path) -> None:
    serial = _sample(tmp_path / "serial", suffix="<page><title>Broken")
    parallel = _sample(tmp_path / "parallel", suffix="<page><title>Broken")
    baseline = serial.run()
    result = parallel.run(cpu_workers=2, cpu_prefetch=2)

    assert not result.complete and result.source_exhausted
    assert result.counts.failed == 1
    assert result.counts.incomplete_files == 1
    assert result.counts.completed_files == 0
    assert result.counts == baseline.counts
    assert _immutable_bytes(parallel) == _immutable_bytes(serial)
    outcomes = list(iter_dump_outcomes(parallel.store, run_name="unit-pilot"))
    assert outcomes[-1].terminal and outcomes[-1].scope == "page"
    assert outcomes[-1].reason == "malformed_xml"
    assert parallel.encoder.encoded_rows == 3


def test_resume_serial_then_parallel_then_serial_reuses_encoded_rows_and_configuration(
    tmp_path: Path,
) -> None:
    baseline = _sample(tmp_path / "baseline", _many_pages(9))
    resumed = _sample(tmp_path / "resumed", _many_pages(9))
    expected = baseline.run()
    first = resumed.run(cpu_workers=1, max_batches=1)
    assert first.counts.successful == first.report.encoded_rows == 2
    before = _immutable_bytes(resumed)

    second = resumed.run(cpu_workers=2, cpu_prefetch=3, max_batches=1)
    assert second.counts.successful == 4 and second.report.encoded_rows == 2
    assert not second.complete
    assert second.configuration == first.configuration
    assert all(resumed.store.read_key(key) == value for key, value in before.items())
    final = resumed.run(cpu_workers=1, cpu_prefetch=1)

    assert final.complete and final.report.encoded_rows == 5
    assert resumed.encoder.encoded_rows == 9
    assert first.configuration == second.configuration == final.configuration
    assert final.configuration == expected.configuration
    assert final.manifest == expected.manifest
    assert _immutable_bytes(resumed) == _immutable_bytes(baseline)
    assert [
        receipt.sequence for _, receipt in iter_dump_receipts(resumed.store, run_name="unit-pilot")
    ] == list(range(final.batches))
    repeated = resumed.run(cpu_workers=2, cpu_prefetch=8)
    assert repeated.reused and repeated.report.encoded_rows == 0
    assert resumed.encoder.encoded_rows == 9


def test_callback_exception_bounds_lookahead_and_terminates_spawned_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = fixture(tmp_path, _many_pages(20))
    original = XmlSource.iter_outcomes
    seen: list[int] = []

    def track(self, source):
        for row in original(self, source):
            seen.append(row.ordinal)
            yield row

    monkeypatch.setattr(XmlSource, "iter_outcomes", track)
    previous_children = {child.pid for child in multiprocessing.active_children()}
    workers: list[multiprocessing.Process] = []

    def pause(event: DumpBatchProgress) -> None:
        assert event.sequence == 0 and event.counts.successful == 1
        workers.extend(
            child
            for child in multiprocessing.active_children()
            if child.pid not in previous_children
        )
        assert len(workers) == 2
        raise RuntimeError("stop after committed callback")

    options = DumpPipelineOptions(batch_records=1, partition_rows=1, encode_batch_rows=1)
    with pytest.raises(RuntimeError, match="committed callback"):
        sample.run(options=options, cpu_workers=2, cpu_prefetch=3, on_batch=pause)

    assert seen == [1, 2, 3]  # The entire twenty-page source was not submitted.
    assert all(not worker.is_alive() and worker.exitcode is not None for worker in workers)
    accepted = sample.verify()
    assert accepted.batches == accepted.counts.successful == 1
    assert not accepted.complete
    assert sample.encoder.encoded_rows == 1
    result = sample.run(options=options, cpu_workers=1)
    assert result.complete and result.report.encoded_rows == 19
    assert sample.encoder.encoded_rows == 20


def test_duplicate_speculation_retains_its_prefetch_slot_until_completion(tmp_path: Path) -> None:
    duplicate = page(1, revision_id=100, text=TEXTS[0])
    sample = fixture(tmp_path, [duplicate] * 10)
    sample.run(options=DumpPipelineOptions(batch_records=1), max_batches=1)
    configuration = load_record(
        sample.store.root / "namespaces/dev/dump-runs/unit-pilot/configuration.json",
        DumpPipelineConfiguration,
    )
    rows = list(
        XmlSource(
            sample.source, wiki="enwiki", language="en", base_url="https://en.wikipedia.org"
        ).iter_outcomes(sample.inventory.files[0])
    )[1:]

    class OutstandingPool:
        outstanding = 0
        maximum = 0
        waited = 0

        def apply_async(self, function, arguments):
            self.outstanding += 1
            self.maximum = max(self.maximum, self.outstanding)
            pool = self

            class Result:
                def wait(self, timeout=None):
                    pool.outstanding -= 1
                    pool.waited += 1

                def get(self, timeout=None):
                    raise AssertionError(
                        "Serial admission never consumes a duplicate's parse result"
                    )

            return Result()

    pool = OutstandingPool()
    database = next(sample.state.glob("*/index.sqlite3"))
    with closing(sqlite3.connect(database)) as connection:
        outcomes = list(
            dump_pipeline._prepared_pages(
                iter(rows),
                connection=connection,
                builder=sample.builder,
                configuration=configuration,
                timing=dump_pipeline._Timing(),
                pool=pool,
                prefetch=3,
            )
        )
    assert pool.maximum <= 3
    assert pool.outstanding == 0 and pool.waited == len(rows)
    assert [item.outcome.ordinal for item in outcomes] == list(range(2, 11))
    assert all(item.outcome.reason == "duplicate_revision" for item in outcomes)


@pytest.mark.parametrize(
    "arguments",
    [
        {"cpu_workers": 0},
        {"cpu_workers": True},
        {"cpu_workers": "invalid"},
        {"cpu_prefetch": 0},
        {"cpu_prefetch": True},
    ],
)
def test_invalid_execution_flags_fail_before_publishing_or_encoding(
    tmp_path: Path, arguments: dict[str, object]
) -> None:
    sample = fixture(tmp_path)
    with pytest.raises(ValueError, match="cpu-workers|cpu-prefetch"):
        sample.run(**arguments)
    assert not sample.store.list_keys()
    assert sample.encoder.calls == sample.encoder.encoded_rows == 0
