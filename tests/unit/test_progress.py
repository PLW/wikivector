from __future__ import annotations

import io
import json

import pytest

from wikivector.progress import ProgressReporter


class Clock:
    now = 50.0

    def __call__(self) -> float:
        return self.now


class TrackingStream(io.StringIO):
    flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


def test_stage_messages_are_flushed_and_timings_are_recorded():
    clock = Clock()
    stream = TrackingStream()
    reporter = ProgressReporter(stream=stream, clock=clock)
    clock.now += 2.0
    with reporter.stage("Publish corpus", passages=28679):
        assert "Publish corpus: started" in stream.getvalue()
        assert stream.flush_count == 1
        clock.now += 1.25
    assert stream.flush_count == 2
    assert "Publish corpus: completed (1.2s)" in stream.getvalue()
    report = reporter.as_dict()
    assert report["elapsed_seconds"] == 3.25
    events = report["events"]
    assert events[0] == {
        "stage": "Publish corpus",
        "status": "started",
        "elapsed_seconds": 2.0,
        "details": {"passages": 28679},
    }
    assert events[1]["duration_seconds"] == 1.25
    assert events[1]["elapsed_seconds"] == 3.25
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_default_output_is_stderr_and_does_not_pollute_json_stdout(capsys):
    reporter = ProgressReporter(clock=Clock())
    with reporter.stage("Encode passages", rows=3):
        print('{"result": "ok"}')
    captured = capsys.readouterr()
    assert captured.out == '{"result": "ok"}\n'
    assert "Encode passages: started" in captured.err
    assert "Encode passages: completed" in captured.err


def test_disabled_text_preserves_events_and_skipped_reason():
    stream = TrackingStream()
    reporter = ProgressReporter(enabled=False, stream=stream, clock=Clock())
    with reporter.stage("Select passages"):
        pass
    reporter.skip("Alternate batching replay", "disabled by validation policy")
    assert stream.getvalue() == ""
    assert stream.flush_count == 0
    events = reporter.as_dict()["events"]
    assert [event["status"] for event in events] == ["started", "completed", "skipped"]
    assert events[-1]["details"]["reason"] == "disabled by validation policy"
    assert events[-1]["duration_seconds"] == 0.0


@pytest.mark.parametrize("exception", [RuntimeError("failed"), KeyboardInterrupt()])
def test_failed_stage_records_class_and_preserves_original_exception(exception):
    clock = Clock()
    reporter = ProgressReporter(enabled=False, clock=clock)
    with pytest.raises(type(exception)) as caught, reporter.stage("Read published release"):
        clock.now += 5.5
        raise exception
    assert caught.value is exception
    events = reporter.as_dict()["events"]
    assert [event["status"] for event in events] == ["started", "failed"]
    assert events[-1]["duration_seconds"] == 5.5
    assert events[-1]["details"] == {"exception_type": type(exception).__name__}


def test_logging_failure_does_not_fail_work_or_replace_the_original_error():
    stream = io.StringIO()
    stream.close()
    reporter = ProgressReporter(stream=stream, clock=Clock())
    with reporter.stage("Successful work"):
        pass
    error = RuntimeError("original failure")
    with pytest.raises(RuntimeError) as caught, reporter.stage("Failed work"):
        raise error
    assert caught.value is error
    assert reporter.as_dict()["output_errors"] == 4
    assert [event["status"] for event in reporter.as_dict()["events"]] == [
        "started",
        "completed",
        "started",
        "failed",
    ]


def test_report_snapshots_cannot_change_recorded_events():
    reporter = ProgressReporter(enabled=False, clock=Clock())
    reporter.skip("Replay", "deferred")
    snapshot = reporter.as_dict()
    snapshot["events"][0]["status"] = "completed"
    snapshot["events"][0]["details"]["reason"] = "changed"
    snapshot["events"].clear()
    actual = reporter.as_dict()["events"]
    assert len(actual) == 1
    assert actual[0]["status"] == "skipped"
    assert actual[0]["details"]["reason"] == "deferred"


@pytest.mark.parametrize("name", ["", "  ", "stage\nnext", "stage\x00"])
def test_invalid_stage_name_is_rejected_before_work(name):
    reporter = ProgressReporter(enabled=False, clock=Clock())
    with pytest.raises(ValueError, match="single-line"), reporter.stage(name):
        pytest.fail("invalid name entered work")
    assert reporter.as_dict()["events"] == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object()])
def test_unserializable_details_are_rejected_before_work(value):
    reporter = ProgressReporter(enabled=False, clock=Clock())
    with pytest.raises(ValueError), reporter.stage("Stage", count=value):
        pytest.fail("invalid detail entered work")


def test_skipped_stage_requires_an_explanation():
    reporter = ProgressReporter(enabled=False, clock=Clock())
    with pytest.raises(ValueError, match="reason"):
        reporter.skip("Replay", " ")
    assert reporter.as_dict()["events"] == []
