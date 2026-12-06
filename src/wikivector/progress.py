"""Small, operation-scoped stage timings with optional stderr progress.

This reporter does not start threads, change logging configuration, or inspect
the environment. Its event snapshots can be saved with a workflow report. The
messages are progress observations, not validation receipts or proof that a
whole workflow has completed.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from time import monotonic
from typing import Literal, TextIO

type ProgressValue = str | int | float | bool | None
type ProgressStatus = Literal["started", "completed", "failed", "skipped"]


class ProgressReporter:
    """Report whole stages without putting diagnostics on JSON stdout.

    ``enabled=False`` suppresses text only; events and timings are still kept.
    Ordinary output errors are counted and ignored so a disconnected logging
    destination cannot fail publication or hide the original stage exception.
    Instances are intended for one sequential workflow, not shared workers.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        stream: TextIO | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.enabled = enabled
        self.stream = sys.stderr if stream is None else stream
        self.clock = clock
        self._started = clock()
        self._events: list[dict[str, object]] = []
        self._output_errors = 0

    @staticmethod
    def _validate(name: str, details: Mapping[str, ProgressValue]) -> None:
        if not name.strip() or any(ord(character) < 32 for character in name):
            raise ValueError("progress stage must be a nonempty single-line name")
        for key, value in details.items():
            if not key.strip() or any(ord(character) < 32 for character in key):
                raise ValueError("progress detail keys must be nonempty single-line names")
            if value is not None and type(value) not in (str, int, float, bool):
                raise ValueError("progress details must be JSON scalar values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("progress details must be finite")

    def _record(
        self,
        name: str,
        status: ProgressStatus,
        now: float,
        details: Mapping[str, ProgressValue],
        *,
        duration: float | None = None,
    ) -> None:
        elapsed = max(0.0, now - self._started)
        event: dict[str, object] = {
            "stage": name,
            "status": status,
            "elapsed_seconds": elapsed,
            "details": dict(details),
        }
        if duration is not None:
            event["duration_seconds"] = max(0.0, duration)
        self._events.append(event)
        if not self.enabled:
            return
        message = f"[wikivector +{elapsed:.1f}s] {name}: {status}"
        if duration is not None:
            message += f" ({max(0.0, duration):.1f}s)"
        if details:
            message += " " + " ".join(f"{key}={value!r}" for key, value in details.items())
        try:
            print(message, file=self.stream, flush=True)
        except (OSError, ValueError):
            self._output_errors += 1

    @contextmanager
    def stage(self, name: str, **details: ProgressValue) -> Iterator[None]:
        """Emit a start and a terminal event; propagate the original failure."""
        self._validate(name, details)
        started = self.clock()
        self._record(name, "started", started, details)
        try:
            yield
        except BaseException as error:
            now = self.clock()
            self._record(
                name,
                "failed",
                now,
                {**details, "exception_type": type(error).__name__},
                duration=now - started,
            )
            raise
        else:
            now = self.clock()
            self._record(name, "completed", now, details, duration=now - started)

    def skip(self, name: str, reason: str, **details: ProgressValue) -> None:
        """Record a deliberately omitted stage without calling it completed."""
        self._validate(name, details)
        if not reason.strip():
            raise ValueError("a skipped stage requires a reason")
        self._record(name, "skipped", self.clock(), {**details, "reason": reason}, duration=0.0)

    def as_dict(self) -> dict[str, object]:
        """Return an independent JSON-safe snapshot without emitting text."""
        events: list[dict[str, object]] = []
        for event in self._events:
            details = event["details"]
            assert isinstance(details, dict)
            events.append({**event, "details": dict(details)})
        return {
            "elapsed_seconds": max(0.0, self.clock() - self._started),
            "events": events,
            "output_errors": self._output_errors,
        }
