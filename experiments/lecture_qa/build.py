"""Construct a bounded QA bank through resumable, guarded generation batches."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .common import write_json
from .cost import estimate_cost
from .generate import _generation_policy, _progress, generate_bank, teacher_settings


def build_qa(config: dict[str, Any], *, max_batches: int | None = None) -> dict[str, Any]:
    """Run the selected corpus to completion or stop at a visible error/budget boundary.

    Saved jobs and responses are the durable source of truth. Each returned batch
    also checkpoints build-progress.json, so interruption never requires restarting
    successful teacher requests. Freezing, human review, and training stay separate.
    """
    settings = teacher_settings(config)
    if _generation_policy(config, settings) is None:
        raise ValueError("build requires the guarded full-bank generation_policy")
    options = config.get("build", {})
    if not isinstance(options, dict) or set(options) - {"batch_requests", "max_batches_per_run"}:
        raise ValueError("build supports batch_requests and max_batches_per_run")
    batch_requests = options.get("batch_requests", settings["max_requests_per_run"])
    budget = max_batches if max_batches is not None else options.get("max_batches_per_run", 60)
    for name, value in (("batch_requests", batch_requests), ("max_batches", budget)):
        if type(value) is not int or not 1 <= value <= 100000:
            raise ValueError(f"{name} must be an integer from 1 to 100000")
    # Reject an invalid rate policy before any paid request can be submitted.
    estimate_cost(config, {})
    started = time.monotonic()
    batches = []
    previous_completed = None
    last = None
    report: dict[str, Any] = {}
    for index in range(1, budget + 1):
        try:
            current = generate_bank(config, max_requests=batch_requests)
        except (ValueError, RuntimeError, KeyError, TypeError, OSError) as error:
            if last is None:
                # Preflight errors have no trusted generation identity to publish.
                raise
            report.update(
                complete=False,
                stop_reason="generation_error",
                elapsed_seconds=round(time.monotonic() - started, 3),
                errors=[f"{type(error).__name__}: {error}"],
            )
            write_json(Path(last["output"]) / "build-progress.json", report, replace=True)
            return report
        if last is not None and current["identity"] != last["identity"]:
            raise ValueError("Generation identity changed between build batches")
        last = current
        batches.append(
            {
                "batch": index,
                "requests_processed": current["requests_processed_this_run"],
                "new_submission_reservations": current["new_submission_reservations_this_run"],
                "completed_passages": current["completed_passages"],
                "elapsed_seconds": current["elapsed_seconds"],
                "error_count": len(current["errors"]),
            }
        )
        if current["errors"]:
            reason = "generation_error"
        elif current["complete"]:
            reason = "completed"
        elif (
            current["completed_passages"] == previous_completed
            or current["requests_processed_this_run"] == 0
        ):
            reason = "no_progress"
        elif index == budget:
            reason = "batch_limit"
        else:
            reason = "running"
        report = {
            "operation": "build-qa",
            "generation_identity": current["identity"],
            "output": current["output"],
            "complete": current["complete"],
            "stop_reason": reason,
            "requested_passages": current["requested_passages"],
            "completed_passages": current["completed_passages"],
            "batch_requests": batch_requests,
            "max_batches_this_run": budget,
            "batches_this_run": len(batches),
            "requests_processed_this_run": sum(row["requests_processed"] for row in batches),
            "new_submission_reservations_this_run": sum(
                row["new_submission_reservations"] for row in batches
            ),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "observed_usage": current["observed_usage"],
            "cost_estimate": estimate_cost(config, current["observed_usage"]),
            "batches": batches,
            "errors": current["errors"]
            or (
                ["Generation made no progress; inspect saved jobs before resuming"]
                if reason == "no_progress"
                else []
            ),
            "note": "Build reuses saved successes and resumes acknowledged background IDs. It stops after an error, completion, or the configured batch limit. A new run never advances beyond this frozen selected corpus. Review and freeze are separate steps; no training was launched.",
        }
        write_json(Path(current["output"]) / "build-progress.json", report, replace=True)
        _progress(
            "build_batch_completed",
            batch=index,
            completed_passages=current["completed_passages"],
            requested_passages=current["requested_passages"],
            stop_reason=reason,
            elapsed_seconds=report["elapsed_seconds"],
            output=current["output"],
        )
        if reason != "running":
            return report
        previous_completed = current["completed_passages"]
    raise AssertionError("positive build budget must return a report")
