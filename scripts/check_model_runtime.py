#!/usr/bin/env python3
"""Check the CPU encoder-library runtime without models, network, GPU or services.

Run this in a fresh process. Importing Transformers' model classes can initialize
Torch's Dynamo cache even though E5 uses eager inference. The cache must have an
explicit writable location; a numeric container UID need not have a passwd row.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any


def _configured_cache() -> Path:
    configured = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not configured or not configured.strip():
        raise ValueError(
            "TORCHINDUCTOR_CACHE_DIR is unset or empty; rebuild the shared image or set it "
            "explicitly to a writable absolute directory such as /tmp/torchinductor"
        )
    path = Path(configured)
    if not path.is_absolute():
        raise ValueError("TORCHINDUCTOR_CACHE_DIR must be an absolute path")
    path.mkdir(parents=True, exist_ok=True)
    # A real write also catches read-only mounts; os.access alone is insufficient.
    with tempfile.NamedTemporaryFile(dir=path, prefix=".wikivector-runtime-", mode="wb") as probe:
        probe.write(b"WikiVector runtime cache probe\n")
        probe.flush()
        os.fsync(probe.fileno())
    return path.resolve(strict=True)


def check_model_runtime() -> dict[str, Any]:
    """Return an actionable diagnostic; never load weights or infer a username."""
    report: dict[str, Any] = {
        "schema_version": 1,
        "operation": "model-runtime-check",
        "recorded_at": datetime.now(UTC).isoformat(),
        "ok": False,
        "status": "fail",
        "stage": "cache-preflight",
        "device": "cpu",
        "uid": os.getuid(),
        "gid": os.getgid(),
        "python": platform.python_version(),
        "configured_cache": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        "effective_cache": None,
        "model_weights_loaded": False,
        "downloads_attempted": False,
        "gpu_requested": False,
        "image_id": os.environ.get("WV_IMAGE_ID") or None,
        "source_revision": os.environ.get("WV_SOURCE_REVISION") or None,
        "requirements_sha256": os.environ.get("WV_LOCK_SHA256") or None,
    }
    try:
        configured = _configured_cache()
        report["cache_writable"] = True
        report["stage"] = "library-imports"
        torch = import_module("torch")
        transformers = import_module("transformers")
        report["versions"] = {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
        }
        # Access both lazy model classes. Importing the top-level Transformers
        # package alone does not exercise the runtime path used by E5.
        auto_model = transformers.AutoModel
        bert_model = transformers.BertModel
        report["imported_classes"] = [auto_model.__name__, bert_model.__name__]
        report["stage"] = "effective-cache"
        effective = import_module("torch._inductor.runtime.cache_dir_utils").cache_dir()
        if not isinstance(effective, str) or not Path(effective).is_absolute():
            raise ValueError("Torch returned an invalid runtime cache directory")
        report["effective_cache"] = str(Path(effective).resolve(strict=True))
        if Path(effective).resolve(strict=True) != configured:
            raise ValueError("Torch's effective cache differs from TORCHINDUCTOR_CACHE_DIR")
        report["stage"] = "cpu-operation"
        # Exercise only an explicit CPU operation, without constructing a model.
        if torch.tensor([1.0, 2.0], device="cpu", dtype=torch.float32).sum().item() != 3.0:
            raise ValueError("the basic Torch CPU operation returned an unexpected value")
        report.update(ok=True, status="pass", stage="complete")
    except Exception as error:
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["advice"] = (
            "Use the rebuilt shared image with an explicit writable TORCHINDUCTOR_CACHE_DIR. "
            "This check does not require a model download, GPU or database."
        )
    return report


def _write_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".model-runtime-", mode="w", encoding="utf-8", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional JSON report destination")
    arguments = parser.parse_args(argv)
    report = check_model_runtime()
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if arguments.report is not None:
        try:
            _write_report(arguments.report, rendered)
        except OSError as error:
            report.update(
                ok=False,
                status="fail",
                stage="report-write",
                error_type=type(error).__name__,
                error=str(error),
            )
            rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(rendered, end="")
    if not report["ok"]:
        print(
            f"Model runtime check failed at {report['stage']}: {report.get('error', 'unknown error')}",
            file=sys.stderr,
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
