"""Small command line interface; later phases add explicit pipeline commands."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from wikivector import __version__
from wikivector.config import ConfigError, load_config
from wikivector.doctor import CheckResult, Device, DoctorReport, make_report, run_doctor


def _write_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".doctor-",
            suffix=".json",
            dir=path.parent,
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(content + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _print_report(report: DoctorReport, *, as_json: bool) -> None:
    if as_json:
        print(report.model_dump_json(indent=2))
        return
    print(
        f"WikiVector doctor: {report.status.upper()} (target={report.target}, device={report.device})"
    )
    for check in report.checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.message}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wikivector", description="Wikipedia passage infrastructure tools"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser(
        "doctor", help="Check the selected environment without downloading models"
    )
    doctor.add_argument(
        "--config", type=Path, help="Target YAML; defaults to WV_CONFIG or configs/a10.yaml"
    )
    doctor.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    doctor.add_argument(
        "--services", action="store_true", help="Also contact configured PostgreSQL and Qdrant"
    )
    doctor.add_argument(
        "--require-cache",
        action="store_true",
        help="Fail when pinned model cache files are missing",
    )
    doctor.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Write the complete JSON report to stdout",
    )
    doctor.add_argument(
        "--output", type=Path, help="Also atomically save the JSON report at this path"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    device = cast(Device, arguments.device)
    try:
        config = load_config(arguments.config)
    except ConfigError as error:
        report = make_report(
            target=None,
            device=device,
            checks=[CheckResult(name="configuration", status="fail", message=str(error))],
        )
        exit_code = 2
    else:
        report = run_doctor(
            config,
            device=device,
            services=arguments.services,
            require_cache=arguments.require_cache,
        )
        exit_code = report.exit_code
    _print_report(report, as_json=arguments.as_json)
    if arguments.output is not None:
        try:
            _write_report(arguments.output, report.model_dump_json(indent=2))
        except OSError as error:
            print(f"Unable to save environment report ({type(error).__name__})", file=sys.stderr)
            return 2
    return exit_code
