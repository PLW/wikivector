"""Stop this bank's previous H100 trial processes and launch a fresh detached trial."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_hex

from .common import file_sha256, read_json, read_jsonl, write_json


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    uid: int
    argv: tuple[str, ...]
    cwd: Path
    executable: Path
    start_time: int


@dataclass(frozen=True)
class Context:
    repo: Path
    root: Path
    bank: Path
    bank_identity: str
    bank_report: Path
    config: Path
    python: Path
    uid: int
    prefetch_code: str
    evaluate_code: str


@dataclass(frozen=True)
class Handle:
    pid: int
    fd: int


def prepare_context(repo: Path, config_path: Path, bank_report: Path) -> Context:
    """Validate the transferred bank before stopping anything; no GPU or downloads."""
    from .__main__ import experiment_config

    repo = repo.resolve()
    config_path, bank_report = (path.expanduser().resolve() for path in (config_path, bank_report))
    root = Path(experiment_config(config_path)["output_dir"])
    script = repo / "scripts/lecture_qa_h100_trial.sh"
    source = script.read_text().split("<<'WV_H100_PYTHON'\n", 1)[1]
    source = source.rsplit("\nWV_H100_PYTHON", 1)[0]
    helpers = {"__name__": "_h100_trial_helpers", "__file__": str(script)}
    exec(compile(source, str(script), "exec"), helpers)
    bank, manifest = helpers["filtered_bank"](root, bank_report)
    for name in ("all", "train", "dev", "test", "validation"):
        if file_sha256(bank / f"{name}.jsonl") != manifest["files"][name]:
            raise ValueError(f"QA bank {name} differs from its frozen manifest")
    if file_sha256(root / "corpus/corpus.jsonl") != manifest["corpus_sha256"]:
        raise ValueError("QA bank and prepared passage corpus differ")
    if not read_jsonl(bank / "train.jsonl") or not read_jsonl(bank / "validation.jsonl"):
        raise ValueError("The selected bank needs nonempty train and validation data")
    return Context(
        repo,
        root,
        bank,
        manifest["identity"],
        bank_report,
        config_path,
        Path(sys.executable).absolute(),
        os.getuid(),
        helpers["PREFETCH"],
        helpers["EVALUATE"],
    )


def read_process(pid: int, proc_root: Path = Path("/proc")) -> Process | None:
    try:
        directory = proc_root / str(pid)
        fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        argv = tuple(
            os.fsdecode(part) for part in (directory / "cmdline").read_bytes().split(b"\0") if part
        )
        return Process(
            pid,
            int(fields[1]),
            directory.stat().st_uid,
            argv,
            Path(os.readlink(directory / "cwd")).resolve(),
            Path(os.readlink(directory / "exe")).resolve(),
            int(fields[19]),
        )
    except (OSError, ValueError, IndexError):
        return None


def snapshot_processes() -> dict[int, Process]:
    return {
        process.pid: process
        for entry in Path("/proc").iterdir()
        if entry.name.isdecimal() and (process := read_process(int(entry.name))) is not None
    }


def _option(argv: tuple[str, ...], name: str, default: str = "") -> str:
    for index, value in enumerate(argv):
        if value == name and index + 1 < len(argv):
            return argv[index + 1]
        if value.startswith(name + "="):
            return value.partition("=")[2]
    return default


def _path(value: str, context: Context) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else context.repo / path).resolve()


def _owned_training(value: str, context: Context) -> bool:
    path = _path(value, context)
    if (
        path.name != "training.json"
        or path.parent.parent != context.root / "bound"
        or not re.fullmatch(r"[0-9a-f]{64}", path.parent.name)
    ):
        return False
    config = read_json(path)
    return (
        all(
            _path(config["data"][f"{split}_jsonl"], context) == context.bank / f"{split}.jsonl"
            for split in ("train", "validation")
        )
        and _path(config["outputdir"], context) == context.root / "training" / path.parent.name
    )


def matches_task(process: Process, context: Context) -> bool:
    """Recognize exact old coordinator/stage forms, including orphaned model downloads."""
    if (
        process.uid != context.uid
        or process.cwd != context.repo
        or process.executable != context.python.resolve()
        or process.pid == os.getpid()
    ):
        return False
    args = process.argv[1:]
    try:
        if len(args) >= 2 and args[0] == "-" and _path(args[1], context) == context.repo:
            config = _option(args, "--config", "configs/lecture-qa-full-v1.json")
            report = _option(args, "--bank-report")
            return (
                bool(report)
                and _path(config, context) == context.config
                and read_json(_path(report, context)) == read_json(context.bank_report)
            )
        if len(args) == 4 and args[:2] == ("-c", context.prefetch_code):
            return _owned_training(args[2], context)
        if args[:2] == ("-m", "experiments.lecture_qa.train"):
            return _option(args, "--mode") in {
                "inspect",
                "smoke",
                "train",
                "reload",
            } and _owned_training(_option(args, "--config"), context)
        if len(args) == 4 and args[:2] == ("-c", context.evaluate_code):
            path = _path(args[2], context)
            evaluation = read_json(path)["evaluation"]
            return (
                path.name == "experiment.json"
                and path.parent.parent == context.root / "bound"
                and _path(evaluation["qa_bank"], context) == context.bank
                and _owned_training(evaluation["training_config"], context)
                and _path(evaluation["training_config"], context).parent == path.parent
            )
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return False


def capture_tasks(context: Context) -> list[Handle]:
    processes = snapshot_processes()
    owned = {pid for pid, process in processes.items() if matches_task(process, context)}
    while True:
        children = {
            pid
            for pid, process in processes.items()
            if process.uid == context.uid and process.ppid in owned and pid != os.getpid()
        }
        expanded = owned | children
        if expanded == owned:
            break
        owned = expanded
    handles = []
    try:
        for pid in sorted(owned):
            try:
                fd = os.pidfd_open(pid, 0)
            except ProcessLookupError:
                continue
            current = read_process(pid)  # pidfd is opened BEFORE checking for PID reuse.
            if current is not None and current == processes[pid]:
                handles.append(Handle(pid, fd))
            else:
                os.close(fd)
        return handles
    except BaseException:
        for handle in handles:
            os.close(handle.fd)
        raise


def stop_handles(handles: list[Handle], timeout: float = 10.0) -> None:
    pending = {handle.fd for handle in handles}
    try:
        for sig, seconds in ((signal.SIGTERM, timeout), (signal.SIGKILL, 2.0)):
            for fd in pending:
                try:
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + seconds
            while pending and (remaining := deadline - time.monotonic()) > 0:
                readable, _, _ = select.select(list(pending), [], [], min(remaining, 0.2))
                pending.difference_update(readable)
            if not pending:
                return
        raise RuntimeError("Previous trial processes did not exit; a new trial was not launched")
    finally:
        for handle in handles:
            os.close(handle.fd)


def stop_tasks(context: Context) -> None:
    for _ in range(2):  # Recheck after parent exit for stage children that became orphans.
        handles = capture_tasks(context)
        if handles:
            print(
                "[h100-restart] stopping previous task PIDs: "
                + ", ".join(str(handle.pid) for handle in handles),
                flush=True,
            )
        stop_handles(handles)


def restart(context: Context, log_dir: Path, *, startup_seconds: float = 1.0) -> dict:
    trial_root = context.root / "h100-trials"
    trial_root.mkdir(parents=True, exist_ok=True)
    log_dir = log_dir.expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    latest_log = log_dir / "h100-trial.latest.log"
    if latest_log.exists() and not latest_log.is_symlink():
        raise ValueError(f"Refusing to replace a regular file: {latest_log}")
    with (trial_root / ".restart.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another clean restart is in progress for this experiment"
            ) from error
        stop_tasks(context)
        now = datetime.now(UTC)
        tag = f"threshold-076-{now:%Y%m%dT%H%M%SZ}-{token_hex(3)}"
        log = log_dir / f"h100-trial.{tag}.log"
        trial = trial_root / tag
        trial.mkdir()  # Never reuse an existing trial, even on an unlikely tag collision.
        env = {**os.environ, "WV_QA_PYTHON": str(context.python), "PYTHONUNBUFFERED": "1"}
        command = [
            "bash",
            str(context.repo / "scripts/lecture_qa_h100_trial.sh"),
            "--config",
            str(context.config),
            "--bank-report",
            str(context.bank_report),
            "--trial-tag",
            tag,
        ]
        with log.open("x") as stream:
            child = subprocess.Popen(
                command,
                cwd=context.repo,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        metadata = {
            "pid": child.pid,
            "trial_tag": tag,
            "log": str(log),
            "trial_directory": str(trial),
            "trial_report": str(trial / "trial-report.json"),
            "bank_identity": context.bank_identity,
            "created_at": now.isoformat(),
            "status": "launched",
        }
        pointer = log_dir / "h100-trial.latest.json"
        write_json(pointer, metadata, replace=True)
        link = log_dir / f".h100-trial.{tag}.link"
        link.symlink_to(log)
        os.replace(link, latest_log)
        print(
            f"[h100-restart] new trial: {tag}\n[h100-restart] PID: {child.pid}"
            f"\n[h100-restart] log: {log}",
            flush=True,
        )
        time.sleep(startup_seconds)
        code = child.poll()
        if code is not None:
            metadata.update(status="completed" if code == 0 else "failed", exit_code=code)
            write_json(pointer, metadata, replace=True)
            if code:
                raise RuntimeError(f"Trial exited immediately with exit code {code}; read {log}")
        print("[h100-restart] monitor: tail -n 30 -F " + shlex.quote(str(latest_log)), flush=True)
        return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lecture-qa-full-v1.json"))
    parser.add_argument("--bank-report", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, default=Path.home() / "wikivector-run-logs")
    args = parser.parse_args(argv)
    try:
        if (
            sys.version_info[:2] != (3, 12)
            or not hasattr(os, "pidfd_open")
            or not hasattr(signal, "pidfd_send_signal")
        ):
            raise ValueError("Use the existing Python 3.12 H100 environment on Linux")
        repo = Path(__file__).resolve().parents[2]
        print("[h100-restart] verifying selected bank and prepared corpus", flush=True)
        context = prepare_context(repo, args.config, args.bank_report)
        restart(context, args.log_dir)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"[h100-restart] stopped: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
