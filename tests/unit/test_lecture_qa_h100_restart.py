"""Fresh H100 restarts are tested without a GPU, network, or unrelated process signals."""

from __future__ import annotations

import dataclasses
import fcntl
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.lecture_qa import h100_restart
from experiments.lecture_qa.__main__ import bind_data, experiment_config
from experiments.lecture_qa.common import read_json, write_json
from tests.unit.test_lecture_qa_h100_trial import REPO, transferred_bank


@pytest.fixture
def case(tmp_path, monkeypatch):
    selected = transferred_bank(tmp_path)
    monkeypatch.setenv("WV_QA_PYTHON", sys.executable)
    context = h100_restart.prepare_context(REPO, selected.config, selected.report)
    experiment = experiment_config(selected.config)
    experiment["h100_trial"] = {"version": "lecture-qa-h100-trial.v1", "tag": "old-trial"}
    experiment["bm25"].update(corpus_scope="training_qa_sources", partitions=["train"])
    experiment["evaluation"].update(qa_split="dev", arms=["base", "bm25", "qlora"])
    binding = bind_data(experiment, REPO / "configs/lecture-qa-training-v1.json", selected.bank)
    trial = selected.root / "h100-trials/old-trial"
    write_json(trial / "binding.json", binding)
    write_json(trial / "experiment-input.json", experiment)
    return SimpleNamespace(**vars(selected), context=context, binding=binding, old_trial=trial)


def process(case, *arguments, pid=4242, ppid=1):
    context = case.context
    return h100_restart.Process(
        pid=pid,
        ppid=ppid,
        uid=os.getuid(),
        argv=(str(context.python), *map(str, arguments)),
        cwd=context.repo,
        executable=Path(sys.executable).resolve(),
        start_time=100,
    )


def coordinator(case):
    return process(
        case,
        "-",
        case.context.repo,
        "--bank-report",
        case.report,
        "--config",
        case.config,
        "--trial-tag",
        "old-trial",
    )


def prefetch(case):
    return process(
        case,
        "-c",
        case.context.prefetch_code,
        case.binding["training_config"],
        case.root / "existing-cache",
    )


def test_legacy_stdin_coordinator_and_orphan_stages_match_the_selected_bank(case):
    candidates = [
        coordinator(case),
        prefetch(case),
        process(
            case,
            "-m",
            "experiments.lecture_qa.train",
            "--mode",
            "smoke",
            "--config",
            case.binding["training_config"],
            "--max-steps",
            "20",
        ),
        process(
            case,
            "-c",
            case.context.evaluate_code,
            case.binding["experiment_config"],
            case.old_trial / "evaluation-report.json",
        ),
    ]
    assert all(candidate.ppid == 1 for candidate in candidates)
    assert all(h100_restart.matches_task(candidate, case.context) for candidate in candidates)


def test_similar_commands_other_owner_repo_bank_or_python_are_not_selected(case, tmp_path):
    valid = coordinator(case)
    other_report = tmp_path / "different-bank-report.json"
    write_json(other_report, {"identity": "f" * 64, "output": str(case.bank)})
    argv = list(valid.argv)
    argv[argv.index("--bank-report") + 1] = str(other_report)
    altered_prefetch = list(prefetch(case).argv)
    altered_prefetch[2] += "\nprint('different task')\n"
    outsiders = [
        dataclasses.replace(valid, uid=os.getuid() + 1),
        dataclasses.replace(valid, cwd=tmp_path),
        dataclasses.replace(valid, executable=tmp_path / "unrelated-python"),
        dataclasses.replace(valid, argv=tuple(argv)),
        dataclasses.replace(prefetch(case), argv=tuple(altered_prefetch)),
        process(case, "-c", "import time; time.sleep(1000)", case.report),
    ]
    assert not any(h100_restart.matches_task(candidate, case.context) for candidate in outsiders)


def test_stage_config_for_another_bank_is_not_selected_even_inside_the_same_repo(case):
    training_path = Path(case.binding["training_config"])
    config = read_json(training_path)
    config["data"]["train_jsonl"] = str(case.root / "qa-banks" / ("e" * 64) / "train.jsonl")
    write_json(training_path, config, replace=True)
    assert not h100_restart.matches_task(prefetch(case), case.context)


def test_pid_reuse_between_snapshot_and_pidfd_recheck_is_not_signalled(case, monkeypatch):
    before = coordinator(case)
    after = dataclasses.replace(before, start_time=before.start_time + 1)
    fd = os.open(os.devnull, os.O_RDONLY)
    events = []
    monkeypatch.setattr(h100_restart, "snapshot_processes", lambda: {before.pid: before})

    def open_pidfd(pid, flags=0):
        events.append(("open", pid))
        return fd

    def reread(pid, *args, **kwargs):
        events.append(("recheck", pid))
        assert events[0] == ("open", before.pid)
        return after

    monkeypatch.setattr(h100_restart.os, "pidfd_open", open_pidfd)
    monkeypatch.setattr(h100_restart, "read_process", reread)
    try:
        assert h100_restart.capture_tasks(case.context) == []
        assert events == [("open", before.pid), ("recheck", before.pid)]
        with pytest.raises(OSError):
            os.fstat(fd)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def test_actual_owned_process_tree_is_stopped_with_stable_handles(case, monkeypatch):
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        pytest.skip("Linux pidfds are required for a race-safe process cleanup")
    # Both sleepers deliberately ignore TERM so the bounded KILL path is exercised too.
    child_code = (
        "import os, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('child-ready', os.getpid(), flush=True); time.sleep(60)"
    )
    parent_code = (
        "import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "print('parent-ready', child.pid, flush=True); time.sleep(60)"
    )
    parent = subprocess.Popen(
        [sys.executable, "-u", "-c", parent_code],
        cwd=case.context.repo,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    handles = []
    rescue_fds = []
    try:
        assert parent.stdout is not None
        lines = [parent.stdout.readline().strip(), parent.stdout.readline().strip()]
        assert {line.split()[0] for line in lines} == {"parent-ready", "child-ready"}
        child_pid = int(next(line.split()[1] for line in lines if line.startswith("child-ready")))
        rescue_fds = [os.pidfd_open(parent.pid), os.pidfd_open(child_pid)]
        monkeypatch.setattr(
            h100_restart, "matches_task", lambda candidate, context: candidate.pid == parent.pid
        )
        handles = h100_restart.capture_tasks(case.context)
        assert {handle.pid for handle in handles} == {parent.pid, child_pid}
        started = time.monotonic()
        h100_restart.stop_handles(handles, timeout=0.1)
        assert time.monotonic() - started < 5.0
        assert parent.wait(timeout=2) == -signal.SIGKILL
        assert set(select.select(rescue_fds, [], [], 1.0)[0]) == set(rescue_fds)
    finally:
        # Rescue uses only retained pidfds for these explicitly spawned processes.
        for fd in rescue_fds:
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                os.close(fd)
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=2)
        for stream in (parent.stdout, parent.stderr):
            if stream is not None:
                stream.close()


class FakeLaunch:
    def __init__(self, *, returncode=None):
        self.returncode = returncode
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        os.write(kwargs["stdout"].fileno(), b"fake launcher startup\n")
        return SimpleNamespace(pid=99000 + len(self.calls), poll=lambda: self.returncode)


def test_restart_uses_fresh_tag_log_and_detached_process_while_preserving_bank_cache_and_gpu_lock(
    case, tmp_path, monkeypatch
):
    cache = tmp_path / "existing-model-cache"
    cache.mkdir()
    cached = cache / "downloaded-model-part"
    cached.write_bytes(b"model cache stays available")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "existing-hf-home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    log_dir = tmp_path / "logs"
    lock = case.root / "h100-trials/.gpu.lock"
    lock.write_text("existing lock inode must remain\n")
    before_inode = lock.stat().st_ino
    bank_before = {p.name: p.read_bytes() for p in case.bank.iterdir() if p.is_file()}
    stopped = []
    monkeypatch.setattr(h100_restart, "stop_tasks", lambda context: stopped.append(context) or [])
    launch = FakeLaunch()
    monkeypatch.setattr(h100_restart.subprocess, "Popen", launch)
    first = h100_restart.restart(case.context, log_dir, startup_seconds=0)
    second = h100_restart.restart(case.context, log_dir, startup_seconds=0)
    assert len(stopped) == len(launch.calls) == 2
    assert first["trial_tag"] != second["trial_tag"]
    assert first["log"] != second["log"]
    assert first["trial_directory"] != second["trial_directory"]
    for report, (command, kwargs) in zip((first, second), launch.calls, strict=True):
        assert command[command.index("--trial-tag") + 1] == report["trial_tag"]
        assert command[command.index("--bank-report") + 1] == str(case.report)
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.STDOUT
        assert kwargs["start_new_session"] is True
        assert Path(kwargs["cwd"]).resolve() == REPO
        assert kwargs["stdout"].closed
        environment = kwargs.get("env", os.environ)
        assert environment["HF_HUB_CACHE"] == str(cache)
        assert environment["HF_HOME"] == str(tmp_path / "existing-hf-home")
        assert environment["WV_QA_PYTHON"] == str(case.context.python)
        assert report["bank_identity"] == case.manifest["identity"]
        assert Path(report["log"]).read_text() == "fake launcher startup\n"
        assert Path(report["trial_directory"]) == (case.root / "h100-trials" / report["trial_tag"])
    assert read_json(log_dir / "h100-trial.latest.json") == second
    assert (log_dir / "h100-trial.latest.log").resolve() == Path(second["log"])
    assert lock.stat().st_ino == before_inode
    assert lock.read_text() == "existing lock inode must remain\n"
    assert cached.read_bytes() == b"model cache stays available"
    assert {p.name: p.read_bytes() for p in case.bank.iterdir() if p.is_file()} == bank_before


@pytest.mark.parametrize("damaged", ["bank", "corpus"])
def test_bad_frozen_data_fails_before_stopping_or_launching(case, tmp_path, monkeypatch, damaged):
    path = case.bank / "train.jsonl" if damaged == "bank" else case.root / "corpus/corpus.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    actions = []
    monkeypatch.setattr(h100_restart, "stop_tasks", lambda *_: actions.append("stop"))
    monkeypatch.setattr(
        h100_restart.subprocess, "Popen", lambda *_a, **_k: actions.append("launch")
    )
    assert (
        h100_restart.main(
            [
                "--config",
                str(case.config),
                "--bank-report",
                str(case.report),
                "--log-dir",
                str(tmp_path / "logs"),
            ]
        )
        == 1
    )
    assert actions == []


def test_immediate_child_failure_is_reported_with_exit_code_and_saved_log(
    case, tmp_path, monkeypatch
):
    monkeypatch.setattr(h100_restart, "stop_tasks", lambda context: [])
    launch = FakeLaunch(returncode=17)
    monkeypatch.setattr(h100_restart.subprocess, "Popen", launch)
    log_dir = tmp_path / "logs"
    with pytest.raises(RuntimeError, match="17") as caught:
        h100_restart.restart(case.context, log_dir, startup_seconds=0)
    latest = read_json(log_dir / "h100-trial.latest.json")
    assert latest["status"] != "running"
    assert latest["log"] in str(caught.value)
    assert Path(latest["log"]).read_text() == "fake launcher startup\n"
    assert launch.calls[0][1]["stdout"].closed


def test_another_restart_lock_blocks_cleanup_and_launch(case, tmp_path, monkeypatch):
    actions = []
    monkeypatch.setattr(h100_restart, "stop_tasks", lambda *_: actions.append("stop"))
    monkeypatch.setattr(
        h100_restart.subprocess, "Popen", lambda *_a, **_k: actions.append("launch")
    )
    restart_lock = case.root / "h100-trials/.restart.lock"
    with restart_lock.open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises((ValueError, RuntimeError), match="[Rr]estart"):
            h100_restart.restart(case.context, tmp_path / "logs", startup_seconds=0)
    assert actions == []


def test_read_process_handles_parentheses_and_disappearing_proc_entries(tmp_path):
    pid = 12345
    proc = tmp_path / "proc"
    entry = proc / str(pid)
    entry.mkdir(parents=True)
    fields = ["S", "123", *(["0"] * 17), "777", "0"]
    (entry / "stat").write_text(f"{pid} (python (worker)) " + " ".join(fields) + "\n")
    uid = os.getuid()
    (entry / "status").write_text(f"Name:\tpython\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    (entry / "cmdline").write_bytes(b"/usr/bin/python\0-m\0timeit\0")
    (entry / "cwd").symlink_to(REPO, target_is_directory=True)
    (entry / "exe").symlink_to(Path(sys.executable).resolve())
    found = h100_restart.read_process(pid, proc_root=proc)
    assert found is not None
    assert (found.pid, found.ppid, found.uid, found.start_time) == (pid, 123, uid, 777)
    assert found.argv == ("/usr/bin/python", "-m", "timeit")
    assert found.cwd == REPO
    (entry / "stat").unlink()
    assert h100_restart.read_process(pid, proc_root=proc) is None
