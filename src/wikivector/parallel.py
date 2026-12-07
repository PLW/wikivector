"""Operational CPU preparation capacity, independent of corpus identity."""

from __future__ import annotations

import math
import multiprocessing
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing.pool import ApplyResult, Pool
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, cast
from weakref import WeakKeyDictionary

_workers: WeakKeyDictionary[Pool, tuple[BaseProcess, ...]] = WeakKeyDictionary()


@contextmanager
def spawn_cpu_pool(
    workers: int, *, initializer: Callable[..., None] | None = None, initargs: tuple[Any, ...] = ()
) -> Iterator[Pool]:
    """Spawn with bounded native threads and fail visibly if a worker dies.

    The env is inherited before child module imports, then restored immediately
    in the parent. CPython 3.12 Pool silently replaces dead processes but cannot
    recover their in-flight results. The one isolated private access below keeps
    references to original Process handles so such loss cannot hang a scan.
    """
    environment = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    previous = {name: os.environ.get(name) for name in environment}
    try:
        os.environ.update(environment)
        pool = multiprocessing.get_context("spawn").Pool(
            workers, initializer=initializer, initargs=initargs
        )
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    try:
        processes = tuple(cast(list[BaseProcess], getattr(pool, "_pool", ())))
        if len(processes) != workers:
            raise RuntimeError("CPU worker pool does not expose the expected worker handles")
        _workers[pool] = processes
        yield pool
    finally:
        pool.terminate()
        pool.join()
        _workers.pop(pool, None)


def wait_for_pool_task(result: ApplyResult[Any], pool: Pool) -> None:
    """Wait without swallowing ordinary task errors or hanging on a lost task."""
    processes = _workers.get(pool)
    if processes is None:
        # Kept for direct private-helper callers and explicit test doubles.
        result.wait()
        return
    while True:
        dead = next((process for process in processes if process.exitcode is not None), None)
        if dead is not None:
            raise RuntimeError(
                f"CPU preparation worker {dead.pid} exited unexpectedly (exit {dead.exitcode}); "
                "the current uncommitted batch can be retried from its last checkpoint"
            )
        if result.ready():
            return
        result.wait(timeout=0.25)


def available_cpus() -> int:
    """Respect Linux affinity and the current cgroup CPU quota when available."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        # A non-cgroup-v2 host still has its affinity/CPU count bound.
        pass
    return max(1, count)


def resolve_cpu_workers(value: int | str) -> int:
    if value == "auto":
        # Leave capacity for sequential XML decompression, GPU dispatch and the
        # single durable writer. Explicit counts remain an operator override.
        return max(1, available_cpus() - 2)
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError("cpu-workers must be 'auto' or a positive integer")
    return value


def resolve_prefetch(workers: int, value: int | None) -> int:
    if value is None:
        return 2 * workers
    if type(value) is not int or value < 1:
        raise ValueError("cpu-prefetch must be a positive integer")
    return value
