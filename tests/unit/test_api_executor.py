"""Bounded admission remains true when an HTTP caller is cancelled."""

from __future__ import annotations

import asyncio
from threading import Event

import pytest

from wikivector.api.executor import BoundedExecutor, ExecutorBusy, ExecutorClosed


@pytest.mark.parametrize(
    "workers,pending", [(0, 1), (33, 1), (True, 1), (1, -1), (1, 257), (1, False)]
)
def test_execution_pool_rejects_unbounded_or_coerced_limits(workers, pending):
    with pytest.raises(ValueError):
        BoundedExecutor(workers=workers, pending=pending)


def test_capacity_counts_running_and_waiting_work():
    pool = BoundedExecutor(workers=1, pending=1)
    started = Event()
    finish = Event()

    def blocking():
        started.set()
        assert finish.wait(5)
        return "first"

    try:
        first = pool.submit(blocking)
        assert started.wait(5)
        second = pool.submit(lambda: "second")
        with pytest.raises(ExecutorBusy, match="capacity"):
            pool.submit(lambda: "overload")
        finish.set()
        assert first.result(5) == "first"
        assert second.result(5) == "second"
        assert pool.call(lambda: "capacity-released") == "capacity-released"
    finally:
        finish.set()
        pool.close()
    pool.close()
    with pytest.raises(ExecutorClosed):
        pool.submit(lambda: None)


def test_operation_exception_releases_admission():
    pool = BoundedExecutor(workers=1, pending=0)
    try:

        def broken():
            raise ValueError("controlled failure")

        with pytest.raises(ValueError, match="controlled"):
            pool.call(broken)
        assert pool.call(lambda: 7) == 7
    finally:
        pool.close()


def test_cancelled_async_caller_does_not_release_running_work():
    pool = BoundedExecutor(workers=1, pending=0)
    started = Event()
    finish = Event()

    def blocking():
        started.set()
        assert finish.wait(5)
        return 1

    async def exercise():
        task = asyncio.create_task(pool.run(blocking))
        while not started.is_set():
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(ExecutorBusy):
            pool.submit(lambda: 2)
        finish.set()

    try:
        asyncio.run(exercise())
    finally:
        finish.set()
        pool.close()
