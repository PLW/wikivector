"""A fixed worker pool whose admission queue is explicitly bounded.

The standard executor's internal queue is unbounded. A nonblocking semaphore
admits work before submission and is released only when that work really ends,
including when its HTTP caller disconnects. Saturation is an explicit retryable
error, rather than an accumulating queue of model inputs or artifact reads.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore, Lock
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


class ExecutorBusy(RuntimeError):
    """The explicitly bounded execution capacity is currently occupied."""


class ExecutorClosed(RuntimeError):
    """The executor has finished accepting new work."""


class BoundedExecutor:
    def __init__(self, *, workers: int = 1, pending: int = 8, name: str = "wikivector") -> None:
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("executor workers must be an integer between 1 and 32")
        if type(pending) is not int or not 0 <= pending <= 256:
            raise ValueError("executor pending capacity must be an integer between 0 and 256")
        self._capacity = BoundedSemaphore(workers + pending)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
        self._guard = Lock()
        self._closed = False

    def submit(self, operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        with self._guard:
            if self._closed:
                raise ExecutorClosed("execution pool is shutting down")
            if not self._capacity.acquire(blocking=False):
                raise ExecutorBusy("execution capacity is full; retry after a running request ends")
            try:
                future = self._pool.submit(operation, *args, **kwargs)
            except BaseException:
                self._capacity.release()
                raise
        future.add_done_callback(lambda completed: self._capacity.release())
        return future

    def call(self, operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        return self.submit(operation, *args, **kwargs).result()

    async def run(self, operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        # Shield leaves already admitted work accounted for until it finishes.
        # Its caller may be cancelled without freeing a still occupied slot.
        future = self.submit(operation, *args, **kwargs)
        return await asyncio.shield(asyncio.wrap_future(future))

    def close(self) -> None:
        with self._guard:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
