"""Bounded, ordered CPU work for an explicitly parallel offline command."""

from __future__ import annotations

import multiprocessing as mp
import signal
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, wait
from itertools import islice
from pathlib import Path
from typing import TypeVar

from .pace import DEFAULT_CORE_PERCENT, LowImpact, configure_process

_T = TypeVar("_T")
_R = TypeVar("_R")
_worker: LowImpact | None = None
_settings: dict | None = None


def _initialize(available, stop_file, core_percent, cancelled):
    global _settings
    # The parent handles console interrupts and notifies all children together.
    # Do not interrupt a worker while it is sending a result over the queue.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # A fresh process takes one distinct allowed CPU for its whole lifetime.
    # Configure inside the first task so the caller sees any initial failure.
    _settings = dict(
        cpu_id=available.get(),
        core_percent=core_percent,
        stop_file=stop_file,
        cancelled=cancelled.is_set,
    )


def _run(fn, task):
    global _worker
    if _settings is None:
        raise RuntimeError("离线工作进程未初始化")
    if _worker is None:
        _worker = LowImpact(**_settings)
    _worker._check_stop()
    return fn(task, _worker)


class LocalPool:
    """Use only the selected CPUs. Enter in a dedicated CLI process."""

    def __init__(
        self,
        cpu_ids: Sequence[int],
        *,
        core_percent: int = DEFAULT_CORE_PERCENT,
        stop_file: Path | None = None,
    ):
        self.ids = tuple(cpu_ids)
        if len(self.ids) < 2:
            raise ValueError("并行模式需要至少两个不同的逻辑处理器")
        self.percent = core_percent
        self.stop_file = stop_file
        self._executor = None

    def __enter__(self):
        self.checkpoint()
        if self._executor is not None:
            raise RuntimeError("不能重复进入同一进程池")
        configure_process(self.ids, self.percent)
        ctx = mp.get_context("spawn")
        self._available = ctx.SimpleQueue()
        for cpu_id in self.ids:
            self._available.put(cpu_id)
        self._cancelled = ctx.Event()
        self._executor = ProcessPoolExecutor(
            max_workers=len(self.ids),
            mp_context=ctx,
            initializer=_initialize,
            initargs=(self._available, self.stop_file, self.percent, self._cancelled),
        )
        self._started = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._cancelled.set()
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self._executor = None
            self._available.close()

    def checkpoint(self):
        if self.stop_file is not None and self.stop_file.exists():
            raise KeyboardInterrupt

    def progress(self, finished: int, planned: int, created: int | None = None):
        if finished == 1 or finished == planned or finished % 10 == 0:
            label = "已核验" if created is None else f"新增 {created}"
            print(
                f"[{finished}/{planned}] {label} · CPU {self.ids} · 单核目标 {self.percent}% · "
                f"运行 {time.monotonic() - self._started:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    def map(self, fn: Callable, tasks: Iterable[_T]) -> Iterator:
        """At most two pending tasks per worker and a stable reduction order."""
        if self._executor is None:
            raise RuntimeError("请在进程池上下文内执行任务")
        self.checkpoint()
        remaining = iter(tasks)
        pending = deque(
            self._executor.submit(_run, fn, task) for task in islice(remaining, 2 * len(self.ids))
        )
        try:
            while pending:
                self.checkpoint()
                future = pending[0]
                while not future.done():
                    wait((future,), timeout=0.25)
                    self.checkpoint()
                yield pending.popleft().result()
                self.checkpoint()
                for task in remaining:
                    pending.append(self._executor.submit(_run, fn, task))
                    break
        except BaseException:
            self._cancelled.set()
            for future in pending:
                future.cancel()
            raise


def ordered(
    fn: Callable[[_T, LowImpact | None], _R],
    tasks: Iterable[_T],
    *,
    pace: LowImpact | None,
    pool: LocalPool | None,
) -> Iterator[_R]:
    """Run the same importable function in serial and parallel modes."""
    if pool is not None:
        if pace is not None:
            raise ValueError("不能同时使用单进程限速与并行模式")
        yield from pool.map(fn, tasks)
    else:
        for task in tasks:
            yield fn(task, pace)
