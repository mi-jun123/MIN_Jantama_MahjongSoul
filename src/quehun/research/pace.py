"""Process-local resource limits for the offline M5 command line tools."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

DEFAULT_CORE_PERCENT = 12
MAX_CORE_PERCENT = 90


def configure_process(cpu_ids: tuple[int, ...] | None, core_percent: int):
    """Limit the calling CLI process to a subset of its inherited CPU set."""
    if type(core_percent) is not int or not 1 <= core_percent <= MAX_CORE_PERCENT:
        raise ValueError(f"低负载模式的单核占用目标应为 1 到 {MAX_CORE_PERCENT} 之间的整数")
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("低负载模式需要 psutil，请先安装项目的 research 可选依赖") from exc
    process = psutil.Process()
    try:
        cores = process.cpu_affinity()
        if not cores:
            raise RuntimeError("当前进程没有可用的逻辑处理器")
        selected = [cores[0]] if cpu_ids is None else list(cpu_ids)
        if not selected or any(type(i) is not int or i not in cores for i in selected):
            raise ValueError("指定的逻辑处理器不在本进程的允许范围内")
        if len(selected) != len(set(selected)):
            raise ValueError("指定的逻辑处理器不能重复")
        total = psutil.cpu_count() or len(cores)
        process.cpu_affinity(selected)
        priority = psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19
        process.nice(priority)
        if set(process.cpu_affinity()) != set(selected) or process.nice() != priority:
            raise RuntimeError("未能确认单核或指定处理器范围与低优先级限制，已停止")
    except (AttributeError, OSError, psutil.Error) as exc:
        raise RuntimeError("无法设置单核或指定处理器范围与低优先级，已停止以避免高负载运行") from exc
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    return selected[0], total, psutil.cpu_percent


class LowImpact:
    """Limit this CLI process, including native inference threads, until exit."""

    def __init__(
        self,
        *,
        stop_file: Path | None = None,
        core_percent: int = DEFAULT_CORE_PERCENT,
        cpu_id: int | None = None,
        cancelled=None,
    ):
        self.core_percent = core_percent
        self.stop_file = stop_file
        self._cancelled = cancelled
        self._check_stop()
        ids = None if cpu_id is None else (cpu_id,)
        self.core, self.total, self._system_load = configure_process(ids, core_percent)
        self._system_load()  # Discard the initial non-blocking sample.
        self._cpu_start = self._cpu = time.process_time()
        self._start = self._wall = self._sample = time.monotonic()
        self.busy_wait = 0.0

    def _check_stop(self):
        if self._cancelled is not None and self._cancelled():
            raise KeyboardInterrupt
        if self.stop_file is not None and self.stop_file.exists():
            raise KeyboardInterrupt

    def _wait(self, seconds: float):
        # Even a slow model load or a busy computer must not delay a stop
        # request for the full cooldown.
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            time.sleep(min(left, 0.5))
            self._check_stop()

    def checkpoint(self, *, rest: bool = False):
        """Cooperate between decisions and files, including on verified resume."""
        consumed = time.process_time() - self._cpu
        if not rest and consumed < 0.03 and time.monotonic() - self._wall < 0.5:
            return
        self._check_stop()
        # Charge only CPU actually consumed, not time already spent waiting
        # for the disk or yielding to another application. Discard idle credit.
        target = consumed * 100 / self.core_percent
        wait = max(2.0 if rest else 0.0, target - (time.monotonic() - self._wall))
        if wait:
            self._wait(wait)
        now = time.monotonic()
        if now - self._sample >= 2:
            if self._system_load() >= 60:
                while True:
                    self._check_stop()
                    self._wait(2)
                    if self._system_load() < 45:
                        break
                self.busy_wait += time.monotonic() - now
            self._sample = time.monotonic()
        self._check_stop()
        self._cpu = time.process_time()
        self._wall = time.monotonic()

    def status(self) -> str:
        elapsed = max(time.monotonic() - self._start, 0.001)
        used = time.process_time() - self._cpu_start
        percent = 100 * used / elapsed / self.total
        return (
            f"PID {os.getpid()} · CPU {self.core} / {self.total} · 单核目标 {self.core_percent}% · "
            f"运行 {elapsed:.1f}s · 进程 CPU 时间 {used:.1f}s · "
            f"占整机平均 {percent:.2f}% · 忙时暂停 {self.busy_wait:.1f}s"
        )

    def progress(self, finished: int, planned: int, created: int | None = None):
        if finished == 1 or finished == planned or finished % 10 == 0:
            label = "已核验" if created is None else f"新增 {created}"
            print(f"[{finished}/{planned}] {label} · {self.status()}", file=sys.stderr, flush=True)
