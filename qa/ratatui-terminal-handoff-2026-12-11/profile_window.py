"""Driver side of a measured stretch: CPU per thread, and py-spy for the stacks.

``ProfileWindows.open(phase, pid)`` notes the CPU time of the process and of
each of its threads; ``close()`` returns what they used in between. With
``stacks=True`` and a py-spy executable it also runs ``py-spy record`` on the
process for a fixed time and leaves the raw stacks in ``pyspy-<phase>.txt``.

py-spy reads the process from outside, so it sees a thread wherever it is. A
sampler thread inside the process only runs when it holds the interpreter
lock, and it was tried first: at the default switch interval it saw half of
the UI thread's CPU time, and with the interval lowered to 0.2 ms the
application used three times the CPU.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import psutil


class ProfileWindows:
    def __init__(self, folder: Path, py_spy: str | None = None, mode: str = "idle",
                 seconds: int = 18, rate: int = 100) -> None:
        self.folder = folder
        self.py_spy = py_spy
        self.mode = mode  # "idle": every thread, waiting or not; "gil": the lock's holder only
        self.seconds = seconds  # py-spy takes whole seconds
        self.rate = rate
        self.pid: int | None = None
        self._phase = ""
        self._spy: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._poller: threading.Thread | None = None
        self._first: dict[int, float] = {}
        self._last: dict[int, float] = {}
        self._cpu = 0.0
        self._t = 0.0

    def _threads(self) -> dict[int, float]:
        try:
            return {t.id: t.user_time + t.system_time for t in psutil.Process(self.pid).threads()}
        except psutil.Error:
            return {}

    def _process_cpu(self) -> float:
        times = psutil.Process(self.pid).cpu_times()
        return times.user + times.system

    def _poll(self) -> None:
        while not self._stop.wait(0.25):
            self._last.update(self._threads())

    def open(self, phase: str, pid: int, stacks: bool = False) -> None:
        self.pid = pid
        self._phase = phase
        self._spy = None
        if stacks and self.py_spy:
            output = self.folder / f"pyspy-{phase}.txt"
            output.unlink(missing_ok=True)
            log = open(self.folder / f"pyspy-{phase}.log", "wb")
            self._spy = subprocess.Popen(
                [self.py_spy, "record", "--pid", str(pid), "--idle" if self.mode == "idle"
                 else "--gil", "--threads", "--function", "--full-filenames", "--rate",
                 str(self.rate), "--format", "raw", "--output", str(output), "--duration",
                 str(self.seconds)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        self._first = self._threads()
        self._last = dict(self._first)
        self._cpu = self._process_cpu()
        self._t = time.perf_counter()
        self._stop.clear()
        self._poller = threading.Thread(target=self._poll, daemon=True)
        self._poller.start()

    def close(self) -> dict:
        seconds = time.perf_counter() - self._t
        cpu = self._process_cpu() - self._cpu
        self._stop.set()
        if self._poller is not None:
            self._poller.join(timeout=5)
        self._last.update(self._threads())
        # A thread first seen inside the window started inside it: all its time counts.
        threads = {native: round(total - self._first.get(native, 0.0), 3)
                   for native, total in self._last.items()}
        result: dict[str, object] = {
            "phase": self._phase,
            "seconds": round(seconds, 2),
            "cpu_seconds": round(cpu, 2),
            "threads": {str(native): used for native, used in sorted(
                threads.items(), key=lambda item: -item[1]) if used >= 0.005},
        }
        if self._spy is not None:
            try:
                self._spy.wait(timeout=self.seconds + 30)
            except subprocess.TimeoutExpired:
                self._spy.kill()
            output = self.folder / f"pyspy-{self._phase}.txt"
            result["stacks"] = {"file": output.name if output.exists() else None,
                                "mode": self.mode, "seconds": self.seconds, "rate": self.rate,
                                "py_spy_exit": self._spy.returncode}
        return result
