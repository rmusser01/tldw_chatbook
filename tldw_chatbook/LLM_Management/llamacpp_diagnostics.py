"""Bounded, allowlisted diagnostics; arbitrary child output is never retained."""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from threading import RLock
from typing import Self

CHUNK_BYTES = 8192
MAX_ENTRIES = 128
_MAX_EVIDENCE_LINE = 2048
_LOG_PREFIX = re.compile(rb"^[0-9]{1,4}(?:\.[0-9]{2,3}){3} [idtw] ")
_SYSTEM_LABEL = b"cmn  common_param: "
_COMPUTE_BUFFER = re.compile(
    rb"(?:llama_init_from_model|graph_reserve|sched_reserve):[ \t]+"
    rb"([a-z0-9_:.-]+) compute buffer size ="
)
_OFFLOAD = re.compile(
    rb"load_tensors:[ \t]+offloaded ([0-9]{1,6})/([0-9]{1,6}) layers to gpu"
)
_METAL_BUFFER = re.compile(rb"(mtl|metal)([0-9]{0,4})\Z")
_CONTEXT_SETTING = re.compile(
    rb"llama_context: (n_ctx|n_ctx_seq|n_batch|n_ubatch|flash_attn)"
    rb"[ \t]*=[ \t]*([a-z0-9]{1,12})"
)
_FIT_NO_ADJUSTMENT = re.compile(
    rb"common_params_fit_impl: (?:"
    rb"will leave [0-9]{1,12} >= [0-9]{1,12} mib of free device memory, no changes needed"
    rb"|targets for free memory can be met on all devices, no changes needed)"
)
_FIT_SUCCESS = b"common_fit_params: successfully fit params to free device memory"
_FIT_FAILURES = (
    b"common_fit_params: failed to fit params to free device memory:",
    b"common_fit_params: encountered an error while trying to fit params to free device memory:",
)
_KV_TYPES = re.compile(
    rb"llama_kv_cache:.*[ ,]k \(([a-z0-9_]{1,12})\):.*[ ,]v \(([a-z0-9_]{1,12})\):"
)
_THREADS = re.compile(
    rb"system_info: n_threads = ([0-9]{1,6})"
    rb"(?: \(n_threads_batch = ([0-9]{1,6})\))? / "
)
_NUMERIC_CONTEXT = {
    b"n_ctx": "context_total",
    b"n_ctx_seq": "context_per_slot",
    b"n_batch": "batch_size",
    b"n_ubatch": "ubatch_size",
}
_CATEGORIES = (
    (
        (b"out of memory", b"failed to allocate", b"cannot allocate"),
        "Insufficient memory. Reduce context, batch size, or GPU layers.",
    ),
    (
        (
            b"unknown argument",
            b"unrecognized option",
            b"invalid argument",
            b"invalid value for",
        ),
        "Unsupported option or value. Check tuning and the installed runtime version.",
    ),
    (
        (b"address already in use", b"failed to bind", b"cannot bind"),
        "Listener unavailable. Choose an unused host and port.",
    ),
    (
        (
            b"library not loaded",
            b"cannot open shared object",
            b"no cuda",
            b"failed to initialize",
            b"failed to load backend",
        ),
        "Backend or library unavailable. Check the runtime installation and GPU support.",
    ),
    (
        (b"failed to load model", b"error loading model", b"invalid magic"),
        "Model load failed. Verify the GGUF and runtime compatibility.",
    ),
    (
        (b"load_tensors", b"loading model", b"llama_model_loader"),
        "Loading model. API readiness has not yet been verified.",
    ),
)


@dataclass(frozen=True, slots=True)
class StartupFacts:
    """Allowlisted facts reported by one child, with contradictory facts omitted."""

    context_total: int | None = None
    context_per_slot: int | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    gpu_layers: int | None = None
    max_offloadable_layers: int | None = None
    device: str | None = None
    backend: str | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    flash_attention: str | None = None
    threads: int | None = None
    threads_batch: int | None = None
    fit_result: str | None = None
    fit_without_adjustment: bool = False
    conflicted: frozenset[str] = frozenset()


class DiagnosticSink:
    """Thread-safe fixed messages and typed facts owned by one exact launch claim."""

    def __init__(self) -> None:
        self._entries: deque[str] = deque(maxlen=MAX_ENTRIES)
        self._lock = RLock()
        self._startup: dict[str, set[int | str]] = {}

    def feed_startup_line(self, line: bytes) -> None:
        """Keep only typed values from known llama.cpp startup lines."""
        if len(line) > _MAX_EVIDENCE_LINE:
            return
        lower = _LOG_PREFIX.sub(b"", line.lower(), count=1).removeprefix(_SYSTEM_LABEL)
        values: dict[str, int | str] = {}
        if match := _COMPUTE_BUFFER.match(lower):
            if match[1] == b"cpu":
                values["backend"] = "cpu"
            else:
                values["backend"] = "other"
                metal = _METAL_BUFFER.fullmatch(match[1])
                values["device"] = (
                    metal[1].upper().decode("ascii") + metal[2].decode("ascii")
                    if metal
                    else "unknown"
                )
        elif match := _OFFLOAD.fullmatch(lower):
            applied, possible = int(match[1]), int(match[2])
            if applied <= possible and possible > 0:
                values["gpu_layers"] = applied
                values["max_offloadable_layers"] = possible
                if applied:
                    values["backend"] = "other"
            else:
                values["gpu_layers"] = "unknown"
                values["max_offloadable_layers"] = "unknown"
        elif lower == _FIT_SUCCESS:
            values["fit_result"] = "succeeded"
        elif lower.startswith(_FIT_FAILURES):
            values["fit_result"] = "failed"
        elif _FIT_NO_ADJUSTMENT.fullmatch(lower):
            values["fit_placement"] = "unchanged"
        elif lower.startswith(
            (
                b"common_params_fit_impl: cannot meet free memory target",
                b"common_params_fit_impl: context size reduced from ",
            )
        ):
            values["fit_placement"] = "adjusted"
        elif match := _CONTEXT_SETTING.fullmatch(lower):
            name, value = match.groups()
            if name == b"flash_attn":
                values["flash_attention"] = {b"disabled": "off", b"enabled": "on"}.get(
                    value, "unknown"
                )
            elif value.isdigit() and 0 < int(value) <= 2**31 - 1:
                values[_NUMERIC_CONTEXT[name]] = int(value)
        elif match := _KV_TYPES.match(lower):
            values["cache_type_k"], values["cache_type_v"] = (
                value.decode("ascii") for value in match.groups()
            )
        elif match := _THREADS.match(lower):
            if int(match[1]) > 0:
                values["threads"] = int(match[1])
            if match[2] is not None and int(match[2]) > 0:
                values["threads_batch"] = int(match[2])
            # CPU qualification also accepts older builds that use the same
            # thread count when they omit the separate batch field.
            values["cpu_threads_batch"] = int(match[2] or match[1])
        with self._lock:
            for name, value in values.items():
                observed = self._startup.setdefault(name, set())
                if len(observed) < 2:
                    observed.add(value)

    def context_total(self) -> int | None:
        """Return an unambiguous total reported by the owned child's context."""
        with self._lock:
            totals = self._startup.get("context_total", ())
            if len(totals) != 1:
                return None
            total = next(iter(totals))
            return total if isinstance(total, int) else None

    def startup_facts(self) -> StartupFacts:
        """Take one immutable typed projection while holding the evidence lock."""
        with self._lock:
            facts = {
                key: next(iter(values))
                for key, values in self._startup.items()
                if len(values) == 1
            }
            conflicted = frozenset(
                key
                for key, values in self._startup.items()
                if key != "backend" and (len(values) > 1 or "unknown" in values)
            )
            backends = self._startup.get("backend", set()).copy()

        def number(key: str) -> int | None:
            value = facts.get(key)
            return value if type(value) is int else None

        def word(key: str) -> str | None:
            value = facts.get(key)
            return value if type(value) is str and value != "unknown" else None

        # CPU staging buffers are expected alongside a Metal compute buffer.
        backend = (
            "accelerator" if "other" in backends else ("cpu" if backends else None)
        )
        return StartupFacts(
            context_total=number("context_total"),
            context_per_slot=number("context_per_slot"),
            batch_size=number("batch_size"),
            ubatch_size=number("ubatch_size"),
            gpu_layers=number("gpu_layers"),
            max_offloadable_layers=number("max_offloadable_layers"),
            device=word("device") if backend != "cpu" else "none",
            backend=backend,
            cache_type_k=word("cache_type_k"),
            cache_type_v=word("cache_type_v"),
            flash_attention=word("flash_attention"),
            threads=number("threads"),
            threads_batch=number("threads_batch"),
            fit_result=word("fit_result"),
            fit_without_adjustment=(
                facts.get("fit_result") == "succeeded"
                and facts.get("fit_placement") == "unchanged"
            ),
            conflicted=conflicted,
        )

    def cpu_qualification_settings(self) -> tuple[tuple[str, int | str], ...] | None:
        """Project a complete unambiguous CPU observation or decline qualification."""
        names = (
            "batch_size",
            "cache_type_k",
            "cache_type_v",
            "flash_attention",
            "threads",
            "cpu_threads_batch",
            "ubatch_size",
        )
        with self._lock:
            if (
                self._startup.get("backend") != {"cpu"}
                or self._startup.get("flash_attention") != {"off"}
                or any(len(self._startup.get(name, ())) != 1 for name in names)
            ):
                return None
            return tuple(
                (
                    "threads_batch" if name == "cpu_threads_batch" else name,
                    next(iter(self._startup[name])),
                )
                for name in names
            )

    def feed(self, chunk: bytes) -> None:
        """Classify a bounded transient chunk without retaining its contents."""
        if len(chunk) > CHUNK_BYTES + 128:
            raise ValueError("Diagnostic chunk exceeds the read bound.")
        lower = chunk.lower()
        with self._lock:
            for needles, message in _CATEGORIES:
                if any(needle in lower for needle in needles):
                    if not self._entries or self._entries[-1] != message:
                        self._entries.append(message)
                    break

    def exited(self, code: int) -> None:
        with self._lock:
            self._entries.append(f"Process exited (code={int(code)}).")

    def snapshot(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._entries)


class DiagnosticPump:
    """Drain both pipes fairly on the owning worker with no reader threads.

    Nonblocking pipe support on Windows requires Python 3.12, the app minimum.
    A descendant keeping a pipe open cannot keep this owner alive after exit.
    """

    def __init__(self, process: subprocess.Popen, sink: DiagnosticSink) -> None:
        self.process = process
        self.sink = sink
        self._streams = [
            stream for stream in (process.stdout, process.stderr) if stream is not None
        ]
        self._tails: dict[int, bytes] = {}
        self._lines: dict[int, bytes | None] = {}
        try:
            for stream in self._streams:
                os.set_blocking(stream.fileno(), False)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        for stream in self._streams:
            stream.close()
        self._streams.clear()
        self._tails.clear()
        self._lines.clear()

    def _observe_startup_lines(self, fd: int, chunk: bytes) -> None:
        # Assemble only short complete lines. An overlong line is discarded
        # through its newline, so its suffix cannot supply forged evidence.
        partial = self._lines.get(fd, b"")
        *lines, tail = chunk.split(b"\n")
        for line in lines:
            if partial is not None and len(partial) + len(line) <= _MAX_EVIDENCE_LINE:
                self.sink.feed_startup_line((partial + line).rstrip(b"\r"))
            partial = b""
        self._lines[fd] = (
            partial + tail
            if partial is not None and len(partial) + len(tail) <= _MAX_EVIDENCE_LINE
            else None
        )

    def _drain_round(self) -> bool:
        progressed = False
        for stream in self._streams:
            fd = stream.fileno()
            try:
                chunk = os.read(fd, CHUNK_BYTES)
            except BlockingIOError:
                continue
            if chunk:
                progressed = True
                self.sink.feed(self._tails.get(fd, b"") + chunk)
                self._observe_startup_lines(fd, chunk)
                self._tails[fd] = chunk[-128:]
        return progressed

    def drain_available(self) -> None:
        """Consume a bounded burst without waiting for a child to exit."""
        for _ in range(32):
            if not self._drain_round():
                break

    def wait(self, *, timeout: float | None = None) -> int:
        """Drain until the direct child exits; timeout is for bounded fixtures."""
        deadline = time.monotonic() + timeout if timeout is not None else None
        while self.process.poll() is None:
            progressed = self._drain_round()
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired("diagnostic child", timeout)
            if not progressed:
                time.sleep(0.02)
        # Bound the final drain even if a descendant still writes to these pipes.
        self.drain_available()
        code = self.process.wait()
        self.sink.exited(code)
        return code
