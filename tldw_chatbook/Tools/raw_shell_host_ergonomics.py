"""Host-mode raw shell ergonomics: dev-env passthrough, prefix allowlists, PTY, and background processes (TASK-48305, ADR-426)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re
import select
import shlex
import subprocess
import sys
import threading
import time
from typing import Any
from uuid import uuid4

from tldw_chatbook.STT.executor_process_tree import (
    ExecutorProcessTree,
    ProcessContainmentError,
    WorkerContainmentIdentity,
)

EXTENDED_RAW_TIMEOUT_MAX_SECONDS = 3600.0
DEFAULT_BACKGROUND_MAX_PROCESSES = 8
DEFAULT_BACKGROUND_BUFFER_BYTES = 64 * 1024

_BASE_USABILITY_KEYS = frozenset(
    {
        "PATH", "HOME", "USERPROFILE", "TMPDIR", "TEMP", "TMP",
        "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_MESSAGES",
        "LC_COLLATE", "LC_MONETARY", "LC_NUMERIC", "LC_TIME", "LC_PAPER",
        "LC_NAME", "LC_ADDRESS", "LC_TELEPHONE", "LC_MEASUREMENT",
        "LC_IDENTIFICATION", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
    }
)

DEV_TOOLCHAIN_ENV_KEYS = frozenset(
    {
        "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
        "SSH_AUTH_SOCK", "GIT_SSH_COMMAND",
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "no_proxy",
        "DOCKER_HOST", "KUBECONFIG",
        "GOPATH", "GOMODCACHE", "CARGO_HOME", "RUSTUP_HOME",
        "NVM_DIR", "NODE_OPTIONS", "JAVA_HOME",
        "TERM", "COLORTERM", "EDITOR", "VISUAL",
        "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
    }
)

_INJECTION_DENYLIST_KEYS = frozenset(
    {
        "PYTHONPATH", "PYTHONINSPECT", "PYTHONSTARTUP",
        "BASH_ENV", "ENV", "LD_PRELOAD", "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
    }
)

_SECRET_DENYLIST_GLOBS = (
    "*_API_KEY",
    "*_SECRET",
    "*_SECRET_*",
    "*_TOKEN",
    "*_PASSWORD",
    "*_PASSWD",
    "*_PRIVATE_KEY",
    "*_CREDENTIAL*",
    "AWS_SECRET_*",
    "AWS_SESSION_TOKEN",
    "TLDW_*_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "NPM_TOKEN",
    "PYPI_TOKEN",
)

# Reject any shell chaining, redirection, command substitution, backgrounding,
# or newline injection before matching a reviewed prefix allowlist.
_SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r]")


def is_scrubbed_secret_or_injection_env(
    key: str,
    *,
    extra_denylist_globs: Sequence[str] = (),
) -> bool:
    """Return True if ``key`` must never be forwarded to a host shell."""
    upper = key.upper()
    if upper in _INJECTION_DENYLIST_KEYS:
        return True
    for pattern in (*_SECRET_DENYLIST_GLOBS, *extra_denylist_globs):
        if fnmatch.fnmatchcase(upper, pattern.upper()):
            return True
    return False


def build_host_dev_environment(
    source: Mapping[str, str] | None = None,
    *,
    include_dev_toolchains: bool = True,
    extra_passthrough_globs: Sequence[str] = (),
    extra_denylist_globs: Sequence[str] = (),
) -> dict[str, str]:
    """Build a host-shell environment preserving dev toolchains while scrubbing secrets."""
    env_source = os.environ if source is None else source
    allowed_exact = (
        _BASE_USABILITY_KEYS | DEV_TOOLCHAIN_ENV_KEYS
        if include_dev_toolchains
        else _BASE_USABILITY_KEYS
    )
    out: dict[str, str] = {}
    for key, value in env_source.items():
        if is_scrubbed_secret_or_injection_env(
            key, extra_denylist_globs=extra_denylist_globs
        ):
            continue
        if key in allowed_exact or any(
            fnmatch.fnmatchcase(key, pat) for pat in extra_passthrough_globs
        ):
            out[key] = value
    return out


def normalize_prefix_allowlist(
    rules: Sequence[str | Sequence[str]] | None,
) -> tuple[tuple[str, ...], ...]:
    """Normalize reviewed command-prefix rules into non-empty token tuples."""
    if not rules:
        return ()
    normalized: list[tuple[str, ...]] = []
    for rule in rules:
        if isinstance(rule, str):
            stripped = rule.strip()
            if not stripped or _SHELL_META_RE.search(stripped):
                continue
            try:
                tokens = tuple(shlex.split(stripped))
            except ValueError:
                continue
        elif isinstance(rule, Sequence):
            tokens = tuple(str(tok).strip() for tok in rule if str(tok).strip())
        else:
            continue
        if tokens and not any(_SHELL_META_RE.search(t) for t in tokens):
            normalized.append(tokens)
    return tuple(normalized)


def command_matches_prefix_allowlist(
    command: str,
    allowlist: Sequence[str | Sequence[str]] | None,
    *,
    posix: bool = True,
) -> bool:
    """Return True iff ``command`` is a single non-chained command matching a prefix."""
    if not isinstance(command, str) or not command.strip():
        return False
    prefixes = normalize_prefix_allowlist(allowlist)
    if not prefixes:
        return False
    if _SHELL_META_RE.search(command):
        return False
    try:
        tokens = shlex.split(command, posix=posix)
    except ValueError:
        return False
    if not tokens:
        return False
    for prefix in prefixes:
        if len(tokens) >= len(prefix) and tuple(tokens[: len(prefix)]) == prefix:
            return True
    return False


@dataclass(frozen=True, slots=True)
class RawShellHostConfig:
    """Host-mode raw shell ergonomics settings parsed from ``[tools.raw_shell]``."""

    include_dev_toolchains: bool = True
    env_passthrough: tuple[str, ...] = ()
    env_denylist: tuple[str, ...] = ()
    prefix_allowlist: tuple[tuple[str, ...], ...] = ()
    max_timeout_seconds: float = 300.0
    pty_enabled: bool = False


def parse_raw_shell_host_config(
    raw_section: Mapping[str, Any] | None,
) -> RawShellHostConfig:
    """Parse ``[tools.raw_shell]`` settings with safe bounds and defaults."""
    if not isinstance(raw_section, Mapping):
        return RawShellHostConfig()
    include_dev = bool(raw_section.get("include_dev_toolchains", True))
    raw_pass = raw_section.get("env_passthrough", ())
    passthrough = tuple(
        str(item).strip()
        for item in (raw_pass if isinstance(raw_pass, (list, tuple)) else ())
        if str(item).strip()
    )
    raw_deny = raw_section.get("env_denylist", ())
    denylist = tuple(
        str(item).strip()
        for item in (raw_deny if isinstance(raw_deny, (list, tuple)) else ())
        if str(item).strip()
    )
    raw_prefixes = raw_section.get("prefix_allowlist", ())
    prefixes = normalize_prefix_allowlist(
        raw_prefixes if isinstance(raw_prefixes, (list, tuple)) else ()
    )
    raw_max_timeout = raw_section.get("max_timeout_seconds", 300.0)
    try:
        max_timeout = float(raw_max_timeout)
    except (TypeError, ValueError):
        max_timeout = 300.0
    if max_timeout <= 0:
        max_timeout = 300.0
    max_timeout = min(max_timeout, EXTENDED_RAW_TIMEOUT_MAX_SECONDS)
    pty_enabled = bool(raw_section.get("pty_enabled", False))
    return RawShellHostConfig(
        include_dev_toolchains=include_dev,
        env_passthrough=passthrough,
        env_denylist=denylist,
        prefix_allowlist=prefixes,
        max_timeout_seconds=max_timeout,
        pty_enabled=pty_enabled,
    )


class _PopenProcessAdapter:
    """Adapt ``subprocess.Popen`` to the process protocol expected by ``ExecutorProcessTree``."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self._proc = proc
        self.pid = proc.pid

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def terminate(self) -> None:
        self._proc.terminate()

    def kill(self) -> None:
        self._proc.kill()

    def join(self, timeout: float | None = None) -> None:
        try:
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass


class _SubprocessTreeHandle:
    """Own one ``ExecutorProcessTree`` bound to a ``subprocess.Popen`` child."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self._proc = proc
        identity = WorkerContainmentIdentity(
            pid=proc.pid,
            process_group_id=proc.pid if os.name == "posix" else None,
        )
        self._tree = ExecutorProcessTree(
            _PopenProcessAdapter(proc),
            threading.Event(),
            identity,
        )
        self._cleaned_up = False
        if proc.poll() is None:
            try:
                self._tree.admit()
            except ProcessContainmentError:
                # Child may have exited in the window between Popen and admit().
                if proc.poll() is None:
                    raise

    def terminate(self, *, grace_seconds: float = 0.5) -> bool:
        self._cleaned_up = self._tree.terminate_tree(
            term_timeout=grace_seconds,
            kill_timeout=1.0,
        )
        return self._cleaned_up

    def close(self) -> bool:
        self._cleaned_up = self._tree.close()
        return self._cleaned_up

    def cleanup_proven(self) -> bool:
        if self._proc.poll() is None:
            return False
        if not self._cleaned_up:
            self._cleaned_up = self._tree.close()
        return bool(self._cleaned_up and not self._tree.quarantined)


@dataclass(frozen=True, slots=True)
class PtyCommandResult:
    """Bounded outcome of one PTY-attached command execution."""

    output: str
    exit_code: int | None
    timed_out: bool
    truncated: bool
    elapsed_seconds: float
    cleanup_proven: bool


def run_pty_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float = 30.0,
    env: Mapping[str, str] | None = None,
    max_output_bytes: int = 64 * 1024,
) -> PtyCommandResult:
    """Run ``argv`` attached to a PTY on POSIX (falling back to pipes on Win32)."""
    started = time.monotonic()
    resolved_env = (
        dict(env) if env is not None else build_host_dev_environment()
    )
    deadline = started + max(0.05, float(timeout_seconds))

    if sys.platform == "win32":
        proc = subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env=resolved_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
        )
        tree = _SubprocessTreeHandle(proc)
        timed_out = False
        try:
            raw_out, _ = proc.communicate(timeout=max(0.05, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            tree.terminate(grace_seconds=0.5)
            raw_out, _ = proc.communicate(timeout=2.0)
        cleanup = tree.cleanup_proven()
        raw_bytes = raw_out or b""
        truncated = len(raw_bytes) > max_output_bytes
        text = raw_bytes[:max_output_bytes].decode("utf-8", errors="replace")
        return PtyCommandResult(
            output=text,
            exit_code=None if timed_out else proc.returncode,
            timed_out=timed_out,
            truncated=truncated,
            elapsed_seconds=time.monotonic() - started,
            cleanup_proven=cleanup,
        )

    import pty

    master_fd, slave_fd = pty.openpty()
    tree: _SubprocessTreeHandle | None = None
    proc_posix: subprocess.Popen[bytes] | None = None
    chunks: list[bytes] = []
    total_bytes = 0
    truncated = False
    timed_out = False
    try:
        proc_posix = subprocess.Popen(
            list(argv),
            cwd=str(cwd),
            env=resolved_env,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
            start_new_session=True,
            shell=False,
        )
        tree = _SubprocessTreeHandle(proc_posix)
        os.close(slave_fd)
        slave_fd = -1
        os.set_blocking(master_fd, False)

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([master_fd], [], [], min(0.05, remaining))
            if ready:
                try:
                    data = os.read(master_fd, 4096)
                except OSError:
                    break
                if not data:
                    break
                if total_bytes < max_output_bytes:
                    keep = data[: max_output_bytes - total_bytes]
                    chunks.append(keep)
                    if len(keep) < len(data):
                        truncated = True
                else:
                    truncated = True
                total_bytes += len(data)
            elif proc_posix.poll() is not None:
                # Drain any buffered trailing bytes after exit.
                try:
                    while True:
                        tail = os.read(master_fd, 4096)
                        if not tail:
                            break
                        if total_bytes < max_output_bytes:
                            keep = tail[: max_output_bytes - total_bytes]
                            chunks.append(keep)
                            if len(keep) < len(tail):
                                truncated = True
                        else:
                            truncated = True
                        total_bytes += len(tail)
                except OSError:
                    pass
                break

        if timed_out:
            tree.terminate(grace_seconds=0.5)
        try:
            proc_posix.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            tree.terminate(grace_seconds=0.2)
            proc_posix.wait(timeout=1.0)
    finally:
        if slave_fd >= 0:
            try:
                os.close(slave_fd)
            except OSError:
                pass
        try:
            os.close(master_fd)
        except OSError:
            pass

    output_text = b"".join(chunks).decode("utf-8", errors="replace")
    return PtyCommandResult(
        output=output_text,
        exit_code=None if timed_out or proc_posix is None else proc_posix.returncode,
        timed_out=timed_out,
        truncated=truncated,
        elapsed_seconds=time.monotonic() - started,
        cleanup_proven=tree.cleanup_proven() if tree is not None else False,
    )


@dataclass(frozen=True, slots=True)
class BackgroundProcessSnapshot:
    """Bounded poll/stop snapshot for one background shell process."""

    proc_id: str
    command: str
    running: bool
    exit_code: int | None
    stdout_delta: str
    stderr_delta: str
    truncated: bool
    elapsed_seconds: float
    cleanup_proven: bool


class _ManagedBackgroundProcess:
    def __init__(
        self,
        *,
        proc_id: str,
        command: str,
        proc: subprocess.Popen[bytes],
        tree: _SubprocessTreeHandle,
        max_buffer_bytes: int,
    ) -> None:
        self.proc_id = proc_id
        self.command = command
        self.proc = proc
        self.tree = tree
        self.started_at = time.monotonic()
        self._lock = threading.Lock()
        self._stdout_buf = bytearray()
        self._stderr_buf = bytearray()
        self._truncated = False
        self._max_buffer = max(1024, max_buffer_bytes)
        self._threads: list[threading.Thread] = []
        if proc.stdout is not None:
            t_out = threading.Thread(
                target=self._drain_stream,
                args=(proc.stdout, self._stdout_buf),
                daemon=True,
                name=f"bg-shell-out-{proc_id[:8]}",
            )
            t_out.start()
            self._threads.append(t_out)
        if proc.stderr is not None:
            t_err = threading.Thread(
                target=self._drain_stream,
                args=(proc.stderr, self._stderr_buf),
                daemon=True,
                name=f"bg-shell-err-{proc_id[:8]}",
            )
            t_err.start()
            self._threads.append(t_err)

    def _drain_stream(self, stream: Any, buf: bytearray) -> None:
        read_fn = getattr(stream, "read1", stream.read)
        try:
            while True:
                chunk = read_fn(4096)
                if not chunk:
                    break
                with self._lock:
                    if len(buf) + len(chunk) <= self._max_buffer:
                        buf.extend(chunk)
                    else:
                        self._truncated = True
                        combined = bytes(buf) + chunk
                        buf[:] = combined[-self._max_buffer :]
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def poll(self) -> BackgroundProcessSnapshot:
        rc = self.proc.poll()
        with self._lock:
            out_text = bytes(self._stdout_buf).decode("utf-8", errors="replace")
            err_text = bytes(self._stderr_buf).decode("utf-8", errors="replace")
            self._stdout_buf.clear()
            self._stderr_buf.clear()
            truncated = self._truncated
            self._truncated = False
        return BackgroundProcessSnapshot(
            proc_id=self.proc_id,
            command=self.command,
            running=(rc is None),
            exit_code=rc,
            stdout_delta=out_text,
            stderr_delta=err_text,
            truncated=truncated,
            elapsed_seconds=time.monotonic() - self.started_at,
            cleanup_proven=(rc is not None and self.tree.cleanup_proven()),
        )

    def stop(self, *, grace_seconds: float = 0.5) -> BackgroundProcessSnapshot:
        if self.proc.poll() is None:
            self.tree.terminate(grace_seconds=grace_seconds)
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
        for thread in self._threads:
            thread.join(timeout=1.0)
        snap = self.poll()
        return BackgroundProcessSnapshot(
            proc_id=snap.proc_id,
            command=snap.command,
            running=False,
            exit_code=snap.exit_code,
            stdout_delta=snap.stdout_delta,
            stderr_delta=snap.stderr_delta,
            truncated=snap.truncated,
            elapsed_seconds=snap.elapsed_seconds,
            cleanup_proven=self.tree.cleanup_proven(),
        )


class BackgroundShellManager:
    """Session-owned registry of bounded background shell processes."""

    def __init__(
        self,
        *,
        max_processes: int = DEFAULT_BACKGROUND_MAX_PROCESSES,
        max_buffer_bytes: int = DEFAULT_BACKGROUND_BUFFER_BYTES,
    ) -> None:
        self._max_processes = max(1, int(max_processes))
        self._max_buffer_bytes = max(1024, int(max_buffer_bytes))
        self._lock = threading.Lock()
        self._processes: dict[str, _ManagedBackgroundProcess] = {}

    def start(
        self,
        argv: Sequence[str],
        *,
        command: str,
        cwd: Path,
        env: Mapping[str, str] | None = None,
    ) -> str:
        with self._lock:
            live = sum(
                1 for item in self._processes.values() if item.proc.poll() is None
            )
            if live >= self._max_processes:
                raise RuntimeError(
                    f"Maximum concurrent background shell processes ({self._max_processes}) reached."
                )
        resolved_env = (
            dict(env) if env is not None else build_host_dev_environment()
        )
        proc_id = uuid4().hex[:12]
        popen_kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "env": resolved_env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "shell": False,
        }
        if sys.platform != "win32":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(list(argv), **popen_kwargs)
        tree = _SubprocessTreeHandle(proc)
        managed = _ManagedBackgroundProcess(
            proc_id=proc_id,
            command=command,
            proc=proc,
            tree=tree,
            max_buffer_bytes=self._max_buffer_bytes,
        )
        with self._lock:
            self._processes[proc_id] = managed
        return proc_id

    def poll(self, proc_id: str) -> BackgroundProcessSnapshot:
        with self._lock:
            managed = self._processes.get(proc_id)
        if managed is None:
            raise KeyError(f"Unknown background process: {proc_id}")
        return managed.poll()

    def stop(self, proc_id: str) -> BackgroundProcessSnapshot:
        with self._lock:
            managed = self._processes.pop(proc_id, None)
        if managed is None:
            raise KeyError(f"Unknown background process: {proc_id}")
        return managed.stop()

    def close_all(self) -> list[BackgroundProcessSnapshot]:
        with self._lock:
            items = list(self._processes.values())
            self._processes.clear()
        return [item.stop() for item in items]
