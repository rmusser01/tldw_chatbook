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
        "SSH_AUTH_SOCK",
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "no_proxy",
        "DOCKER_HOST", "KUBECONFIG",
        "GOPATH", "GOMODCACHE", "CARGO_HOME", "RUSTUP_HOME",
        "NVM_DIR", "JAVA_HOME",
        "TERM", "COLORTERM", "EDITOR", "VISUAL",
        "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
    }
)

_INJECTION_DENYLIST_KEYS = frozenset(
    {
        "PYTHONPATH", "PYTHONINSPECT", "PYTHONSTARTUP",
        "NODE_OPTIONS",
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
    "*_ENCRYPTION_KEY",
    "*_STORAGE_KEY",
    "*_MASTER_KEY",
    "*_SIGNING_KEY",
    "*_ACCESS_KEY*",
    "*_COOKIE*",
    "*DATABASE_URL",
    "*_CREDENTIAL*",
    "AWS_SECRET_*",
    "AWS_SESSION_TOKEN",
    "TLDW_*_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "NPM_TOKEN",
    "PYPI_TOKEN",
)

# Reject any shell chaining, redirection, command substitution, glob/expansion,
# cmd/PowerShell escape/block syntax, backgrounding, NUL, or newline injection
# before matching a reviewed prefix allowlist.
_SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r\0%^{}*?\[\]!]")

# Flags that perform arbitrary file writes, external command execution, or
# destructive mutations even on otherwise read-only allowlisted prefixes.
_DANGEROUS_ALLOWLIST_FLAGS = frozenset(
    {
        "--output",
        "-o",
        "--ext-diff",
        "--exec",
        "-exec",
        "--eval",
        "-e",
        "--force",
        "-f",
        "--hard",
        "--delete",
        "--in-place",
        "-i",
    }
)

# Commands where `-c` executes arbitrary inline code or overrides config hooks.
_DASH_C_EXEC_COMMANDS = frozenset(
    {"git", "python", "python3", "py", "sh", "bash", "zsh", "dash", "node", "pwsh", "powershell", "cmd", "cmd.exe"}
)

# Irreversible one-way-door token sequences that can never bypass approval via prefix allowlist.
_ONE_WAY_DOOR_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("rm",),
    ("rmdir",),
    ("del",),
    ("erase",),
    ("remove-item",),
    ("chmod",),
    ("chown",),
    ("mkfs",),
    ("dd",),
    ("git", "push"),
    ("git", "reset"),
    ("git", "clean"),
    ("git", "checkout"),
    ("git", "rebase"),
    ("git", "config"),
    ("docker", "rm"),
    ("docker", "rmi"),
    ("docker", "system", "prune"),
    ("kubectl", "delete"),
    ("kubectl", "apply"),
    ("terraform", "apply"),
    ("terraform", "destroy"),
)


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
    case_insensitive: bool | None = None,
) -> dict[str, str]:
    """Build a host-shell environment preserving dev toolchains while scrubbing secrets."""
    env_source = os.environ if source is None else source
    ci = (os.name == "nt") if case_insensitive is None else bool(case_insensitive)
    allowed_exact = (
        _BASE_USABILITY_KEYS | DEV_TOOLCHAIN_ENV_KEYS
        if include_dev_toolchains
        else _BASE_USABILITY_KEYS
    )
    allowed_ci = frozenset(k.upper() for k in allowed_exact) if ci else frozenset()
    out: dict[str, str] = {}
    for key, value in env_source.items():
        if is_scrubbed_secret_or_injection_env(
            key, extra_denylist_globs=extra_denylist_globs
        ):
            continue
        matched = (key.upper() in allowed_ci) if ci else (key in allowed_exact)
        if not matched:
            if ci:
                key_u = key.upper()
                matched = any(
                    fnmatch.fnmatchcase(key_u, pat.upper())
                    for pat in extra_passthrough_globs
                )
            else:
                matched = any(
                    fnmatch.fnmatchcase(key, pat) for pat in extra_passthrough_globs
                )
        if matched:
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


def _tokens_hit_one_way_door_or_dangerous_flag(tokens: Sequence[str]) -> bool:
    if not tokens:
        return True
    lowered = tuple(tok.lower() for tok in tokens)
    head_base = Path(lowered[0]).name
    normalized_head = (head_base, *lowered[1:])
    for blocked in _ONE_WAY_DOOR_PREFIXES:
        if len(normalized_head) >= len(blocked) and normalized_head[: len(blocked)] == blocked:
            return True
    for tok in lowered[1:]:
        if tok == "~" or tok.startswith("~/"):
            return True
        flag_name = tok.split("=", 1)[0]
        if flag_name in _DANGEROUS_ALLOWLIST_FLAGS:
            return True
        if head_base in _DASH_C_EXEC_COMMANDS and flag_name in {"-c", "--config"}:
            return True
        # Catch attached short-flag payloads (-o/tmp/x, -e..., -i.bak, -c...) and
        # clustered short flags (-rf, -vf) that bypass exact flag_name matching.
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            short_body = tok[1:]
            if short_body[0] in {"o", "e", "i"} or "f" in short_body:
                return True
            if head_base in _DASH_C_EXEC_COMMANDS and "c" in short_body:
                return True
    return False


def _strip_outer_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {'"', "'"}:
        return token[1:-1]
    return token


def parse_allowlisted_argv(
    command: str,
    allowlist: Sequence[str | Sequence[str]] | None,
    *,
    posix: bool = True,
) -> tuple[str, ...] | None:
    """Return parsed argv iff ``command`` safely matches a reviewed prefix rule."""
    if not isinstance(command, str) or not command.strip():
        return None
    prefixes = normalize_prefix_allowlist(allowlist)
    if not prefixes:
        return None
    if _SHELL_META_RE.search(command):
        return None
    if not posix and "\\" in command:
        # Reject ambiguous Windows/PowerShell escape differentials.
        return None
    try:
        tokens = shlex.split(command, posix=posix)
    except ValueError:
        return None
    if not posix:
        tokens = [_strip_outer_quotes(tok) for tok in tokens]
    if not tokens or _tokens_hit_one_way_door_or_dangerous_flag(tokens):
        return None
    for prefix in prefixes:
        if len(tokens) >= len(prefix) and tuple(tokens[: len(prefix)]) == prefix:
            return tuple(tokens)
    return None


def command_matches_prefix_allowlist(
    command: str,
    allowlist: Sequence[str | Sequence[str]] | None,
    *,
    posix: bool = True,
) -> bool:
    """Return True iff ``command`` is a single safe command matching a reviewed prefix."""
    return parse_allowlisted_argv(command, allowlist, posix=posix) is not None


@dataclass(frozen=True, slots=True)
class RawShellHostConfig:
    """Host-mode raw shell ergonomics settings parsed from ``[tools.raw_shell]``."""

    include_dev_toolchains: bool = True
    env_passthrough: tuple[str, ...] = ()
    env_denylist: tuple[str, ...] = ()
    prefix_allowlist: tuple[tuple[str, ...], ...] = ()
    max_timeout_seconds: float = 300.0
    pty_enabled: bool = False
    background_processes_enabled: bool = True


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
    bg_enabled = bool(raw_section.get("background_processes_enabled", True))
    return RawShellHostConfig(
        include_dev_toolchains=include_dev,
        env_passthrough=passthrough,
        env_denylist=denylist,
        prefix_allowlist=prefixes,
        max_timeout_seconds=max_timeout,
        pty_enabled=pty_enabled,
        background_processes_enabled=bg_enabled,
    )


def load_raw_shell_host_config_from_app_config(
    app_config: Mapping[str, Any] | None,
) -> RawShellHostConfig:
    """Extract ``[tools.raw_shell]`` from either normalized or raw ``app_config``."""
    if not isinstance(app_config, Mapping):
        return RawShellHostConfig()
    tools_section = app_config.get("tools")
    if isinstance(tools_section, Mapping):
        raw_shell = tools_section.get("raw_shell")
        if isinstance(raw_shell, Mapping):
            return parse_raw_shell_host_config(raw_shell)
    raw_cfg = app_config.get("COMPREHENSIVE_CONFIG_RAW")
    if isinstance(raw_cfg, Mapping):
        raw_tools = raw_cfg.get("tools")
        if isinstance(raw_tools, Mapping):
            raw_shell = raw_tools.get("raw_shell")
            if isinstance(raw_shell, Mapping):
                return parse_raw_shell_host_config(raw_shell)
    return RawShellHostConfig()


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
    cancelled: bool = False


def _run_win32_conpty_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    deadline: float,
    resolved_env: dict[str, str],
    max_output_bytes: int,
    started: float,
    cancel_event: threading.Event | None = None,
) -> PtyCommandResult | None:
    """Run ``argv`` attached to a Windows 10+ ConPTY via ``CreatePseudoConsole``.

    Returns ``None`` if ``CreatePseudoConsole`` is unavailable on this Windows build
    so the caller can fall back to pipe-based contained execution.
    """
    import ctypes
    from ctypes import wintypes

    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_dll_cls is None:
        return None
    try:
        kernel32 = win_dll_cls("kernel32", use_last_error=True)
    except OSError:
        return None
    if not hasattr(kernel32, "CreatePseudoConsole"):
        return None

    class COORD(ctypes.Structure):
        _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

    kernel32.CreatePipe.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.CreatePipe.restype = wintypes.BOOL
    kernel32.CreatePseudoConsole.argtypes = [
        COORD,
        wintypes.HANDLE,
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    kernel32.CreatePseudoConsole.restype = ctypes.c_long
    kernel32.ClosePseudoConsole.argtypes = [ctypes.c_void_p]
    kernel32.ClosePseudoConsole.restype = None
    kernel32.InitializeProcThreadAttributeList.argtypes = [
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel32.UpdateProcThreadAttribute.argtypes = [
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.c_size_t,
        wintypes.LPVOID,
        ctypes.c_size_t,
        wintypes.LPVOID,
        wintypes.LPVOID,
    ]
    kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel32.DeleteProcThreadAttributeList.argtypes = [wintypes.LPVOID]
    kernel32.DeleteProcThreadAttributeList.restype = None
    kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.BOOL,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.LPCWSTR,
        wintypes.LPVOID,
        wintypes.LPVOID,
    ]
    kernel32.CreateProcessW.restype = wintypes.BOOL
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", STARTUPINFOW),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    CREATE_UNICODE_ENVIRONMENT = 0x00000400
    CREATE_SUSPENDED = 0x00000004
    PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE = 0x00020016
    WAIT_TIMEOUT = 0x00000102
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    in_read = wintypes.HANDLE()
    in_write = wintypes.HANDLE()
    out_read = wintypes.HANDLE()
    out_write = wintypes.HANDLE()
    hpc = ctypes.c_void_p()
    job_handle = wintypes.HANDLE()
    attr_buf = None
    attr_initialized = False
    pi = PROCESS_INFORMATION()
    process_created = False
    completed = False

    try:
        if not kernel32.CreatePipe(ctypes.byref(in_read), ctypes.byref(in_write), None, 0):
            return None
        if not kernel32.CreatePipe(ctypes.byref(out_read), ctypes.byref(out_write), None, 0):
            return None
        hr = kernel32.CreatePseudoConsole(
            COORD(120, 40), in_read, out_write, 0, ctypes.byref(hpc)
        )
        if hr != 0:
            return None
        kernel32.CloseHandle(in_read)
        in_read = wintypes.HANDLE()
        kernel32.CloseHandle(out_write)
        out_write = wintypes.HANDLE()

        size = ctypes.c_size_t(0)
        kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attr_buf = ctypes.create_string_buffer(size.value)
        if not kernel32.InitializeProcThreadAttributeList(
            attr_buf, 1, 0, ctypes.byref(size)
        ):
            return None
        attr_initialized = True
        if not kernel32.UpdateProcThreadAttribute(
            attr_buf,
            0,
            PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
            hpc,
            ctypes.sizeof(ctypes.c_void_p),
            None,
            None,
        ):
            return None

        si_ex = STARTUPINFOEXW()
        si_ex.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
        si_ex.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)
        cmd_line = subprocess.list2cmdline(list(argv))
        env_block = "\0".join(f"{k}={v}" for k, v in resolved_env.items()) + "\0\0"
        env_buf = ctypes.create_unicode_buffer(env_block)
        created = kernel32.CreateProcessW(
            None,
            ctypes.create_unicode_buffer(cmd_line),
            None,
            None,
            False,
            EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED,
            env_buf,
            str(cwd),
            ctypes.byref(si_ex),
            ctypes.byref(pi),
        )
        if not created:
            return None
        process_created = True

        # Assign ConPTY process to a Kill-on-Close Job Object before resuming so
        # timeout/cancel/teardown terminates the entire descendant process tree.
        raw_job = kernel32.CreateJobObjectW(None, None)
        job_handle = wintypes.HANDLE(raw_job or 0)
        if job_handle.value:
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            kernel32.SetInformationJobObject(
                job_handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            kernel32.AssignProcessToJobObject(job_handle, pi.hProcess)
        kernel32.ResumeThread(pi.hThread)

        chunks: list[bytes] = []
        total_bytes = 0
        truncated = False

        def _drain_conpty() -> None:
            nonlocal total_bytes, truncated
            read_buf = ctypes.create_string_buffer(4096)
            bytes_read = wintypes.DWORD(0)
            while True:
                ok = kernel32.ReadFile(
                    out_read, read_buf, 4096, ctypes.byref(bytes_read), None
                )
                if not ok or bytes_read.value == 0:
                    break
                data = read_buf.raw[: bytes_read.value]
                if total_bytes < max_output_bytes:
                    keep = data[: max_output_bytes - total_bytes]
                    chunks.append(keep)
                    if len(keep) < len(data):
                        truncated = True
                else:
                    truncated = True
                total_bytes += len(data)

        reader = threading.Thread(target=_drain_conpty, daemon=True)
        reader.start()

        timed_out = False
        cancelled = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            slice_ms = max(10, min(50, int(remaining * 1000)))
            wait_res = kernel32.WaitForSingleObject(pi.hProcess, slice_ms)
            if wait_res != WAIT_TIMEOUT:
                break

        if timed_out or cancelled:
            if job_handle.value:
                kernel32.TerminateJobObject(job_handle, 1)
            else:
                kernel32.TerminateProcess(pi.hProcess, 1)
            kernel32.WaitForSingleObject(pi.hProcess, 2000)

        exit_code_dw = wintypes.DWORD(0)
        kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code_dw))
        if hpc.value:
            kernel32.ClosePseudoConsole(hpc)
            hpc = ctypes.c_void_p()
        reader.join(timeout=1.5)
        completed = True
        output_text = b"".join(chunks).decode("utf-8", errors="replace")
        return PtyCommandResult(
            output=output_text,
            exit_code=None if (timed_out or cancelled) else int(exit_code_dw.value),
            timed_out=timed_out,
            truncated=truncated,
            elapsed_seconds=time.monotonic() - started,
            cleanup_proven=not reader.is_alive(),
            cancelled=cancelled,
        )
    except Exception:
        if process_created:
            # Never return None after CreateProcessW succeeded (would double-execute via fallback).
            return PtyCommandResult(
                output="",
                exit_code=None,
                timed_out=False,
                truncated=False,
                elapsed_seconds=time.monotonic() - started,
                cleanup_proven=False,
                cancelled=bool(cancel_event is not None and cancel_event.is_set()),
            )
        return None
    finally:
        if process_created and not completed:
            try:
                if job_handle.value:
                    kernel32.TerminateJobObject(job_handle, 1)
                elif pi.hProcess:
                    kernel32.TerminateProcess(pi.hProcess, 1)
                if pi.hProcess:
                    kernel32.WaitForSingleObject(pi.hProcess, 1000)
            except Exception:
                pass
        if hpc.value:
            try:
                kernel32.ClosePseudoConsole(hpc)
            except Exception:
                pass
        if attr_initialized and attr_buf is not None:
            try:
                kernel32.DeleteProcThreadAttributeList(attr_buf)
            except Exception:
                pass
        for handle in (
            job_handle,
            pi.hThread,
            pi.hProcess,
            in_read,
            in_write,
            out_read,
            out_write,
        ):
            if handle and getattr(handle, "value", handle):
                try:
                    kernel32.CloseHandle(handle)
                except Exception:
                    pass


def run_pty_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float = 30.0,
    env: Mapping[str, str] | None = None,
    max_output_bytes: int = 64 * 1024,
    cancel_event: threading.Event | None = None,
) -> PtyCommandResult:
    """Run ``argv`` attached to a PTY on POSIX or ConPTY on Windows 10+."""
    started = time.monotonic()
    if cancel_event is not None and cancel_event.is_set():
        return PtyCommandResult(
            output="",
            exit_code=None,
            timed_out=False,
            truncated=False,
            elapsed_seconds=0.0,
            cleanup_proven=True,
            cancelled=True,
        )
    resolved_env = (
        dict(env) if env is not None else build_host_dev_environment()
    )
    deadline = started + max(0.05, float(timeout_seconds))

    if sys.platform == "win32":
        conpty_result = _run_win32_conpty_command(
            argv,
            cwd=cwd,
            deadline=deadline,
            resolved_env=resolved_env,
            max_output_bytes=max_output_bytes,
            started=started,
            cancel_event=cancel_event,
        )
        if conpty_result is not None:
            return conpty_result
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
        cancelled = False
        raw_out = b""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                tree.terminate(grace_seconds=0.5)
                try:
                    raw_out, _ = proc.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    raw_out = b""
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                tree.terminate(grace_seconds=0.5)
                try:
                    raw_out, _ = proc.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    raw_out = b""
                break
            try:
                raw_out, _ = proc.communicate(timeout=min(0.05, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        cleanup = tree.cleanup_proven()
        raw_bytes = raw_out or b""
        truncated = len(raw_bytes) > max_output_bytes
        text = raw_bytes[:max_output_bytes].decode("utf-8", errors="replace")
        return PtyCommandResult(
            output=text,
            exit_code=None if (timed_out or cancelled) else proc.returncode,
            timed_out=timed_out,
            truncated=truncated,
            elapsed_seconds=time.monotonic() - started,
            cleanup_proven=cleanup,
            cancelled=cancelled,
        )

    import pty

    master_fd, slave_fd = pty.openpty()
    tree: _SubprocessTreeHandle | None = None
    proc_posix: subprocess.Popen[bytes] | None = None
    chunks: list[bytes] = []
    total_bytes = 0
    truncated = False
    timed_out = False
    cancelled = False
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
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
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

        if timed_out or cancelled:
            tree.terminate(grace_seconds=0.5)
        try:
            proc_posix.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            tree.terminate(grace_seconds=0.2)
            proc_posix.wait(timeout=1.0)
    finally:
        if proc_posix is not None and proc_posix.poll() is None:
            try:
                if tree is not None:
                    tree.terminate(grace_seconds=0.2)
                else:
                    proc_posix.kill()
            except Exception:
                try:
                    proc_posix.kill()
                except Exception:
                    pass
            try:
                proc_posix.wait(timeout=1.0)
            except Exception:
                pass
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
        exit_code=None if (timed_out or cancelled or proc_posix is None) else proc_posix.returncode,
        timed_out=timed_out,
        truncated=truncated,
        elapsed_seconds=time.monotonic() - started,
        cleanup_proven=tree.cleanup_proven() if tree is not None else False,
        cancelled=cancelled,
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
        self._reserved_slots = 0

    def start(
        self,
        argv: Sequence[str],
        *,
        command: str,
        cwd: Path,
        env: Mapping[str, str] | None = None,
    ) -> str:
        with self._lock:
            # Prune exited handles only if registry grew beyond 4x max_processes.
            if len(self._processes) >= self._max_processes * 4:
                stale_ids = [
                    pid
                    for pid, item in self._processes.items()
                    if item.proc.poll() is not None
                ]
                for stale in stale_ids:
                    self._processes.pop(stale, None)
            live = sum(
                1 for item in self._processes.values() if item.proc.poll() is None
            )
            if live + self._reserved_slots >= self._max_processes:
                raise RuntimeError(
                    f"Maximum concurrent background shell processes ({self._max_processes}) reached."
                )
            self._reserved_slots += 1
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
        try:
            proc = subprocess.Popen(list(argv), **popen_kwargs)
            tree = _SubprocessTreeHandle(proc)
            managed = _ManagedBackgroundProcess(
                proc_id=proc_id,
                command=command,
                proc=proc,
                tree=tree,
                max_buffer_bytes=self._max_buffer_bytes,
            )
        except BaseException:
            with self._lock:
                self._reserved_slots = max(0, self._reserved_slots - 1)
            raise
        with self._lock:
            self._reserved_slots = max(0, self._reserved_slots - 1)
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
