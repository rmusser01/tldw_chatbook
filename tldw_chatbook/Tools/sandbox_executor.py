"""Workspace-bound Docker/Podman and native OS sandbox execution tiers (TASK-48306, ADR-426)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Literal

from tldw_chatbook.Tools.raw_cli_executor import (
    RawCliRequest,
    RawCliResult,
    RawCliStreamEvent,
)
from tldw_chatbook.Utils.process_tree import (
    JobResourceLimits,
    spawn_contained_subprocess,
    windows_job_object_available,
)

SandboxBackendKind = Literal[
    "docker",
    "podman",
    "seatbelt",
    "bwrap",
    "windows_restricted",
]


class SandboxUnavailableError(RuntimeError):
    """Raised when a requested sandbox backend fails preflight (never falls back to host)."""


class ReviewBoundaryQuotaError(ValueError):
    """Raised when review-check sources exceed aggregate byte or file quotas."""


@dataclass(frozen=True, slots=True)
class WorkspaceMountSpec:
    """One admitted workspace root bind-mounted into a sandbox."""

    host_path: Path
    container_path: str = "/workspace"
    read_only: bool = False
    excluded_relpaths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SandboxPolicy:
    """Workspace-scoped sandbox backend, resource limits, network, and approval posture."""

    backend: SandboxBackendKind
    image: str = "python:3.12-slim"
    mounts: tuple[WorkspaceMountSpec, ...] = ()
    scratch_dir: Path | None = None
    network_mode: str = "none"
    egress_proxy: str | None = None
    cpu_limit: float = 2.0
    memory_limit: str = "2g"
    pids_limit: int = 256
    tmpfs_size: str = "256m"
    sandbox_auto_allow: bool = False


@dataclass(frozen=True, slots=True)
class SandboxPreflightResult:
    """Truthful readiness probe result for one sandbox backend."""

    available: bool
    backend: SandboxBackendKind
    badge_label: str
    executable: str | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ReviewBoundaryLease:
    """Quota-enforced disposable directory for ADR-281 code-review checks."""

    root: Path
    release: Callable[[], bool]


def _sanitize_relpath(relpath: str) -> str:
    cleaned = relpath.strip().replace("\\", "/").lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise ValueError(f"Invalid exclusion/source relative path: {relpath!r}")
    return cleaned


def _parse_memory_bytes(spec: str) -> int:
    match = re.fullmatch(r"\s*(\d+)\s*([kmgKMG]?)[bB]?\s*", str(spec or ""))
    if not match:
        return 2 * 1024 * 1024 * 1024
    val = int(match.group(1))
    unit = match.group(2).lower()
    mult = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3}[unit]
    return max(64 * 1024 * 1024, val * mult)


def build_container_run_argv(
    policy: SandboxPolicy,
    command_argv: Sequence[str],
    *,
    executable: str | None = None,
    workdir: str = "/workspace",
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Build hardened ``docker`` / ``podman`` run argv honoring roots, exclusions, and limits."""
    if policy.backend not in ("docker", "podman"):
        raise ValueError(f"Expected container backend, got {policy.backend!r}")
    if not command_argv:
        raise ValueError("command_argv must be non-empty")

    binary = executable or policy.backend
    argv: list[str] = [
        binary,
        "run",
        "--rm",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--cpus={max(0.25, float(policy.cpu_limit))}",
        f"--memory={policy.memory_limit}",
        f"--pids-limit={max(16, int(policy.pids_limit))}",
        f"--tmpfs=/tmp:rw,noexec,nosuid,size={policy.tmpfs_size}",
        f"--network={policy.network_mode or 'none'}",
        "-w",
        workdir,
    ]
    for mount in policy.mounts:
        host_resolved = Path(mount.host_path).resolve()
        host_abs = str(host_resolved)
        mode = "ro" if mount.read_only else "rw"
        argv.extend(["-v", f"{host_abs}:{mount.container_path}:{mode}"])
        for rel in mount.excluded_relpaths:
            safe_rel = _sanitize_relpath(rel)
            dest = f"{mount.container_path.rstrip('/')}/{safe_rel}"
            excluded_host = host_resolved / safe_rel
            if mount.read_only and not excluded_host.exists() and not excluded_host.is_symlink():
                # Read-only mount cannot accept synthetic mountpoints for absent paths.
                continue
            if excluded_host.is_dir():
                argv.extend(
                    [
                        "--mount",
                        f"type=tmpfs,destination={dest},readonly,tmpfs-size=1m",
                    ]
                )
            else:
                # Regular files (e.g. .env) cannot host a tmpfs mount; bind-mask /dev/null.
                argv.extend(["-v", f"/dev/null:{dest}:ro"])
    if policy.scratch_dir is not None:
        argv.extend(["-v", f"{Path(policy.scratch_dir).resolve()}:/scratch:rw"])
    if policy.egress_proxy:
        argv.extend(
            [
                "-e",
                f"HTTP_PROXY={policy.egress_proxy}",
                "-e",
                f"HTTPS_PROXY={policy.egress_proxy}",
            ]
        )
    if env:
        for key, value in sorted(env.items()):
            argv.extend(["-e", f"{key}={value}"])
    argv.append(policy.image)
    argv.extend(command_argv)
    return tuple(argv)


def _sb_escape_raw(path_str: str) -> str:
    if any(ch in path_str for ch in ("\n", "\r", "\0")):
        raise ValueError(f"Seatbelt path contains control characters: {path_str!r}")
    return path_str.replace("\\", "\\\\").replace('"', '\\"')


def _sb_escape(path: Path) -> str:
    return _sb_escape_raw(str(path.resolve()))


def build_seatbelt_profile(policy: SandboxPolicy) -> str:
    """Build a macOS Seatbelt (``sandbox-exec``) profile confining writes and exclusions."""
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow file-read*)",
        "(deny file-write*)",
        '(allow file-write* (subpath "/dev/null") (subpath "/private/tmp") (subpath "/tmp"))',
    ]
    for mount in policy.mounts:
        root_resolved = Path(mount.host_path).resolve()
        escaped_root = _sb_escape_raw(str(root_resolved))
        if not mount.read_only:
            lines.append(f'(allow file-write* (subpath "{escaped_root}"))')
        for rel in mount.excluded_relpaths:
            safe_rel = _sanitize_relpath(rel)
            # Do NOT resolve leaf symlinks so symlinked exclusions remain denied at their repo path.
            excluded_lexical = _sb_escape_raw(str(root_resolved / safe_rel))
            lines.append(
                f'(deny file-read* file-write* (subpath "{excluded_lexical}"))'
            )
    if policy.scratch_dir is not None:
        lines.append(f'(allow file-write* (subpath "{_sb_escape(policy.scratch_dir)}"))')
    # Place $HOME sensitive credential denies AFTER all allow rules (Seatbelt is last-match-wins).
    try:
        home_resolved = Path.home().resolve()
        for sensitive_rel in (".ssh", ".aws", ".gnupg", ".kube", ".config/tldw_cli"):
            sens = _sb_escape_raw(str(home_resolved / sensitive_rel))
            lines.append(f'(deny file-read* file-write* (subpath "{sens}"))')
    except OSError:
        pass
    if (policy.network_mode or "none") == "none":
        lines.append("(deny network*)")
    else:
        lines.append("(allow network*)")
    return "\n".join(lines)


def build_seatbelt_argv(
    policy: SandboxPolicy,
    command_argv: Sequence[str],
    *,
    executable: str = "/usr/bin/sandbox-exec",
) -> tuple[str, ...]:
    """Build macOS ``sandbox-exec -p <profile>`` argv."""
    if not command_argv:
        raise ValueError("command_argv must be non-empty")
    return (executable, "-p", build_seatbelt_profile(policy), *command_argv)


def build_bwrap_argv(
    policy: SandboxPolicy,
    command_argv: Sequence[str],
    *,
    executable: str = "bwrap",
) -> tuple[str, ...]:
    """Build Linux Bubblewrap (``bwrap``) argv confining roots, exclusions, and network."""
    if not command_argv:
        raise ValueError("command_argv must be non-empty")
    argv: list[str] = [
        executable,
        "--unshare-all",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
        "--ro-bind",
        "/lib",
        "/lib",
        *(("--ro-bind", "/lib64", "/lib64") if Path("/lib64").exists() else ()),
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    if (policy.network_mode or "none") != "none":
        argv.append("--share-net")
    for mount in policy.mounts:
        host_resolved = Path(mount.host_path).resolve()
        host_abs = str(host_resolved)
        flag = "--ro-bind" if mount.read_only else "--bind"
        argv.extend([flag, host_abs, host_abs])
        for rel in mount.excluded_relpaths:
            safe_rel = _sanitize_relpath(rel)
            excluded_path = host_resolved / safe_rel
            if mount.read_only and not excluded_path.exists() and not excluded_path.is_symlink():
                continue
            excluded_abs = str(excluded_path)
            if excluded_path.is_dir():
                argv.extend(["--tmpfs", excluded_abs])
            else:
                argv.extend(["--ro-bind", "/dev/null", excluded_abs])
    if policy.scratch_dir is not None:
        scratch_abs = str(Path(policy.scratch_dir).resolve())
        argv.extend(["--bind", scratch_abs, scratch_abs])
    argv.append("--")
    argv.extend(command_argv)
    return tuple(argv)


def build_windows_sandbox_limits(policy: SandboxPolicy) -> JobResourceLimits:
    """Translate ``SandboxPolicy`` ceilings into Win32 Job Object resource limits."""
    return JobResourceLimits(
        max_memory_bytes=_parse_memory_bytes(policy.memory_limit),
        max_active_processes=max(8, int(policy.pids_limit)),
    )


def preflight_sandbox(
    policy: SandboxPolicy,
    *,
    executable_lookup: Callable[[str], str | None] = shutil.which,
    platform_name: str | None = None,
    probe_runner: Callable[[Sequence[str]], bool] | None = None,
    windows_job_probe: Callable[[], bool] = windows_job_object_available,
) -> SandboxPreflightResult:
    """Verify whether ``policy.backend`` is genuinely operational (never silently falls back)."""
    plat = sys.platform if platform_name is None else platform_name
    net_label = policy.network_mode or "none"

    if policy.backend in ("docker", "podman"):
        binary = executable_lookup(policy.backend)
        if not binary:
            return SandboxPreflightResult(
                available=False,
                backend=policy.backend,
                badge_label=f"Sandbox unavailable ({policy.backend})",
                reason=f"{policy.backend} binary not found on PATH",
            )
        if probe_runner is not None:
            ok = bool(probe_runner((binary, "info")))
        else:
            try:
                proc = subprocess.run(
                    [binary, "info"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
                ok = proc.returncode == 0
            except Exception:
                ok = False
        if not ok:
            return SandboxPreflightResult(
                available=False,
                backend=policy.backend,
                badge_label=f"Sandbox unavailable ({policy.backend})",
                executable=binary,
                reason=f"{policy.backend} daemon is not reachable",
            )
        label_name = "Docker" if policy.backend == "docker" else "Podman"
        return SandboxPreflightResult(
            available=True,
            backend=policy.backend,
            badge_label=f"Sandbox: {label_name} (network={net_label})",
            executable=binary,
        )

    if policy.backend == "seatbelt":
        if plat != "darwin":
            return SandboxPreflightResult(
                available=False,
                backend="seatbelt",
                badge_label="Sandbox unavailable (Seatbelt)",
                reason="Seatbelt requires macOS (darwin)",
            )
        binary = executable_lookup("sandbox-exec") or (
            "/usr/bin/sandbox-exec" if Path("/usr/bin/sandbox-exec").exists() else None
        )
        if not binary:
            return SandboxPreflightResult(
                available=False,
                backend="seatbelt",
                badge_label="Sandbox unavailable (Seatbelt)",
                reason="sandbox-exec binary not found",
            )
        return SandboxPreflightResult(
            available=True,
            backend="seatbelt",
            badge_label=f"Sandbox: Seatbelt (network={net_label})",
            executable=binary,
        )

    if policy.backend == "bwrap":
        if not plat.startswith("linux"):
            return SandboxPreflightResult(
                available=False,
                backend="bwrap",
                badge_label="Sandbox unavailable (bwrap)",
                reason="Bubblewrap (bwrap) requires Linux",
            )
        binary = executable_lookup("bwrap")
        if not binary:
            return SandboxPreflightResult(
                available=False,
                backend="bwrap",
                badge_label="Sandbox unavailable (bwrap)",
                reason="bwrap binary not found on PATH",
            )
        return SandboxPreflightResult(
            available=True,
            backend="bwrap",
            badge_label=f"Sandbox: bwrap (network={net_label})",
            executable=binary,
        )

    if policy.backend == "windows_restricted":
        if plat != "win32":
            return SandboxPreflightResult(
                available=False,
                backend="windows_restricted",
                badge_label="Sandbox unavailable (Win32)",
                reason="windows_restricted sandbox requires Windows",
            )
        if not windows_job_probe():
            return SandboxPreflightResult(
                available=False,
                backend="windows_restricted",
                badge_label="Sandbox unavailable (Win32)",
                reason="Win32 Job Object containment probe failed",
            )
        # Fail closed per ADR-426: Job Objects alone limit CPU/RAM/PIDs but do not
        # enforce AppContainer filesystem/network isolation; never claim verified
        # sandbox confinement or unlock sandbox_auto_allow until AppContainer DACLs land.
        return SandboxPreflightResult(
            available=False,
            backend="windows_restricted",
            badge_label="Sandbox unavailable (use Docker/Podman on Windows)",
            reason=(
                "windows_restricted lacks AppContainer filesystem/network confinement; "
                "configure docker or podman for verified Windows sandboxing"
            ),
        )

    return SandboxPreflightResult(
        available=False,
        backend=policy.backend,
        badge_label="Sandbox unavailable",
        reason=f"Unsupported sandbox backend: {policy.backend!r}",
    )


def allows_auto_approval(
    preflight: SandboxPreflightResult, policy: SandboxPolicy
) -> bool:
    """Return True only when sandbox_auto_allow is opted in AND verified FS/net sandbox passed."""
    return bool(
        policy.sandbox_auto_allow
        and preflight.available
        and preflight.backend != "windows_restricted"
    )


class SandboxExecutor:
    """Fail-closed sandboxed executor implementing ADR-281 ``reserve_review_boundary``."""

    def __init__(
        self,
        policy: SandboxPolicy,
        *,
        executable_lookup: Callable[[str], str | None] = shutil.which,
        platform_name: str | None = None,
        probe_runner: Callable[[Sequence[str]], bool] | None = None,
    ) -> None:
        self.policy = policy
        self._executable_lookup = executable_lookup
        self._platform_name = platform_name
        self._probe_runner = probe_runner

    def preflight(self) -> SandboxPreflightResult:
        return preflight_sandbox(
            self.policy,
            executable_lookup=self._executable_lookup,
            platform_name=self._platform_name,
            probe_runner=self._probe_runner,
        )

    def build_argv(
        self,
        command_argv: Sequence[str],
        *,
        workdir: str = "/workspace",
        env: Mapping[str, str] | None = None,
    ) -> tuple[SandboxPreflightResult, tuple[str, ...]]:
        """Preflight and build the sandboxed argv, raising ``SandboxUnavailableError`` on failure."""
        pf = self.preflight()
        if not pf.available:
            raise SandboxUnavailableError(
                f"Sandbox backend {self.policy.backend!r} unavailable ({pf.reason}); "
                "refusing silent fallback to host execution."
            )
        if self.policy.backend in ("docker", "podman"):
            return pf, build_container_run_argv(
                self.policy,
                command_argv,
                executable=pf.executable,
                workdir=workdir,
                env=env,
            )
        if self.policy.backend == "seatbelt":
            return pf, build_seatbelt_argv(
                self.policy,
                command_argv,
                executable=pf.executable or "/usr/bin/sandbox-exec",
            )
        if self.policy.backend == "bwrap":
            return pf, build_bwrap_argv(
                self.policy,
                command_argv,
                executable=pf.executable or "bwrap",
            )
        return pf, tuple(command_argv)

    def reserve_review_boundary(
        self,
        *,
        parent: Path,
        sources: Mapping[str, bytes],
        max_bytes: int,
        max_files: int,
    ) -> ReviewBoundaryLease:
        """Enforce aggregate byte/file quotas BEFORE materializing a disposable review directory (ADR-281)."""
        if len(sources) > max_files:
            raise ReviewBoundaryQuotaError(
                f"Review sources exceed max_files ({len(sources)} > {max_files})"
            )
        total_bytes = sum(len(body) for body in sources.values())
        if total_bytes > max_bytes:
            raise ReviewBoundaryQuotaError(
                f"Review sources exceed max_bytes ({total_bytes} > {max_bytes})"
            )
        validated: list[tuple[str, bytes]] = []
        for rel_name, body in sources.items():
            safe_rel = _sanitize_relpath(rel_name)
            validated.append((safe_rel, bytes(body)))

        parent_path = Path(parent)
        parent_path.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="tldw-review-sandbox-", dir=str(parent_path)))
        if os.name == "posix":
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
        try:
            root_resolved = root.resolve()
            for safe_rel, body in validated:
                dest = (root_resolved / safe_rel).resolve()
                if not dest.is_relative_to(root_resolved):
                    raise ReviewBoundaryQuotaError(
                        f"Review source escapes boundary: {safe_rel!r}"
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise

        released = False

        def release() -> bool:
            nonlocal released
            if released:
                return True
            try:
                if root.exists():
                    shutil.rmtree(root)
                released = not root.exists()
                return released
            except OSError:
                return False

        return ReviewBoundaryLease(root=root, release=release)

    def execute_command(
        self,
        request: RawCliRequest,
        command_argv: Sequence[str],
        *,
        max_output_bytes: int = 64 * 1024,
        on_event: Callable[[RawCliStreamEvent], None] | None = None,
    ) -> RawCliResult:
        """Run one sandboxed command under ``spawn_contained_subprocess`` with bounded stream readers."""
        started = time.monotonic()
        _pf, sandbox_argv = self.build_argv(command_argv)
        limits = (
            build_windows_sandbox_limits(self.policy)
            if self.policy.backend == "windows_restricted"
            else None
        )
        contained = spawn_contained_subprocess(
            sandbox_argv,
            cwd=request.initial_directory,
            resource_limits=limits,
        )

        out_buf = bytearray()
        err_buf = bytearray()
        out_trunc = [False]
        err_trunc = [False]

        def _drain(stream: Any, buf: bytearray, trunc_flag: list[bool], label: Literal["stdout", "stderr"]) -> None:
            if stream is None:
                return
            read_fn = getattr(stream, "read1", stream.read)
            total = 0
            try:
                while True:
                    chunk = read_fn(4096)
                    if not chunk:
                        break
                    total += len(chunk)
                    if len(buf) < max_output_bytes:
                        keep = chunk[: max_output_bytes - len(buf)]
                        buf.extend(keep)
                        if len(keep) < len(chunk):
                            trunc_flag[0] = True
                        if on_event is not None and keep:
                            on_event(
                                RawCliStreamEvent(
                                    stream=label,
                                    text=keep.decode("utf-8", errors="replace"),
                                    total_bytes=total,
                                    truncated=trunc_flag[0],
                                )
                            )
                    else:
                        trunc_flag[0] = True
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t_out = threading.Thread(
            target=_drain,
            args=(contained.process.stdout, out_buf, out_trunc, "stdout"),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain,
            args=(contained.process.stderr, err_buf, err_trunc, "stderr"),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            contained.process.wait(timeout=request.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            contained.terminate_and_prove_dead(term_timeout=0.5, kill_timeout=2.0)
        cleanup = contained.terminate_and_prove_dead(term_timeout=0.2, kill_timeout=1.0)
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)

        truncated = bool(out_trunc[0] or err_trunc[0])
        out_text = bytes(out_buf).decode("utf-8", errors="replace")
        err_text = bytes(err_buf).decode("utf-8", errors="replace")
        return RawCliResult(
            invocation_id=request.invocation_id,
            caller=request.caller,
            resolved_shell="bash" if os.name == "posix" else "powershell",
            initial_directory=request.initial_directory,
            elapsed_seconds=time.monotonic() - started,
            stdout_preview=out_text,
            stderr_preview=err_text,
            record_output=out_text + err_text,
            exit_code=None if timed_out else contained.process.returncode,
            terminal_state="timed_out" if timed_out else "exited",
            truncated=truncated,
            cleanup_proven=cleanup,
        )

    def execute(
        self,
        request: RawCliRequest,
        *,
        cancel_event: Any = None,
        on_event: Callable[[RawCliStreamEvent], None] | None = None,
        admit_worker: Any = None,
        required_output: Any = None,
        **kwargs: Any,
    ) -> RawCliResult:
        """``RawShellExecutor.execute``-compatible adapter routing through ``execute_command``."""
        del cancel_event, admit_worker, kwargs
        from tldw_chatbook.Tools.raw_cli_executor import resolve_shell_argv

        command_argv = request.direct_argv or resolve_shell_argv(
            request.shell, request.command
        )
        result = self.execute_command(request, command_argv, on_event=on_event)
        if required_output is not None:
            if result.stdout_preview:
                required_output.append("stdout", result.stdout_preview)
            if result.stderr_preview:
                required_output.append("stderr", result.stderr_preview)
            required_output.sealed = result.cleanup_proven
        return result


__all__ = [
    "ReviewBoundaryLease",
    "ReviewBoundaryQuotaError",
    "SandboxBackendKind",
    "SandboxExecutor",
    "SandboxPolicy",
    "SandboxPreflightResult",
    "SandboxUnavailableError",
    "WorkspaceMountSpec",
    "allows_auto_approval",
    "build_bwrap_argv",
    "build_container_run_argv",
    "build_seatbelt_argv",
    "build_seatbelt_profile",
    "build_windows_sandbox_limits",
    "preflight_sandbox",
]
