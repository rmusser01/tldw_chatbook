"""Bounded, explicit llama.cpp capability checks."""

from __future__ import annotations

import os
import re
import selectors
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from .llamacpp_fit import (
    FIT_CONTEXT_FLAGS,
    FIT_MODE_FLAGS,
    FIT_OPTION_NAMES,
    FIT_TARGET_FLAGS,
    FitCapability,
    reviewed_metal_devices,
)
from .llamacpp_profiles import TUNING_OPTION_NAMES
from .llamacpp_runtimes import (
    RuntimeRef,
    RuntimeRegistryError,
    RuntimeRepository,
    RuntimeUse,
)

_PROBE_SECONDS = 5.0
_TOTAL_SECONDS = 20.0
_CLEANUP_SECONDS = 1.0
_OUTPUT_BYTES = 64 * 1024
_VERSION = re.compile(
    r"^version:[ \t]*([0-9]{1,12})(?: \(([a-fA-F0-9]{7,64})\))?$", re.M
)
_PACKAGE_VERSION = re.compile(
    r"^version:[ \t]*[0-9]{1,12}(?:\.[0-9]{1,12}){1,3}(?:-dev)? "
    r"\(build ([0-9]{1,12}), commit ([a-fA-F0-9]{7,64})\)$",
    re.M,
)
_FLAG = re.compile(rb"--?[A-Za-z0-9][A-Za-z0-9_-]{0,61}(?=,|[ \t]|$)")
_HELP_HEADER = re.compile(rb"^(?:---+ common params ---+|usage:)", re.I)
_HELP_SECTION = re.compile(rb"^---+ [a-zA-Z ]+ ---+$")
_FLASH_MODES = re.compile(rb"^[ \t]+(?:\[on\|off\|auto\]|\{on,off,auto\})(?=[ \t]|$)")
_MAX_OPTIONS = 256
DEVICE_OPTIONS = ("--device", "-dev")
_LIST_DEVICES = "--list-devices"
_PRIORITY_FLAGS = (
    TUNING_OPTION_NAMES
    | FIT_OPTION_NAMES
    | {
        *DEVICE_OPTIONS,
        _LIST_DEVICES,
        "--help",
    }
)
_FIT_VALUE_FORMS = {
    FIT_MODE_FLAGS: re.compile(rb"^[ \t]+(?:\[on\|off\]|\{on,off\})(?=[ \t]|$)"),
    FIT_TARGET_FLAGS: re.compile(rb"^[ \t]+MiB(?:0,MiB1,MiB2,\.\.\.)?(?=[ \t]|$)"),
    FIT_CONTEXT_FLAGS: re.compile(rb"^[ \t]+N(?=[ \t]|$)"),
}
_FIT_CHANGED = "The fit options could not be verified. Check the executable again."
_DEVICE = re.compile(
    rb"^[ \t]+((?:CUDA|HIP|ROCm|Vulkan|SYCL|OpenCL|Metal|MTL|MUSA|CANN|OpenVINO)"
    rb"[0-9]{0,4}|BLAS):[ \t]"
)
_DEVICE_HEADER = b"Available devices:"
_DEVICE_CHANGED = (
    "The selected device could not be verified. Check the executable again "
    "or choose Runtime default for the device."
)


@dataclass(frozen=True)
class ProbeEvidence:
    """Safe facts for one exact generation, or unknown for each missing check."""

    ref: RuntimeRef
    build: str | None = None
    flags: tuple[str, ...] | None = None
    devices: tuple[str, ...] | None = field(default=None, repr=False)
    cancelled: bool = False
    flags_complete: bool = False
    flash_attention_values: bool | None = None
    fit: FitCapability | None = None


def _drain(
    child: subprocess.Popen,
    cancel: Event,
    deadline: float,
) -> tuple[bytes, bytes] | None:
    assert child.stdout is not None and child.stderr is not None
    with selectors.DefaultSelector() as selector:
        for stream in (child.stdout, child.stderr):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, bytearray())
        buffers = [key.data for key in selector.get_map().values()]
        while selector.get_map() or child.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or cancel.is_set():
                return None
            if not selector.get_map():
                cancel.wait(min(remaining, 0.05))
                continue
            for key, _ in selector.select(min(remaining, 0.05)):
                try:
                    chunk = os.read(key.fd, 8192)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(key.fd)
                elif len(key.data) + len(chunk) > _OUTPUT_BYTES:
                    return None
                else:
                    key.data.extend(chunk)
    return (bytes(buffers[0]), bytes(buffers[1])) if child.returncode == 0 else None


def _run_check(
    use: RuntimeUse, arg: str, cwd: Path, cancel: Event, overall_deadline: float
) -> tuple[bytes, bytes] | None:
    if cancel.is_set():
        return None
    deadline = min(
        time.monotonic() + _PROBE_SECONDS, overall_deadline - _CLEANUP_SECONDS
    )
    use.prepare_spawn()
    if cancel.is_set() or time.monotonic() >= deadline:
        return None
    try:
        child = subprocess.Popen(  # noqa: S603 - explicitly chosen executable and fixed argv
            [str(use.executable), arg],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={"PATH": os.defpath, "LANG": "C", "LC_ALL": "C", "TMPDIR": str(cwd)},
            start_new_session=True,
            umask=0o077,
        )
    except OSError:
        return None
    try:
        use.record_child(child.pid)
        try:
            output = _drain(child, cancel, deadline)
        except OSError:
            output = None
    finally:
        if child.returncode is None:
            # Signal before reaping, including when the exited leader's
            # descendants still have its pipes open.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except OSError:
                with suppress(OSError):
                    child.kill()
            with suppress(OSError, subprocess.TimeoutExpired):
                child.wait(timeout=_CLEANUP_SECONDS)
        for stream in (child.stdout, child.stderr):
            if stream is not None:
                with suppress(OSError):
                    stream.close()
    if child.poll() is None or not use.child_group_gone():
        return None
    return output


def _version(output: tuple[bytes, bytes] | None) -> str | None:
    if output is None:
        return None
    text = b"\n".join(output).decode("utf-8", errors="replace")
    observed = {*_VERSION.findall(text), *_PACKAGE_VERSION.findall(text)}
    if len(observed) != 1:
        return None
    build, commit = observed.pop()
    return f"b{build} ({commit.lower()})" if commit else f"b{build}"


def _help_lines(output: tuple[bytes, bytes] | None) -> tuple[bytes, ...]:
    if output is None:
        return ()
    listings = []
    for stream in output:
        lines = stream.splitlines()
        for index, line in enumerate(lines):
            if _HELP_HEADER.match(line):
                listings.append((index, lines))
                break
    if len(listings) != 1:
        return ()
    start, lines = listings[0]
    body = tuple(lines[start + 1 :])
    return () if any(_HELP_HEADER.match(line) for line in body) else body


def _help_options(
    lines: tuple[bytes, ...],
) -> Iterator[tuple[tuple[str, ...], bytes | None]]:
    """Yield declared aliases and their argument column, excluding prose."""
    for line in lines:
        if _HELP_SECTION.fullmatch(line) or not line.startswith(b"-"):
            continue
        aliases = []
        tail = line
        while match := _FLAG.match(tail):
            aliases.append(match[0].decode("ascii"))
            tail = tail[match.end() :]
            if not tail.startswith(b","):
                yield tuple(aliases), tail
                break
            tail = tail[1:].lstrip()
        else:
            yield tuple(aliases), None


def _help_flags(
    output: tuple[bytes, bytes] | None,
) -> tuple[tuple[str, ...] | None, bool, bool | None]:
    flags: set[str] = set()
    priority: set[str] = set()
    complete = True
    flash_attention_forms: set[bool | None] = set()
    for aliases, argument in _help_options(_help_lines(output)):
        for flag in aliases:
            if flag in _PRIORITY_FLAGS:
                priority.add(flag)
            elif len(flags) < _MAX_OPTIONS:
                flags.add(flag)
            elif flag not in flags:
                complete = False
        if argument is None:
            complete = False
        elif {"-fa", "--flash-attn"}.intersection(aliases):
            if _FLASH_MODES.match(argument):
                flash_attention_forms.add(True)
            elif not argument or argument.startswith((b"  ", b"\t")):
                flash_attention_forms.add(False)
            else:
                flash_attention_forms.add(None)
    if "--help" not in priority:
        return None, False, None
    remaining = _MAX_OPTIONS - len(priority)
    return (
        tuple(sorted(priority | set(sorted(flags)[:remaining]))),
        complete and len(flags) <= remaining,
        flash_attention_forms.pop() if len(flash_attention_forms) == 1 else None,
    )


def _fit_capability(
    output: tuple[bytes, bytes] | None,
    ref: RuntimeRef,
    build: str,
    devices: tuple[str, ...] | None,
) -> FitCapability | None:
    options = tuple(_help_options(_help_lines(output)))
    if not any("--help" in aliases and tail is not None for aliases, tail in options):
        return None
    supported = {}
    for names, pattern in _FIT_VALUE_FORMS.items():
        matching = [
            (aliases, tail)
            for aliases, tail in options
            if set(names).intersection(aliases)
        ]
        if matching and all(
            tail is not None and pattern.match(tail) for _, tail in matching
        ):
            supported[names] = next(
                name
                for name in names
                if any(name in aliases for aliases, _ in matching)
            )
    mode_flag = supported.get(FIT_MODE_FLAGS)
    return (
        FitCapability(
            ref,
            build,
            mode_flag,
            supported.get(FIT_TARGET_FLAGS),
            supported.get(FIT_CONTEXT_FLAGS),
            reviewed_metal_devices(devices),
        )
        if mode_flag is not None
        else None
    )


def verify_runtime_fit(
    use: RuntimeUse, capability: FitCapability, cancel: Event
) -> None:
    """Recheck the captured argument forms on the exact process launch lease."""
    if use.ref != capability.ref:
        raise RuntimeRegistryError(_FIT_CHANGED)
    deadline = time.monotonic() + _PROBE_SECONDS + _CLEANUP_SECONDS
    try:
        with tempfile.TemporaryDirectory(prefix="llamacpp-probe-") as directory:
            output = _run_check(use, "--help", Path(directory), cancel, deadline)
    except OSError:
        raise RuntimeRegistryError(_FIT_CHANGED) from None
    if cancel.is_set():
        return
    current = _fit_capability(
        output, use.ref, capability.build, capability.metal_devices
    )
    if current != capability:
        raise RuntimeRegistryError(_FIT_CHANGED)


def _devices(output: tuple[bytes, bytes] | None) -> tuple[str, ...] | None:
    if output is None:
        return None
    listings = []
    for stream in output:
        lines = stream.splitlines()
        for index, line in enumerate(lines):
            if line == _DEVICE_HEADER:
                listings.append(lines[index + 1 :])
    if len(listings) != 1:
        return None
    devices = set()
    for line in listings[0]:
        if not line.startswith((b" ", b"\t")):
            break
        match = _DEVICE.match(line)
        if match:
            selector = match[1].decode("ascii")
            if selector in devices or len(devices) >= 32:
                return None
            devices.add(selector)
    return tuple(sorted(devices)) if devices else None


def verify_runtime_device(use: RuntimeUse, selector: str, cancel: Event) -> None:
    """Recheck an explicit device with the same bounded probe on the launch lease."""
    deadline = time.monotonic() + _PROBE_SECONDS + _CLEANUP_SECONDS
    try:
        with tempfile.TemporaryDirectory(prefix="llamacpp-probe-") as directory:
            devices = _devices(
                _run_check(use, _LIST_DEVICES, Path(directory), cancel, deadline)
            )
    except OSError:
        raise RuntimeRegistryError(_DEVICE_CHANGED) from None
    if cancel.is_set():
        return
    if selector not in (devices or ()):
        raise RuntimeRegistryError(_DEVICE_CHANGED)


def probe_runtime(
    repository: RuntimeRepository,
    ref: RuntimeRef,
    cancel: Event,
    *,
    expected_revision: int,
) -> ProbeEvidence:
    """Run three bounded, fixed checks and publish only safe current evidence."""
    if cancel.is_set():
        return ProbeEvidence(ref, cancelled=True)
    deadline = time.monotonic() + _TOTAL_SECONDS
    use = repository.resolve_for_launch(ref)
    try:
        with tempfile.TemporaryDirectory(prefix="llamacpp-probe-") as directory:
            cwd = Path(directory)
            build = _version(_run_check(use, "--version", cwd, cancel, deadline))
            flags = None
            flags_complete = False
            flash_attention_values = None
            devices = None
            help_output = None
            if build and use.child_group_gone() and not cancel.is_set():
                help_output = _run_check(use, "--help", cwd, cancel, deadline)
                flags, flags_complete, flash_attention_values = _help_flags(help_output)
            if flags and _LIST_DEVICES in flags and use.child_group_gone():
                devices = _devices(
                    _run_check(use, _LIST_DEVICES, cwd, cancel, deadline)
                )
            if cancel.is_set():
                return ProbeEvidence(ref, cancelled=True)
            if not use.child_group_gone():
                return ProbeEvidence(ref)
            repository.store_probe(
                use,
                build,
                flags,
                expected_revision=expected_revision,
                flags_complete=flags_complete,
                flash_attention_values=flash_attention_values,
            )
            return ProbeEvidence(
                ref,
                build,
                flags,
                devices,
                flags_complete=flags_complete,
                flash_attention_values=flash_attention_values,
                fit=_fit_capability(help_output, ref, build, devices)
                if build
                else None,
            )
    except OSError:
        raise RuntimeRegistryError("The executable check could not finish.") from None
    finally:
        use.close()
