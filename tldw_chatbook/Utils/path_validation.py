"""
Path validation utilities to prevent directory traversal attacks.

This module provides functions to validate file paths and ensure they don't
escape allowed directories.
"""

import os
import stat
import sys
import time
import unicodedata
from pathlib import Path
from typing import Optional, Sequence, Union

# No module-scope loguru import: this module sits inside the pinned
# workspace worker's stdlib-only import closure (Phase 0c), so merely
# importing it must not pull loguru. Logging happens only on actual
# validation-failure paths, which fetch the logger where they write
# (``_logging_logger()``), never at a validator's first line: a successful
# validation in a fresh process must not load loguru either.


# Telemetry belongs to actual validation calls; pure recovery path parsing must
# not bootstrap config, optional engines or persistent metrics during discovery.
#
# The metrics module is looked up, never imported from here (TASK-40608,
# measured 2026-11-26). The application has loaded it long before its first
# validation, so it records as before. Two kinds of process have not, and
# record nothing: the remote worker bundle (Phase 1d: a bare interpreter with
# no ``tldw_chatbook`` package) and the local one-shot tool worker. That
# worker used to import the module on its first validation, with psutil and
# loguru behind it: 106 modules, most of the worker's time on every local tool
# call (a file read: about 10 ms of work behind roughly 90 ms of imports), for
# a metric nothing reads, because the process serves one request and exits.
_METRICS_MODULE = "tldw_chatbook.Metrics.metrics_logger"


def log_counter(
    name: str, value: int = 1, labels: Optional[dict[str, str]] = None
) -> None:
    """Record a counter metric, or do nothing where metrics are unavailable.

    Args:
        name: Metric name.
        value: Amount to add.
        labels: Optional metric labels.
    """
    emit = getattr(sys.modules.get(_METRICS_MODULE), "log_counter", None)
    if emit is not None:
        emit(name, value, labels)


def log_histogram(
    name: str, value: float, labels: Optional[dict[str, str]] = None
) -> None:
    """Record a histogram observation, or do nothing where metrics are unavailable.

    Args:
        name: Metric name.
        value: Observed value.
        labels: Optional metric labels.
    """
    emit = getattr(sys.modules.get(_METRICS_MODULE), "log_histogram", None)
    if emit is not None:
        emit(name, value, labels)


class _NoOpLogger:
    """Silent stand-in for loguru's logger where loguru is not installed.

    Only the methods called on ``logger`` in this module are defined. The
    remote worker bundle (Task 8) runs on a bare interpreter without
    loguru; validation diagnostics there are dropped rather than allowed
    to break ``validate_path``/``validate_path_simple``.
    """

    __slots__ = ()

    def debug(self, *_args, **_kwargs) -> None:
        return None

    def info(self, *_args, **_kwargs) -> None:
        return None

    def warning(self, *_args, **_kwargs) -> None:
        return None

    def error(self, *_args, **_kwargs) -> None:
        return None


def _logging_logger():
    """Return loguru's logger, or a silent no-op when loguru is absent.

    The import happens per call, never at module scope, and callers call
    this where they write a message. The ImportError fallback exists for
    the stdlib-only remote worker bundle (Phase 1d). In the parent, where
    loguru is an installed dependency, the return value is unchanged.
    """
    try:
        from loguru import logger
    except ImportError:
        return _NoOpLogger()
    return logger


def fold_path_part(part: str) -> str:
    """One path component in the form every denylist/exclusion compares.

    Case-folded (TASK-19800, see ``sensitive_paths._compare_key``) AND Unicode
    normalization-folded (TASK-37655): APFS, like other filesystems that
    ignore normalization when opening files, opens an NFD ``naïve.txt`` as
    the stored NFC file, so an exact-codepoint compare let either spelling
    past a rule written in the other. This is Unicode's canonical caseless
    match, ``NFD(casefold(NFD(x)))``; ASCII folds exactly as ``casefold``.
    """
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", part).casefold())


def validate_recovery_relative_path(value: str) -> str:
    """Validate one bounded portable tree name; empty string names its root."""
    if type(value) is not str or len(value.encode("utf-8")) > 1024:
        raise ValueError("invalid_recovery_relative_path")
    if not value:
        return value
    if any(part in {"", ".", ".."} for part in value.split("/")) or any(
        ord(char) < 32 or char in "\\:" for char in value
    ):
        raise ValueError("invalid_recovery_relative_path")
    return value


#: Ultra-short recovery pointer, LED with (round 1 review CRITICAL 2): the
#: full `ROOT_DENIAL_RECOVERY_HINT` sentence below is itself too long to
#: survive the Console transcript's live tool-step-marker truncation
#: (``console_agent_bridge._STEP_MARKER_RESULT_LIMIT`` = 160 chars) once
#: the tool's own "Failed to {read/write/list} ... " prefix and the path
#: itself are accounted for -- measured: for a realistic 45-60 char path,
#: the visible (pre-truncation) budget is only ~155-158 chars, and the
#: prefix + "Path '<path>' is outside every allowed root." core sentence
#: alone already consumes ~95-135 of that, leaving too little room for
#: "Settings > Workspaces" to ever appear. This pointer is deliberately the
#: FIRST thing after the bare "outside every allowed root" acknowledgement
#: -- before the path is even repeated -- so it is what survives
#: truncation, not what gets cut. See `test_recovery_pointer_survives_real_
#: transcript_truncation` (Tests/Utils/test_path_validation_multi.py) for
#: the actual truncation math, not just an estimate.
#:
#: The pointer is deliberately workspace-agnostic. This function's
#: caller, `validate_path_multi` below, has no cheap way to know which
#: workspace the denied run belongs to: it is a generic multi-root path
#: validator with no workspace awareness, called from three sites in
#: `Tools/file_operation_tools.py` that would each need to resolve and
#: thread the run's *effective* workspace id here -- duplicating
#: `workspace_file_roots.allowed_file_roots`'s own None-falls-back-to-
#: active-workspace logic, across a Utils -> Tools/Workspaces layering
#: boundary this module does not otherwise cross, just to pick a copy
#: variant. So the pointer stays workspace-agnostic and universally
#: correct instead: external-folder access belongs to named Workspaces, while
#: an ordinary Chat remains valid with its private scratch space.
ROOT_DENIAL_RECOVERY_POINTER = "Need that folder? Add it to a named Workspace."

#: Fuller explanation appended after the short pointer and path detail. This
#: is the part truncation is allowed to eat into: the pointer still gives the
#: recovery route, while this sentence makes clear that a Chat itself is not
#: missing required setup.
ROOT_DENIAL_RECOVERY_HINT = (
    "Chats do not need a folder. To give local file tools access outside "
    "private scratch, bind that folder in Settings > Workspaces and use a "
    "chat in that Workspace."
)


def validate_browsing_path(value: str | Path) -> Path:
    """Validate a local picker path without restricting interactive navigation.

    Args:
        value: Absolute path supplied by the picker navigation boundary.

    Returns:
        The lexical path, preserving parent segments and symlink aliases.
        Existence and permissions are checked by the subsequent filesystem call.

    Raises:
        ValueError: The value has an invalid type, contains NUL, or is relative.
    """
    if not isinstance(value, (str, Path)) or "\x00" in str(value):
        raise ValueError("Invalid browsing path")
    path = value if isinstance(value, Path) else Path(value)
    if not path.is_absolute():
        raise ValueError("Browsing path must be absolute")
    return path


def validate_canonical_directory(value: os.PathLike[str] | str) -> Path:
    """Validate an existing absolute directory without normalizing aliases.

    Args:
        value: Directory spelling that must already be canonical, including
            every ancestor. Hidden profile directories are permitted.

    Returns:
        The validated canonical directory. Callers must still pin descriptors
        and enforce their own authority and containment during filesystem use.

    Raises:
        ValueError: If the value is not an existing canonical directory. The
            error contains no path content.
    """
    try:
        raw = os.fspath(value)
        if type(raw) is not str or not raw or "\x00" in raw:
            raise ValueError
        path = Path(raw)
        if not path.is_absolute() or str(path) != raw:
            raise ValueError
        if path.resolve(strict=True) != path:
            raise ValueError
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            raise ValueError
        return path
    except (OSError, TypeError, ValueError, RuntimeError):
        raise ValueError("Canonical directory required") from None


def validate_path(
    user_path: Union[str, Path],
    base_directory: Union[str, Path],
    *,
    redact_paths: bool = False,
    allow_hidden: bool = False,
) -> Path:
    """
    Validates that a user-provided path is within the allowed base directory.

    Args:
        user_path: The path provided by the user
        base_directory: The allowed base directory
        redact_paths: Log only bounded failure categories when the path is
            privacy-sensitive.
        allow_hidden: If True, permit hidden path components (e.g. ``.github/``)
            as long as the path stays within the base directory. Defaults to
            False, preserving the original behavior of rejecting hidden files
            and directories.

    Returns:
        Path: The validated absolute path

    Raises:
        ValueError: If the path is invalid or attempts directory traversal
    """
    start_time = time.time()
    log_counter("path_validation_validate_path_attempt")
    redacted_failure: str | None = None

    try:
        # Convert to Path objects
        user_path = Path(user_path)
        base_directory = Path(base_directory).resolve()

        # Resolve the full path (follows symlinks and resolves ..)
        if user_path.is_absolute():
            full_path = user_path.resolve()
        else:
            full_path = (base_directory / user_path).resolve()

        # Check if the resolved path is within the base directory
        try:
            full_path.relative_to(base_directory)
        except ValueError:
            if redact_paths:
                _logging_logger().warning("Path traversal attempt detected.")
            else:
                _logging_logger().warning(
                    f"Path traversal attempt detected: {user_path} -> {full_path}"
                )
            log_counter(
                "path_validation_security_violation",
                labels={"type": "directory_traversal"},
            )
            if redact_paths:
                redacted_failure = "Path is outside the allowed directory"
                raise ValueError(redacted_failure)
            raise ValueError(f"Path '{user_path}' is outside the allowed directory")

        # Additional checks for safety.
        # Hidden-file check applies only to the user-supplied portion (relative
        # to base_directory) — a base dir that itself lives under a dotted
        # ancestor (e.g. ~/.local/share/...) must not falsely trip this.
        # allow_hidden opts workspace-confined tools out of this rejection.
        relative_parts = full_path.relative_to(base_directory).parts
        if not allow_hidden and any(
            part.startswith(".") for part in relative_parts if part != "."
        ):
            if redact_paths:
                _logging_logger().warning("Hidden file/directory access attempt detected.")
            else:
                _logging_logger().warning(f"Hidden file/directory access attempt: {full_path}")
            log_counter(
                "path_validation_security_violation",
                labels={"type": "hidden_file_access"},
            )
            if redact_paths:
                redacted_failure = "Access to hidden files/directories is not allowed"
            raise ValueError("Access to hidden files/directories is not allowed")

        # Some callers pass the destination's own immediate parent as
        # base_directory (e.g. to validate an arbitrary user-chosen export
        # destination while still using this function for traversal/symlink
        # checks, rather than confining to one fixed app-data root). In that
        # pattern a hidden final directory is folded into base_directory
        # itself, so it never appears in relative_parts above and the check
        # is silently bypassed. Catch that by also rejecting a base
        # directory whose own final component is dotted. This deliberately
        # does not walk base_directory's ancestors, so a base dir that lives
        # *under* a dotted ancestor (e.g. ~/.local/share/...) is unaffected.
        # allow_hidden also opts out of this check so workspace-confined
        # tools can be rooted at a dotted directory.
        if not allow_hidden and base_directory.name.startswith("."):
            if redact_paths:
                _logging_logger().warning("Hidden base directory rejected.")
            else:
                _logging_logger().warning(f"Hidden base directory rejected: {base_directory}")
            log_counter(
                "path_validation_security_violation",
                labels={"type": "hidden_file_access"},
            )
            if redact_paths:
                redacted_failure = "Access to hidden files/directories is not allowed"
            raise ValueError("Access to hidden files/directories is not allowed")

        # Log success
        duration = time.time() - start_time
        log_histogram(
            "path_validation_validate_path_duration",
            duration,
            labels={"status": "success"},
        )
        log_counter("path_validation_validate_path_success")

        return full_path

    except Exception as e:
        # Log error
        duration = time.time() - start_time
        log_histogram(
            "path_validation_validate_path_duration",
            duration,
            labels={"status": "error"},
        )
        log_counter(
            "path_validation_validate_path_error",
            labels={"error_type": type(e).__name__},
        )

        if redact_paths:
            _logging_logger().error(
                "Path validation failed (category={}).",
                type(e).__name__,
            )
        else:
            _logging_logger().error(f"Path validation error for '{user_path}': {e}")
        if redact_paths:
            raise ValueError(redacted_failure or "Invalid path") from None
        if isinstance(e, ValueError):
            raise
        raise ValueError(f"Invalid path: {user_path}")


#: Base names Windows maps to a device in any directory (Microsoft's "Naming
#: Files, Paths, and Namespaces" list, with the console handles, ``COM0`` and
#: ``LPT0``, and the superscript digits). The one copy in the package: call
#: ``is_windows_device_name`` instead of writing another list (TASK-46333).
_WINDOWS_DEVICE_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {
        f"{port}{digit}"
        for port in ("COM", "LPT")
        for digit in "0123456789\u00b9\u00b2\u00b3"
    }
)


def is_windows_device_name(name: str) -> bool:
    """Return whether Windows may open a device for the file name ``name``.

    Windows ignores trailing dots and spaces, then maps the part before the
    first ``.`` or ``:`` (its trailing spaces dropped) in any case, in any
    directory: ``NUL``, ``con.json``, ``CON .txt`` and ``aux:x`` all name a
    device. Decided from the text alone, with the same answer on every
    platform, so a caller can refuse a name before any filesystem call.

    Args:
        name: One path component, not a path.

    Returns:
        True when the component names a Windows device.
    """
    stem = name.rstrip(". ")
    for separator in ".:":
        stem = stem.split(separator, 1)[0]
    return stem.rstrip(" ").upper() in _WINDOWS_DEVICE_STEMS


def validate_filename(filename: str) -> str:
    """
    Validates a filename to ensure it doesn't contain path separators or other dangerous characters.

    Args:
        filename: The filename to validate

    Returns:
        str: The validated filename

    Raises:
        ValueError: If the filename is invalid
    """
    start_time = time.time()
    log_counter("path_validation_validate_filename_attempt")

    if not filename:
        log_counter(
            "path_validation_validate_filename_error",
            labels={"error_type": "empty_filename"},
        )
        raise ValueError("Filename cannot be empty")

    # Check for path separators
    if os.path.sep in filename or "/" in filename or "\\" in filename:
        log_counter(
            "path_validation_security_violation",
            labels={"type": "path_separator_in_filename"},
        )
        raise ValueError("Filename cannot contain path separators")

    # Check for parent directory references
    if ".." in filename:
        log_counter(
            "path_validation_security_violation",
            labels={"type": "parent_directory_reference"},
        )
        raise ValueError("Filename cannot contain parent directory references")

    # Check for null bytes
    if "\x00" in filename:
        log_counter(
            "path_validation_security_violation",
            labels={"type": "null_byte_in_filename"},
        )
        raise ValueError("Filename cannot contain null bytes")

    # Check for reserved names on Windows
    if is_windows_device_name(filename):
        log_counter(
            "path_validation_security_violation", labels={"type": "reserved_filename"}
        )
        raise ValueError(f"'{filename}' is a reserved filename")

    # Log success
    duration = time.time() - start_time
    log_histogram("path_validation_validate_filename_duration", duration)
    log_counter("path_validation_validate_filename_success")

    return filename


def safe_join_path(base_directory: Union[str, Path], *paths: Union[str, Path]) -> Path:
    """
    Safely joins paths ensuring the result stays within the base directory.

    Args:
        base_directory: The base directory
        *paths: Path components to join

    Returns:
        Path: The safely joined path

    Raises:
        ValueError: If the resulting path would escape the base directory
    """
    base = Path(base_directory).resolve()

    # Start with the base directory
    result = base

    for path_component in paths:
        # Validate each component
        if isinstance(path_component, str):
            validate_filename(path_component)
        result = result / path_component

    # Validate the final path
    return validate_path(result, base)


def is_safe_path(user_path: Union[str, Path], base_directory: Union[str, Path]) -> bool:
    """
    Checks if a path is safe without raising exceptions.

    Args:
        user_path: The path to check
        base_directory: The allowed base directory

    Returns:
        bool: True if the path is safe, False otherwise
    """
    try:
        validate_path(user_path, base_directory)
        return True
    except ValueError:
        return False


def get_safe_relative_path(
    full_path: Union[str, Path], base_directory: Union[str, Path]
) -> Optional[Path]:
    """
    Gets the relative path from base_directory, or None if the path is unsafe.

    Args:
        full_path: The full path
        base_directory: The base directory

    Returns:
        Optional[Path]: The relative path, or None if unsafe
    """
    try:
        full_path = Path(full_path).resolve()
        base_directory = Path(base_directory).resolve()
        return full_path.relative_to(base_directory)
    except ValueError:
        return None


def validate_path_simple(
    user_path: Union[str, Path],
    require_exists: bool = False,
    *,
    probe_existing: bool = True,
    reject_shell_metacharacters: bool = False,
) -> Path:
    """
    Simple path validation that checks for common security issues without requiring a base directory.

    Args:
        user_path: The path to validate
        require_exists: Whether to require the path exists
        probe_existing: Whether to inspect and resolve an existing selected path.
            Disable this when a later no-follow boundary owns link validation.
        reject_shell_metacharacters: Also reject ``| ; && || ` $( ${`` in the
            path. These are COMMAND-INJECTION guards, and they are legal
            characters in a POSIX filename -- ``Q3 P&L; final.txt`` is a real
            file a user can create and select. Off by default since
            TASK-38227: dev refused such names in every importer, although no
            caller hands the path to a shell (every spawn in the package is
            list-argv, and the one Windows ``cmd /c`` fallback went through
            ``os.startfile`` in TASK-39040). Pass True only at a boundary
            that does hand the path to a shell. Traversal, NUL and ``~``
            expansion are checked either way.

    Returns:
        Path: The validated path

    Raises:
        ValueError: If the path contains security risks
    """
    start_time = time.time()
    log_counter("path_validation_validate_path_simple_attempt")

    try:
        path_str = str(user_path)

        # Check for null bytes
        if "\x00" in path_str:
            log_counter(
                "path_validation_security_violation", labels={"type": "null_byte"}
            )
            raise ValueError("Path cannot contain null bytes")

        # Check for obvious traversal attempts
        dangerous_patterns = [
            "../..",  # Multiple parent refs (POSIX)
            "..\\..",  # Multiple parent refs (Windows) -- kept in parity
            # with the POSIX pattern above; a single "..\" segment is a
            # legitimate, unresolved component (e.g. "nested\..\locks") and
            # must not be flagged here. This function has no base directory
            # to resolve against, so genuine traversal outside an intended
            # base is the sibling validate_path()/validate_path_safety()'s
            # job; this raw substring scan only catches egregious,
            # unresolvable inputs.
            "~/",  # Home directory expansion
            "~\\",  # Windows home
            "\x00",  # Null byte
        ]
        if reject_shell_metacharacters:
            # Opt-in only (TASK-38227). Only meaningful where the path reaches
            # a shell. They are legal filename characters, so applying them to
            # a plain open()/stat() boundary rejects files the user owns.
            dangerous_patterns += [
                "|",  # Pipe (command injection)
                ";",  # Command separator
                "&&",  # Command chaining
                "||",  # Command chaining
                "`",  # Command substitution
                "$(",  # Command substitution
                "${",  # Variable expansion
            ]

        for pattern in dangerous_patterns:
            if pattern in path_str:
                log_counter(
                    "path_validation_security_violation",
                    labels={"type": "dangerous_pattern", "pattern": pattern},
                )
                raise ValueError(f"Path contains dangerous pattern: {pattern}")

        # Convert to Path object and check basic validity
        path = Path(user_path)

        if probe_existing:
            # If path exists, resolve it to catch symlink attacks
            if path.exists():
                resolved = path.resolve()
                # Check if resolution changed the path significantly (possible symlink attack)
                if path.is_absolute() and resolved != path:
                    _logging_logger().warning("Path resolution changed during validation")
            elif require_exists:
                raise ValueError("Path does not exist")
        elif require_exists:
            raise ValueError("require_exists requires probe_existing=True")

        # Log success
        duration = time.time() - start_time
        log_histogram("path_validation_validate_path_simple_duration", duration)
        log_counter("path_validation_validate_path_simple_success")

        return path

    except Exception as e:
        # Log error
        duration = time.time() - start_time
        log_histogram(
            "path_validation_validate_path_simple_duration",
            duration,
            labels={"status": "error"},
        )
        log_counter(
            "path_validation_validate_path_simple_error",
            labels={"error_type": type(e).__name__},
        )

        if isinstance(e, ValueError):
            raise
        raise ValueError(f"Invalid path: {user_path}")


def validate_existing_absolute_directory(user_path: Union[str, Path]) -> Path:
    """Return one normalized existing directory without imposing a root.

    This is the central mode for explicitly host-authorized process working
    directories. It validates and normalizes the path, but intentionally does
    not claim workspace confinement.
    """
    try:
        path = Path(user_path)
        path_text = str(path)
        path_text.encode("utf-8")
        if "\x00" in path_text or not path.is_absolute():
            raise ValueError
        normalized = path.resolve(strict=True)
        if not normalized.is_dir():
            raise ValueError
        return normalized
    except (OSError, TypeError, ValueError, UnicodeError):
        raise ValueError("Path must be an absolute existing directory") from None


def validate_path_multi(
    user_path: Union[str, Path], roots: Sequence[Union[str, Path]]
) -> Path:
    """Validate ``user_path`` against several allowed roots (first match wins).

    Relative paths resolve against ``roots[0]`` (the primary root — callers
    pass the tool sandbox first so legacy relative-path behavior is
    unchanged). The rejection message names every consulted root so a
    denial is actionable.

    Every attempt is made with ``redact_paths=True`` (TASK-19558). This is
    the choke point for the agent file-tool family (``ReadFileTool`` /
    ``WriteFileTool`` / ``ListDirectoryTool`` / ``EditFileTool``, via
    ``Tools/file_operation_tools.py``), so ``user_path`` here is
    MODEL-supplied and prompt-injection-reachable; without redaction a
    single traversal probe wrote attacker-chosen text AND the user's real
    directory layout into the log once PER ROOT. The refusal below is
    unaffected -- it is built here, from ``user_path``, and still names the
    path and every consulted root, because that message goes to the model
    as a recovery route rather than into diagnostics.

    Args:
        user_path: The path provided by the user or model.
        roots: Allowed base directories, in priority order.

    Returns:
        The validated absolute path.

    Raises:
        ValueError: No roots given, or the path escapes all of them.
    """
    root_list = [Path(root) for root in roots]
    if not root_list:
        raise ValueError("No allowed roots configured for path validation.")
    candidate = Path(user_path)
    for index, root in enumerate(root_list):
        if index > 0 and not candidate.is_absolute():
            continue  # relative paths anchor to the primary root only
        try:
            return validate_path(user_path, root, redact_paths=True)
        except ValueError:
            continue
    consulted = ", ".join(str(root.resolve()) for root in root_list)
    # Ordering is load-bearing (round 1 review CRITICAL 2): the ultra-short
    # POINTER comes first, before the path is even repeated, because it is
    # the one piece of this message that MUST survive the transcript's
    # 160-char truncation -- the path and consulted-roots list may not.
    raise ValueError(
        f"Outside every allowed root. {ROOT_DENIAL_RECOVERY_POINTER} "
        f"Path: '{user_path}'. {ROOT_DENIAL_RECOVERY_HINT} "
        f"(Checked: {consulted})"
    )
