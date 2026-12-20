"""Reveal a local file in the host's file manager (TASK-34000.32, L-22).

Moved from ``UI/Screens/local_files_screen.py`` (``_reveal_file``) so the
Library Media reader can offer the same action without importing a screen.
Both callers import it inside the function that uses it (ADR-097: no new
pre-imported module).

Every path goes through ``Utils/path_validation.validate_browsing_path``
(NUL and absolute-path checks; CLAUDE.md's rule for file paths) before a
``stat`` or a command sees it (TASK-34000.32 pre-flight P5). Commands are
argv lists and no shell runs: an absolute path cannot start with ``-``, so
it cannot pass as an option to ``open``; ``as_uri`` percent-encodes the
quote the ``gdbus`` argument wraps it in. Fix round 1: stdin/stdout/stderr
are DEVNULL, though that alone does not stop a child opening /dev/tty
(``open_file`` also starts its own session); ``open -R`` and
``gdbus`` are reaped with a bounded wait, so their failure reaches the
caller (both callers run this off the event loop); and Windows ``explorer
/select,`` reads an unquoted comma as its own separator, so a path holding
one opens its folder instead (``reveal_opens_folder_instead``).

TASK-47866 adds ``open_file`` (a written file's Open action) under the same
rules, limited to document types so a written script is never run. HTML goes
to the host opener like any document: ``webbrowser`` can inherit the TUI's
terminal or run a text browser in it (the ban ``change_review_screen`` notes).
Off macOS and Windows, Open needs a graphical display: without one xdg-open
falls back to a terminal browser (w3m) that opens /dev/tty itself.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from .path_validation import validate_browsing_path

_WINDOWS_UNC_OR_DEVICE_RE = re.compile(r"^[\\/]{2}")


def _validate_reveal_path(value: str | Path) -> Path:
    """Validate a path for file-manager reveal or existence probing.

    Refuses relative paths, NUL bytes, Windows UNC/device paths, and quotes on
    Windows before any ``stat`` or command launch runs.
    """
    raw = os.fspath(value)
    if sys.platform == "win32":
        if _WINDOWS_UNC_OR_DEVICE_RE.match(raw):
            raise ValueError("Windows UNC and device paths are refused for reveal.")
        if '"' in raw:
            raise ValueError("Windows reveal paths may not contain double quotes.")
    path = validate_browsing_path(value)
    if sys.platform == "win32":
        text = str(path)
        if _WINDOWS_UNC_OR_DEVICE_RE.match(text) or '"' in text:
            raise ValueError("Windows UNC, device, or quoted paths are refused.")
    return path


def file_manager_reveal_label() -> str:
    """The reveal action's label on this host, or "" when it has none.

    Returns:
        "Show in Finder" on macOS, "Show in folder" on Windows and on Linux
        with ``gdbus`` (the FileManager1 D-Bus call), "" otherwise.
    """
    if sys.platform == "darwin":
        return "Show in Finder"
    if sys.platform == "win32":
        return "Show in folder"
    if sys.platform.startswith("linux") and shutil.which("gdbus"):
        return "Show in folder"
    return ""


def existing_regular_file(candidates: Iterable[str]) -> str:
    """The first candidate naming an existing regular file, or "".

    Blocking (``stat``): call it off the event loop. A directory, a FIFO or
    a broken link never qualifies.

    Args:
        candidates: Absolute paths, in preference order.

    Returns:
        The first qualifying path, or "".
    """
    for candidate in candidates:
        try:
            path = _validate_reveal_path(candidate)
            if stat.S_ISREG(os.stat(path).st_mode):
                return str(path)
        except (OSError, ValueError):
            continue
    return ""


#: What a caller says after ``reveal_opens_folder_instead`` held: the Reader's
#: toast and Local Files' status line (fix round 2, N-2) read the same.
REVEAL_FOLDER_INSTEAD_COPY = (
    "Opened the original's folder: Windows can't select a file whose path "
    "has a comma."
)


def reveal_opens_folder_instead(path: Path) -> bool:
    """Whether this host can only open ``path``'s folder, not select it.

    Fix round 1 (m-3): Windows ``explorer /select,<path>`` reads an unquoted
    comma as its own argument separator and selects the wrong item, so a
    path holding one opens its folder instead; callers say so.

    Args:
        path: The path about to be revealed.

    Returns:
        True on Windows for a path containing a comma.
    """
    return sys.platform == "win32" and "," in str(path)


def reveal_in_file_manager(path: Path) -> bool:
    """Ask the host file manager to select ``path`` (or open its folder).

    Blocking for up to 5 s on macOS and Linux (the launcher is reaped): call
    it off the event loop.

    Args:
        path: An absolute path the caller already checked.

    Returns:
        False when this host has no reveal command or it reported failure.

    Raises:
        ValueError: ``validate_browsing_path`` refused the path (relative,
            or carrying a NUL).
        subprocess.TimeoutExpired: the launcher did not finish within 5 s.
    """
    path = _validate_reveal_path(path)
    detached = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        system_root = os.environ.get("SystemRoot") or "C:/Windows"
        explorer_path = Path(system_root) / "explorer.exe"
        explorer = str(explorer_path)
        if not re.match(r"^(?:[A-Za-z]:[/\\]|/)", explorer) or '"' in explorer:
            raise ValueError("SystemRoot must resolve to an absolute unquoted path.")
        command: str | list[str] = [explorer, "/select,", str(path)]
        if reveal_opens_folder_instead(path):
            # A quote cannot occur in a Windows name, so a quoted folder is
            # one argument to explorer whatever commas it holds.
            command = (
                f'"{explorer}" "{path.parent}"'
                if "," in str(path.parent)
                else [explorer, str(path.parent)]
            )
        # explorer exits 1 even when it succeeds: launch it, do not wait.
        subprocess.Popen(command, **detached)
        return True
    if sys.platform == "darwin":
        command = ["/usr/bin/open", "-R", str(path)]
    elif sys.platform.startswith("linux") and (gdbus := shutil.which("gdbus")):
        command = [
            gdbus,
            "call",
            "--session",
            "--dest",
            "org.freedesktop.FileManager1",
            "--object-path",
            "/org/freedesktop/FileManager1",
            "--method",
            "org.freedesktop.FileManager1.ShowItems",
            f"['{path.as_uri()}']",
            "",
        ]
    else:
        return False
    return subprocess.run(command, timeout=5, check=False, **detached).returncode == 0


#: TASK-47866: Open hands only these documents to the host's default app.
#: An allowlist, because the default "app" for a script, an installer or a
#: ``.command`` file runs it; a type missing here still gets Reveal.
_OPENABLE_SUFFIXES = frozenset(
    ".csv .docx .epub .gif .htm .html .jpeg .jpg .json .log .m4a .md .markdown "
    ".mov .mp3 .mp4 .pdf .png .pptx .rst .rtf .svg .toml .tsv "
    ".txt .wav .webm .webp .xlsx .xml .yaml .yml".split()
)  # Macro-capable office formats (.doc/.xls/.ppt, *m, .odt/.ods/.odp): Reveal only.
_HTML_SUFFIXES = frozenset({".html", ".htm"})


def open_label(path: str | Path) -> str:
    """The Open action's label for ``path``, or "" when it may not be opened.

    Pure (no ``stat``): safe while rendering. "" on a host whose opener
    could fall back to the terminal (no DISPLAY or WAYLAND_DISPLAY off macOS
    and Windows), as Reveal is hidden without ``gdbus``.
    """
    suffix = Path(path).suffix.casefold()
    headless = sys.platform not in {"darwin", "win32"} and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    if suffix not in _OPENABLE_SUFFIXES or headless:
        return ""
    return "Open in browser" if suffix in _HTML_SUFFIXES else "Open"


def open_file(path: str | Path) -> bool:
    """Open ``path`` in the host's default app (a browser, for HTML).

    Blocking for up to 5 s (the launcher is reaped): call it off the event
    loop. The same validation and argv-only, terminal-detached launch as
    ``reveal_in_file_manager``. The allowlist applies to the file a link
    resolves to, and that resolved file is what opens.

    Returns:
        False when this host has no opener or it reported failure.

    Raises:
        ValueError: the path failed validation, is not an existing regular
            file, or names a type (or host) Open refuses.
        subprocess.TimeoutExpired: the launcher did not finish within 5 s.
    """
    path = _validate_reveal_path(_validate_reveal_path(path).resolve())
    try:
        regular = stat.S_ISREG(path.stat().st_mode)
    except OSError:
        regular = False
    if not regular or not open_label(path):
        raise ValueError("This file is not opened from Chatbook.")
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]  # Windows only
        return True
    if sys.platform == "darwin":
        command = ["/usr/bin/open", str(path)]
    elif opener := shutil.which("xdg-open"):
        command = [opener, str(path)]
    else:
        return False
    detached = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    # Its own session: no controlling terminal for a fallback to take over.
    done = subprocess.run(
        command, timeout=5, check=False, start_new_session=True, **detached
    )
    return done.returncode == 0
