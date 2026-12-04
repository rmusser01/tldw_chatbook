"""Read-only Session Git diffs for Folder files (TASK-34000.30, N-36).

Argv builders and output bounding for "View diff". Every command is a
direct argv, never a shell: ``--no-pager`` before the subcommand, literal
pathspecs, fsmonitor, external diff drivers, textconv, colour and renames
off, and every path after ``--``. An unstaged diff still runs the
repository's clean filters on worktree files, exactly as Session Git status
already does on a repository the user trusted (owner ruling, 2026-12-03). A
file Git does not track yet is shown from its bytes on disk, without Git.

Imported lazily by ``FileNotesGitService._run_diff`` and the Folder files
workspace, so it never joins the Library route's pre-import pass (ADR-097).
"""

from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import unified_diff
from pathlib import Path
from typing import Literal

from tldw_chatbook.Notes.notes_sync_conflicts import (
    COMPARISON_MAX_INPUT_CHARS,
    COMPARISON_MAX_OUTPUT_CHARS,
    bound_diff_output,
)

#: The git child's stdout cap: four times the display bound, so a diff a few
#: times over the limit is still read and shortened rather than refused.
DIFF_STDOUT_LIMIT_BYTES = 4 * COMPARISON_MAX_OUTPUT_CHARS + 1
#: A new (untracked) file is read up to this many bytes.
UNTRACKED_READ_LIMIT_BYTES = 4 * COMPARISON_MAX_INPUT_CHARS
#: Bytes sniffed for a NUL to call a new file binary (git's own heuristic).
_BINARY_SNIFF_BYTES = 8000
#: Git's C-style escapes for a header path (``quote_c_style``).
_C_ESCAPES = {
    "\a": "\\a",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\v": "\\v",
    "\f": "\\f",
    "\r": "\\r",
    '"': '\\"',
    "\\": "\\\\",
}

SessionGitDiffState = Literal["ready", "empty", "unavailable", "error"]


@dataclass(frozen=True, slots=True)
class SessionGitDiff:
    """One bounded, read-only diff of exact session groups."""

    staged: bool
    state: SessionGitDiffState
    text: str = ""
    shortened: bool = False
    message: str | None = None


def build_diff_argv(
    git_executable: str,
    repository_paths: Sequence[bytes],
    *,
    staged: bool,
) -> tuple[str | bytes, ...]:
    """Build one literal, side-channel-free ``git diff`` for exact paths.

    ``core.quotePath=false`` prints a non-ASCII name as written; Git still
    C-quotes a name with a control character, so it cannot forge a line.
    """
    return (
        git_executable,
        "--no-pager",
        "--no-replace-objects",
        "--literal-pathspecs",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.quotePath=false",
        "-c",
        "diff.renames=false",
        "diff",
        *(("--cached",) if staged else ()),
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        "--no-renames",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--unified=3",
        "--",
        *repository_paths,
    )


def build_tracked_paths_argv(
    git_executable: str,
    repository_paths: Sequence[bytes],
) -> tuple[str | bytes, ...]:
    """List which of ``repository_paths`` the index tracks (NUL-separated)."""
    return (
        git_executable,
        "--no-pager",
        "--literal-pathspecs",
        "-c",
        "core.fsmonitor=false",
        "ls-files",
        "-z",
        "--",
        *repository_paths,
    )


def _header_path(prefixed_path: str) -> str:
    """Quote a header path the way Git does, so a name cannot forge a line."""
    if not any(
        character in _C_ESCAPES or ord(character) < 0x20 or ord(character) == 0x7F
        for character in prefixed_path
    ):
        return prefixed_path
    quoted = "".join(
        _C_ESCAPES.get(character)
        or (
            f"\\{ord(character):03o}"
            if ord(character) < 0x20 or ord(character) == 0x7F
            else character
        )
        for character in prefixed_path
    )
    return f'"{quoted}"'


def untracked_file_diff(worktree_root: Path, repository_path: str) -> str:
    """Show a file Git does not track yet as a whole-file addition.

    Opens the file without following a link and without blocking, refuses
    anything that is not a regular file (a FIFO or device swapped in after
    the endpoint check would otherwise hang the reading thread), reads a
    bounded prefix, decodes UTF-8 with replacement, and names a binary file
    instead of painting it. A file that is gone returns "".
    """
    target = worktree_root.joinpath(*repository_path.split("/"))
    shown = _header_path(f"b/{repository_path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        descriptor = os.open(target, flags)
    except FileNotFoundError:
        return ""
    except OSError:
        return f"New file {shown} — it could not be read.\n"
    try:
        regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
    except OSError:
        regular = False
    if not regular:
        os.close(descriptor)
        return f"New file {shown} — not a regular file, not shown.\n"
    try:
        with os.fdopen(descriptor, "rb") as handle:
            data = handle.read(UNTRACKED_READ_LIMIT_BYTES)
    except OSError:
        return f"New file {shown} — it could not be read.\n"
    if b"\0" in data[:_BINARY_SNIFF_BYTES]:
        return f"New file {shown} — binary, not shown.\n"
    lines = data.decode("utf-8", "replace").splitlines()
    body = "\n".join(
        unified_diff([], lines, fromfile="/dev/null", tofile=shown, lineterm="")
    )
    return f"New file, not tracked by Git yet: {shown}\n{body}\n"


def bounded_session_diff(chunks: Sequence[bytes | str]) -> tuple[str, bool]:
    """Join diff output and bound it to the sync comparison's display limits."""
    text = "".join(
        chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else chunk
        for chunk in chunks
    )
    return bound_diff_output(text)


def session_git_diff_display(diff: SessionGitDiff) -> str:
    """The text a read-only diff view shows for one result."""
    if diff.state == "ready":
        return diff.text
    if diff.state == "empty":
        return "No changes to show."
    return diff.message or "Git could not produce this diff. Refresh, then try again."
