"""Read-only Session Git diffs for Folder files (TASK-34000.30, N-36).

Argv builders and output bounding for "View diff". Every command is a
direct argv, never a shell: ``--no-pager`` before the subcommand, literal
pathspecs, fsmonitor, external diff drivers, textconv, colour and renames
off, and every path after ``--``. An unstaged diff still runs the
repository's clean filters on worktree files, exactly as Session Git status
already does on a repository the user trusted (owner ruling, 2026-12-03). A
file Git does not track yet is shown from its bytes on disk, without Git.

Read-only means read-only (TASK-34000.30 review, I-1/I-2): the index is never
refreshed (``diff.autoRefreshIndex=false``, so no ``index.lock``, no index
write, no ``post-index-change`` hook), and a partial clone never lazy-fetches
a missing blob (``DIFF_ENVIRONMENT``: no lazy fetch, no transport at all, so
no repo-configured upload-pack, ssh command or credential helper runs). The
text is made terminal-safe here, the one choke point every view consumes
(I-3): see ``visible_diff_text``.

Imported lazily by ``FileNotesGitService._run_diff`` and the Folder files
workspace, so it never joins the Library route's pre-import pass (ADR-097).
"""

from __future__ import annotations

import os
import re
import stat
import sys
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from difflib import unified_diff
from pathlib import Path
from types import MappingProxyType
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
#: Added to the diff children's environment. ``GIT_NO_LAZY_FETCH`` stops a
#: partial clone fetching a missing blob (git 2.39.4+ and 2.44+); an empty
#: ``GIT_ALLOW_PROTOCOL`` refuses every transport on any git since 2.12, and
#: beats a repository's own ``protocol.*.allow``. The diff then fails, and
#: reads as an error, instead of touching the network or the object store.
DIFF_ENVIRONMENT: Mapping[str, str] = MappingProxyType(
    {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
)
#: What ``visible_diff_text`` escapes: C0 except tab and newline (a lone CR
#: included), DEL, C1, the Unicode line and paragraph separators, the bidi
#: embeddings, overrides and isolates, and lone surrogates.
_TERMINAL_UNSAFE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069\ud800-\udfff]"
)
#: Directory walk and leaf flags for a new-file read that follows no link.
_DIRECTORY_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_LEAF_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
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

    ``core.quotePath=false`` prints a non-ASCII name as written. Git still
    C-quotes C0 and DEL, but not U+2028 or NEL (bytes >= 0x80), so the name
    is safe to paint only after ``visible_diff_text``, which every result
    goes through. ``diff.autoRefreshIndex=false`` keeps the read from
    rewriting ``.git/index`` (and running its ``post-index-change`` hook).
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
        "diff.autoRefreshIndex=false",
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


def listed_by_git(raw_path: bytes, listed: Collection[bytes]) -> bool:
    """Whether ``ls-files -z`` answered for ``raw_path``.

    On macOS Git precomposes its argv (``core.precomposeunicode``, on by
    default), so an NFD session path is answered with the NFC bytes the index
    holds; comparing bytes alone would call a tracked note new (review M3).
    """
    if raw_path in listed:
        return True
    if sys.platform != "darwin":
        return False
    composed = unicodedata.normalize("NFC", os.fsdecode(raw_path))
    return os.fsencode(composed) in listed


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


def _open_beneath(worktree_root: Path, components: list[str]) -> int:
    """Open ``worktree_root/components`` following no link at any depth.

    Each folder is opened relative to its parent's descriptor with
    ``O_NOFOLLOW | O_DIRECTORY``, so a folder swapped for a link after the
    endpoint check cannot lead the read outside the worktree (review M2).
    Without ``dir_fd`` support (Windows) the resolved path must stay inside.

    Raises:
        OSError: a link, a missing component, or any refused open.
        ValueError: the fallback resolved outside the worktree.
    """
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError("unsafe repository path")
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_DIRECTORY"):
        target = worktree_root.joinpath(*components)
        target.resolve(strict=True).relative_to(worktree_root.resolve(strict=True))
        return os.open(target, _LEAF_FLAGS)
    directory = os.open(worktree_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in components[:-1]:
            child = os.open(component, _DIRECTORY_FLAGS, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(components[-1], _LEAF_FLAGS, dir_fd=directory)
    finally:
        os.close(directory)


def _added_lines(data: bytes) -> list[str]:
    """Split like Git: on ``\\n`` only, dropping a CRLF line's CR (review M5)."""
    lines = data.decode("utf-8", "replace").split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def untracked_file_diff(worktree_root: Path, repository_path: str) -> str:
    """Show a file Git does not track yet as a whole-file addition.

    Opens the file without following a link at any depth and without
    blocking, refuses anything that is not a regular file (a FIFO or device
    swapped in after the endpoint check would otherwise hang the reading
    thread), reads a bounded prefix, decodes UTF-8 with replacement, and
    names a binary file instead of painting it. A file that is gone returns
    "". The text is raw: ``bounded_session_diff`` makes it terminal-safe.
    """
    shown = _header_path(f"b/{repository_path}")
    try:
        descriptor = _open_beneath(worktree_root, repository_path.split("/"))
    except FileNotFoundError:
        return ""
    except (OSError, ValueError):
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
    body = "\n".join(
        unified_diff(
            [], _added_lines(data), fromfile="/dev/null", tofile=shown, lineterm=""
        )
    )
    return f"New file, not tracked by Git yet: {shown}\n{body}\n"


def _visible(match: re.Match[str]) -> str:
    character = match.group()
    codepoint = ord(character)
    if character == "\r":
        return r"\r"
    if codepoint < 0x20 or 0x7F <= codepoint <= 0x9F:
        return f"\\x{codepoint:02x}"
    if 0xDC80 <= codepoint <= 0xDCFF:
        return f"\\x{codepoint - 0xDC00:02x}"
    return f"\\u{codepoint:04x}"


def visible_diff_text(text: str) -> str:
    """Make every terminal-dangerous character a visible escape (review I-3).

    A read-only ``TextArea`` passes ESC, CSI, OSC and C1 straight to the
    terminal, and splits lines on U+2028, NEL and the other separators
    ``str.splitlines`` knows, so a note's bytes or name could drive the
    terminal or paint a forged ``+++`` line. CRLF becomes ``\\n`` first;
    everything else follows ``sanitize_git_stderr`` and the session owner's
    ``_sanitize_display_path``: ``\\r``, ``\\xNN`` for C0, DEL, C1 and
    surrogate-escaped bytes, ``\\uNNNN`` for separators, bidi controls and
    other lone surrogates. Tab, newline and a zero-width joiner stay. Escapes
    are plain ASCII, so applying it twice changes nothing.
    """
    return _TERMINAL_UNSAFE.sub(_visible, text.replace("\r\n", "\n"))


def bounded_session_diff(chunks: Sequence[bytes | str]) -> tuple[str, bool]:
    """Join diff output, make it terminal-safe, then bound it to the sync
    comparison's display limits (escapes are bounded too)."""
    text = "".join(
        chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else chunk
        for chunk in chunks
    )
    return bound_diff_output(visible_diff_text(text))


def session_git_diff_display(diff: SessionGitDiff) -> str:
    """The text a read-only diff view shows for one result, terminal-safe
    even for a ``SessionGitDiff`` built outside the service."""
    if diff.state == "ready":
        return visible_diff_text(diff.text)
    if diff.state == "empty":
        return "No changes to show."
    return visible_diff_text(
        diff.message or "Git could not produce this diff. Refresh, then try again."
    )
