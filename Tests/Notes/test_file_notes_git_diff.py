"""Pure pieces of the Session Git diff (TASK-34000.30, N-36).

The new module is imported inside each test (``_diff()``), not at the top:
on dev the module does not exist, and each node must fail on its own with
the ``ModuleNotFoundError`` that names the missing capability (pre-flight
ruling R5) while the file still collects.
"""

from __future__ import annotations

import os
import stat
import sys

import pytest

from tldw_chatbook.Notes.notes_sync_conflicts import (
    COMPARISON_MAX_OUTPUT_CHARS,
    COMPARISON_MAX_OUTPUT_LINES,
)

HOSTILE = (os.fsencode("-n.md"), os.fsencode("--output=pwned.md"))


def _diff():
    import tldw_chatbook.Notes.file_notes_git_diff as diff_module

    return diff_module


@pytest.mark.parametrize("staged", [False, True])
def test_diff_argv_disables_side_channels_and_keeps_paths_after_double_dash(
    staged,
) -> None:
    """AC#8: no pager/ext-diff/textconv/colour/fsmonitor, literal paths last."""
    argv = _diff().build_diff_argv("/usr/bin/git", HOSTILE, staged=staged)
    diff_at = argv.index("diff")
    assert argv[0] == "/usr/bin/git"
    assert argv.index("--no-pager") < diff_at
    assert argv.index("--literal-pathspecs") < diff_at
    pairs = {argv[index : index + 2] for index in range(len(argv) - 1)}
    assert ("-c", "core.fsmonitor=false") in pairs
    for flag in ("--no-ext-diff", "--no-textconv", "--no-color", "--no-renames"):
        assert flag in argv[diff_at:], flag
    assert ("--cached" in argv) is staged
    boundary = argv.index("--")
    assert argv[boundary + 1 :] == HOSTILE
    assert all(isinstance(arg, str) for arg in argv[: boundary + 1])


def test_diff_argv_prints_non_ascii_names_as_written() -> None:
    """A unicode name reads as itself in the header, not as octal escapes.

    ``core.quotePath=false`` still C-quotes control characters, so a name
    with a newline cannot forge a second header line.
    """
    argv = _diff().build_diff_argv("/usr/bin/git", HOSTILE, staged=False)
    pairs = {argv[index : index + 2] for index in range(len(argv) - 1)}
    assert ("-c", "core.quotePath=false") in pairs
    assert argv.index("core.quotePath=false") < argv.index("diff")


def test_tracked_paths_argv_is_literal_and_nul_separated() -> None:
    argv = _diff().build_tracked_paths_argv("/usr/bin/git", HOSTILE)
    assert "--literal-pathspecs" in argv and "-z" in argv and "ls-files" in argv
    assert argv[argv.index("--") + 1 :] == HOSTILE


def test_a_new_file_shows_as_whole_added_lines(tmp_path) -> None:
    """Review Focus 2: untracked text, and bytes that are not UTF-8."""
    untracked_file_diff = _diff().untracked_file_diff
    (tmp_path / "new.md").write_text("first\nsecond\n", encoding="utf-8")
    text = untracked_file_diff(tmp_path, "new.md")
    assert "+++ b/new.md" in text and "+first" in text and "+second" in text
    (tmp_path / "latin.md").write_bytes(b"caf\xe9\n")
    assert "+caf�" in untracked_file_diff(tmp_path, "latin.md")
    (tmp_path / "blob.md").write_bytes(b"\x00\x01binary")
    assert "binary" in untracked_file_diff(tmp_path, "blob.md")
    assert untracked_file_diff(tmp_path, "gone.md") == ""


def test_a_new_file_in_a_subfolder_and_a_directory(tmp_path) -> None:
    """Repository paths are ``/``-separated; a directory is never read."""
    untracked_file_diff = _diff().untracked_file_diff
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.md").write_text("deep\n", encoding="utf-8")
    assert "+deep" in untracked_file_diff(tmp_path, "sub/deep.md")
    assert "not a regular file" in untracked_file_diff(tmp_path, "sub")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX names")
def test_a_new_file_name_cannot_forge_a_header_line(tmp_path) -> None:
    """A newline in a new file's name is C-quoted as Git quotes it, so the
    name cannot print a line of its own (a fake added line or hunk)."""
    untracked_file_diff = _diff().untracked_file_diff
    name = 'x.md\n+forged "line".md'
    (tmp_path / name).write_text("body\n", encoding="utf-8")
    text = untracked_file_diff(tmp_path, name)
    assert '"b/x.md\\n+forged \\"line\\".md"' in text, text
    assert "\n+forged" not in text
    assert "+body" in text
    (tmp_path / "plain -n.md").write_text("plain\n", encoding="utf-8")
    assert "+++ b/plain -n.md" in untracked_file_diff(tmp_path, "plain -n.md")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
def test_a_new_file_never_follows_a_link(tmp_path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("private", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(secret)
    assert "private" not in _diff().untracked_file_diff(tmp_path, "link.md")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
@pytest.mark.timeout(10)
def test_a_new_file_swapped_for_a_fifo_never_blocks(tmp_path) -> None:
    """Pre-flight R2: a FIFO swapped in after the endpoint check (a TOCTOU)
    must not hang the ``to_thread`` read -- O_NONBLOCK, then S_ISREG."""
    os.mkfifo(tmp_path / "pipe.md")
    assert stat.S_ISFIFO((tmp_path / "pipe.md").stat().st_mode)
    text = _diff().untracked_file_diff(tmp_path, "pipe.md")
    assert "not a regular file" in text


def test_a_huge_new_file_is_read_only_up_to_its_limit(tmp_path) -> None:
    """The read is bounded before decoding: never the whole file."""
    module = _diff()
    limit = module.UNTRACKED_READ_LIMIT_BYTES
    line = b"0123456789abcde\n"
    (tmp_path / "huge.md").write_bytes(line * (2 * limit // len(line)))
    text = module.untracked_file_diff(tmp_path, "huge.md")
    shown = [row for row in text.splitlines() if row.startswith("+0")]
    assert 0 < len(shown) <= limit // len(line) + 1


def test_bounded_output_uses_the_sync_comparison_limits() -> None:
    big = "\n".join(f"+line {index}" for index in range(3_000))
    text, shortened = _diff().bounded_session_diff((big.encode(),))
    assert shortened
    assert len(text) <= COMPARISON_MAX_OUTPUT_CHARS
    assert len(text.splitlines()) <= COMPARISON_MAX_OUTPUT_LINES


def test_bounded_output_decodes_bad_bytes_and_keeps_small_diffs_whole() -> None:
    text, shortened = _diff().bounded_session_diff((b"+caf\xe9\n", "+tea\n"))
    assert (text, shortened) == ("+caf�\n+tea\n", False)


def test_display_copy_never_paints_an_empty_box() -> None:
    module = _diff()
    display, SessionGitDiff = module.session_git_diff_display, module.SessionGitDiff
    assert display(SessionGitDiff(False, "empty")) == "No changes to show."
    assert "Refresh" in display(SessionGitDiff(True, "error"))
    assert display(
        SessionGitDiff(True, "unavailable", message="Repository changed.")
    ) == "Repository changed."


def test_the_sync_comparison_bound_is_public() -> None:
    """Session Git shortens with the sync comparison's own bound (Step 4)."""
    from tldw_chatbook.Notes import notes_sync_conflicts

    assert callable(notes_sync_conflicts.bound_diff_output)
    assert "bound_diff_output" in notes_sync_conflicts.__all__
    assert not hasattr(notes_sync_conflicts, "_bound_diff_output")
