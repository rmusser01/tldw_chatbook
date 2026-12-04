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
    # Review I-1: never refresh (rewrite) the index or run its hook.
    assert ("-c", "diff.autoRefreshIndex=false") in pairs
    assert argv.index("diff.autoRefreshIndex=false") < diff_at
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
    assert "+caf\N{REPLACEMENT CHARACTER}" in untracked_file_diff(tmp_path, "latin.md")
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
    assert (text, shortened) == ("+caf\N{REPLACEMENT CHARACTER}\n+tea\n", False)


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


# --- Fix round 1 (TASK-34000.30 N-36 review: I-3, M2, M5) -------------------

#: Every character the review rules terminal-dangerous: C0 except tab and
#: newline, DEL, C1, the Unicode line/paragraph separators, bidi overrides
#: and isolates, and lone surrogates.
_DANGEROUS = (
    {chr(code) for code in range(0x20) if chr(code) not in "\t\n"}
    | {chr(0x7F)}
    | {chr(code) for code in range(0x80, 0xA0)}
    | {"\N{LINE SEPARATOR}", "\N{PARAGRAPH SEPARATOR}"}
    | {chr(code) for code in range(0x202A, 0x202F)}
    | {chr(code) for code in range(0x2066, 0x206A)}
)


def _dangerous_left(text: str) -> set[str]:
    return {
        character
        for character in text
        if character in _DANGEROUS or 0xD800 <= ord(character) <= 0xDFFF
    }


def test_bounded_output_makes_every_terminal_control_visible() -> None:
    """I-3: escapes follow ``sanitize_git_stderr`` / ``_sanitize_display_path``:
    ``\\xNN`` for C0, DEL, C1 and surrogate-escaped bytes, ``\\uNNNN`` for
    separators, bidi controls and other lone surrogates. Tab and newline stay;
    CRLF becomes a plain newline; a zero-width joiner (emoji) stays."""
    content = (
        "+osc \x1b]52;c;Zm9v\x07 csi \x1b[2J bs \x08 vt \x0b ff \x0c fs \x1c\n"
        "+del \x7f c1 \x9b nel \x85 ls \N{LINE SEPARATOR} ps \N{PARAGRAPH SEPARATOR}\n"
        "+bidi \N{LEFT-TO-RIGHT EMBEDDING}a\N{RIGHT-TO-LEFT OVERRIDE} \N{LEFT-TO-RIGHT ISOLATE}b\N{POP DIRECTIONAL ISOLATE} zwj \U0001F469\N{ZERO WIDTH JOINER}\U0001F4BB\ttab\r\n"
        "+cr \r alone, surrogates \ud800 \udc9b\n"
    )
    text, shortened = _diff().bounded_session_diff((content,))
    assert not shortened
    assert not _dangerous_left(text), _dangerous_left(text)
    for visible in (
        r"\x1b]52;c;Zm9v\x07", r"\x1b[2J", r"\x08", r"\x0b", r"\x0c", r"\x1c",
        r"\x7f", r"\x9b", r"\x85", "\\u2028", "\\u2029", "\\u202a", "\\u202e",
        "\\u2066", "\\u2069", r"\r alone", r"\ud800", r"\x9b",
    ):
        assert visible in text, visible
    assert "\U0001F469\N{ZERO WIDTH JOINER}\U0001F4BB\ttab\n" in text
    assert text.splitlines() == text.split("\n")[:-1]


def test_display_makes_controls_visible_in_a_diff_it_did_not_build() -> None:
    """``session_git_diff_display`` is what both Task 8 surfaces paint; it
    escapes text and messages too, so a diff built elsewhere stays safe."""
    module = _diff()
    shown = module.session_git_diff_display(
        module.SessionGitDiff(False, "ready", text="+\x1b[2Jx\N{LINE SEPARATOR}+++ forged\n")
    )
    assert not _dangerous_left(shown) and r"\x1b[2J" in shown
    assert not any(line.startswith("+++ forged") for line in shown.splitlines())
    message = module.session_git_diff_display(
        module.SessionGitDiff(True, "error", message="bad \x1b[31m")
    )
    assert message == r"bad \x1b[31m"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX names")
def test_a_new_file_name_with_a_line_separator_cannot_paint_a_line(tmp_path) -> None:
    """I-3: U+2028 and NEL are bytes >= 0x80, which Git's quoting (and
    ``_header_path``) leaves alone; the display escape catches them."""
    name = "x\N{LINE SEPARATOR}+++ forged \x85-also.md"
    (tmp_path / name).write_text("body\n", encoding="utf-8")
    text, _ = _diff().bounded_session_diff(
        (_diff().untracked_file_diff(tmp_path, name),)
    )
    assert "\\u2028+++ forged \\x85-also.md" in text, text
    lines = text.splitlines()
    assert not any(line.startswith(("+++ forged", "-also")) for line in lines)


def test_a_new_file_splits_lines_only_on_newline(tmp_path) -> None:
    """M5: Git splits on ``\\n`` only. ``str.splitlines`` would break this
    one line in four and count ``+1,4``; CRLF lines lose only their CR."""
    untracked_file_diff = _diff().untracked_file_diff
    (tmp_path / "vt.md").write_bytes(b"a\x0bb\x0cc\x1cd\n")
    text = untracked_file_diff(tmp_path, "vt.md")
    assert "@@ -0,0 +1 @@" in text, text
    assert [line for line in text.split("\n") if line.startswith("+") and not line.startswith("+++")] == ["+a\x0bb\x0cc\x1cd"]
    (tmp_path / "crlf.md").write_bytes(b"x\r\ny\r\n")
    crlf = untracked_file_diff(tmp_path, "crlf.md")
    assert "@@ -0,0 +1,2 @@" in crlf and "+x\n+y\n" in crlf and "\r" not in crlf
    (tmp_path / "empty.md").write_bytes(b"")
    assert "+" not in untracked_file_diff(tmp_path, "empty.md").split("\n", 1)[1]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
@pytest.mark.parametrize("walk", ["dir_fd", "resolve_fallback"])
def test_a_new_file_never_follows_a_swapped_parent_directory(
    tmp_path, monkeypatch, walk
) -> None:
    """M2: ``O_NOFOLLOW`` guards only the last component. A folder swapped
    for a link after the endpoint check must not lead the read outside --
    by the ``dir_fd`` walk, or by the resolve check used where ``os.open``
    takes no ``dir_fd`` (Windows), forced here by hiding the support."""
    module = _diff()
    if walk == "resolve_fallback":
        monkeypatch.setattr(module.os, "supports_dir_fd", set())
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "deep.md").write_text("inside\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "deep.md").write_text("private outside\n", encoding="utf-8")
    untracked_file_diff = module.untracked_file_diff
    assert "+inside" in untracked_file_diff(root, "sub/deep.md")
    (root / "sub" / "deep.md").unlink()
    (root / "sub").rmdir()
    (root / "sub").symlink_to(outside, target_is_directory=True)
    text = untracked_file_diff(root, "sub/deep.md")
    assert "private" not in text, text
    assert "could not be read" in text
