"""Session Git diffs against a real repository (TASK-34000.30, N-36).

Every case runs the real ``FileNotesGitService`` over the real process
runner and a real ``git`` in ``tmp_path`` (the integration suite's
disposable repository: private HOME, no global or system config). Paths
come from the session owner, never from the UI.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Awaitable, Mapping, Sequence
from pathlib import Path

import pytest

from Tests.Notes.test_file_notes_git_integration import (
    _change,
    _disposable_repository,
)
from tldw_chatbook.Notes.file_notes_git_service import (
    AsyncGitProcessRunner,
    FileNotesGitService,
    GitCommandResult,
    GitStatusAdmissionError,
)
from tldw_chatbook.Notes.file_notes_session_owner import FileNotesSessionOwner
from tldw_chatbook.Notes.notes_sync_conflicts import (
    COMPARISON_MAX_OUTPUT_CHARS,
    COMPARISON_MAX_OUTPUT_LINES,
)

pytestmark = pytest.mark.asyncio

HOSTILE_NAMES = ["-n.md", "--output=pwned.md", "a;b $(touch hacked).md"] + (
    [] if sys.platform == "win32" else ["x|y&z.md"]
)


async def _trusted(repository, *changes):
    """A trusted service whose session recorded ``changes`` (ids 1..n)."""
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    for item in changes:
        assert owner.record_change(binding, item.change)
    service = FileNotesGitService(
        owner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    discovery = await service.discover(binding)
    assert discovery.repository is not None
    assert owner.publish_trust(binding, discovery.repository)
    return binding, service


def _driver(tmp_path: Path, name: str) -> tuple[Path, Path]:
    """A shell command that leaves ``<name>-ran`` behind if Git runs it."""
    marker = tmp_path / f"{name}-ran"
    driver = tmp_path / f"{name}.sh"
    driver.write_text(f"#!/bin/sh\ntouch '{marker}'\necho DRIVER\n", encoding="utf-8")
    driver.chmod(0o755)
    return driver, marker


async def test_staged_and_unstaged_rows_each_show_their_own_change(tmp_path) -> None:
    """AC#7. RED on dev: FileNotesGitService has no start_diff."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "b.md").write_text("b one\n", encoding="utf-8")
    repository.run("add", "--", "b.md")
    repository.run("commit", "-m", "b")
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    (repository.path / "b.md").write_text("b two\n", encoding="utf-8")
    repository.run("add", "--", "b.md")
    binding, service = await _trusted(
        repository,
        _change(1, "modified", "tracked.md"),
        _change(2, "modified", "b.md"),
    )
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        staged = await service.start_diff(binding, (2,), staged=True)
        assert unstaged.state == "ready"
        assert "-initial" in unstaged.text and "+edited" in unstaged.text
        assert "b.md" not in unstaged.text
        assert staged.state == "ready"
        assert "-b one" in staged.text and "+b two" in staged.text
        assert "tracked.md" not in staged.text
        assert (await service.start_diff(binding, (1,), staged=True)).state == "empty"
        assert (await service.start_diff(binding, (2,), staged=False)).state == "empty"
    finally:
        await service.shutdown()


async def test_a_new_untracked_file_shows_its_whole_text(tmp_path) -> None:
    """Review Focus 2: ``git diff`` prints nothing for it; the view must not."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "new.md").write_text("first line\nsecond line\n", encoding="utf-8")
    (repository.path / "latin.md").write_bytes(b"caf\xe9\n")
    binding, service = await _trusted(
        repository,
        _change(1, "created", "new.md"),
        _change(2, "created", "latin.md"),
    )
    try:
        diff = await service.start_diff(binding, (1,), staged=False)
        assert diff.state == "ready"
        assert "+first line" in diff.text and "+second line" in diff.text
        assert "b/new.md" in diff.text
        latin = await service.start_diff(binding, (2,), staged=False)
        assert "+caf\N{REPLACEMENT CHARACTER}" in latin.text
    finally:
        await service.shutdown()


async def test_a_large_edit_is_bounded_to_the_comparison_limits(tmp_path) -> None:
    """AC#7: the same display limits as the sync comparison, flagged."""
    repository = _disposable_repository(tmp_path)
    big = repository.path / "big.md"
    big.write_text("".join(f"line {index}\n" for index in range(3_000)), encoding="utf-8")
    repository.run("add", "--", "big.md")
    repository.run("commit", "-m", "big")
    big.write_text("".join(f"edit {index}\n" for index in range(3_000)), encoding="utf-8")
    binding, service = await _trusted(repository, _change(1, "modified", "big.md"))
    try:
        diff = await service.start_diff(binding, (1,), staged=False)
        assert diff.state == "ready" and diff.shortened
        assert len(diff.text) <= COMPARISON_MAX_OUTPUT_CHARS
        assert len(diff.text.splitlines()) <= COMPARISON_MAX_OUTPUT_LINES
    finally:
        await service.shutdown()


async def test_a_huge_file_is_bounded_before_it_is_read_whole(tmp_path) -> None:
    """Git's output past the stdout cap is dropped while the child drains,
    and a huge new file is read only up to its limit: both end shortened
    within the display limits."""
    repository = _disposable_repository(tmp_path)
    huge = repository.path / "huge.md"
    huge.write_bytes(b"".join(b"old %07d\n" % index for index in range(200_000)))
    repository.run("add", "--", "huge.md")
    repository.run("commit", "-m", "huge")
    huge.write_bytes(b"".join(b"new %07d\n" % index for index in range(200_000)))
    (repository.path / "huge-new.md").write_bytes(
        b"".join(b"fresh %07d\n" % index for index in range(200_000))
    )
    binding, service = await _trusted(
        repository,
        _change(1, "modified", "huge.md"),
        _change(2, "created", "huge-new.md"),
    )
    try:
        tracked = await service.start_diff(binding, (1,), staged=False)
        untracked = await service.start_diff(binding, (2,), staged=False)
        repository.run("add", "--", "huge.md")
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    for diff in (tracked, untracked, staged):
        assert diff.state == "ready" and diff.shortened, diff.state
        assert len(diff.text) <= COMPARISON_MAX_OUTPUT_CHARS
        assert len(diff.text.splitlines()) <= COMPARISON_MAX_OUTPUT_LINES
    # Git prints the whole removal before the addition; the cut lands in it.
    assert "-old 0000000" in tracked.text and "-old 0000000" in staged.text
    assert "+fresh 0000000" in untracked.text


async def test_many_new_files_stop_being_read_at_the_cap(tmp_path, monkeypatch) -> None:
    """New files are read from disk only until the diff reaches Git's own
    stdout cap, so a diff over many new files stays bounded in memory too.
    The real reader is spied on (it still runs), not replaced."""
    import tldw_chatbook.Notes.file_notes_git_diff as diff_module

    read: list[str] = []
    real_reader = diff_module.untracked_file_diff

    def counting_reader(worktree_root: Path, repository_path: str) -> str:
        read.append(repository_path)
        return real_reader(worktree_root, repository_path)

    monkeypatch.setattr(diff_module, "untracked_file_diff", counting_reader)
    repository = _disposable_repository(tmp_path)
    names = [f"new-{index:02d}.md" for index in range(12)]
    body = b"".join(b"line %05d\n" % index for index in range(10_000))
    for name in names:
        (repository.path / name).write_bytes(body)
    binding, service = await _trusted(
        repository,
        *(_change(sequence, "created", name) for sequence, name in enumerate(names, 1)),
    )
    try:
        diff = await service.start_diff(
            binding, tuple(range(1, len(names) + 1)), staged=False
        )
    finally:
        await service.shutdown()
    assert diff.state == "ready" and diff.shortened
    assert len(diff.text) <= COMPARISON_MAX_OUTPUT_CHARS
    per_file = len(real_reader(repository.path, names[0]))
    assert 0 < len(read) <= diff_module.DIFF_STDOUT_LIMIT_BYTES // per_file + 1
    assert len(read) < len(names), read


async def test_a_hostile_filename_diffs_correctly_and_cannot_steer_git(
    tmp_path, monkeypatch
) -> None:
    """AC#8: '-'-prefixed and shell-metacharacter names, staged and unstaged."""
    repository = _disposable_repository(tmp_path)
    for name in HOSTILE_NAMES:
        (repository.path / name).write_text("old\n", encoding="utf-8")
        repository.run("add", "--", name)
    repository.run("commit", "-m", "hostile names")
    listed = repository.run("ls-files", "-z").stdout.split(b"\0")
    assert {os.fsencode(name) for name in HOSTILE_NAMES} <= set(listed)
    for name in HOSTILE_NAMES:
        (repository.path / name).write_text("new\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    binding, service = await _trusted(
        repository,
        *(
            _change(sequence, "modified", name)
            for sequence, name in enumerate(HOSTILE_NAMES, start=1)
        ),
    )
    try:
        for group_id, name in enumerate(HOSTILE_NAMES, start=1):
            unstaged = await service.start_diff(binding, (group_id,), staged=False)
            assert f"diff --git a/{name} b/{name}" in unstaged.text, unstaged.text
            assert "-old" in unstaged.text and "+new" in unstaged.text
            repository.run("add", "--", name)
            staged = await service.start_diff(binding, (group_id,), staged=True)
            assert f"diff --git a/{name} b/{name}" in staged.text, staged.text
            assert "-old" in staged.text and "+new" in staged.text
    finally:
        await service.shutdown()
    assert not (repository.path / "pwned.md").exists()
    for place in (repository.path, tmp_path, Path.cwd()):
        assert not (place / "hacked").exists(), place


async def test_a_new_file_with_a_hostile_name_is_listed_literally(
    tmp_path, monkeypatch
) -> None:
    """AC#8 for files Git does not track yet: the ``ls-files`` probe that
    tells new from tracked takes the same names after ``--``; once staged,
    ``git diff --cached`` shows each one as a new file."""
    repository = _disposable_repository(tmp_path)
    for name in HOSTILE_NAMES:
        (repository.path / name).write_text(f"body of {name}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    binding, service = await _trusted(
        repository,
        *(
            _change(sequence, "created", name)
            for sequence, name in enumerate(HOSTILE_NAMES, start=1)
        ),
    )
    try:
        for group_id, name in enumerate(HOSTILE_NAMES, start=1):
            unstaged = await service.start_diff(binding, (group_id,), staged=False)
            assert unstaged.state == "ready", unstaged
            assert f"+++ b/{name}" in unstaged.text and f"+body of {name}" in unstaged.text
            repository.run("add", "--", name)
            assert (
                await service.start_diff(binding, (group_id,), staged=False)
            ).state == "empty"
            staged = await service.start_diff(binding, (group_id,), staged=True)
            assert f"diff --git a/{name} b/{name}" in staged.text, staged.text
            assert "new file mode" in staged.text and f"+body of {name}" in staged.text
    finally:
        await service.shutdown()
    assert not (repository.path / "pwned.md").exists()
    for place in (repository.path, tmp_path, Path.cwd()):
        assert not (place / "hacked").exists(), place


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX names")
async def test_a_glob_or_magic_name_matches_only_itself(tmp_path) -> None:
    """AC#8: a name that is a glob or pathspec magic is one literal path.
    As a pathspec, ``*.md`` would sweep in every note, ``[ab].md`` would
    match ``a.md``, and ``:(exclude)x.md`` would diff everything else."""
    repository = _disposable_repository(tmp_path)
    names = ["*.md", "[ab].md", ":(exclude)x.md"]
    for name in (*names, "a.md"):
        (repository.path / name).write_text("old\n", encoding="utf-8")
        repository.run("--literal-pathspecs", "add", "--", name)
    repository.run("commit", "-m", "glob names")
    for name in (*names, "a.md", "tracked.md"):
        (repository.path / name).write_text("new\n", encoding="utf-8")
    binding, service = await _trusted(
        repository,
        *(_change(sequence, "modified", name) for sequence, name in enumerate(names, 1)),
    )
    try:
        for group_id, name in enumerate(names, start=1):
            for staged in (False, True):
                if staged:
                    repository.run("--literal-pathspecs", "add", "--", name)
                diff = await service.start_diff(binding, (group_id,), staged=staged)
                headers = [
                    line for line in diff.text.splitlines() if line.startswith("diff --git")
                ]
                assert headers == [f"diff --git a/{name} b/{name}"], diff.text
    finally:
        await service.shutdown()


@pytest.mark.skipif(sys.platform != "darwin" and sys.platform != "linux", reason="POSIX names")
async def test_control_character_and_unicode_names_show_their_own_diff(tmp_path) -> None:
    """A newline or tab in a name is C-quoted in the header (it cannot forge
    a second line); a unicode name reads as written. Both names are free of
    combining forms, so macOS precomposition cannot rewrite them (lesson
    TASK-38463): ``ls-files -z`` proves the stored bytes."""
    repository = _disposable_repository(tmp_path)
    control = "line\nbreak\tname.md"
    unicode = "snowman \N{SNOWMAN} \N{CJK UNIFIED IDEOGRAPH-65E5}\N{CJK UNIFIED IDEOGRAPH-672C}.md"
    for name in (control, unicode):
        (repository.path / name).write_text("old\n", encoding="utf-8")
        repository.run("add", "--", name)
    repository.run("commit", "-m", "names")
    listed = set(repository.run("ls-files", "-z").stdout.split(b"\0"))
    assert {os.fsencode(control), os.fsencode(unicode)} <= listed
    for name in (control, unicode):
        (repository.path / name).write_text("new\n", encoding="utf-8")
    binding, service = await _trusted(
        repository,
        _change(1, "modified", control),
        _change(2, "modified", unicode),
    )
    try:
        quoted = await service.start_diff(binding, (1,), staged=False)
        readable = await service.start_diff(binding, (2,), staged=False)
    finally:
        await service.shutdown()
    assert 'diff --git "a/line\\nbreak\\tname.md" "b/line\\nbreak\\tname.md"' in quoted.text
    assert "-old" in quoted.text and "+new" in quoted.text
    assert f"diff --git a/{unicode} b/{unicode}" in readable.text, readable.text
    assert "-old" in readable.text and "+new" in readable.text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell drivers")
async def test_external_diff_and_textconv_drivers_never_run(tmp_path) -> None:
    """Q2 boundary: a configured ext-diff or textconv driver is never run."""
    repository = _disposable_repository(tmp_path)
    marker = tmp_path / "driver-ran"
    driver = tmp_path / "driver.sh"
    driver.write_text(f"#!/bin/sh\ntouch '{marker}'\necho DRIVER\n", encoding="utf-8")
    driver.chmod(0o755)
    for key in ("diff.external", "diff.evil.textconv", "diff.evil.command"):
        repository.run("config", "--local", key, str(driver))
    (repository.path / ".gitattributes").write_text("*.md diff=evil\n", encoding="utf-8")
    repository.run("add", "--", ".gitattributes")
    repository.run("commit", "-m", "attributes")
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    binding, service = await _trusted(repository, _change(1, "modified", "tracked.md"))
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        repository.run("add", "--", "tracked.md")
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    for diff in (unstaged, staged):
        assert "+edited" in diff.text and "DRIVER" not in diff.text
    assert not marker.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell drivers")
async def test_pager_colour_and_fsmonitor_settings_never_apply(tmp_path) -> None:
    """Q2 boundary: the repository's pager, colour and fsmonitor settings,
    and an ambient GIT_EXTERNAL_DIFF / GIT_PAGER / PAGER, change nothing:
    no command runs and no colour escape reaches the text."""
    repository = _disposable_repository(tmp_path)
    pager, pager_marker = _driver(tmp_path, "pager")
    monitor, monitor_marker = _driver(tmp_path, "fsmonitor")
    external, external_marker = _driver(tmp_path, "external")
    for key, value in (
        ("core.pager", str(pager)),
        ("pager.diff", str(pager)),
        ("color.ui", "always"),
        ("color.diff", "always"),
        ("core.fsmonitor", str(monitor)),
    ):
        repository.run("config", "--local", key, value)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
    service = FileNotesGitService(
        owner,
        git_executable=repository.git,
        environment={
            **repository.service_environment,
            "GIT_EXTERNAL_DIFF": str(external),
            "GIT_PAGER": str(pager),
            "PAGER": str(pager),
        },
    )
    try:
        discovery = await service.discover(binding)
        assert discovery.repository is not None
        assert owner.publish_trust(binding, discovery.repository)
        unstaged = await service.start_diff(binding, (1,), staged=False)
        # The test's own ``git add`` would run the hook: switch it off here.
        repository.run("-c", "core.fsmonitor=false", "add", "--", "tracked.md")
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    for diff in (unstaged, staged):
        assert diff.state == "ready", diff
        assert "+edited" in diff.text and "DRIVER" not in diff.text
        assert "\x1b" not in diff.text
    for marker in (pager_marker, monitor_marker, external_marker):
        assert not marker.exists(), marker.name


async def test_a_conflicted_file_shows_its_unmerged_diff(tmp_path) -> None:
    """Pre-flight R4 (AC#7 ruling): a conflict row OFFERS View diff, and Git
    shows the unmerged (combined) diff with both sides' lines."""
    repository = _disposable_repository(tmp_path)
    repository.run("checkout", "-b", "other")
    (repository.path / "tracked.md").write_text("theirs\n", encoding="utf-8")
    repository.run("commit", "-am", "theirs")
    repository.run("checkout", "main")
    (repository.path / "tracked.md").write_text("ours\n", encoding="utf-8")
    repository.run("commit", "-am", "ours")
    merged = repository.run("merge", "other", check=False)
    assert merged.returncode != 0, "the merge was expected to conflict"
    binding, service = await _trusted(repository, _change(1, "modified", "tracked.md"))
    try:
        diff = await service.start_diff(binding, (1,), staged=False)
    finally:
        await service.shutdown()
    assert diff.state == "ready", diff
    assert "ours" in diff.text and "theirs" in diff.text
    assert "<<<<<<<" in diff.text


async def test_a_deleted_file_shows_its_removed_lines(tmp_path) -> None:
    """A deletion reads as removed lines, unstaged and staged; it is never
    mistaken for a new file (it is still in the index until staged)."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").unlink()
    binding, service = await _trusted(repository, _change(1, "deleted", "tracked.md"))
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        repository.run("rm", "--cached", "--quiet", "--", "tracked.md")
        staged = await service.start_diff(binding, (1,), staged=True)
        after_stage = await service.start_diff(binding, (1,), staged=False)
    finally:
        await service.shutdown()
    for diff in (unstaged, staged):
        assert diff.state == "ready", diff
        assert "deleted file mode" in diff.text and "-initial" in diff.text
    assert after_stage.state == "empty", after_stage


async def test_a_renamed_file_shows_both_of_its_paths(tmp_path) -> None:
    """A move is one session group with two endpoints. With renames off,
    the old path reads as deleted and the new path as added, unstaged (the
    new path is read from disk) and staged."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").rename(repository.path / "renamed.md")
    binding, service = await _trusted(
        repository, _change(1, "moved", "tracked.md", "renamed.md")
    )
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        repository.run("add", "--all", "--", "tracked.md", "renamed.md")
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    for diff in (unstaged, staged):
        assert diff.state == "ready", diff
        assert "-initial" in diff.text and "+initial" in diff.text
        assert "a/tracked.md" in diff.text and "b/renamed.md" in diff.text
        assert "rename from" not in diff.text
    assert "New file, not tracked by Git yet: b/renamed.md" in unstaged.text
    assert "new file mode" in staged.text


async def test_a_binary_file_is_named_not_painted(tmp_path) -> None:
    """A tracked binary edit reads as Git's one-line summary; a new binary
    file is named, never painted as bytes."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "blob.md").write_bytes(b"\x00\x01old")
    repository.run("add", "--", "blob.md")
    repository.run("commit", "-m", "blob")
    (repository.path / "blob.md").write_bytes(b"\x00\x02new")
    (repository.path / "fresh.md").write_bytes(b"\x00\x03fresh")
    binding, service = await _trusted(
        repository,
        _change(1, "modified", "blob.md"),
        _change(2, "created", "fresh.md"),
    )
    try:
        tracked = await service.start_diff(binding, (1,), staged=False)
        untracked = await service.start_diff(binding, (2,), staged=False)
    finally:
        await service.shutdown()
    assert tracked.state == "ready"
    assert "Binary files a/blob.md and b/blob.md differ" in tracked.text
    assert untracked.state == "ready"
    assert "New file b/fresh.md \N{EM DASH} binary, not shown." in untracked.text
    assert "\x00" not in tracked.text + untracked.text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
async def test_a_link_to_outside_the_repository_is_never_read(tmp_path) -> None:
    """The endpoint check refuses a symlink before any read; the diff is
    unavailable with the row's own reason and never shows the target."""
    repository = _disposable_repository(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("private outside text\n", encoding="utf-8")
    (repository.path / "link.md").symlink_to(secret)
    binding, service = await _trusted(repository, _change(1, "created", "link.md"))
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    for diff in (unstaged, staged):
        assert diff.state == "unavailable", diff
        assert diff.message
        assert "private" not in diff.text + diff.message


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
@pytest.mark.timeout(10)
async def test_a_fifo_endpoint_never_blocks_the_diff(tmp_path) -> None:
    """Pre-flight R2: a FIFO in the session is refused, never opened."""
    repository = _disposable_repository(tmp_path)
    os.mkfifo(repository.path / "pipe.md")
    binding, service = await _trusted(repository, _change(1, "created", "pipe.md"))
    try:
        diff = await service.start_diff(binding, (1,), staged=False)
    finally:
        await service.shutdown()
    assert diff.state == "unavailable", diff
    assert diff.message == "Non-regular endpoints are unsupported"


async def test_admission_refuses_untrusted_stale_unknown_and_shut_down(
    tmp_path,
) -> None:
    """``start_diff`` admits like status: synchronously typed refusals, and a
    group the session no longer holds reads as unavailable, not a crash."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
    service = FileNotesGitService(
        owner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    discovery = await service.discover(binding)
    assert discovery.repository is not None
    with pytest.raises(GitStatusAdmissionError) as untrusted:
        service.start_diff(binding, (1,), staged=False)
    assert untrusted.value.reason == "untrusted"
    assert owner.publish_trust(binding, discovery.repository)
    unknown = await service.start_diff(binding, (99,), staged=False)
    assert unknown.state == "unavailable" and unknown.message
    other = tmp_path / "other"
    other.mkdir()
    owner.select_root(other)
    with pytest.raises(GitStatusAdmissionError) as stale:
        service.start_diff(binding, (1,), staged=False)
    assert stale.value.reason == "stale_binding"
    await service.shutdown()
    with pytest.raises(GitStatusAdmissionError) as sealed:
        service.start_diff(owner.current_binding(), (1,), staged=False)
    assert sealed.value.reason == "shutdown"


async def test_maintenance_closing_after_admission_reads_as_unavailable(
    tmp_path,
) -> None:
    """A diff admitted just before File Notes maintenance closes admission
    ends ``unavailable``; its first Git child (the repository revalidation,
    a maintenance query) must not escape as a RuntimeError."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
    service = FileNotesGitService(
        owner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    try:
        discovery = await service.discover(binding)
        assert discovery.repository is not None
        assert owner.publish_trust(binding, discovery.repository)
        admitted = service.start_diff(binding, (1,), staged=False)
        owner._maintenance_close_admission()
        diff = await admitted
    finally:
        await service.shutdown()
    assert diff.state == "unavailable", diff
    assert diff.message and "maintenance" in diff.message.lower()


class _TimedOutDiffRunner:
    """The real runner, except ``git diff`` reports a timeout with output."""

    def __init__(self) -> None:
        self.delegate = AsyncGitProcessRunner()
        self.diff_limits: list[int | None] = []

    async def run(
        self,
        argv: Sequence[str | bytes],
        *,
        cwd: str,
        environment: Mapping[str, str],
        stdin: bytes | None = None,
        timeout: float | None = None,
        stdout_limit: int | None = None,
        stderr_limit: int | None = None,
    ) -> GitCommandResult:
        if "diff" in argv:
            self.diff_limits.append(stdout_limit)
            return GitCommandResult(
                None, b"+partial\n", b"", timed_out=True, output_overflow=True
            )
        return await self.delegate.run(
            argv,
            cwd=cwd,
            environment=environment,
            stdin=stdin,
            timeout=timeout,
        )

    def shutdown(self) -> Awaitable[bool]:
        return self.delegate.shutdown()


async def test_a_timed_out_diff_is_an_error_not_a_shortened_diff(tmp_path) -> None:
    """A child stopped at the status timeout printed only part of the diff;
    showing it as "shortened" would pass a cut-off read as the display
    bound. It reads as an error, and the diff child was given the cap."""
    from tldw_chatbook.Notes.file_notes_git_diff import DIFF_STDOUT_LIMIT_BYTES

    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
    runner = _TimedOutDiffRunner()
    service = FileNotesGitService(
        owner,
        runner=runner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    try:
        discovery = await service.discover(binding)
        assert discovery.repository is not None
        assert owner.publish_trust(binding, discovery.repository)
        diff = await service.start_diff(binding, (1,), staged=False)
    finally:
        await service.shutdown()
    assert runner.diff_limits == [DIFF_STDOUT_LIMIT_BYTES]
    assert diff.state == "error", diff
    assert "+partial" not in diff.text


async def test_status_still_runs_on_a_runner_without_stdout_limit(tmp_path) -> None:
    """Pre-flight R2: ``_run_status_command`` forwards ``stdout_limit`` only
    when it is not None. The suite's fake runners (``_RecordingRunner`` here;
    15 more in ``test_file_notes_git_service.py``; ``_PathspecRecordingRunner``
    in the UI suite) take no such keyword, so forwarding ``None`` would turn
    every status read into a TypeError. A guard: green on dev."""
    from Tests.Notes.test_file_notes_git_integration import _RecordingRunner

    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
    runner = _RecordingRunner()
    service = FileNotesGitService(
        owner,
        runner=runner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    try:
        discovery = await service.discover(binding)
        assert discovery.repository is not None
        assert owner.publish_trust(binding, discovery.repository)
        status = await service.start_status(binding, owner.snapshot(binding).changes)
    finally:
        await service.shutdown()
    assert status.state == "ready", status
    assert runner.calls, "the recording runner saw no git call"


# --- Fix round 1 (TASK-34000.30 N-36 security review) -----------------------


class _SpyRunner:
    """The real runner, recording the limits each ``git diff`` child got."""

    def __init__(self) -> None:
        self.delegate = AsyncGitProcessRunner()
        self.diff_limits: list[tuple[int | None, int | None]] = []
        self.diff_environments: list[dict[str, str]] = []

    async def run(
        self,
        argv: Sequence[str | bytes],
        *,
        cwd: str,
        environment: Mapping[str, str],
        stdin: bytes | None = None,
        timeout: float | None = None,
        stdout_limit: int | None = None,
        stderr_limit: int | None = None,
    ) -> GitCommandResult:
        if "diff" in argv:
            self.diff_limits.append((stdout_limit, stderr_limit))
            self.diff_environments.append(dict(environment))
        return await self.delegate.run(
            argv,
            cwd=cwd,
            environment=environment,
            stdin=stdin,
            timeout=timeout,
            stdout_limit=stdout_limit,
            stderr_limit=stderr_limit,
        )

    def shutdown(self) -> Awaitable[bool]:
        return self.delegate.shutdown()


def _index_fingerprint(repository) -> tuple[int, int, bytes]:
    index = repository.path / ".git" / "index"
    facts = index.stat()
    return facts.st_ino, facts.st_mtime_ns, index.read_bytes()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX hooks")
async def test_an_unstaged_diff_never_writes_the_index_or_runs_its_hook(
    tmp_path,
) -> None:
    """I-1 (AC#7 "read-only"): ``git diff`` refreshes a stat-dirty entry
    whose bytes are unchanged -- it takes ``index.lock``, rewrites
    ``.git/index`` and runs ``post-index-change`` -- unless
    ``diff.autoRefreshIndex`` is off. ``GIT_OPTIONAL_LOCKS=0`` does not stop
    it. The index must stay byte- and stat-identical and the hook silent."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "b.md").write_text("b one\n", encoding="utf-8")
    repository.run("add", "--", "b.md")
    repository.run("commit", "-m", "b")
    hook, marker = _driver(tmp_path, "post-index-change")
    hooks = repository.path / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "post-index-change").write_text(hook.read_text(), encoding="utf-8")
    (hooks / "post-index-change").chmod(0o755)
    # tracked.md: same bytes, newer mtime (stat-dirty only); b.md: a real edit.
    tracked = repository.path / "tracked.md"
    later = tracked.stat().st_mtime_ns + 5_000_000_000
    os.utime(tracked, ns=(later, later))
    (repository.path / "b.md").write_text("b two, longer\n", encoding="utf-8")
    before = _index_fingerprint(repository)
    binding, service = await _trusted(
        repository,
        _change(1, "modified", "tracked.md"),
        _change(2, "modified", "b.md"),
    )
    try:
        diff = await service.start_diff(binding, (1, 2), staged=False)
    finally:
        await service.shutdown()
    assert diff.state == "ready", diff
    assert "+b two, longer" in diff.text and "a/tracked.md" not in diff.text
    index_unchanged = _index_fingerprint(repository) == before
    hook_ran = marker.exists()
    assert (index_unchanged, hook_ran) == (True, False), (
        "a read-only diff rewrote .git/index or ran post-index-change"
    )


async def _partial_clone(tmp_path):
    """A ``blob:none`` clone of a ``file://`` origin whose configured
    ``remote.origin.uploadpack`` leaves a marker if any transport runs."""
    from Tests.Notes.test_file_notes_git_integration import _Repository

    origin = _disposable_repository(tmp_path, name="origin")
    origin.run("config", "--local", "uploadpack.allowFilter", "true")
    origin.run("config", "--local", "uploadpack.allowAnySHA1InWant", "true")
    clone_path = tmp_path / "clone"
    origin.run(
        "-c",
        "protocol.file.allow=always",
        "clone",
        "-q",
        "--filter=blob:none",
        "--no-checkout",
        f"file://{origin.path}",
        str(clone_path),
        cwd=tmp_path,
    )
    clone = _Repository(
        git=origin.git,
        path=clone_path,
        environment=origin.environment,
        service_environment=origin.service_environment,
    )
    marker = tmp_path / "uploadpack-ran"
    uploadpack = tmp_path / "uploadpack.sh"
    uploadpack.write_text(
        f"#!/bin/sh\ntouch '{marker}'\nexec git-upload-pack \"$@\"\n", encoding="utf-8"
    )
    uploadpack.chmod(0o755)
    clone.run("config", "--local", "remote.origin.uploadpack", str(uploadpack))
    clone.run("read-tree", "HEAD")
    return clone, marker


def _missing_objects(repository) -> set[str]:
    listed = repository.run("rev-list", "--objects", "--missing=print", "HEAD")
    return {
        line for line in listed.stdout.decode().splitlines() if line.startswith("?")
    }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX transport script")
async def test_a_partial_clone_never_fetches_or_runs_its_transport(tmp_path) -> None:
    """I-2 (AC#7 "read-only"): a diff that needs a blob the partial clone
    lacks must not lazy-fetch it -- no network, no new objects, and no
    repo-configured transport command (here ``remote.origin.uploadpack``),
    staged or unstaged. It ends as a clear ``error``, never a crash."""
    clone, marker = await _partial_clone(tmp_path)
    missing = _missing_objects(clone)
    assert missing, "the clone was expected to lack the tracked blob"
    (clone.path / "tracked.md").write_text("edited, longer\n", encoding="utf-8")
    binding, service = await _trusted(clone, _change(1, "modified", "tracked.md"))
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        new_blob = clone.run(
            "hash-object", "-w", "--", "tracked.md"
        ).stdout.decode().strip()
        clone.run("update-index", "--cacheinfo", f"100644,{new_blob},tracked.md")
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    observed = {
        "states": (unstaged.state, staged.state),
        "transport ran": marker.exists(),
        "objects fetched": _missing_objects(clone) != missing,
    }
    assert observed == {
        "states": ("error", "error"),
        "transport ran": False,
        "objects fetched": False,
    }
    assert unstaged.message and staged.message


async def test_terminal_controls_in_content_and_names_are_made_visible(
    tmp_path,
) -> None:
    """I-3: ESC/OSC/CSI, C1, U+2028 and bidi controls in a note's content,
    staged and unstaged and in a new file, reach ``SessionGitDiff.text`` only
    as visible escapes; a name holding U+2028 or NEL cannot paint a forged
    ``+++`` or ``-`` line once a view splits the text into lines."""
    repository = _disposable_repository(tmp_path)
    hostile = "pwn \x1b]52;c;Zm9v\x07 \x1b[2J c1 \x9b ls \N{LINE SEPARATOR} rlo \N{RIGHT-TO-LEFT OVERRIDE}!\n"
    forged = ["x\N{LINE SEPARATOR}+++ forged.md", "y\x85-forged line.md"]
    for name in forged:
        (repository.path / name).write_text("old\n", encoding="utf-8")
        repository.run("add", "--", name)
    repository.run("commit", "-m", "names")
    (repository.path / "tracked.md").write_text(hostile, encoding="utf-8")
    for name in forged:
        (repository.path / name).write_text("new\n", encoding="utf-8")
    (repository.path / "fresh.md").write_text(hostile, encoding="utf-8")
    binding, service = await _trusted(
        repository,
        _change(1, "modified", "tracked.md"),
        _change(2, "modified", forged[0]),
        _change(3, "modified", forged[1]),
        _change(4, "created", "fresh.md"),
    )
    try:
        diffs = [
            await service.start_diff(binding, (1, 2, 3, 4), staged=False),
        ]
        repository.run("add", "--", "tracked.md", *forged)
        diffs.append(await service.start_diff(binding, (1, 2, 3), staged=True))
    finally:
        await service.shutdown()
    for diff in diffs:
        assert diff.state == "ready", diff
        dangerous = {
            character
            for character in diff.text
            if ord(character) < 0x20 and character not in "\t\n"
            or 0x7F <= ord(character) <= 0x9F
            or character in "\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}\N{LEFT-TO-RIGHT EMBEDDING}\N{RIGHT-TO-LEFT EMBEDDING}\N{POP DIRECTIONAL FORMATTING}\N{LEFT-TO-RIGHT OVERRIDE}\N{RIGHT-TO-LEFT OVERRIDE}"
        }
        assert not dangerous, (dangerous, diff.text)
        assert r"\x1b]52;c;Zm9v\x07" in diff.text and r"\x1b[2J" in diff.text
        assert r"\x9b" in diff.text and "\\u2028" in diff.text and "\\u202e" in diff.text
        assert "x\\u2028+++ forged.md" in diff.text
        assert r"y\x85-forged line.md" in diff.text
        for line in diff.text.splitlines():
            assert not line.startswith(("+++ forged", "-forged")), line
    assert "New file, not tracked by Git yet: b/fresh.md" in diffs[0].text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell filter")
async def test_a_failing_git_after_overflowing_output_is_an_error(tmp_path) -> None:
    """M1: any non-zero exit is an error. Here a required clean filter fails
    on the second path after Git printed >2 MB for the first; the brief's
    "non-zero but overflowed" exemption showed that as a shortened diff."""
    repository = _disposable_repository(tmp_path)
    big = repository.path / "a-big.md"
    big.write_bytes(b"".join(b"old %07d\n" % index for index in range(100_000)))
    (repository.path / "z-fail.md").write_text("z old\n", encoding="utf-8")
    # Backdate both, so the index never holds them as racily clean (a racy
    # entry is smudged to size 0, and Git then runs the filter -- and dies --
    # while comparing stat data, before it prints anything).
    past = time.time_ns() - 100_000_000_000
    for name in ("a-big.md", "z-fail.md"):
        os.utime(repository.path / name, ns=(past, past))
    repository.run("add", "--", "a-big.md", "z-fail.md")
    repository.run("commit", "-m", "two")
    (repository.path / ".gitattributes").write_text(
        "z-fail.md filter=boom\n", encoding="utf-8"
    )
    repository.run("add", "--", ".gitattributes")
    repository.run("commit", "-m", "attributes")
    repository.run("config", "--local", "filter.boom.clean", "false")
    repository.run("config", "--local", "filter.boom.required", "true")
    big.write_bytes(b"".join(b"new %07d\n" % index for index in range(100_000)))
    # A size change, so Git flags it by stat and runs the filter while printing.
    (repository.path / "z-fail.md").write_text("z newer and longer\n", encoding="utf-8")
    binding, service = await _trusted(
        repository,
        _change(1, "modified", "a-big.md"),
        _change(2, "modified", "z-fail.md"),
    )
    try:
        diff = await service.start_diff(binding, (1, 2), staged=False)
    finally:
        await service.shutdown()
    assert diff.state == "error", (diff.state, diff.shortened, diff.text[:80])
    assert diff.text == ""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell filter")
async def test_a_noisy_filter_is_bounded_and_not_read_as_a_shortened_diff(
    tmp_path,
) -> None:
    """M4: the diff child's stderr is capped too. The runner folds a stderr
    overflow into ``output_overflow``; that must not mark a complete diff
    "shortened" (only a stdout overflow does)."""
    from tldw_chatbook.Notes.file_notes_git_diff import DIFF_STDOUT_LIMIT_BYTES
    from tldw_chatbook.Notes.file_notes_git_service import (
        DEFAULT_GIT_STDERR_LIMIT_BYTES,
    )

    repository = _disposable_repository(tmp_path)
    noisy = tmp_path / "noisy.sh"
    noisy.write_text(
        "#!/bin/sh\nhead -c 1000000 /dev/zero | tr '\\0' 'n' >&2\ncat\n",
        encoding="utf-8",
    )
    noisy.chmod(0o755)
    (repository.path / ".gitattributes").write_text(
        "tracked.md filter=noisy\n", encoding="utf-8"
    )
    repository.run("add", "--", ".gitattributes")
    repository.run("commit", "-m", "attributes")
    repository.run("config", "--local", "filter.noisy.clean", str(noisy))
    (repository.path / "tracked.md").write_text("edited, longer\n", encoding="utf-8")
    owner = FileNotesSessionOwner()
    binding = owner.select_root(repository.path)
    assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
    runner = _SpyRunner()
    service = FileNotesGitService(
        owner,
        runner=runner,
        git_executable=repository.git,
        environment=repository.service_environment,
    )
    try:
        discovery = await service.discover(binding)
        assert discovery.repository is not None
        assert owner.publish_trust(binding, discovery.repository)
        diff = await service.start_diff(binding, (1,), staged=False)
    finally:
        await service.shutdown()
    assert runner.diff_limits == [
        (DIFF_STDOUT_LIMIT_BYTES, DEFAULT_GIT_STDERR_LIMIT_BYTES)
    ]
    assert diff.state == "ready" and "+edited, longer" in diff.text
    assert not diff.shortened, "a stderr overflow was read as a shortened diff"
    environment = runner.diff_environments[0]
    assert environment.get("GIT_NO_LAZY_FETCH") == "1"
    assert environment.get("GIT_ALLOW_PROTOCOL") == ""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS precomposes argv")
async def test_an_nfd_name_tracked_as_nfc_is_not_a_new_file(tmp_path) -> None:
    """M3: under the macOS default ``core.precomposeunicode=true``,
    ``ls-files -z -- <NFD>`` answers with the NFC index bytes. A tracked,
    edited note whose session path is NFD shows Git's diff only, never an
    extra "New file" chunk of its whole text (lesson TASK-38463: the stored
    bytes are checked with ``ls-files -z``)."""
    import unicodedata

    repository = _disposable_repository(tmp_path)
    nfd = unicodedata.normalize("NFD", "caf\xe9.md")
    nfc = unicodedata.normalize("NFC", nfd)
    assert nfd != nfc
    (repository.path / nfd).write_text("old\n", encoding="utf-8")
    repository.run("add", "--", nfd)
    repository.run("commit", "-m", "accented")
    stored = set(repository.run("ls-files", "-z").stdout.split(b"\0"))
    assert os.fsencode(nfc) in stored and os.fsencode(nfd) not in stored
    (repository.path / nfd).write_text("new\n", encoding="utf-8")
    binding, service = await _trusted(repository, _change(1, "modified", nfd))
    try:
        diff = await service.start_diff(binding, (1,), staged=False)
    finally:
        await service.shutdown()
    assert diff.state == "ready", diff
    assert "-old" in diff.text and "+new" in diff.text
    assert "New file" not in diff.text, diff.text


async def test_git_missing_after_trust_reads_as_unavailable(tmp_path) -> None:
    """M6: no ``RuntimeError("Git is not installed")`` escapes the task, and
    the copy names the cause instead of "the repository changed" (which
    also cleared trust)."""
    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    binding, service = await _trusted(repository, _change(1, "modified", "tracked.md"))
    try:
        service._git_executable = None
        diff = await service.start_diff(binding, (1,), staged=False)
        trusted = service._owner.snapshot(binding).trusted_repository
    finally:
        await service.shutdown()
    assert diff.state == "unavailable", diff
    assert diff.message and "Git is not installed" in diff.message
    assert trusted is not None


async def test_bounding_and_escaping_run_off_the_event_loop(tmp_path, monkeypatch) -> None:
    """TASK-34000.30 N-36 (UI): escaping and bounding a worst-case diff (480 KB
    of ESC) measured 118 ms; on the event loop that froze the whole app while
    View diff loaded. It runs on a worker thread. The real function is spied
    on (it still runs). RED on dev: both calls ran on the loop's own thread."""
    import threading

    import tldw_chatbook.Notes.file_notes_git_diff as diff_module

    threads: list[int] = []
    real_bound = diff_module.bounded_session_diff

    def recording_bound(chunks):
        threads.append(threading.get_ident())
        return real_bound(chunks)

    monkeypatch.setattr(diff_module, "bounded_session_diff", recording_bound)
    repository = _disposable_repository(tmp_path)
    (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
    binding, service = await _trusted(repository, _change(1, "modified", "tracked.md"))
    loop_thread = threading.get_ident()
    try:
        unstaged = await service.start_diff(binding, (1,), staged=False)
        staged = await service.start_diff(binding, (1,), staged=True)
    finally:
        await service.shutdown()
    assert unstaged.state == "ready" and "+edited" in unstaged.text
    assert staged.state == "empty"
    assert len(threads) == 2 and loop_thread not in threads, threads
