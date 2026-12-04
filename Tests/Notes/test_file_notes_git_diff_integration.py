"""Session Git diffs against a real repository (TASK-34000.30, N-36).

Every case runs the real ``FileNotesGitService`` over the real process
runner and a real ``git`` in ``tmp_path`` (the integration suite's
disposable repository: private HOME, no global or system config). Paths
come from the session owner, never from the UI.
"""

from __future__ import annotations

import os
import sys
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
        assert "+caf�" in latin.text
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
    unicode = "snowman \N{SNOWMAN} 日本.md"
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
    assert "New file b/fresh.md — binary, not shown." in untracked.text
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
