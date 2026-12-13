"""The run-log writer never follows a link swapped in after its checks (TASK-44941).

``RunLogWriter`` checks its log and run directories with ``is_within`` and
then creates and writes under them. These tests replace a directory with a
link at the exact moment a check returns (observing the stock ``is_within``
body through ``sys.setprofile``, as ``test_run_log_path_preparation`` does, so
the writer keeps its stock callbacks), or between bind and a later write, and
assert that nothing is written, moved or removed outside the root and that
the writer goes inactive.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents import run_log as run_log_module
from tldw_chatbook.Agents import run_log_tree
from tldw_chatbook.Agents.run_log import RunLogWriter
from tldw_chatbook.Agents.run_log_format import iter_records
from tldw_chatbook.Backup_Recovery import storage_admission
from tldw_chatbook.Tools import file_operation_tools

RUN_ID = "run-abc"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """A log root, and a directory outside it holding a file worth protecting."""
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "victim.txt").write_bytes(b"victim\n")
    monkeypatch.setattr(run_log_module, "resolve_log_root", lambda: root)
    return root, outside


def _snapshot(directory: Path) -> dict[str, object]:
    """Every entry under ``directory`` without following links."""
    entries: dict[str, object] = {}
    for current, dirnames, filenames in os.walk(directory):
        for name in dirnames + filenames:
            path = Path(current) / name
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                entries[relative] = f"link -> {os.readlink(path)}"
            elif path.is_dir():
                entries[relative] = "directory"
            else:
                entries[relative] = path.read_bytes()
    return entries


@contextlib.contextmanager
def _swap_when_checked(target: Path, swap):
    """Run ``swap()`` the moment the containment check of ``target`` returns.

    Yields:
        A list that receives the check's verdict when the swap ran.
    """
    containment_code = file_operation_tools.is_within.__code__
    fired: list[bool] = []

    def observe(frame, event, result):
        if (
            event == "return"
            and frame.f_code is containment_code
            and not fired
            and Path(frame.f_locals["candidate"]) == target
        ):
            fired.append(result)
            swap()

    previous = sys.getprofile()
    assert previous is None
    sys.setprofile(observe)
    try:
        yield fired
    finally:
        installed = sys.getprofile()
        sys.setprofile(previous)
        assert installed is observe


def _replace_with_link(path: Path, target: Path, *, moved: Path) -> None:
    """What an attacker in the root does: move ``path`` aside, link its name."""
    if path.exists() or path.is_symlink():
        path.rename(moved)
    path.symlink_to(target, target_is_directory=True)


def _make_writer(root: Path, root_kind: str, **kwargs) -> RunLogWriter:
    if root_kind == "explicit":
        return RunLogWriter(root=root, **kwargs)
    return RunLogWriter(**kwargs)


def _exercise_every_write(writer: RunLogWriter) -> None:
    """Every write path after bind: append, roll, MANIFEST, close."""
    for _ in range(3):
        writer.append(run_id=RUN_ID, kind="primary", type="model", content="z" * 150)
    writer.write_manifest({"status": "done"})
    writer.close()


# --- Bind: a link swapped in between a check and the action (AC #2, #3) ---


@pytest.mark.parametrize("root_kind", ["resolved", "explicit"])
@pytest.mark.parametrize("existing", [False, True], ids=["fresh", "existing"])
def test_a_link_swapped_in_for_the_log_directory_after_its_check_is_never_followed(
    paths, root_kind, existing
):
    root, outside = paths
    base = root / ".agent-runs"
    if existing:
        (base / "older-run").mkdir(parents=True)
        (base / ".gitignore").write_text("*\n")
    before = _snapshot(outside)
    writer = _make_writer(root, root_kind, segment_bytes=300)

    with _swap_when_checked(
        base, lambda: _replace_with_link(base, outside, moved=root / "moved-away")
    ) as fired:
        writer.bind(RUN_ID)

    assert fired == [True], "the swap must land after a passing check"
    _exercise_every_write(writer)
    assert _snapshot(outside) == before
    assert not writer.is_active
    assert writer.log_dir is None


@pytest.mark.parametrize("root_kind", ["resolved", "explicit"])
@pytest.mark.parametrize("existing", [False, True], ids=["fresh", "existing"])
def test_a_link_swapped_in_for_the_run_directory_after_its_check_is_never_followed(
    paths, root_kind, existing
):
    root, outside = paths
    run_dir = root / ".agent-runs" / RUN_ID
    if existing:
        run_dir.mkdir(parents=True)
    before = _snapshot(outside)
    writer = _make_writer(root, root_kind, segment_bytes=300)

    with _swap_when_checked(
        run_dir,
        lambda: _replace_with_link(
            run_dir, outside, moved=run_dir.with_name("moved-away")
        ),
    ) as fired:
        writer.bind(RUN_ID)

    assert fired == [True], "the swap must land after a passing check"
    _exercise_every_write(writer)
    assert _snapshot(outside) == before
    assert not writer.is_active
    assert writer.log_dir is None


def test_a_run_id_of_more_than_one_component_is_refused(paths):
    """A nested id passes containment, but its middle part could be a link."""
    root, outside = paths
    nested = root / ".agent-runs" / "nested"
    nested.mkdir(parents=True)
    before = _snapshot(outside)
    writer = RunLogWriter()

    with _swap_when_checked(
        nested / "run",
        lambda: _replace_with_link(nested, outside, moved=root / "moved-away"),
    ) as fired:
        writer.bind("nested/run")

    assert fired == [True]
    _exercise_every_write(writer)
    assert _snapshot(outside) == before
    assert not writer.is_active


# --- After bind: a directory swapped before a later write ---


def _append(writer: RunLogWriter, content: str = "second"):
    return writer.append(run_id=RUN_ID, kind="primary", type="model", content=content)


_OPERATIONS = {
    "append": lambda writer: _append(writer),
    # 300-byte segments: this record cannot fit beside the first, so the
    # writer fsyncs the retiring segment and opens the next one.
    "roll": lambda writer: _append(writer, "r" * 200),
    "manifest": lambda writer: writer.write_manifest({"status": "done"}),
    "close": lambda writer: writer.close(),
}


@pytest.mark.parametrize("operation", sorted(_OPERATIONS))
@pytest.mark.parametrize("swapped", ["log", "run"])
def test_a_directory_swapped_for_a_link_after_bind_is_never_written_through(
    paths, swapped, operation
):
    root, outside = paths
    # The attacker's target mirrors the tree, so a followed link would land.
    (outside / RUN_ID).mkdir()
    writer = RunLogWriter(segment_bytes=300)
    writer.bind(RUN_ID)
    assert writer.is_active
    assert _append(writer, "first") == 1
    base = root / ".agent-runs"
    if swapped == "log":
        _replace_with_link(base, outside, moved=root / "moved-away")
    else:
        _replace_with_link(base / RUN_ID, outside / RUN_ID, moved=base / "moved-away")
    before = _snapshot(outside)

    _OPERATIONS[operation](writer)
    _append(writer)

    assert _snapshot(outside) == before
    assert not writer.is_active
    assert _append(writer) is None


def test_a_run_directory_replaced_by_another_directory_after_bind_is_not_written(
    paths,
):
    root, _outside = paths
    writer = RunLogWriter()
    writer.bind(RUN_ID)
    assert _append(writer, "first") == 1
    run_dir = root / ".agent-runs" / RUN_ID
    run_dir.rename(run_dir.with_name("moved-away"))
    run_dir.mkdir()

    assert _append(writer) is None
    writer.write_manifest({"status": "done"})
    writer.close()

    assert not writer.is_active
    assert list(run_dir.iterdir()) == []
    moved = run_dir.with_name("moved-away") / "logs.0001.txt"
    assert [record.content for record in iter_records(moved.read_bytes())] == ["first"]


# --- Files: a link at a segment or MANIFEST name ---


def _plant(kind: str, link: Path, victim: Path) -> None:
    if kind == "symlink":
        link.symlink_to(victim)
    else:
        os.link(victim, link)


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_a_link_at_the_next_segment_is_never_written_through(paths, kind):
    root, outside = paths
    writer = RunLogWriter(segment_bytes=300)
    writer.bind(RUN_ID)
    assert _append(writer, "first") == 1
    _plant(
        kind, root / ".agent-runs" / RUN_ID / "logs.0002.txt", outside / "victim.txt"
    )

    number = _append(writer, "r" * 200)

    assert (outside / "victim.txt").read_bytes() == b"victim\n"
    assert number is None
    assert not writer.is_active


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_a_link_at_the_manifest_is_never_written_through(paths, kind):
    root, outside = paths
    writer = RunLogWriter()
    writer.bind(RUN_ID)
    assert _append(writer, "first") == 1
    _plant(kind, root / ".agent-runs" / RUN_ID / "MANIFEST", outside / "victim.txt")

    writer.write_manifest({"status": "done"})

    assert (outside / "victim.txt").read_bytes() == b"victim\n"
    assert not writer.is_active


def test_a_link_at_gitignore_is_left_alone_and_never_followed(paths):
    root, outside = paths
    base = root / ".agent-runs"
    base.mkdir()
    (base / ".gitignore").symlink_to(outside / "planted")

    writer = RunLogWriter()
    writer.bind(RUN_ID)

    assert writer.is_active
    assert (base / ".gitignore").is_symlink()
    assert not (outside / "planted").exists()


@pytest.mark.timeout(60)
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_at_a_segment_never_blocks_the_writer(paths):
    root, _outside = paths
    writer = RunLogWriter()
    writer.bind(RUN_ID)
    os.mkfifo(root / ".agent-runs" / RUN_ID / "logs.0001.txt")

    assert _append(writer, "first") is None
    assert not writer.is_active


# --- The legacy migration: a rename or merge through a link ---


def _legacy_tree(root: Path, *, dotted_exists: bool) -> Path:
    legacy = root / "agent-runs"
    (legacy / "old-run").mkdir(parents=True)
    (legacy / "old-run" / "logs.0001.txt").write_text("history")
    if dotted_exists:
        (root / ".agent-runs" / "newer-run").mkdir(parents=True)
    return legacy


@pytest.mark.parametrize("dotted_exists", [False, True], ids=["rename", "merge"])
def test_the_legacy_migration_never_moves_through_a_legacy_link(paths, dotted_exists):
    root, outside = paths
    (outside / "outside-run").mkdir()
    legacy = _legacy_tree(root, dotted_exists=dotted_exists)
    before = _snapshot(outside)
    writer = RunLogWriter()

    with _swap_when_checked(
        legacy,
        lambda: _replace_with_link(legacy, outside, moved=root / "legacy-moved"),
    ) as fired:
        writer.bind(RUN_ID)

    assert fired == [True]
    _exercise_every_write(writer)
    assert _snapshot(outside) == before
    # The migration is skipped; this run still logs in a real directory.
    assert legacy.is_symlink(), "the link must not have been moved or merged"
    assert not (root / ".agent-runs").is_symlink()
    assert writer.is_active
    assert writer.log_dir == root / ".agent-runs" / RUN_ID


def test_the_legacy_merge_never_moves_into_a_log_directory_swapped_for_a_link(paths):
    root, outside = paths
    legacy = _legacy_tree(root, dotted_exists=True)
    dotted = root / ".agent-runs"
    before = _snapshot(outside)
    writer = RunLogWriter()

    with _swap_when_checked(
        legacy,
        lambda: _replace_with_link(dotted, outside, moved=root / "dotted-moved"),
    ) as fired:
        writer.bind(RUN_ID)

    assert fired == [True]
    _exercise_every_write(writer)
    assert _snapshot(outside) == before
    assert not writer.is_active
    assert (legacy / "old-run" / "logs.0001.txt").read_text() == "history"


# --- AC #1: every create and open is relative to a held directory ---

_AUDIT: list | None = None
_AUDIT_INSTALLED = False


def _audit(event, args):
    if _AUDIT is not None and event in {
        "open",
        "os.mkdir",
        "os.rename",
        "os.rmdir",
        "os.unlink",
        "os.remove",
    }:
        _AUDIT.append((event, args))


@contextlib.contextmanager
def _record_filesystem_events():
    """Record open/mkdir/rename/rmdir/unlink audit events while active.

    An audit hook cannot be removed, so one inert hook is installed once per
    process and only records inside this context.
    """
    global _AUDIT, _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_audit)
        _AUDIT_INSTALLED = True
    _AUDIT = []
    try:
        yield _AUDIT
    finally:
        events, _AUDIT = _AUDIT, None
        del events


@pytest.mark.skipif(
    not run_log_tree.no_follow_supported(), reason="descriptor-relative calls only"
)
def test_every_create_and_open_in_the_tree_is_relative_to_a_held_directory(
    paths, monkeypatch
):
    root, _outside = paths
    # Storage admission is not under test, and its own walks would add events.
    monkeypatch.setattr(
        storage_admission,
        "acquire_storage",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )
    legacy = _legacy_tree(root, dotted_exists=True)
    (legacy / "loose.txt").write_text("loose")
    tree_names = {
        ".agent-runs",
        "agent-runs",
        "old-run",
        "loose.txt",
        RUN_ID,
        ".gitignore",
        "logs.0001.txt",
        "logs.0002.txt",
        "MANIFEST",
    }

    with _record_filesystem_events() as events:
        writer = RunLogWriter(segment_bytes=300)
        writer.bind(RUN_ID)
        _exercise_every_write(writer)

    assert writer.is_active
    assert (root / ".agent-runs" / RUN_ID / "logs.0002.txt").exists()
    assert (root / ".agent-runs" / "old-run" / "logs.0001.txt").exists()
    assert not legacy.exists()
    seen = set()
    for event, args in events:
        target = args[0]
        if isinstance(target, int):
            continue
        path = Path(os.fsdecode(target))
        if path.is_absolute():
            # Only the root itself is opened by path, and not through a link.
            assert not path.is_relative_to(root) or path == root, (event, args)
            if path == root:
                assert event == "open" and args[2] & os.O_NOFOLLOW, args
                assert args[2] & os.O_DIRECTORY, args
            continue
        if str(path) not in tree_names:
            continue
        seen.add(str(path))
        if event == "open":
            assert args[1] is None, f"{path} opened through open(), not os.open"
            assert args[2] & os.O_NOFOLLOW, (event, args)
        elif event == "os.rename":
            assert args[2] != -1 and args[3] != -1, (event, args)
        else:
            assert args[-1] != -1, (event, args)
    assert {
        ".agent-runs",
        RUN_ID,
        ".gitignore",
        "logs.0001.txt",
        "logs.0002.txt",
        "MANIFEST",
        "old-run",
        "agent-runs",
    } <= seen


# --- Platforms without descriptor-relative calls (Windows) ---


@pytest.fixture
def fallback(monkeypatch):
    """Take the by-path fallback, as Windows does."""
    monkeypatch.setattr(run_log_tree, "no_follow_supported", lambda: False)


def test_without_descriptor_calls_the_writer_still_logs(paths, fallback):
    root, _outside = paths
    legacy = _legacy_tree(root, dotted_exists=True)
    writer = RunLogWriter(segment_bytes=300)
    writer.bind(RUN_ID)
    assert writer.is_active
    numbers = [_append(writer, "a" * 150) for _ in range(3)]
    writer.write_manifest({"status": "done"})
    writer.close()

    assert numbers == [1, 2, 3]
    assert writer.is_active
    run_dir = root / ".agent-runs" / RUN_ID
    assert (root / ".agent-runs" / ".gitignore").read_text() == "*\n"
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "MANIFEST",
        "logs.0001.txt",
        "logs.0002.txt",
        "logs.0003.txt",
    ]
    assert (root / ".agent-runs" / "old-run" / "logs.0001.txt").read_text() == "history"
    assert not legacy.exists()


@pytest.mark.parametrize("swapped", ["log", "run"])
def test_without_descriptor_calls_a_link_swapped_in_after_the_check_is_refused(
    paths, fallback, swapped
):
    root, outside = paths
    target = root / ".agent-runs"
    if swapped == "run":
        target = target / RUN_ID
    before = _snapshot(outside)
    writer = RunLogWriter()

    with _swap_when_checked(
        target,
        lambda: _replace_with_link(target, outside, moved=root / "moved-away"),
    ) as fired:
        writer.bind(RUN_ID)

    assert fired == [True]
    _exercise_every_write(writer)
    assert _snapshot(outside) == before
    assert not writer.is_active


@pytest.mark.parametrize("replacement", ["link", "directory"])
def test_without_descriptor_calls_a_run_directory_replaced_after_bind_is_refused(
    paths, fallback, replacement
):
    root, outside = paths
    (outside / RUN_ID).mkdir()
    writer = RunLogWriter()
    writer.bind(RUN_ID)
    assert _append(writer, "first") == 1
    run_dir = root / ".agent-runs" / RUN_ID
    if replacement == "link":
        _replace_with_link(run_dir, outside / RUN_ID, moved=run_dir.with_name("moved"))
    else:
        run_dir.rename(run_dir.with_name("moved"))
        run_dir.mkdir()
    before = _snapshot(outside)

    _append(writer)
    writer.write_manifest({"status": "done"})
    writer.close()

    assert _snapshot(outside) == before
    assert not writer.is_active
    assert _append(writer) is None
    if replacement == "directory":
        assert list(run_dir.iterdir()) == []


def _windows_entry(tag: int) -> SimpleNamespace:
    return SimpleNamespace(
        st_mode=stat.S_IFDIR | 0o755,
        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT if tag else 0,
        st_reparse_tag=tag,
    )


def test_a_junction_counts_as_a_link_and_a_cloud_placeholder_does_not():
    """Windows ``lstat`` reports a junction as a directory, not ``S_IFLNK``.

    Junctions and symlinks are name-surrogate reparse points; OneDrive's
    placeholders are reparse points too but name the entry itself, so refusing
    them would stop the writer in every synced folder.
    """
    junction = _windows_entry(0xA0000003)  # IO_REPARSE_TAG_MOUNT_POINT
    symlink = _windows_entry(0xA000000C)  # IO_REPARSE_TAG_SYMLINK
    cloud_placeholder = _windows_entry(0x9000101A)  # IO_REPARSE_TAG_CLOUD_1
    plain = _windows_entry(0)

    assert run_log_tree._is_link(junction)
    assert run_log_tree._is_link(symlink)
    assert not run_log_tree._is_link(cloud_placeholder)
    assert not run_log_tree._is_link(plain)


class _OsWithout:
    """``os`` as run_log_tree sees it, with one attribute missing."""

    def __init__(self, missing: str) -> None:
        self._missing = missing

    def __getattr__(self, name):
        if name == self._missing:
            raise AttributeError(name)
        return getattr(os, name)


@pytest.mark.parametrize("missing", ["O_NOFOLLOW", "O_DIRECTORY"])
def test_a_platform_missing_a_no_follow_flag_takes_the_fallback_and_still_logs(
    paths, monkeypatch, missing
):
    root, _outside = paths
    monkeypatch.setattr(run_log_tree, "os", _OsWithout(missing))

    assert run_log_tree.no_follow_supported() is False
    writer = RunLogWriter()
    writer.bind(RUN_ID)
    assert writer.is_active
    assert _append(writer, "first") == 1
    log = root / ".agent-runs" / RUN_ID / "logs.0001.txt"
    assert [record.content for record in iter_records(log.read_bytes())] == ["first"]


# --- The Raw CLI's app-private directory ---


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("swapped", ["log", "run"])
def test_the_raw_cli_directory_never_follows_a_link_swapped_in_after_its_check(
    tmp_path, swapped
):
    from tldw_chatbook import config as app_config
    from tldw_chatbook.Chat.console_raw_cli import (
        LOCAL_COMMAND_RUN_LOG_DIR,
        create_local_command_log_container,
    )

    root = app_config.get_user_data_dir()
    container = app_config.get_local_command_run_log_dir()
    moved = root / "moved-away-local-command-runs"
    assert not container.exists() and not moved.exists()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_bytes(b"victim\n")
    try:
        create_local_command_log_container(root)
        # Control: the app-private writer binds the real directory owner-only.
        control = RunLogWriter(
            root=root, dir_name=LOCAL_COMMAND_RUN_LOG_DIR, app_private=True
        )
        control.bind("control-run")
        assert control.is_active
        assert (
            control.append(
                run_id="control-run", kind="local", type="tool_call", content="ok"
            )
            == 1
        )
        control_run = container / "control-run"
        assert stat.S_IMODE(control_run.stat().st_mode) == 0o700
        assert stat.S_IMODE((control_run / "logs.0001.txt").stat().st_mode) == 0o600
        assert stat.S_IMODE((container / ".gitignore").stat().st_mode) == 0o600
        (container / ".gitignore").unlink()
        target = container if swapped == "log" else container / "raw-run"
        before = _snapshot(outside)
        writer = RunLogWriter(
            root=root, dir_name=LOCAL_COMMAND_RUN_LOG_DIR, app_private=True
        )

        with _swap_when_checked(
            target, lambda: _replace_with_link(target, outside, moved=moved)
        ) as fired:
            writer.bind("raw-run")

        assert fired == [True]
        writer.append(run_id="raw-run", kind="local", type="tool_call", content="x")
        writer.write_manifest({"status": "done"})
        writer.close()
        assert _snapshot(outside) == before
        assert not writer.is_active
    finally:
        for leftover in (container, moved):
            if leftover.is_symlink():
                leftover.unlink()
            elif leftover.exists():
                shutil.rmtree(leftover)
