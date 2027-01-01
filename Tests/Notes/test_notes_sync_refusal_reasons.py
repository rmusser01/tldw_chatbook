"""A synced folder that the walk refuses says why, in both places it can show.

A folder of 1,001 files answered "Check failed for a reason Chatbook doesn't
recognize": the walk names its reason (``max_files_exceeded``), and neither copy
table knew it. A folder that grew past a limit later was worse: the background
pass published a bare "failed", so the row named no reason at all until the user
pressed Check changes, and then only "the cause wasn't recognized".

The runtime, the adapter, the filesystem and the databases here are the real
ones; only the limits are lowered, except where a test counts to 1,000.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from loguru import logger

from Tests.Notes.notes_sync_tail_edit_support import TAIL_EDIT, Vault, build_owner
from tldw_chatbook.Library import library_notes_lasting_sync_state as copy
from tldw_chatbook.Notes import note_import_discovery as walk
from tldw_chatbook.Notes import notes_sync_runtime as sync_runtime
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncDirection,
    named_sync_refusal,
)
from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRootSetup
from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
    LibraryNotesSyncController,
)

pytestmark = [pytest.mark.unit, pytest.mark.bootstrap_profile]

#: What the walk says about one entry that sync leaves out by itself.
_PER_ENTRY = ("obsidian_", "git_")
#: Refusals of a picked set of files. A synced folder is one path, always.
_ONLY_FOR_SEVERAL_PATHS = {
    "empty_selection",
    "mixed_selection",
    "multiple_directories",
    "ambiguous_display_path",
}
#: Everything else ends the folder's pass. That includes an entry the walk could
#: not take, unless ``_DISCOVERY_FILE_GATES`` turns it into that file's own row.
_FOLDER_CODES = sorted(
    code
    for code in walk._MESSAGES
    if not code.startswith(_PER_ENTRY)
    and code not in _ONLY_FOR_SEVERAL_PATHS
    and code not in sync_runtime._DISCOVERY_FILE_GATES
)
_CANARY = "zqleakcanary"


@pytest.fixture
def vault(tmp_path: Path):
    selected = Vault(tmp_path)
    try:
        yield selected
    finally:
        selected.close()


@pytest.fixture
def warnings():
    """Every message the app logs from INFO up."""

    messages: list[str] = []
    sink = logger.add(
        lambda item: messages.append(item.record["message"]), level="INFO"
    )
    try:
        yield messages
    finally:
        logger.remove(sink)


def _setup(folder: Path) -> NotesSyncRootSetup:
    return NotesSyncRootSetup(
        display_name="Second",
        canonical_path=str(folder.resolve()),
        note_scope_id="local_note",
        direction=NotesSyncDirection.BIDIRECTIONAL,
    )


def _row(owner):
    """The folder's row as Manage sync folders projects it."""

    controller = LibraryNotesSyncController(runtime=owner, import_controller=None)
    return controller.snapshot.roots[0]


def _lower(owner, **limits: int) -> None:
    owner._adapter._discovery_bounds = replace(
        owner._adapter._discovery_bounds, **limits
    )


def _many_files(folder: Path) -> None:
    for index in range(4):
        (folder / f"{_CANARY}-{index}.png").write_bytes(b"x")


def _many_entries(folder: Path) -> None:
    for index in range(6):
        (folder / f"{_CANARY}-{index}").mkdir()


def _deep(folder: Path) -> None:
    (folder / _CANARY / _CANARY / _CANARY).mkdir(parents=True)


def _many_entries_skipped(folder: Path) -> None:
    """TASK-66389: what is in a subfolder sync skips for its name counts too."""

    (folder / f"{_CANARY}\u200d").mkdir()
    _many_entries(folder / f"{_CANARY}\u200d")


def _deep_skipped(folder: Path) -> None:
    (folder / f"{_CANARY}\u200d" / _CANARY / _CANARY).mkdir(parents=True)


def _heavy(folder: Path) -> None:
    for index in range(3):
        (folder / f"{_CANARY}-{index}.pdf").write_bytes(b"x" * 1024 * 700)


_LIMITS = pytest.mark.parametrize(
    ("fill", "lowered", "code", "number"),
    [
        (_many_files, {"max_files": 3}, "max_files_exceeded", "(limit: 3)"),
        (_many_entries, {"max_entries": 5}, "max_entries_exceeded", "(limit: 5)"),
        (_deep, {"max_depth": 2}, "max_depth_exceeded", "(limit: 2)"),
        (
            _many_entries_skipped,
            {"max_entries": 5},
            "max_entries_exceeded",
            "(limit: 5)",
        ),
        (_deep_skipped, {"max_depth": 2}, "max_depth_exceeded", "(limit: 2)"),
        # The one limit that follows the user's own setting
        # (``[notes] recovery_capacity_bytes``): 1 MB in this harness.
        (_heavy, {}, "max_total_bytes_exceeded", "(limit: 1 MB)"),
    ],
)


def test_every_refusal_of_a_folder_has_both_messages() -> None:
    """The guard: a new code in the walk fails here until it has its copy.

    ``_reject`` and ``_selection_error`` look the code up in ``_MESSAGES``, so
    the walk cannot raise one that is missing there.
    """

    assert {"max_files_exceeded", "nested_unavailable"} <= set(_FOLDER_CODES)
    assert _ONLY_FOR_SEVERAL_PATHS <= set(walk._MESSAGES)
    assert set(_FOLDER_CODES) - set(copy._CHECK_REFUSAL_COPY) == set()
    assert set(_FOLDER_CODES) - set(copy._CHECK_FAILURE_ROW) == set()


@pytest.mark.parametrize("code", _FOLDER_CODES)
def test_a_refusal_never_shows_a_placeholder_or_the_unknown_cause(code: str) -> None:
    """Also without a number: the sentence has to read on its own."""

    for limit in (None, 1_000):
        error = walk.ImportSelectionError(code, "unused", limit=limit)
        line = copy.check_failure_line(error)
        row, _action = copy.check_failure_row(error, root_id="root-1")
        for text in (line, row):
            assert "recognize" not in text
            assert code not in text
            assert "{" not in text and "  " not in text
        assert line.endswith((".", "!"))
        # ``LastingSyncRootRow.failure`` refuses more than 160 characters.
        assert len(row.replace("Check", "Recovery", 1)) <= 160


@pytest.mark.asyncio
@_LIMITS
async def test_check_names_the_limit_and_its_number_on_both_surfaces(
    vault: Vault,
    tmp_path: Path,
    warnings: list[str],
    fill: Callable[[Path], None],
    lowered: dict[str, int],
    code: str,
    number: str,
) -> None:
    folder = tmp_path / f"{_CANARY}-folder"
    folder.mkdir()
    fill(folder)
    owner = build_owner(vault)
    await owner.start()
    try:
        _lower(owner, **lowered)
        with pytest.raises(walk.ImportSelectionError) as refused:
            await owner.review_setup(_setup(folder))
        assert refused.value.reason_code == code
        line = copy.check_failure_line(refused.value)
        row, next_action = copy.check_failure_row(refused.value, root_id="root-1")
    finally:
        await owner.shutdown()

    assert number in line and "Check again" in line
    assert number in row and next_action == "sync_now"
    assert any(code in message for message in warnings)
    assert _CANARY not in "\n".join([line, row, *warnings])


@pytest.mark.asyncio
async def test_a_folder_of_1001_files_names_the_limit_of_1000(
    vault: Vault, tmp_path: Path
) -> None:
    """The folder from the report, against the limits the app ships."""

    folder = tmp_path / "large"
    folder.mkdir()
    for index in range(1_001):
        (folder / f"note-{index:04}.md").write_text("body\n", encoding="utf-8")
    owner = build_owner(vault)
    await owner.start()
    try:
        with pytest.raises(walk.ImportSelectionError) as refused:
            await owner.review_setup(_setup(folder))
        (folder / "note-1000.md").unlink()
        review = await owner.review_setup(_setup(folder))
    finally:
        await owner.shutdown()

    assert copy.check_failure_line(refused.value) == (
        "That folder holds too many files (limit: 1,000). Every file counts, not "
        "only notes. Move out what needs no sync, or pick a smaller folder, then "
        "Check again."
    )
    assert len(review.safe_actions) == 1_000


@pytest.mark.asyncio
@_LIMITS
async def test_a_folder_that_grows_past_a_limit_says_so_without_a_click(
    vault: Vault,
    warnings: list[str],
    fill: Callable[[Path], None],
    lowered: dict[str, int],
    code: str,
    number: str,
) -> None:
    """The running sync stops the folder; its row and the log say why."""

    owner = build_owner(vault)
    await owner.start()
    try:
        assert owner.snapshot().roots[0].status == "up_to_date"
        _lower(owner, **lowered)
        fill(vault.root)
        assert owner.schedule_hint("root-1") is not None
        await owner.settle()

        root = owner.snapshot().roots[0]
        assert (root.status, root.next_action) == ("failed", "review_changes")
        assert root.reason_code == code
        row = _row(owner)
        assert row.failure.startswith("Sync stopped — ") and number in row.failure
        assert row.next_action_label == "Check changes"
        logged = "\n".join(warnings)
        assert code in logged
        assert _CANARY not in row.failure + logged

        # Nothing is carried while the folder is over the limit ...
        vault.edit_note(TAIL_EDIT)
        assert await owner.note_changed("note-1") == ()
        assert "second edit line" not in vault.file.read_text(encoding="utf-8")

        # ... and the row's own next step brings it back once it fits.
        for entry in vault.root.iterdir():
            if _CANARY not in entry.name:
                continue
            if entry.is_file():
                entry.unlink()
            else:
                for child, _dirs, _files in os.walk(entry, topdown=False):
                    os.rmdir(child)
        plan = await owner.request_sync_now("root-1")
        assert [action.kind.value for action in plan.safe_actions] == ["update_file"]
        assert owner.snapshot().roots[0].reason_code == ""
        assert _row(owner).failure == ""
    finally:
        await owner.shutdown()


@pytest.mark.asyncio
async def test_a_folder_that_grew_while_the_app_was_closed_says_so_at_every_start(
    vault: Vault, warnings: list[str]
) -> None:
    """Only the word "failed" is stored, so the second start walks to name it."""

    _many_files(vault.root)
    for _start in range(2):
        warnings.clear()
        owner = build_owner(vault)
        _lower(owner, max_files=3)
        await owner.start()
        await owner._reason_task
        try:
            row = _row(owner)
            assert row.status == "failed"
            assert "(limit: 3)" in row.failure
            assert "max_files_exceeded" in "\n".join(warnings)
        finally:
            await owner.shutdown()

    # It stays the user's step also when the folder fits again: a stopped folder
    # changes nothing before a Check.
    vault.edit_note(TAIL_EDIT)
    for entry in vault.root.glob(f"{_CANARY}*"):
        entry.unlink()
    owner = build_owner(vault)
    await owner.start()
    await owner._reason_task
    try:
        assert (_row(owner).status, _row(owner).failure) == ("failed", "")
        assert "second edit line" not in vault.file.read_text(encoding="utf-8")
    finally:
        await owner.shutdown()


@pytest.mark.asyncio
async def test_naming_the_reason_at_start_holds_nothing_up_and_overwrites_nothing(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder can be on a drive that hangs, and the user can be faster."""

    owner = build_owner(vault)
    _lower(owner, max_files=3)
    _many_files(vault.root)
    await owner.start()
    await owner.shutdown()

    owner = build_owner(vault)
    walk_root = owner._adapter.walk_root
    walking, go_on = asyncio.Event(), asyncio.Event()

    async def slow_refusal(_root: object) -> object:
        walking.set()
        await go_on.wait()
        raise walk.ImportSelectionError("max_files_exceeded", "unused", limit=3)

    monkeypatch.setattr(owner._adapter, "walk_root", slow_refusal)
    # Start ends although the walk does not; the row shows what is stored.
    await asyncio.wait_for(owner.start(), 60)
    try:
        await asyncio.wait_for(walking.wait(), 60)
        assert owner.snapshot().status == "active"
        assert (_row(owner).status, _row(owner).failure) == ("failed", "")

        # The folder fits now, and the user checks it before the walk ends.
        monkeypatch.setattr(owner._adapter, "walk_root", walk_root)
        await owner.request_sync_now("root-1")
        assert owner.snapshot().roots[0].status == "up_to_date"
        go_on.set()
        await owner._reason_task
        assert owner.snapshot().roots[0].status == "up_to_date"

        # An unfinished operation stays within reach of the row's Recovery.
        await owner._publish("root-1", "failed", "review_changes", action_id="op-1")
        monkeypatch.setattr(owner._adapter, "walk_root", slow_refusal)
        await owner._name_stored_failure({"root-1": vault.root})
        stopped = owner.snapshot().roots[0]
        assert (stopped.reason_code, stopped.action_id) == (
            "max_files_exceeded",
            "op-1",
        )
    finally:
        await owner.shutdown()


@pytest.mark.asyncio
async def test_a_backup_during_the_startup_walk_does_not_lose_the_reason(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backup closes admission for a while too; only quitting ends the pass."""

    owner = build_owner(vault)
    _lower(owner, max_files=3)
    _many_files(vault.root)
    await owner.start()
    await owner.shutdown()

    owner = build_owner(vault)
    walking, go_on = asyncio.Event(), asyncio.Event()

    async def slow_refusal(_root: object) -> object:
        walking.set()
        await go_on.wait()
        raise walk.ImportSelectionError("max_files_exceeded", "unused", limit=3)

    monkeypatch.setattr(owner._adapter, "walk_root", slow_refusal)
    await asyncio.wait_for(owner.start(), 60)
    try:
        await asyncio.wait_for(walking.wait(), 60)
        owner._maintenance_close_admission()
        assert await owner._maintenance_drain(time.monotonic() + 10)
        go_on.set()
        await asyncio.wait_for(owner._reason_task, 60)
        owner._maintenance_resume()
        assert owner.snapshot().roots[0].reason_code == "max_files_exceeded"
    finally:
        await owner.shutdown()


@pytest.mark.asyncio
async def test_quitting_does_not_wait_for_the_reason(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = build_owner(vault)
    _lower(owner, max_files=3)
    _many_files(vault.root)
    await owner.start()
    await owner.shutdown()

    owner = build_owner(vault)

    async def hangs(_root: object) -> object:
        await asyncio.Event().wait()

    monkeypatch.setattr(owner._adapter, "walk_root", hangs)
    await asyncio.wait_for(owner.start(), 60)
    await asyncio.wait_for(owner.shutdown(), 60)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["check", "resume"])
async def test_a_pressed_pass_leaves_its_reason_on_the_row(
    vault: Vault, action: str
) -> None:
    """Also when the page that pressed it is gone: this row is a new page's."""

    owner = build_owner(vault)
    await owner.start()
    try:
        if action == "resume":
            await owner.pause_root("root-1")
        _lower(owner, max_files=3)
        _many_files(vault.root)
        if action == "resume":
            await owner.resume_root("root-1")
        else:
            with pytest.raises(walk.ImportSelectionError):
                await owner.check_root("root-1")
        assert "(limit: 3)" in _row(owner).failure
    finally:
        await owner.shutdown()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file names")
@pytest.mark.parametrize(
    ("name", "shown"),
    [
        # Finder's invisible file for a folder with a custom icon.
        (f"{_CANARY}Icon\r", f"{_CANARY}Icon<U+000D>"),
        (
            f"{_CANARY} \U0001f469\u200d\U0001f4bb ideas.md",
            f"{_CANARY} \U0001f469<U+200D>\U0001f4bb ideas.md",
        ),
        (f"{_CANARY} ", f"{_CANARY}<U+0020>"),
        (f"{_CANARY}\\a.md", f"{_CANARY}<U+005C>a.md"),
        # Finder's "A/B": sync reads the start as a Windows drive.
        (f"A:B {_CANARY}.md", f"A<U+003A>B {_CANARY}.md"),
    ],
)
@pytest.mark.parametrize("folder_entry", [False, True])
async def test_a_name_sync_cannot_use_is_a_skipped_row_and_the_rest_syncs(
    vault: Vault,
    tmp_path: Path,
    warnings: list[str],
    name: str,
    shown: str,
    folder_entry: bool,
) -> None:
    """TASK-66389: it used to refuse the whole folder, also for a file nobody sees."""

    def add_entry(folder: Path) -> None:
        if folder_entry:
            (folder / name).mkdir()
            (folder / name / f"{_CANARY}-inside.md").write_text("body\n", "utf-8")
        else:
            (folder / name).write_bytes(b"")

    folder = tmp_path / "second"
    folder.mkdir()
    for note in ("one.md", "two.md"):
        (folder / note).write_text("body\n", encoding="utf-8")
    add_entry(folder)
    owner = build_owner(vault)
    await owner.start()
    try:
        plan = await owner.review_setup(_setup(folder))
        review = copy.build_reconciliation_review(plan, activation=True)

        # The running sync goes on in both directions beside such an entry.
        add_entry(vault.root)
        assert owner.schedule_hint("root-1") is not None
        await owner.settle()
        assert (_row(owner).status, _row(owner).failure) == ("up_to_date", "")
        vault.edit_note(TAIL_EDIT)
        await owner.note_changed("note-1")
        await owner.settle()
        assert "second edit line" in vault.file.read_text(encoding="utf-8")
    finally:
        await owner.shutdown()

    assert [action.kind.value for action in plan.safe_actions] == ["create_note"] * 2
    assert review.can_activate
    skipped = [row for row in review.rows if row.category == "skipped"]
    assert [row.relative_path for row in skipped] == [shown]
    assert "rename it" in skipped[0].effect
    logged = "\n".join(warnings)
    assert "nested_unsafe_name" in logged
    assert _CANARY not in logged


@pytest.mark.asyncio
async def test_apply_names_the_limit_the_folder_went_over_since_the_check(
    vault: Vault,
) -> None:
    owner = build_owner(vault)
    await owner.start()
    try:
        controller = LibraryNotesSyncController(runtime=owner, import_controller=None)
        vault.edit_note(TAIL_EDIT)
        await controller.check_root("root-1")
        review = controller.snapshot.review
        assert review.can_apply
        _lower(owner, max_files=3)
        _many_files(vault.root)
        await controller.apply_reviewed("root-1", review.observation_token)
        assert controller.snapshot.status_line == (
            "Apply failed — too many files of any kind there (limit: 3); "
            "move out the ones added last. Next: Check again."
        )
        assert "(limit: 3)" in controller.snapshot.roots[0].failure
    finally:
        await owner.shutdown()


def test_a_connected_folder_gets_no_advice_it_cannot_follow() -> None:
    """It cannot be swapped for a smaller one, and its synced notes stay put."""

    error = walk.ImportSelectionError("max_files_exceeded", "unused", limit=1_000)
    line = copy.check_failure_line(error, root_id="root-1")
    assert "(limit: 1,000)" in line and "move out the ones added last" in line
    assert "smaller folder" not in line
    same_name = walk.ImportSelectionError("ambiguous_folder_path", "unused")
    for text in (
        copy.check_failure_line(same_name),
        copy.check_failure_row(same_name, root_id="root-1")[0],
    ):
        # Renaming the synced one holds the folder with nothing to apply.
        assert "ename the newer one" in text


def test_a_code_without_copy_reads_as_the_refusal_it_came_with() -> None:
    """``filesystem.observe`` has codes of its own, such as ``missing_parent``."""

    refusal = sync_runtime.NotesSyncRootRefused(
        "root_discovery_incomplete", reason_code="missing_parent"
    )
    code, limit = named_sync_refusal(refusal)
    stopped, action = copy.stopped_sync_row(code, limit)
    pressed, same_action = copy.check_failure_row(refusal, root_id="root-1")
    assert stopped.replace("Sync stopped", "Check failed") == pressed
    assert action == same_action == "sync_now"


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: 1)() == 0, reason="root reads everything"
)
async def test_a_folder_the_running_sync_cannot_list_says_so_too(vault: Vault) -> None:
    """``NotesSyncRootRefused`` carries a reason as well; the same row shows it."""

    owner = build_owner(vault)
    locked = vault.root / "locked"
    locked.mkdir()
    await owner.start()
    try:
        locked.chmod(0)
        assert owner.schedule_hint("root-1") is not None
        await owner.settle()
        assert _row(owner).failure == (
            "Sync stopped — some files there couldn't be listed"
        )
    finally:
        locked.chmod(0o700)
        await owner.shutdown()


@pytest.mark.asyncio
async def test_an_unknown_failure_of_the_running_sync_shows_no_exception_text(
    vault: Vault, warnings: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A message can carry a path; only codes the copy tables know are shown."""

    owner = build_owner(vault)
    await owner.start()
    try:

        async def fail(_root: object) -> object:
            raise OSError(f"/{_CANARY}/secret.md")

        monkeypatch.setattr(owner._adapter, "observe_root", fail)
        assert owner.schedule_hint("root-1") is not None
        await owner.settle()
        root = owner.snapshot().roots[0]
        assert (root.status, root.reason_code, _row(owner).failure) == (
            "failed",
            "",
            "",
        )
    finally:
        await owner.shutdown()
    assert "OSError" in "\n".join(warnings)
    assert _CANARY not in "\n".join(warnings)
