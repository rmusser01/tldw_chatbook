"""Folder files riders: the pre-link rail (task-32173) and wait polish (task-32180).

task-32136 shipped "Folder files is a mode of Notes" only after a folder is
linked -- ``#file-notes-body`` was display-gated on a linked root, so the
empty state dropped to a full-width onboarding step with no rail. task-32180
collects the loose ends of the wave-1 wait work: the busy row's geometry was
never pinned below 120 columns, and ``Use <folder>`` only ever read the
legacy ``[notes] sync_directory`` key.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

import pytest
from textual.widgets import Button, Static

# Stubs first in the local group: it registers the optional MLX modules the
# application imports below would otherwise probe.
import Tests.UI._optional_module_stubs  # noqa: F401
import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module
from Tests.UI.test_library_crit8_waits import (  # noqa: F401
    _busy_row_cancel_labels,
    _start_blocked_root_change,
    blocked_root_change,
)
from Tests.UI.test_library_file_notes_workspace import (
    _production_workspace_context,
    _static_text,
    _wait_until,
)
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    ROOT_CHANGE_CANCELLED_COPY,
    LibraryFileNotesWorkspace,
)

WIDE = (235, 52)
COMPACT = (60, 24)


def _shell_panes(workspace: LibraryFileNotesWorkspace) -> tuple:
    """Every pane the reader shell owns, rail first."""
    shell = workspace._reader_shell
    assert shell is not None
    return (
        shell.library,
        shell.library_grip,
        shell.items,
        shell.items_grip,
        shell.work,
    )


@asynccontextmanager
async def _mounted_workspace(*, root: Path | None, size: tuple[int, int]):
    """Mount one Folder files workspace and always close it again.

    Cleanup on the happy path only leaves a live workspace and an open
    SQLite handle behind the first failing assertion, where they become the
    next test's flake (PR #2557 review).

    Args:
        root: the folder to start linked to, or None for the empty state.
        size: the terminal size to mount the production app at.

    Yields:
        The pilot and the workspace it mounted.
    """
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=root, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=size) as pilot:
            yield pilot, workspace
    finally:
        await workspace.shutdown()
        replica.close()


@pytest.mark.asyncio
async def test_folder_files_keeps_the_rail_before_a_folder_is_linked() -> None:
    """task-32173 AC1/AC4: the mode reads as a mode from the first frame.

    TASK-34000.30 (N-37, owner approval 2026-12-03, scope A): the work
    column is shown too, holding the one centred empty state in place of
    the editor.
    """
    async with _mounted_workspace(root=None, size=WIDE) as (pilot, workspace):
        screen = pilot.app.screen
        rail = screen.query_one("#library-file-notes-rail")
        await _wait_until(
            pilot,
            lambda: rail.display and rail.region.width > 0,
            "the Library rail never painted in the unlinked Folder files state",
        )

        # Only the panes that need a folder wait for one.
        _library, _library_grip, items, items_grip, work = _shell_panes(workspace)
        assert not items.display
        assert not items_grip.display
        assert work.display
        assert workspace.query_one("#file-notes-unlinked-empty").display
        assert not workspace.query_one("#file-notes-editor-pane").display


@pytest.mark.asyncio
async def test_compact_folder_files_centres_the_empty_state_before_linking() -> None:
    """task-32173 AC2: compact terminals keep the full-width empty state.

    TASK-34000.30 (N-37, owner approval 2026-12-03, scope A): the resolver
    closes the rail below the Library's rail-and-canvas minimum, and no grip
    is shown there either, so at 60 columns the work column -- holding the
    centred empty state -- takes the whole width, and the folder row stays
    hidden until a folder change starts.
    """
    async with _mounted_workspace(root=None, size=COMPACT) as (pilot, workspace):
        await pilot.pause()
        _library, _library_grip, _items, _items_grip, work = _shell_panes(workspace)
        assert not _library.display
        assert not _library_grip.display
        assert work.display
        assert workspace.query_one("#file-notes-unlinked-empty").display
        assert workspace.query_one("#file-notes-empty-choose", Button).display
        assert not workspace.query_one("#file-notes-root-row").display


@pytest.mark.parametrize("start_linked", [True, False], ids=["linked", "unlinked"])
@pytest.mark.asyncio
async def test_the_slow_wait_row_keeps_every_control_on_pane_at_60_columns(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
    start_linked,
) -> None:
    """task-32180 AC1: the busy row's geometry, pinned where it was tightest.

    Both starting states, because they take different CSS paths: the
    ``-empty-root`` class gives the status ``width: auto`` so the empty
    state's short prompt hugs its button (task-2850), and a wait line
    wearing that class hugs its own full length and shoves the decision
    controls off the row (fix round 1). task-32173 made the unlinked case
    reachable in the first place.

    Args:
        blocked_root_change: the shared fixture from the crit-8 wait tests;
            it yields the old root, the new root, and a gate that holds the
            folder scan open so the row stays in its slow state.
        start_linked: whether the workspace starts on a linked folder (the
            two CSS paths this test exists to cover).
    """
    old_root, new_root, blocked = blocked_root_change
    async with _mounted_workspace(
        root=old_root if start_linked else None, size=COMPACT
    ) as (pilot, workspace):
        wait = await _start_blocked_root_change(pilot, workspace, blocked, new_root)
        wait.started_at -= 5.0
        workspace._record_root_scan_progress(
            1240, generation=workspace._root_generation
        )
        workspace._update_root_surface()
        await pilot.pause()
        await pilot.pause()

        row = workspace.query_one("#file-notes-root-row")
        visible = [button for button in row.query(Button) if button.display]
        assert [str(button.label) for button in visible] == [
            "Cancel",
            "Keep waiting",
            "Choose another",
        ]
        off_pane = [
            (str(button.label), button.region)
            for button in visible
            if button.region.right > row.region.right
            or button.region.x < row.region.x
            or button.region.width == 0
        ]
        assert off_pane == [], f"row={row.region!r}"
        # task-32121 AC5 holds at this width too.
        assert _busy_row_cancel_labels(workspace) == ["Cancel"]
        # The row still says what it is doing.
        status = workspace.query_one("#file-notes-root-status")
        assert status.region.width > 0


@pytest.mark.asyncio
async def test_use_folder_offers_the_modern_file_notes_root(
    tmp_path, monkeypatch
) -> None:
    """task-32180 AC2: the key this mode itself writes is offered first.

    Args:
        tmp_path: holds the two candidate folders the settings stub names.
        monkeypatch: swaps the module's ``get_cli_setting`` so the test
            reads its own config instead of the host profile's.
    """
    modern = tmp_path / "modern-vault"
    modern.mkdir()
    legacy = tmp_path / "legacy-sync"
    legacy.mkdir()

    def both_keys(section, key=None, default=None):
        if (section, key) == ("file_notes", "root"):
            return str(modern)
        if (section, key) == ("notes", "sync_directory"):
            return str(legacy)
        return default

    monkeypatch.setattr(workspace_module, "get_cli_setting", both_keys)
    async with _mounted_workspace(root=None, size=WIDE) as (pilot, workspace):
        await pilot.pause()
        assert workspace._configured_sync_folder() == modern
        # TASK-34000.30 (N-37): pre-link the offer is the empty state's.
        button = workspace.query_one("#file-notes-empty-use-sync-folder", Button)
        assert button.display
        assert str(button.label) == "Use modern-vault"

        # The legacy key is still the fallback for a profile that never
        # linked a folder in this mode.
        monkeypatch.setattr(
            workspace_module,
            "get_cli_setting",
            lambda section, key=None, default=None: (
                str(legacy) if (section, key) == ("notes", "sync_directory") else None
            ),
        )
        workspace._update_root_surface()
        await pilot.pause()
        assert str(button.label) == "Use legacy-sync"


@pytest.mark.asyncio
async def test_cancel_appears_only_once_the_wait_admits_it_is_slow(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
) -> None:
    """task-32102: the way out arrives with the line that needs one.

    Revealed at t=0, Cancel offered an escape from an operation the row had
    not yet said anything about -- it read a bare ``Changing folder…``.

    Args:
        blocked_root_change: the crit-8 fixture; its new root's scan never
            returns, so the wait stays in flight for the whole test.
    """
    old_root, new_root, blocked = blocked_root_change
    async with _mounted_workspace(root=old_root, size=WIDE) as (pilot, workspace):
        wait = await _start_blocked_root_change(pilot, workspace, blocked, new_root)
        cancel = workspace.query_one("#library-structural-wait-cancel", Button)
        assert not wait.is_slow(monotonic()), "the patience window closed too early"
        assert not cancel.display
        assert _static_text(workspace, "#file-notes-root-status") == "Changing folder…"

        # task-32121's patience repaint, not a clock of this test's own.
        await _wait_until(
            pilot,
            lambda: "still working"
            in _static_text(workspace, "#file-notes-root-status"),
            "the wait never admitted it was still working",
            attempts=400,
        )
        assert cancel.display and not cancel.disabled
        # The line still keeps the word to the button (task-32121 AC4/AC5).
        assert _busy_row_cancel_labels(workspace) == ["Cancel"]


@pytest.mark.asyncio
async def test_leaving_during_a_folder_change_announces_the_cancellation(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
) -> None:
    """task-32102: the outcome must survive the surface it happened on.

    Escape, the back cue and the app's navigation flush all reach the same
    seam, which wrote the outcome into the root row -- part of the canvas
    being torn down, so nobody ever read it.

    Args:
        blocked_root_change: the crit-8 fixture; the folder change is still
            running when the user leaves.
    """
    old_root, new_root, blocked = blocked_root_change
    async with _mounted_workspace(root=old_root, size=WIDE) as (pilot, workspace):
        screen = pilot.app.screen
        await _start_blocked_root_change(pilot, workspace, blocked, new_root)

        await pilot.press("escape")
        await _wait_until(
            pilot,
            lambda: screen._notes_state.source == "database",
            "Escape was swallowed while a folder change was running",
        )

        assert ROOT_CHANGE_CANCELLED_COPY in [
            notification.message for notification in pilot.app._notifications
        ]
        # Not into the row the user just walked away from.
        assert workspace._root_action_reason != ROOT_CHANGE_CANCELLED_COPY
        assert workspace.root == old_root.resolve()


@pytest.mark.asyncio
async def test_the_wait_line_carries_no_tint_from_the_state_it_replaced(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
) -> None:
    """task-32102: the wait branch returned before the tint resets.

    Args:
        blocked_root_change: the crit-8 fixture; the wait it starts is what
            has to repaint the status clean.
    """
    old_root, new_root, blocked = blocked_root_change
    async with _mounted_workspace(root=old_root, size=WIDE) as (pilot, workspace):
        workspace._runtime_warning = "Folder is read-only"
        workspace._root_offline = True
        workspace._update_root_surface()
        await pilot.pause()
        status = workspace.query_one("#file-notes-root-status", Static)
        assert status.has_class("-warning")
        assert status.has_class("-offline")

        await _start_blocked_root_change(pilot, workspace, blocked, new_root)
        await pilot.pause()

        assert not status.has_class("-warning")
        assert not status.has_class("-offline")
        # And still not the empty state's hug (task-32180 fix round 1).
        assert not status.has_class("-empty-root")


def test_configured_sync_folder_picks_a_key_and_refuses_an_unusable_path(
    tmp_path,
    monkeypatch,
) -> None:
    """The key precedence and the path guard, without mounting anything.

    The mounted test above covers the button copy; this one covers the two
    cases a user hits after editing config by hand -- a relative spelling
    and a folder that has since been deleted -- which must leave the button
    away rather than offer a folder that resolves against the launch
    directory (PR #2557 review).

    Args:
        tmp_path: holds the folders the settings stub names.
        monkeypatch: swaps the module's ``get_cli_setting`` per case.
    """
    modern = tmp_path / "modern-vault"
    modern.mkdir()
    legacy = tmp_path / "legacy-sync"
    legacy.mkdir()

    def settings(values: dict[tuple[str, str], str]):
        return lambda section, key=None, default=None: values.get(
            (section, key), default
        )

    replica = FileNotesReplica(":memory:")
    try:
        workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
        modern_key = ("file_notes", "root")
        legacy_key = ("notes", "sync_directory")
        for case, expected in (
            ({modern_key: str(modern), legacy_key: str(legacy)}, modern),
            ({legacy_key: str(legacy)}, legacy),
            # Config-derived, so never resolved against the launch
            # directory -- an unusable modern value falls back, not through.
            ({modern_key: "relative/vault", legacy_key: str(legacy)}, legacy),
            # Deleted since it was configured, and a file is not a folder.
            ({modern_key: str(tmp_path / "gone")}, None),
            ({modern_key: "   "}, None),
            ({}, None),
        ):
            monkeypatch.setattr(
                workspace_module, "get_cli_setting", settings(case)
            )
            assert workspace._configured_sync_folder() == expected, case
    finally:
        replica.close()
