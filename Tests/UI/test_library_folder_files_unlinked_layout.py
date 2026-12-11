"""Unlinked Folder files keeps the Library rail where Notes keeps it (TASK-34000.30, N-37).

Owner approval 2026-12-03: scope A (unlinked only). With no folder linked,
120x36 painted three full-width lines and ~25 blank rows with no Library
rail at all; where the rail did paint it started 3-4 rows lower than on
every other Library route. Boots of the production app on Library with the
real Folder files workspace (no folder linked), measured against the same
boot's Database Notes route.
"""

from __future__ import annotations

import pytest
from textual.widget import Widget
from textual.widgets import Button

import Tests.UI._optional_module_stubs  # noqa: F401
from Tests.UI.test_library_crit8_waits import (  # noqa: F401
    _reveal_structural_cancel,
    _start_blocked_root_change,
    blocked_root_change,
)
from Tests.UI.test_library_file_notes_workspace import (
    _production_workspace_context,
    _wait_until,
)
from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    ROOT_CHANGE_CANCELLED_COPY,
    LibraryFileNotesWorkspace,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZES = [(60, 24), (64, 24), (80, 24), (100, 30), (120, 36), (160, 45), (235, 52)]


def _anchor(shell) -> tuple[int, int] | None:
    """Top-left of the rail, else of its grip, else None."""
    for pane in (shell.library, shell.library_grip):
        if pane.display and pane.region.width > 0:
            return pane.region.x, pane.region.y
    return None


def _painted_centre(app, widget, needle: str) -> float:
    strips = list(app.screen._compositor.render_strips())
    row = strips[widget.region.y].text
    start = row.index(needle)
    return start + len(needle) / 2


async def _switch(screen, pilot, source: str) -> None:
    screen.query_one(f"#library-notes-source-{source}", Button).press()
    await _wait_until(
        pilot,
        lambda: screen._notes_state.source == source,
        f"the {source} source never took the canvas",
    )
    await pilot.pause()
    await pilot.pause()


async def _settled(pilot, probe, laid_out, message: str):
    """Return ``probe()`` once it reads the same across a pause, laid out.

    Review N-2: a bare ``pilot.pause()`` declares the app idle on a busy
    host while its reflow is still pending, and the geometry read after it
    can be a frame old. Waits on the layout only -- on dev it settles too,
    so the assertions after it fail with their own messages.
    """
    last = object()
    for _ in range(150):
        current = probe()
        if laid_out() and current == last:
            return current
        last = current
        await pilot.pause(0.02)
    raise AssertionError(message)


@pytest.mark.parametrize("size", SIZES, ids=[f"{w}x{h}" for w, h in SIZES])
async def test_unlinked_folder_files_rail_sits_where_the_notes_rail_sits(size) -> None:
    """AC#10. RED on dev: no rail at 120x36, and y +3/+4 at 160x45."""
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=size) as pilot:
            app = pilot.app
            screen = app.screen
            await _switch(screen, pilot, "database")
            database_shell = screen.query_one(".library-notes-route")
            database_anchor, _region = await _settled(
                pilot,
                lambda: (_anchor(database_shell), database_shell.region),
                lambda: database_shell.region.width > 0,
                "Database Notes never settled its layout",
            )
            await _switch(screen, pilot, "files")
            shell = workspace._reader_shell
            assert shell is not None
            await _settled(
                pilot,
                lambda: (_anchor(shell), shell.work.region, workspace.region),
                lambda: workspace.region.width > 0,
                "Folder files never settled its layout",
            )
            files_anchor = _anchor(shell)
            width = size[0]
            if width < 64:
                # Owner ruling: no rail at 60x24; the block takes the width.
                assert files_anchor is None
                assert shell.work.region.width >= workspace.region.width - 1
            else:
                assert files_anchor == database_anchor, (files_anchor, database_anchor)
            if width >= 80:
                # Owner ruling: open down to about 80 columns (120x36 included).
                assert shell.library.display and shell.library.region.width > 0

            empties = [
                widget
                for widget in workspace.query("#file-notes-unlinked-empty")
                if widget.display
            ]
            assert len(empties) == 1
            for selector in (
                "#file-notes-recovery-review",
                "#file-notes-authority",
                "#file-notes-root-row",
            ):
                assert not workspace.query_one(selector).display, selector
            title = workspace.query_one("#file-notes-unlinked-title")

            def title_painted() -> bool:
                if title.region.width == 0:
                    return False
                strips = list(app.screen._compositor.render_strips())
                return "No folder linked" in strips[title.region.y].text

            await _wait_until(pilot, title_painted, "the empty state never painted")
            work = shell.work.region
            centre = _painted_centre(app, title, "No folder linked")
            assert abs(centre - (work.x + work.width / 2)) <= 1, (centre, work)
            await _wait_until(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "file-notes-empty-choose",
                f"Choose folder… is not focused on arrival: {screen.focused!r}",
            )
    finally:
        await workspace.shutdown()
        replica.close()


async def test_a_refused_pick_before_any_link_says_why_in_the_empty_state(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
    monkeypatch,
) -> None:
    """Review Focus 5: the reason the hidden folder row used to carry.

    A real folder change started from the empty state, cancelled once it
    admits it is slow: the folder row shows its wait controls while the
    change runs, hides again once it ends, and the reason is read in the
    empty state beside a Choose folder… that still works.

    Args:
        blocked_root_change: the crit-8 fixture; its new root's scan never
            returns, so the change waits until Cancel ends it.
        monkeypatch: keeps the pick's persistence out of the shared config.
    """
    _old_root, new_root, blocked = blocked_root_change
    _keep_the_link_out_of_the_shared_config(monkeypatch)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            wait = await _start_blocked_root_change(pilot, workspace, blocked, new_root)
            assert workspace.query_one("#file-notes-root-row").display
            await _reveal_structural_cancel(pilot, workspace, wait)
            workspace.query_one("#library-structural-wait-cancel", Button).press()
            await _wait_until(
                pilot,
                lambda: workspace._structural_wait is None,
                "Cancel did not end the folder change",
            )
            await pilot.pause()
            assert workspace.root is None
            assert not workspace.query_one("#file-notes-root-row").display
            reason = workspace.query_one("#file-notes-unlinked-reason")
            assert reason.display
            assert ROOT_CHANGE_CANCELLED_COPY in str(reason.render())
            choose = workspace.query_one("#file-notes-empty-choose", Button)
            assert choose.display and not choose.disabled and choose.focusable
    finally:
        await workspace.shutdown()
        replica.close()


def _keep_the_link_out_of_the_shared_config(monkeypatch) -> list[dict]:
    """Record the folder the pick would persist instead of writing it.

    ``_root_selected`` persists the root (and the picker's browse
    location), and the CI-shape run points every test at one shared
    ``TLDW_CONFIG_PATH`` -- a linked vault left there would configure
    ``Use <folder>`` for every later test in the session.
    """
    import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module
    from tldw_chatbook.config import ConfigMutationResult

    saved: list[dict] = []

    def save_root_mutation(section_values):
        saved.append(section_values)
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(
        workspace_module, "apply_settings_mutation_to_cli_config", save_root_mutation
    )
    monkeypatch.setattr(
        workspace_module, "remember_browse_directory", lambda *args, **kwargs: None
    )
    return saved


def _shown(widget) -> bool:
    """Whether ``widget`` and every ancestor up to its screen is displayed."""
    return all(
        node.display for node in widget.ancestors_with_self if isinstance(node, Widget)
    )


def _record_focus_writes(screen, monkeypatch) -> list[tuple[str | None, bool]]:
    """Record every ``set_focus`` write on ``screen``, and whether it showed.

    Textual's own focus reset goes through ``set_focus`` too, so a landing on
    a control inside a hidden row is caught at the moment it is written
    (gc.md: a focus claim checks every write, not where focus ends).
    """
    writes: list[tuple[str | None, bool]] = []
    original = screen.set_focus

    def recording(widget, *args, **kwargs):
        writes.append(
            (None, True) if widget is None else (widget.id, _shown(widget))
        )
        return original(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", recording)
    return writes


def _focused_id(screen) -> str | None:
    return getattr(screen.focused, "id", None)


async def test_a_keyboard_cancel_before_any_link_lands_on_the_visible_choose_folder(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
    monkeypatch,
) -> None:
    """Review I-1: Cancel hides the folder row it sits in, with focus on it.

    Textual moved that focus to a sibling whose own ``display`` was on --
    the row's Choose folder…, inside the hidden row -- so the focus ring
    vanished and Tab started from a control nobody could see. It lands on
    the empty state's Choose folder… instead.

    Args:
        blocked_root_change: the crit-8 fixture; the change waits until
            Cancel ends it.
        monkeypatch: records focus writes and isolates the shared config.
    """
    _old_root, new_root, blocked = blocked_root_change
    _keep_the_link_out_of_the_shared_config(monkeypatch)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            screen = pilot.app.screen
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-empty-choose",
                "Choose folder… was never focused on arrival",
            )
            wait = await _start_blocked_root_change(pilot, workspace, blocked, new_root)
            await _reveal_structural_cancel(pilot, workspace, wait)
            cancel = workspace.query_one("#library-structural-wait-cancel", Button)
            screen.set_focus(cancel)
            await pilot.pause()
            assert screen.focused is cancel
            writes = _record_focus_writes(screen, monkeypatch)

            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: workspace._structural_wait is None,
                "Cancel did not end the folder change",
            )
            for _ in range(4):
                await pilot.pause()

            assert not workspace.query_one("#file-notes-root-row").display
            focused = screen.focused
            assert _focused_id(screen) == "file-notes-empty-choose", writes
            assert _shown(focused), writes
            hidden = [widget_id for widget_id, shown in writes if not shown]
            assert hidden == [], f"focus was written to hidden controls: {writes}"
    finally:
        await workspace.shutdown()
        replica.close()


@pytest.mark.parametrize("door", ["choose", "use"])
async def test_the_wait_before_any_link_hands_focus_to_its_way_out(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
    monkeypatch,
    door,
) -> None:
    """Review I-1: the change disables the focused Choose folder…, and focus
    fell to nothing for the whole wait. The way out takes it once it shows,
    as the app's move (no user focus intent is recorded).

    Review N-1 (``use``): Enter on Use <folder> starts the same change and
    hides that button, which dropped focus to nothing too.

    Args:
        blocked_root_change: the crit-8 fixture; the change stays in flight.
        monkeypatch: records focus writes and isolates the shared config.
        door: which empty-state button starts the change.
    """
    import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module

    _old_root, new_root, blocked = blocked_root_change
    _keep_the_link_out_of_the_shared_config(monkeypatch)
    if door == "use":
        # The configured folder is the one whose scan never finishes.
        monkeypatch.setattr(
            workspace_module,
            "get_cli_setting",
            lambda section, key=None, default=None: (
                str(new_root) if (section, key) == ("notes", "sync_directory")
                else default
            ),
        )
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            screen = pilot.app.screen
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-empty-choose",
                "Choose folder… was never focused on arrival",
            )
            writes = _record_focus_writes(screen, monkeypatch)
            # A settled session: the harness never types, so the post-resize
            # window that counts every focus move as the app's stays open and
            # would make the intent check below pass whoever moved focus.
            screen._notes_state.resize_settling = False
            if door == "use":
                use = workspace.query_one("#file-notes-empty-use-sync-folder", Button)
                await _wait_until(
                    pilot, lambda: use.display, "Use <folder> was never offered"
                )
                screen.set_focus(use)
                await pilot.pause()
                await pilot.press("enter")
                await _wait_until(
                    pilot,
                    lambda: blocked.started.is_set()
                    and workspace._structural_wait is not None,
                    "Use <folder> never started the folder change",
                )
                wait = workspace._structural_wait
            else:
                wait = await _start_blocked_root_change(
                    pilot, workspace, blocked, new_root
                )
            intent = screen._notes_state.focus_intent_generation
            await _reveal_structural_cancel(pilot, workspace, wait)
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "library-structural-wait-cancel",
                "the wait's Cancel never took focus (it stayed on nothing)",
            )
            await pilot.pause()
            assert _shown(screen.focused)
            assert screen._notes_state.focus_intent_generation == intent
            hidden = [widget_id for widget_id, shown in writes if not shown]
            assert hidden == [], f"focus was written to hidden controls: {writes}"
    finally:
        await workspace.shutdown()
        replica.close()


async def test_choose_another_before_any_link_returns_to_the_visible_choose_folder(
    blocked_root_change,  # noqa: F811  (the imported fixture, by name)
    monkeypatch,
) -> None:
    """Review I-1: Choose another hides the row too, then opens the picker;
    dismissing the picker restores focus to whatever the row's hide left --
    which was the hidden row's own Choose folder….

    Args:
        blocked_root_change: the crit-8 fixture; the change waits until
            Choose another abandons it.
        monkeypatch: records focus writes and isolates the shared config.
    """
    _old_root, new_root, blocked = blocked_root_change
    _keep_the_link_out_of_the_shared_config(monkeypatch)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            screen = pilot.app.screen
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-empty-choose",
                "Choose folder… was never focused on arrival",
            )
            wait = await _start_blocked_root_change(pilot, workspace, blocked, new_root)
            await _reveal_structural_cancel(pilot, workspace, wait)
            another = workspace.query_one("#file-notes-root-choose-another", Button)
            screen.set_focus(another)
            await pilot.pause()
            assert screen.focused is another
            writes = _record_focus_writes(screen, monkeypatch)

            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: pilot.app.screen is not screen,
                "Choose another never opened the folder picker",
            )
            await pilot.press("escape")
            await _wait_until(
                pilot,
                lambda: pilot.app.screen is screen,
                "the folder picker never closed",
            )
            for _ in range(4):
                await pilot.pause()

            assert workspace._structural_wait is None
            assert not workspace.query_one("#file-notes-root-row").display
            focused = screen.focused
            assert _focused_id(screen) == "file-notes-empty-choose", writes
            assert _shown(focused), writes
            hidden = [widget_id for widget_id, shown in writes if not shown]
            assert hidden == [], f"focus was written to hidden controls: {writes}"
    finally:
        await workspace.shutdown()
        replica.close()


async def test_linking_after_the_empty_state_opens_the_file_list(
    tmp_path, monkeypatch
) -> None:
    """Scope A: the linked layout is unchanged -- the list opens at 100x30
    (the unlinked layout is never hysteresis for the first linked one)."""
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("note", encoding="utf-8")
    saved = _keep_the_link_out_of_the_shared_config(monkeypatch)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(100, 30)) as pilot:
            workspace._root_selected(vault)
            await _wait_until(
                pilot,
                lambda: workspace.root is not None
                and workspace._reader_shell.items.display,
                "the file list never opened after linking",
            )
            assert workspace.query_one("#file-notes-root-row").display
            # ``query``, not ``query_one``: a guard, green on dev, where the
            # empty state does not exist yet.
            assert not any(
                empty.display for empty in workspace.query("#file-notes-unlinked-empty")
            )
            assert saved, "the pick never reached the persistence seam"
    finally:
        await workspace.shutdown()
        replica.close()


@pytest.mark.parametrize("size", [(100, 30), (120, 36)], ids=["100x30", "120x36"])
async def test_a_folder_linked_in_config_opens_the_file_list_on_arrival(
    size, tmp_path, monkeypatch
) -> None:
    """Guard: the root adopted at activation is a link too.

    A workspace built without an explicit root reads ``[file_notes] root``
    on a worker thread in ``_initialize``. When that read lands after the
    screen's first layout resolve -- as a file-backed replica opening makes
    it do in the app -- that resolve ran unlinked, and the adoption posts no
    ``FileNotesRootChanged``, so it needs its own re-resolve or the file
    list stays shut. The worker-thread read is slowed here so the order is
    the app's, not the in-memory harness's (where the read wins the race).
    """
    import threading
    import time

    import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("note", encoding="utf-8")

    def configured_root(section, key=None, default=None):
        if (section, key) == ("file_notes", "root"):
            if threading.current_thread() is not threading.main_thread():
                time.sleep(0.5)
            return str(vault)
        return default

    monkeypatch.setattr(workspace_module, "get_cli_setting", configured_root)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(replica=replica)
    try:
        async with _production_workspace_context(workspace, size=size) as pilot:
            await _wait_until(
                pilot,
                lambda: workspace.root is not None
                and "note.md" in workspace.entries,
                "the configured folder was never scanned",
            )
            await _wait_until(
                pilot,
                lambda: workspace._reader_shell.items.display
                and workspace._reader_shell.items.region.width > 0,
                "the file list never opened for the configured folder",
            )
            # ``query``, not ``query_one``: a guard, green on dev, where the
            # empty state does not exist yet.
            assert not any(
                empty.display for empty in workspace.query("#file-notes-unlinked-empty")
            )
            assert workspace.query_one("#file-notes-root-row").display
    finally:
        await workspace.shutdown()
        replica.close()


@pytest.mark.parametrize("delay", [0.5, 2.0], ids=["read-0.5s", "read-2.0s"])
async def test_a_folder_linked_in_config_lands_arrival_focus_on_the_files_search(
    delay, tmp_path, monkeypatch
) -> None:
    """Final review I-1: the first visit with ``[file_notes] root`` set.

    The root is adopted on a worker thread. Read slowly (2.0 s), the
    arrival's focus restore ran first and focused the empty state's Choose
    folder…; the adoption hid it and Textual reset focus to nothing. Read
    sooner (0.5 s), the restore ran while the file list was still shut and
    settled for Change…, where dev's arrival landed in the Files search box.
    The first linked resolve lands the arrival target again. Every focus
    write is recorded: none may target a hidden control.

    Args:
        delay: How long the worker-thread config read takes.
        tmp_path: holds the configured folder.
        monkeypatch: slows the read and records focus writes.
    """
    import threading
    import time

    from textual.screen import Screen

    import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("note", encoding="utf-8")

    def configured_root(section, key=None, default=None):
        if (section, key) == ("file_notes", "root"):
            if threading.current_thread() is not threading.main_thread():
                time.sleep(delay)
            return str(vault)
        return default

    monkeypatch.setattr(workspace_module, "get_cli_setting", configured_root)
    writes: list[tuple[str | None, bool]] = []
    original = Screen.set_focus

    def recording(self, widget, *args, **kwargs):
        writes.append((None, True) if widget is None else (widget.id, _shown(widget)))
        return original(self, widget, *args, **kwargs)

    monkeypatch.setattr(Screen, "set_focus", recording)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            screen = pilot.app.screen
            await _wait_until(
                pilot,
                lambda: workspace.root is not None
                and "note.md" in workspace.entries,
                "the configured folder was never scanned",
            )
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-search",
                "arrival focus never reached the Files search box",
                attempts=250,
            )
            for _ in range(4):
                await pilot.pause()
            assert _focused_id(screen) == "file-notes-search", writes
            assert _shown(screen.focused), writes
            hidden = [widget_id for widget_id, shown in writes if not shown]
            assert hidden == [], f"focus was written to hidden controls: {writes}"
    finally:
        await workspace.shutdown()
        replica.close()


async def test_an_arrival_that_settled_for_change_moves_to_the_opened_search(
    tmp_path, monkeypatch
) -> None:
    """Final review I-1, the 0.5 s interleaving, forced: the arrival's focus
    restore runs after the folder is adopted but before the link's
    re-resolve opens the file list, so it settles for Change…. That
    re-resolve lands the arrival target -- the now-open Files search box --
    because no click or key moved focus since. The order is forced by
    holding back every Folder files layout resolve until the restore ran.

    Args:
        tmp_path: holds the folder that gets linked.
        monkeypatch: holds back the layout resolves.
    """
    from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
        AdaptiveReaderShellResized,
    )

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("note", encoding="utf-8")
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            screen = pilot.app.screen
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-empty-choose",
                "Choose folder… was never focused on arrival",
            )
            controller = screen._notes_controller
            resolve = controller._sync_library_file_notes_reader_layout_from_shell
            hold = {"on": True, "held": 0}

            def holding(*args, **kwargs):
                if hold["on"]:
                    hold["held"] += 1
                    return None
                return resolve(*args, **kwargs)

            monkeypatch.setattr(
                controller, "_sync_library_file_notes_reader_layout_from_shell", holding
            )
            assert await workspace.set_root(vault, persist=False)
            await pilot.pause()
            assert hold["held"], "the link never asked for a re-resolve"
            assert not workspace._reader_shell.items.display
            # The arrival's own restore, run in the window: the list is shut.
            assert screen._restore_library_notes_authority_focus("files")
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-choose-root",
                "the restore did not settle for Change…",
            )
            hold["on"] = False
            workspace.post_message(AdaptiveReaderShellResized())
            await _wait_until(
                pilot,
                lambda: _focused_id(screen) == "file-notes-search",
                "the link's re-resolve left focus on Change…",
            )
            assert _shown(screen.focused)
    finally:
        await workspace.shutdown()
        replica.close()


async def test_a_configured_folder_name_with_markup_labels_use_literally(
    tmp_path, monkeypatch
) -> None:
    """R3: the Use <folder> label escapes the user's folder name."""
    import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module

    configured = tmp_path / "[b]vault"
    configured.mkdir()

    def sync_directory_setting(section, key=None, default=None):
        if (section, key) == ("notes", "sync_directory"):
            return str(configured)
        return default

    monkeypatch.setattr(workspace_module, "get_cli_setting", sync_directory_setting)
    replica = FileNotesReplica(":memory:")
    workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
    try:
        async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
            await pilot.pause()
            use = workspace.query_one("#file-notes-empty-use-sync-folder", Button)
            assert use.display
            assert str(use.label) == "Use [b]vault"
            # The escaped label is compared as painted, so a repaint of the
            # row keeps it rather than relabelling (and re-laying out) the
            # button on every call.
            painted = use.label
            workspace._update_root_surface()
            assert use.label is painted
    finally:
        await workspace.shutdown()
        replica.close()


async def test_the_first_linked_layout_after_an_unlinked_one_drops_hysteresis() -> None:
    """R3: the helper, without a boot -- unlinked, then linked once, then linked.

    ``async`` only because the module's ``pytestmark`` marks every test
    asyncio; it awaits nothing."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Library_Modules.library_notes_controller import (
        LibraryNotesController,
    )

    previous = object()
    fake = SimpleNamespace(_file_notes_layout_was_unlinked=False)
    helper = LibraryNotesController._library_file_notes_layout_previous
    assert helper(fake, previous, unlinked=True) is previous
    assert helper(fake, previous, unlinked=False) is None
    assert helper(fake, previous, unlinked=False) is previous
