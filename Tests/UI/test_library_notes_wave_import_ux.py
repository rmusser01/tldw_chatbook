"""Add from files and Import once layout/copy contracts (import-ux wave).

Covers tasks 32125 (chooser), 32130 (receipt copy), 32134 (source changes)
and 32135 (one-line review rows with per-group bulk actions).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.geometry import Region
from textual.widgets import Button, Collapsible, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Library.library_note_import_state import (
    LibraryNoteImportItemSnapshot,
    LibraryNoteImportSnapshot,
)
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Library import library_browse_location as browse_location_module
from tldw_chatbook.Third_Party.textual_fspicker import FileOpen, SelectDirectory
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    LibraryNoteImportCanvas,
)
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from tldw_chatbook.Library.library_notes_state import LibraryNotesListState
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas
from tldw_chatbook.app import TldwCli

# Picker construction reads the canonical config. Writes in these tests are
# intercepted by the per-test preference saver.
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _plain(widget: Static) -> str:
    return getattr(widget.renderable, "plain", str(widget.renderable))


def _import_snapshot(**changes: object) -> LibraryNoteImportSnapshot:
    snapshot = LibraryNoteImportSnapshot(
        phase="select",
        selected_names=(),
        selection_kind="",
        destination="",
        status_line="Choose one or more files, or one folder.",
        preview_items=(),
        page=1,
        page_count=1,
        can_check=False,
        check_disabled_reason="Choose a source first.",
        can_import=False,
        import_disabled_reason="Check the selection before importing.",
    )
    return replace(snapshot, **changes)


def _item(index: int, **changes: object) -> LibraryNoteImportItemSnapshot:
    item = LibraryNoteImportItemSnapshot(
        item_id=f"item-{index}",
        name=f"vault/Archive/note-{index}.md",
        classification="new",
        action="create_new",
        reason="Ready to import as a new note.",
        effect_summary="Content: create 1 new note.",
        membership_summary="Create in vault / Archive.",
    )
    return replace(item, **changes)


class _ChooserHost(ConsolidatedCSSApp):
    CSS_PATH = TldwCli.CSS_PATH

    def __init__(self) -> None:
        super().__init__()
        self.snapshot = initial_lasting_sync_snapshot()

    def compose(self) -> ComposeResult:
        yield LibraryNotesAddFromFilesCanvas(self.snapshot, id="chooser")


class _ImportHost(ConsolidatedCSSApp):
    CSS_PATH = TldwCli.CSS_PATH

    def __init__(self, snapshot: LibraryNoteImportSnapshot) -> None:
        super().__init__()
        self.snapshot = snapshot
        self.messages: list[object] = []

    def compose(self) -> ComposeResult:
        yield LibraryNoteImportCanvas(self.snapshot, id="library-note-import-canvas")

    def on_library_note_import_canvas_change_source_requested(
        self, message: LibraryNoteImportCanvas.ChangeSourceRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_clear_source_requested(
        self, message: LibraryNoteImportCanvas.ClearSourceRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_group_action_requested(
        self, message: LibraryNoteImportCanvas.GroupActionRequested
    ) -> None:
        self.messages.append(message)


# --- task-32125 -----------------------------------------------------------


async def test_both_relationships_are_buttons_under_their_own_descriptions() -> None:
    """Import once sits with Keep a folder synced, not in the pinned bar."""
    app = _ChooserHost()

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        body = app.query_one("#notes-sync-body")
        children = list(body.children)
        ids = [child.id for child in children]

        assert "notes-add-import-once" in ids
        assert ids.index("notes-add-import-once") < ids.index("notes-add-keep-synced")
        import_index = ids.index("notes-add-import-once")
        keep_index = ids.index("notes-add-keep-synced")
        assert "Import once —" in _plain(children[import_index - 1])
        assert "Keep a folder synced —" in _plain(children[keep_index - 1])

        pinned = app.query_one("#notes-sync-pinned-actions")
        assert [button.id for button in pinned.query(Button)] == ["notes-sync-back"]


async def test_chooser_header_names_no_relationship_before_one_is_chosen() -> None:
    """The authority line stops announcing Lasting sync on the chooser."""
    canvas = LibraryNotesCanvas(
        mode="lasting_add",
        lasting_sync_snapshot=initial_lasting_sync_snapshot(),
    )

    copy = canvas._authority_copy()

    assert "Lasting sync" not in copy
    assert "Add from files" in copy


# --- task-32130 -----------------------------------------------------------


async def test_receipt_discloses_every_skipped_path_and_reason() -> None:
    """The receipt names the skipped files instead of only counting them."""
    app = _ImportHost(
        _import_snapshot(
            phase="receipt",
            status_line="Import completed.",
            receipt_line="61 imported · 0 updated · 11 skipped · 0 failed",
            receipt_detail="Import finished · 61 notes created · 11 files skipped",
            skipped_count=2,
            skipped_items=(
                ("vault/.obsidian/app.json", "Not a note file (app configuration)."),
                ("vault/Inbox/Untitled.md", "Empty file — nothing to import."),
            ),
        )
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        disclosure = app.query_one("#note-import-skipped", Collapsible)
        assert "Skipped (2)" in str(disclosure.title)
        rows = "\n".join(
            _plain(row) for row in disclosure.query(".note-import-skipped-row")
        )
        assert "vault/.obsidian/app.json" in rows
        assert "Not a note file (app configuration)." in rows
        assert "Empty file — nothing to import." in rows
        assert "61 notes created" in _plain(
            app.query_one("#note-import-receipt-detail", Static)
        )


# --- task-32134 -----------------------------------------------------------


async def test_a_chosen_folder_can_be_changed_or_cleared() -> None:
    """A wrong folder is recoverable without leaving Import once."""
    app = _ImportHost(
        _import_snapshot(
            phase="select",
            selected_names=("vault",),
            selection_kind="folder",
            status_line="1 folder selected.",
            can_check=True,
            check_disabled_reason="",
        )
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # A folder import is exclusive, so Add another file stays absent.
        assert not app.query("#note-import-add-source")
        app.query_one("#note-import-change-source", Button).press()
        app.query_one("#note-import-clear-source", Button).press()
        await pilot.pause()

    assert isinstance(app.messages[0], LibraryNoteImportCanvas.ChangeSourceRequested)
    assert isinstance(app.messages[1], LibraryNoteImportCanvas.ClearSourceRequested)


async def test_selected_files_keep_add_another_file_beside_change_and_clear() -> None:
    """File selections keep their documented Add another file control."""
    app = _ImportHost(
        _import_snapshot(
            phase="destination",
            selected_names=("draft.md",),
            selection_kind="files",
            status_line="1 file selected.",
        )
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.query_one("#note-import-add-source", Button)
        assert app.query_one("#note-import-change-source", Button)
        assert app.query_one("#note-import-clear-source", Button)


async def test_notes_list_offers_last_import_while_a_session_receipt_exists() -> None:
    """The list surfaces the retained receipt after Back to Notes (32134)."""
    class _ListHost(ConsolidatedCSSApp):
        CSS_PATH = TldwCli.CSS_PATH

        def compose(self) -> ComposeResult:
            yield LibraryNotesCanvas(
                list_state=LibraryNotesListState(
                    rows=(),
                    header_copy="Notes (0)",
                    status_copy="",
                    empty_copy="No notes yet. Create one to see it here.",
                ),
                mode="list",
                import_receipt_available=True,
                id="library-notes-canvas",
            )

    app = _ListHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.query_one("#library-notes-import-receipt", Button)


# --- task-32135 -----------------------------------------------------------


async def test_review_rows_are_one_line_with_their_controls_adjacent() -> None:
    """Path, action and destination share one row with Skip/Create."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 1 item before import.",
            preview_items=(_item(1),),
            can_import=True,
            import_disabled_reason="",
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        row = app.query_one(".note-import-row", Horizontal)
        text = _plain(row.query_one(".note-import-row-text", Static))
        assert "vault/Archive/note-1.md" in text
        assert "create 1 new note" in text
        assert "vault / Archive" in text
        assert row.query_one("#note-import-action-item-1-skip", Button)
        assert row.query_one("#note-import-action-item-1-create", Button)
        assert row.size.height == 1


async def test_each_review_group_offers_skip_all_and_create_all() -> None:
    """A 71-item review can be settled per action class, not row by row."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 3 items before import.",
            preview_items=(
                _item(1),
                _item(2),
                _item(
                    3,
                    classification="unsupported",
                    action="skip",
                    reason="This file type is not supported.",
                    effect_summary="Content: no change.",
                    membership_summary="Folder placement: no change.",
                ),
            ),
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        headings = [
            _plain(heading)
            for heading in app.query(".note-import-group-heading").results(Static)
        ]
        assert "New (2)" in headings
        assert "Unsupported (1)" in headings
        app.query_one("#note-import-group-new-skip", Button).press()
        await pilot.pause()
        # An unsupported group cannot create anything, so it offers Skip only.
        assert not app.query("#note-import-group-unsupported-create")
        assert app.query_one("#note-import-group-new-create", Button)

    message = app.messages[-1]
    assert isinstance(message, LibraryNoteImportCanvas.GroupActionRequested)
    assert (message.classification, message.action) == ("new", "skip")


async def test_review_shows_at_least_fifteen_rows_at_235x52() -> None:
    """A full review page fits on one screen at the wide terminal size."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 25 sources before import.",
            # Distinct folders: a run of interchangeable rows collapses to one
            # summary row instead (task-32250), which this test is not about.
            preview_items=tuple(
                replace(_item(index), name=f"vault/Folder {index}/note.md")
                for index in range(1, 26)
            ),
            can_import=True,
            import_disabled_reason="",
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        visible = app.screen._compositor.visible_widgets
        rows = [row for row in app.query(".note-import-row") if row in visible]
        assert len(rows) >= 15


async def test_review_reserves_an_options_slot_above_the_groups() -> None:
    """Task 5's Obsidian toggle has a named home above the grouped rows."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 1 item before import.",
            preview_items=(_item(1),),
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        body = app.query_one("#note-import-body")
        ids = [child.id for child in body.children]
        assert "notes-import-review-options" in ids
        # An empty 1fr slot would push every group to the bottom of the body.
        assert app.query_one("#notes-import-review-options").size.height == 0
        first_heading = next(
            child
            for child in body.children
            if child.has_class("note-import-group-row")
        )
        assert ids.index("notes-import-review-options") < body.children.index(
            first_heading
        )


async def test_a_clipped_row_still_reaches_its_effect_and_destination() -> None:
    """At 60 columns the row clips, so the rest stays reachable (32135 review)."""
    from textual.containers import Container

    snapshot = _import_snapshot(
        phase="review",
        status_line="Review 1 item before import.",
        preview_items=(_item(1),),
        can_import=True,
        import_disabled_reason="",
    )

    class _CompactHost(ConsolidatedCSSApp):
        CSS_PATH = TldwCli.CSS_PATH

        def compose(self) -> ComposeResult:
            with Container(id="library-canvas", classes="library-notes-compact"):
                yield LibraryNoteImportCanvas(
                    snapshot,
                    compact=True,
                    id="library-note-import-canvas",
                )

    app = _CompactHost()
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        summary = app.query_one(".note-import-row-text", Static)
        # The row is clipped at this width…
        assert summary.size.width < len(_plain(summary))
        # …so the whole sentence is on the tooltip,
        assert "create 1 new note" in str(summary.tooltip)
        assert "vault / Archive" in str(summary.tooltip)
        # and the destination repeats on its own line.
        destination = app.query_one(".note-import-row-destination", Static)
        assert destination.display is True
        assert "vault / Archive" in _plain(destination)


async def test_every_review_control_stays_inside_a_narrow_viewport() -> None:
    """A row's trailing buttons must be reachable, not clipped off-screen."""
    from textual.containers import Container

    snapshot = _import_snapshot(
        phase="review",
        status_line="Review 2 items before import.",
        preview_items=(
            _item(
                1,
                classification="uncertain_match",
                action="create_new",
                reason="This source may match an existing note.",
                uncertain=True,
            ),
            _item(
                2,
                classification="changed_repeat",
                action="update_existing",
                reason="This source differs from an existing note.",
                can_update=True,
                effect_summary="Content: keep existing content.",
                membership_summary="Folder placement: unchanged.",
            ),
        ),
        can_import=True,
        import_disabled_reason="",
    )

    class _CompactHost(ConsolidatedCSSApp):
        CSS_PATH = TldwCli.CSS_PATH

        def compose(self) -> ComposeResult:
            with Container(id="library-canvas", classes="library-notes-compact"):
                yield LibraryNoteImportCanvas(
                    snapshot,
                    compact=True,
                    id="library-note-import-canvas",
                )

    app = _CompactHost()
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        body = app.query_one("#note-import-body")
        buttons = list(body.query(Button))
        assert len(buttons) >= 9  # both rows' full control sets are mounted
        overflowing = [
            button.id
            for button in buttons
            if button.region.right > body.content_region.right
            or button.region.x < body.content_region.x
        ]
        assert overflowing == []


async def test_a_wide_row_does_not_repeat_its_destination() -> None:
    """The second line is compact-only; the wide row already ends in it."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 1 item before import.",
            preview_items=(_item(1),),
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        assert not app.query(".note-import-row-destination")


# --- task-32174 (last-used picker start directory) -------------------------
#
# Import once and Keep a folder synced both open a vendored, plain
# ``FileOpen`` (``Third_Party.textual_fspicker``) with no built-in
# per-context memory of its own -- unlike ``EnhancedFileOpen``
# (``Widgets/enhanced_file_picker.py``), which already remembers a start
# directory per ``context=``. These pickers get the same behaviour
# caller-side instead, mirroring ``LibraryScreen._library_ingest_browse_
# location`` (see ``Tests/UI/test_library_screen.py::test_ingest_browse_
# location_prefers_last_used_then_home``). ``LibraryScreen.__init__`` is
# pure attribute setup -- no I/O, no compose(), no worker starts -- so
# constructing one with a throwaway app stand-in is enough to reach these
# flows, with no mount required.
#
# PR #2554 review: these go through the production picker-opening methods
# and their registered callbacks, not the private resolver/persist helpers
# -- dropping ``location=`` from the ``FileOpen`` call, or the persistence
# call from the callback, has to fail something here. The shared
# validation/ordering contract lives in
# ``Tests/Library/test_library_browse_location.py``.


def _minimal_notes_screen() -> LibraryScreen:
    from tldw_chatbook.UI.Library_Modules.library_note_import_wiring import (
        build_library_note_import_controller,
    )

    app = MagicMock()
    app._library_note_import_controller = build_library_note_import_controller(app)
    screen = LibraryScreen(app)
    screen._notes_state.view = "import"
    screen._library_selected_row_id = LIBRARY_ROW_BROWSE_NOTES
    return screen


class _PickerHost:
    """App stand-in that captures the picker a flow pushes, and its callback."""

    def __init__(self) -> None:
        self.pushed = None
        self.callback = None
        self.screen = None

    def push_screen(self, screen, callback=None):
        self.pushed = screen
        self.callback = callback
        return None


@contextmanager
def _as_host(screen: LibraryScreen, host: _PickerHost):
    owner = screen._library_note_import_controller
    token = owner.attach_view(lambda snapshot: None, lambda: False)
    screen._library_note_import_view = token
    host.screen = screen
    with (
        patch.object(LibraryScreen, "app", new=property(lambda self: host)),
        patch.object(LibraryScreen, "is_attached", new=property(lambda self: True)),
    ):
        try:
            yield
        finally:
            owner.detach_view(token)
            screen._library_note_import_view = None


def _capture_saved_directories(monkeypatch) -> list[tuple]:
    """Capture the start-directory write, whatever else rides with it.

    task-32643 folded this context's recent-roots list into the SAME config
    write, so the seam is now ``save_settings_to_cli_config`` (one dict of
    sections). These pins are about the start directory only, so the
    ``[filepicker]`` half is dropped here rather than asserted -- it has its
    own pins in ``Tests/Library/test_library_browse_location.py``. Following
    the rename matters: a stale patch would leave the real writer running and
    assert against a list nothing ever appended to.
    """
    saved: list[tuple] = []

    def _write(settings):
        for section, values in settings.items():
            if section == "filepicker":
                continue
            for key, value in values.items():
                saved.append((section, key, value))
        return True

    monkeypatch.setattr(
        browse_location_module, "save_settings_to_cli_config", _write
    )
    return saved


async def test_import_once_picker_opens_at_the_remembered_directory(
    tmp_path, monkeypatch
) -> None:
    """task-32174 AC#1: the real picker instance gets the remembered start."""
    screen = _minimal_notes_screen()
    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.library_screen.get_cli_setting",
        lambda section, key=None, default=None: (
            str(tmp_path)
            if (section, key) == ("library.notes_import", "last_directory")
            else default
        ),
    )
    host = _PickerHost()
    with _as_host(screen, host):
        screen._push_library_note_import_picker()

    assert isinstance(host.pushed, FileOpen)
    assert Path(host.pushed._location) == tmp_path.resolve()


async def test_import_once_picker_opens_at_home_without_a_usable_memory(
    tmp_path, monkeypatch
) -> None:
    """A remembered value that is relative, traversing or gone is refused --
    it used to be handed to the picker after a bare ``is_dir()`` probe."""
    screen = _minimal_notes_screen()
    (tmp_path / "relative-dir").mkdir()
    monkeypatch.chdir(tmp_path)
    for remembered in ("relative-dir", "../..", str(tmp_path / "deleted"), None):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Screens.library_screen.get_cli_setting",
            lambda *args, _value=remembered, **kwargs: _value,
        )
        host = _PickerHost()
        with _as_host(screen, host):
            screen._push_library_note_import_picker()
        assert Path(host.pushed._location) == Path.home(), remembered


async def test_import_once_remembers_the_directory_it_selected(
    tmp_path, monkeypatch
) -> None:
    """AC#1: completing a selection through the picker's own callback is
    what persists the directory -- a picked file contributes its parent."""
    screen = _minimal_notes_screen()
    picked = tmp_path / "note.md"
    picked.write_text("# hi", encoding="utf-8")
    monkeypatch.setattr(screen, "run_worker", lambda work, **kwargs: work())
    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.library_screen.get_cli_setting",
        lambda *args, **kwargs: None,
    )
    saved = _capture_saved_directories(monkeypatch)

    host = _PickerHost()
    with _as_host(screen, host):
        screen._push_library_note_import_picker()
        await host.callback(picked)

    assert saved == [("library.notes_import", "last_directory", str(tmp_path))]
    assert screen._library_note_import_controller.snapshot.selected_paths == (picked,)


async def test_import_once_and_ingest_keep_independent_last_directories(
    tmp_path, monkeypatch
) -> None:
    """Each picker context is keyed independently -- one cannot leak into
    another the way ``Tests/UI/test_file_picker_start_dir.py`` pins for
    ``EnhancedFileOpen`` contexts."""
    screen = _minimal_notes_screen()
    store: dict[tuple[str, str], str] = {}

    def fake_get(section, key=None, default=None):
        return store.get((section, key), default)

    def fake_save(section, key, value):
        store[(section, key)] = value
        return True

    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.library_screen.get_cli_setting", fake_get
    )
    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.library_screen.save_setting_to_cli_config",
        fake_save,
    )
    monkeypatch.setattr(
        browse_location_module,
        "save_settings_to_cli_config",
        lambda settings: all(
            fake_save(section, key, value)
            for section, values in settings.items()
            if section != "filepicker"
            for key, value in values.items()
        ),
    )
    monkeypatch.setattr(screen, "run_worker", lambda work, **kwargs: work())

    ingest_dir = tmp_path / "ingest-dir"
    notes_dir = tmp_path / "notes-import-dir"
    ingest_dir.mkdir()
    notes_dir.mkdir()
    (notes_dir / "picked.md").write_text("# hi", encoding="utf-8")

    screen._remember_library_ingest_location(ingest_dir / "picked.txt")
    host = _PickerHost()
    with _as_host(screen, host):
        screen._push_library_note_import_picker()
        await host.callback(notes_dir / "picked.md")

    assert store[("library.ingest", "last_directory")] == str(ingest_dir)
    assert store[("library.notes_import", "last_directory")] == str(notes_dir)
    assert screen._library_ingest_browse_location() == str(ingest_dir)
    assert screen._library_note_import_browse_location() == str(notes_dir)


def _folder_requested_event() -> MagicMock:
    event = MagicMock()
    event.stop = MagicMock()
    return event


async def test_notes_sync_picker_opens_at_the_remembered_directory(
    tmp_path, monkeypatch
) -> None:
    """task-32174 AC#2: Keep a folder synced remembers its own directory."""
    controller = _minimal_notes_screen()._notes_controller
    monkeypatch.setattr(
        "tldw_chatbook.UI.Library_Modules.library_notes_controller.get_cli_setting",
        lambda section, key=None, default=None: (
            str(tmp_path)
            if (section, key) == ("library.notes_sync", "last_directory")
            else default
        ),
    )
    host = _PickerHost()
    with _as_host(controller._screen, host):
        controller.handle_library_notes_lasting_folder_requested(
            _folder_requested_event()
        )

    # task-32611: this door can only answer with a folder, so it opens the
    # folder-only dialog, not the files-AND-folder one it used to push.
    assert isinstance(host.pushed, SelectDirectory)
    assert Path(host.pushed._location) == tmp_path.resolve()


async def test_notes_sync_picker_opens_at_home_without_a_usable_memory(
    tmp_path, monkeypatch
) -> None:
    controller = _minimal_notes_screen()._notes_controller
    (tmp_path / "relative-dir").mkdir()
    monkeypatch.chdir(tmp_path)
    for remembered in ("relative-dir", str(tmp_path / "deleted"), None):
        monkeypatch.setattr(
            "tldw_chatbook.UI.Library_Modules.library_notes_controller."
            "get_cli_setting",
            lambda *args, _value=remembered, **kwargs: _value,
        )
        host = _PickerHost()
        with _as_host(controller._screen, host):
            controller.handle_library_notes_lasting_folder_requested(
                _folder_requested_event()
            )
        assert Path(host.pushed._location) == Path.home(), remembered


async def test_notes_sync_remembers_the_folder_it_selected(tmp_path, monkeypatch) -> None:
    """AC#2: the folder just picked becomes the next open's start directory,
    persisted from the picker's own callback."""
    screen = _minimal_notes_screen()
    controller = screen._notes_controller
    picked_folder = tmp_path / "sync-folder"
    picked_folder.mkdir()
    monkeypatch.setattr(
        "tldw_chatbook.UI.Library_Modules.library_notes_controller.get_cli_setting",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(screen, "run_worker", lambda work, **kwargs: work())
    saved = _capture_saved_directories(monkeypatch)

    host = _PickerHost()
    with _as_host(screen, host):
        controller.handle_library_notes_lasting_folder_requested(
            _folder_requested_event()
        )
        await host.callback(picked_folder)

    assert saved == [
        ("library.notes_sync", "last_directory", str(picked_folder))
    ]
    assert (
        controller._library_notes_sync_controller.snapshot.setup.folder
        == str(picked_folder)
    )


# --- task-32176 -----------------------------------------------------------


async def test_group_actions_say_they_only_change_this_page() -> None:
    """A bulk action settles the rendered page, so its label says so."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 2 items before import.",
            preview_items=(
                _item(1),
                _item(
                    2,
                    classification="unsupported",
                    action="skip",
                    reason="This file type is not supported.",
                ),
            ),
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        labels = {
            str(button.label)
            for button in app.query(".note-import-group-action").results(Button)
        }
        assert labels == {"Skip all on this page", "Create all on this page"}


# --- task-32257 -----------------------------------------------------------


async def test_a_disabled_import_control_carries_its_reason_as_text() -> None:
    """The reason lived on the tooltip, so the control said only 'unavailable'."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 1 item before import.",
            preview_items=(_item(1),),
            can_import=False,
            import_disabled_reason="Choose how to handle the folder name collision.",
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        label = str(app.query_one("#note-import-import", Button).label)

    assert "Import selected items" in label
    assert "Choose how to handle the folder name collision" in label


async def test_a_disabled_check_control_carries_its_reason_as_text() -> None:
    """Check selection shares the helper, so it shared the defect (32257)."""
    app = _ImportHost(
        _import_snapshot(
            phase="select",
            can_check=False,
            check_disabled_reason="Choose a source first.",
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        label = str(app.query_one("#note-import-check", Button).label)

    assert "Check selection" in label
    assert "Choose a source first" in label


def test_the_canvas_takes_its_non_importable_set_from_the_planner_enum() -> None:
    """task-32176: one source of truth for what cannot be imported."""
    from tldw_chatbook.Notes.note_import_plan_models import (
        NON_IMPORTABLE_CLASSIFICATIONS,
        ImportClassification,
    )
    from tldw_chatbook.Widgets.Library import library_note_import_canvas

    assert library_note_import_canvas._NON_IMPORTABLE == {
        classification.value for classification in NON_IMPORTABLE_CLASSIFICATIONS
    }
    # Every classification still needs a group label, which is the third place
    # the set used to be spelled out by hand.
    assert set(library_note_import_canvas._CLASSIFICATION_LABELS) == {
        classification.value for classification in ImportClassification
    }


# --- task-32258 (one import, three surfaces) -------------------------------
#
# The numbers are produced by the real chain -- real discovery, parser,
# planner, receipt ledger and executor over a real temp ChaChaNotes database
# -- because the disagreement being pinned is between two real denominators:
# the review counts SOURCES, while the ledger counts PLANNED CHANGES (one per
# note a source creates). A fake receipt could not reproduce it.


def _real_import_controller(root: Path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
    from tldw_chatbook.Notes.note_import_discovery import discover_import_sources
    from tldw_chatbook.Notes.note_import_execution_models import (
        approve_note_import_plan,
    )
    from tldw_chatbook.Notes.note_import_executor import (
        LocalNoteImportTarget,
        NoteImportExecutor,
    )
    from tldw_chatbook.Notes.note_import_parsers import parse_import_sources
    from tldw_chatbook.Notes.note_import_plan_models import ImportBounds
    from tldw_chatbook.Notes.note_import_planner import (
        analyze_root_collision,
        apply_item_override,
        classify_import_batch,
        confirm_uncertain_match,
        resolve_root_collision,
    )
    from tldw_chatbook.Notes.note_import_receipts import NoteImportReceiptRepository
    from tldw_chatbook.UI.Library_Modules.library_note_import_controller import (
        LibraryNoteImportController,
    )

    database = CharactersRAGDB(root / "chachanotes.db", "wave-import-test")
    repository = LocalNoteFolderRepository(database)
    published: list[object] = []
    controller = LibraryNoteImportController(
        bounds=ImportBounds(
            max_files=1_000,
            max_file_bytes=16 * 1024 * 1024,
            max_total_bytes=256 * 1024 * 1024,
            max_depth=32,
        ),
        database=lambda: database,
        folder_repository=lambda: repository,
        receipt_repository=lambda: NoteImportReceiptRepository(root / "receipts.db"),
        discover_import_sources=discover_import_sources,
        parse_import_sources=parse_import_sources,
        classify_import_batch=classify_import_batch,
        analyze_root_collision=analyze_root_collision,
        resolve_root_collision=resolve_root_collision,
        confirm_uncertain_match=confirm_uncertain_match,
        apply_item_override=apply_item_override,
        approve_note_import_plan=approve_note_import_plan,
        executor_factory=lambda db, folders, ledger: NoteImportExecutor(
            target=LocalNoteImportTarget(db=db, folder_repository=folders),
            receipt_repository=ledger,
        ),
        publish_snapshot=published.append,
        refresh_after_settlement=lambda: None,
    )
    return controller, published


async def test_one_import_leaves_review_progress_and_receipt_reconciled(
    tmp_path: Path,
) -> None:
    """Review said 66, progress said 67, the receipt said 59 + 8 (task-32258)."""
    vault = tmp_path / "vault"
    (vault / "Notes").mkdir(parents=True)
    (vault / "Notes" / "one.md").write_text("# One\n\nBody.\n", encoding="utf-8")
    (vault / "Notes" / "two.md").write_text("# Two\n\nBody.\n", encoding="utf-8")
    # One source, two notes: this is where the two denominators separate.
    (vault / "rows.csv").write_text(
        "title,content\nCSV one,first\nCSV two,second\n", encoding="utf-8"
    )
    (vault / "picture.png").write_bytes(b"not a note")

    (tmp_path / "profile").mkdir()
    controller, _published = _real_import_controller(tmp_path / "profile")
    controller.accept_selected_path(vault, is_folder=True)
    await controller.check()

    review = controller.presentation_snapshot
    sources = len(controller.snapshot.plan.items)
    assert review.status_line == f"Review {sources} sources before import."

    progress_totals: list[int] = []
    inner = controller._publish_snapshot

    def capture(snapshot):
        if snapshot.phase == "importing":
            progress_totals.append(snapshot.progress_total)
        inner(snapshot)

    controller._publish_snapshot = capture
    await controller.approve_and_execute()

    settled = controller.presentation_snapshot
    receipt = controller.snapshot.receipt
    # Every surface counts something it names, and the two denominators are
    # reconciled out loud rather than left to contradict each other.
    assert set(progress_totals) == {receipt.total}
    assert receipt.total > sources  # the CSV source creates two notes
    assert (
        receipt.imported + receipt.updated + receipt.skipped + receipt.failed
        == receipt.total
    )
    assert settled.receipt_detail == (
        f"{receipt.total} planned changes from {sources} reviewed sources."
    )
    assert settled.receipt_line == (
        f"{receipt.imported} notes created · {receipt.skipped} file skipped"
    )
    # …and the outcome is stated once: the header carries the session state,
    # the receipt line the counts, the detail the denominators.
    assert settled.status_line == "Import completed."
    assert "created" not in settled.status_line
    assert "created" not in settled.receipt_detail


# --- task-32250 (pagination, elision, pane) --------------------------------


async def test_a_review_row_states_its_outcome_without_elision_at_235x52() -> None:
    """Every New row used to end "· ke…" -- the row's whole point, cut off."""
    long_name = (
        "vault/Inbox/A note with an extremely long file name that keeps going "
        "and going so the list has to clip or wrap it somewhere sensible.md"
    )
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 1 source before import.",
            preview_items=(
                replace(
                    _item(1),
                    name=long_name,
                    effect_summary=(
                        "Content: create 1 new note: Long name · keywords "
                        "archive, inbox · 2 links."
                    ),
                    membership_summary="Create in vault / Inbox.",
                ),
            ),
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        summary = app.query_one(".note-import-row-text", Static)
        text = _plain(summary)
        # Nothing is clipped at this width.
        assert summary.size.width >= len(text)

    # The decision-bearing half survives …
    assert "keywords archive, inbox" in text
    assert "2 links" in text
    assert "Create in vault / Inbox" in text
    # … the path gives way for it, keeping the name a reader recognises …
    assert "somewhere sensible.md" in text
    assert "…" in text


async def test_a_long_uniform_run_collapses_to_one_summary_row() -> None:
    """23 near-identical Archive rows are not a review (task-32250 AC#4)."""
    items = tuple(
        replace(_item(index), name=f"vault/Archive/Archived note {index:03d}.md")
        for index in range(1, 24)
    )
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 23 sources before import.",
            preview_items=items,
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        runs = list(app.query(".note-import-run").results(Collapsible))
        assert len(runs) == 1
        title = str(runs[0].title)
        assert "vault/Archive" in title
        assert "23 files" in title
        assert "Create all" in title
        assert "vault / Archive" in title
        # Nothing is hidden: every individual decision is one press away.
        assert runs[0].collapsed is True
        assert len(runs[0].query(".note-import-row")) == 23


async def test_a_short_run_is_not_collapsed() -> None:
    """A handful of rows stays readable as rows (task-32250 AC#4)."""
    items = tuple(
        replace(_item(index), name=f"vault/Archive/note {index}.md")
        for index in range(1, 4)
    )
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 3 sources before import.",
            preview_items=items,
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        assert not app.query(".note-import-run")
        assert len(app.query(".note-import-row")) == 3


async def test_a_group_heading_says_what_its_count_means_on_this_page() -> None:
    """"New (23)" then "New (22)" were the same words for different numbers."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 30 sources before import.",
            preview_items=(
                replace(_item(1), name="vault/One/a.md"),
                replace(_item(2), name="vault/Two/b.md"),
                replace(
                    _item(3),
                    name="vault/Canvas/Overview.canvas",
                    classification="unsupported",
                    action="skip",
                    reason="Obsidian canvas — not a note.",
                ),
            ),
            group_totals=(("new", 30), ("unsupported", 1)),
            page=1,
            page_count=2,
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        headings = [
            _plain(heading)
            for heading in app.query(".note-import-group-heading").results(Static)
        ]

    assert "New (2 of 30 on this page)" in headings
    # A group that fits entirely on the page keeps the plain count.
    assert "Unsupported (1)" in headings


async def test_the_pager_says_which_end_of_the_review_it_is_at() -> None:
    """A disabled pager and an active one looked identical (task-32250 AC#5)."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 30 sources before import.",
            preview_items=(_item(1),),
            page=2,
            page_count=2,
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        previous = app.query_one("#note-import-page-previous", Button)
        following = app.query_one("#note-import-page-next", Button)

    assert previous.disabled is False
    assert str(previous.label) == "Previous page"
    assert following.disabled is True
    assert "last page" in str(following.label)


def test_pagination_keeps_each_group_contiguous() -> None:
    """A page used to hold slices of three different groups (task-32250 AC#2).

    The pure state is the right level for this: the canvas can only render
    the page it is handed, so the ordering contract belongs to the pager.
    """
    from tldw_chatbook.Library.library_note_import_state import (
        _page as build_page,
    )
    from tldw_chatbook.Notes.note_import_plan_models import (
        ImportAction,
        ImportBounds,
        ImportClassification,
        ImportPreviewItem,
        ImportSource,
        ImportSourceKind,
        NoteImportPlan,
        ParsedNotePayload,
        ProposedFolderMembership,
    )

    def _row(index: int, classification: ImportClassification) -> ImportPreviewItem:
        importable = classification is ImportClassification.NEW
        return ImportPreviewItem(
            item_id=f"item-{index:03d}",
            source=ImportSource(
                kind=ImportSourceKind.DIRECTORY_MEMBER,
                # A folder each: interchangeable rows collapse to one summary
                # row and would then all fit on a single page (task-32250).
                display_path=f"vault/{classification.value}-{index:03d}/note.md",
                source_path=Path(f"/private/vault/{index:03d}.md"),
            ),
            payloads=(
                (ParsedNotePayload(title=f"N{index}", content="Body"),)
                if importable
                else ()
            ),
            memberships=(
                (ProposedFolderMembership(payload_index=0, folder_segments=("vault",)),)
                if importable
                else ()
            ),
            classification=classification,
            reason="Ready." if importable else "Not a note.",
            default_action=ImportAction.CREATE_NEW if importable else ImportAction.SKIP,
            selected_action=(
                ImportAction.CREATE_NEW if importable else ImportAction.SKIP
            ),
            allowed_actions=(
                (ImportAction.SKIP, ImportAction.CREATE_NEW)
                if importable
                else (ImportAction.SKIP,)
            ),
            match=None,
            replace_content=False,
            add_membership=importable,
        )

    # Interleaved on disk, exactly as a real vault walk produces them.
    rows = []
    for index in range(1, 31):
        rows.append(_row(index, ImportClassification.NEW))
        if index % 6 == 0:
            rows.append(_row(1000 + index, ImportClassification.UNSUPPORTED))
    plan = NoteImportPlan(
        bounds=ImportBounds(
            max_files=200,
            max_file_bytes=1_000_000,
            max_total_bytes=5_000_000,
            max_depth=8,
        ),
        items=tuple(rows),
        proposed_folder_paths=(("vault",),),
    )

    first = build_page(plan, 1, 25)
    second = build_page(plan, 2, 25)

    assert {item.classification.value for item in first.items} == {"new"}
    assert dict(first.group_totals) == {"new": 30, "unsupported": 5}
    # The split group's rows are contiguous: page 2 finishes New, then starts
    # Unsupported. No page holds two slices of the same group.
    assert [item.classification.value for item in second.items] == (
        ["new"] * 5 + ["unsupported"] * 5
    )
    assert first.page_count == 2


def test_the_review_takes_the_pane_while_it_is_the_task_in_hand() -> None:
    """task-32250 AC#6: the list keeps no share while a review is open.

    Driven through the screen's real preference derivation, because the
    override has to survive the same resolver the shell calls.
    """
    from dataclasses import replace as _replace

    from tldw_chatbook.Utils.adaptive_reader_state import (
        AdaptiveReaderLayoutPreferences,
    )

    screen = _minimal_notes_screen()
    controller = screen._notes_controller
    preferences = AdaptiveReaderLayoutPreferences(
        library_open=True, items_open=True, custom_widths_enabled=False
    )

    controller._library_notes_view = "import"
    controller._library_note_import_snapshot = _replace(
        controller._library_note_import_snapshot, phase="review"
    )
    reviewing = controller._library_notes_work_first_preferences(preferences)

    controller._library_note_import_snapshot = _replace(
        controller._library_note_import_snapshot, phase="select"
    )
    choosing = controller._library_notes_work_first_preferences(preferences)

    assert (reviewing.library_open, reviewing.items_open) == (False, False)
    # task-32259 AC#2: Import once is a whole task in every phase, so choosing
    # a source closes the list to its grip too -- only Library navigation is
    # the review's own to take. (Was: the list stayed open while choosing;
    # that corollary of task-32250 is superseded.)
    assert (choosing.library_open, choosing.items_open) == (True, False)


# --- task-32256 (relationship descriptions) --------------------------------

#: task-32612 extended both sentences with the consequence neither named --
#: which of the two keeps the reader's folder structure. The pin below is
#: unchanged in substance: whatever these sentences say, all of it has to
#: reach the screen at all three widths.
_IMPORT_ONCE_COPY = (
    "Import once — Copy files into Notes, reproducing your folder structure "
    "as Library folders. Later changes to the originals are not tracked."
)
_KEEP_SYNCED_COPY = (
    "Keep a folder synced — Create a lasting connection. Changes continue "
    "between the folder and Notes, and every note is collected in one "
    "managed Library folder rather than your folder structure."
)


def _relationship_copy(app) -> list[Static]:
    body = app.query_one("#notes-sync-body")
    return [
        child
        for child in body.children
        if isinstance(child, Static) and "—" in _plain(child)
    ]


def _rendered_text(widget: Static) -> str:
    """Return what the widget actually PAINTS, wrapped lines joined.

    Asserting on ``renderable.plain`` is vacuous for a truncation bug: the
    source text is what truncation never touches (task-32256 review, finding
    6). Textual wraps on spaces and the strip keeps no trailing blanks, so
    joining the strips with one space reconstructs the sentence exactly when
    -- and only when -- every word of it reached the screen.
    """
    size = widget.size
    strips = widget.render_lines(Region(0, 0, size.width, size.height))
    return " ".join(strip.text.rstrip() for strip in strips)


@pytest.mark.parametrize("width", (235, 113, 60))
async def test_both_relationship_descriptions_render_complete(width: int) -> None:
    """The screen whose whole job is to explain the two relationships.

    235 is the wide terminal; 113 is the share the reader pane actually gets
    there; 60 is the narrow floor, where the copy must WRAP rather than be
    cut -- a clipped description would be a truncated explanation delivered
    at the point of an irreversible-feeling choice (task-32256).
    """
    app = _ChooserHost()

    async with app.run_test(size=(width, 40)) as pilot:
        await pilot.pause()
        descriptions = _relationship_copy(app)
        painted = [_rendered_text(child) for child in descriptions]
        sizes = [(child.size.width, child.size.height) for child in descriptions]

    assert _IMPORT_ONCE_COPY in painted
    assert _KEEP_SYNCED_COPY in painted
    # Nothing is ever painted as half a word, at any of the three widths.
    assert not any("…" in text for text in painted)
    # Below the width where a sentence fits it wraps rather than clipping.
    for text, (cells, lines) in zip(painted, sizes):
        assert cells * lines >= len(text), (text, cells, lines)


def test_the_pager_and_the_canvas_find_the_same_runs() -> None:
    """Two run definitions would make every page count wrong (task-32250).

    The pager budgets a page by rendered rows and a collapsed run renders as
    one, so if the canvas drew a boundary the pager did not, a full page would
    render short or overflow.
    """
    from itertools import groupby

    from tldw_chatbook.Library.library_note_import_state import (
        add_selected_file,
        begin_checking,
        initial_note_import_snapshot,
        project_library_note_import_snapshot,
        review_run_key,
        set_destination_segments,
        show_review,
    )
    from tldw_chatbook.Notes.note_import_plan_models import (
        ImportAction,
        ImportBounds,
        ImportClassification,
        ImportPreviewItem,
        ImportSource,
        ImportSourceKind,
        NoteImportPlan,
        ParsedNotePayload,
        ProposedFolderMembership,
    )
    from tldw_chatbook.Widgets.Library import library_note_import_canvas as canvas

    def _row(folder: str, index: int, classification: ImportClassification):
        importable = classification is ImportClassification.NEW
        return ImportPreviewItem(
            item_id=f"{folder}-{index}",
            source=ImportSource(
                kind=ImportSourceKind.DIRECTORY_MEMBER,
                display_path=f"vault/{folder}/{index:03d}.md",
                source_path=Path(f"/private/vault/{folder}/{index:03d}.md"),
            ),
            payloads=(
                (ParsedNotePayload(title=f"N{index}", content="Body"),)
                if importable
                else ()
            ),
            memberships=(
                (
                    ProposedFolderMembership(
                        payload_index=0, folder_segments=("vault", folder)
                    ),
                )
                if importable
                else ()
            ),
            classification=classification,
            reason="Ready." if importable else "Not a note.",
            default_action=ImportAction.CREATE_NEW if importable else ImportAction.SKIP,
            selected_action=(
                ImportAction.CREATE_NEW if importable else ImportAction.SKIP
            ),
            allowed_actions=(
                (ImportAction.SKIP, ImportAction.CREATE_NEW)
                if importable
                else (ImportAction.SKIP,)
            ),
            match=None,
            replace_content=False,
            add_membership=importable,
        )

    rows = [_row("Archive", index, ImportClassification.NEW) for index in range(1, 13)]
    rows += [_row("Inbox", index, ImportClassification.NEW) for index in range(1, 4)]
    rows += [
        _row("Canvas", index, ImportClassification.UNSUPPORTED) for index in range(1, 3)
    ]
    plan = NoteImportPlan(
        bounds=ImportBounds(
            max_files=200,
            max_file_bytes=1_000_000,
            max_total_bytes=5_000_000,
            max_depth=8,
        ),
        items=tuple(rows),
        proposed_folder_paths=(("vault",),),
    )
    state = set_destination_segments(
        add_selected_file(initial_note_import_snapshot(), Path("/private/vault/a.md")),
        ("vault",),
    )
    state = show_review(begin_checking(state), plan)
    projected = project_library_note_import_snapshot(state)

    pager_runs = [len(tuple(run)) for _, run in groupby(state.page.items, key=review_run_key)]
    canvas_runs = [len(run) for run in canvas._uniform_runs(projected.preview_items)]

    assert pager_runs == canvas_runs == [12, 3, 2]
    # …and they agree on the ORDER of the groups those runs sit in, which is
    # what the pager budgeted the page against (review finding 8).
    from tldw_chatbook.Notes.note_import_plan_models import (
        REVIEW_CLASSIFICATION_ORDER,
    )

    assert canvas._REVIEW_ORDER == tuple(
        classification.value for classification in REVIEW_CLASSIFICATION_ORDER
    )
    assert tuple(canvas._CLASSIFICATION_LABELS) == canvas._REVIEW_ORDER


async def test_a_bracketed_folder_name_is_not_parsed_as_markup() -> None:
    """The run summary is user-derived text (task-32262 review, finding 3).

    Every other Static on this canvas sets ``markup=False``; the collapsed-run
    summary reaches ``Collapsible(title=…)``, whose ``Content.from_text``
    defaults to markup ON — so a vault folder named ``[@click=app.quit]``
    became a live action link and the folder name vanished from the row.
    ``normalize_folder_name`` accepts that name, so it is reachable.
    """
    hostile = "[@click=app.quit]Archive"
    items = tuple(
        replace(_item(index), name=f"vault/{hostile}/note {index}.md")
        for index in range(1, 12)
    )
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 11 sources before import.",
            preview_items=items,
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        title = app.query_one(".note-import-run", Collapsible).query_one(
            "CollapsibleTitle"
        )
        rendered = title.label

    assert hostile in rendered.plain
    assert rendered.spans == []


async def test_a_run_too_big_for_one_page_says_so_on_both_halves() -> None:
    """250 identical rows read "250 files" on page 1 and "50 files" on page 2.

    That is the shape task-32250 was filed about, one level down. The run is
    bounded at the mount ceiling by design; the summary has to say which of
    the two numbers it means, the way the group heading already does.
    """
    items = tuple(
        replace(_item(index), name=f"vault/Archive/note {index:03d}.md")
        for index in range(1, 51)
    )
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 250 sources before import.",
            preview_items=items,
            group_totals=(("new", 250),),
            run_totals=((("vault/Archive", "new", "create_new", "", items[0].membership_summary), 250),),
            page=2,
            page_count=2,
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        title = str(app.query_one(".note-import-run", Collapsible).title)

    assert "50 of 250 files" in title
    assert "vault/Archive" in title


# --- task-32242: the older ingest browser gets the same two guarantees ------


@pytest.mark.parametrize(
    "remembered",
    ["relative/dir", "../../etc", "/definitely/not/here/32242"],
)
async def test_ingest_browser_refuses_an_unusable_remembered_directory(
    remembered, monkeypatch, tmp_path
) -> None:
    """AC#1: a relative/traversing/vanished value never reaches ``FileOpen``.

    It used to do a bare ``Path(...).expanduser().is_dir()``, so a relative
    stored value was resolved against the process working directory.
    """
    screen = _minimal_notes_screen()
    screen._ingest_state.form.path = ""
    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.library_screen.get_cli_setting",
        lambda section, key=None, default=None: (
            remembered if section == "library.ingest" else None
        ),
    )
    monkeypatch.setattr(
        browse_location_module,
        "get_cli_setting",
        lambda section, key=None, default=None: None,
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "relative").mkdir()
    (tmp_path / "relative" / "dir").mkdir()

    assert screen._library_ingest_browse_location() == str(Path.home())


async def test_a_superseded_ingest_selection_cannot_win(
    tmp_path, monkeypatch
) -> None:
    """AC#2: of two picks made before the first write lands, the later one wins."""
    screen = _minimal_notes_screen()
    older = tmp_path / "older"
    newer = tmp_path / "newer"
    older.mkdir()
    newer.mkdir()
    saved = _capture_saved_directories(monkeypatch)

    pending: list = []
    monkeypatch.setattr(screen, "run_worker", lambda work, **kwargs: pending.append(work))

    screen._persist_library_ingest_location(older / "a.txt")
    screen._persist_library_ingest_location(newer / "b.txt")
    # Workers finish out of order: the older selection's write lands last.
    for work in reversed(pending):
        work()

    assert saved == [("library.ingest", "last_directory", str(newer))]


# --- task-32541 -----------------------------------------------------------


async def test_the_unchanged_repeat_header_offers_no_create_all() -> None:
    """An unchanged repeat has nothing to create; its header offered "Create
    all on this page" anyway (A 61), one press from re-creating 56 notes."""
    app = _ImportHost(
        _import_snapshot(
            phase="review",
            status_line="Review 2 items before import.",
            preview_items=(
                _item(
                    1,
                    classification="unchanged_repeat",
                    action="skip",
                    reason="This source matches an unchanged existing note.",
                    effect_summary="Content: no change.",
                    membership_summary="Folder placement: no change.",
                ),
                _item(2),
            ),
        )
    )

    async with app.run_test(size=(235, 52)) as pilot:
        await pilot.pause()
        assert app.query_one("#note-import-group-unchanged_repeat-skip", Button)
        assert not app.query("#note-import-group-unchanged_repeat-create")
        assert app.query_one("#note-import-group-new-create", Button)
