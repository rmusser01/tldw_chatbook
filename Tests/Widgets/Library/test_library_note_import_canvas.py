"""Render and physical-message contracts for the Notes import-once canvas."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from textual import events
from textual.app import ComposeResult
from textual.containers import Container, VerticalScroll
from textual.widgets import Button, Input, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp

from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_GLYPH_SELECTED,
)
from tldw_chatbook.Library.library_note_import_state import (
    UNIFORM_RUN_MIN,
    LibraryNoteImportItemSnapshot,
    LibraryNoteImportSnapshot,
)
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    LibraryNoteImportCanvas,
)
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas
from tldw_chatbook.app import TldwCli

pytestmark = pytest.mark.asyncio


def _snapshot(**changes: object) -> LibraryNoteImportSnapshot:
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


def _item(**changes: object) -> LibraryNoteImportItemSnapshot:
    item = LibraryNoteImportItemSnapshot(
        item_id="item-1",
        name="draft.md",
        classification="new",
        action="create_new",
    )
    return replace(item, **changes)


def _plain(widget: Static) -> str:
    return getattr(widget.renderable, "plain", str(widget.renderable))


class _CanvasApp(ConsolidatedCSSApp):
    def __init__(
        self, snapshot: LibraryNoteImportSnapshot, *, compact: bool = False
    ) -> None:
        super().__init__()
        self.snapshot = snapshot
        self.compact = compact
        self.messages: list[object] = []

    def compose(self) -> ComposeResult:
        yield LibraryNoteImportCanvas(
            self.snapshot, compact=self.compact, id="import-canvas"
        )

    def on_library_note_import_canvas_add_source_requested(
        self, message: LibraryNoteImportCanvas.AddSourceRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_destination_changed(
        self, message: LibraryNoteImportCanvas.DestinationChanged
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_check_requested(
        self, message: LibraryNoteImportCanvas.CheckRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_collision_choice_requested(
        self, message: LibraryNoteImportCanvas.CollisionChoiceRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_collision_name_changed(
        self, message: LibraryNoteImportCanvas.CollisionNameChanged
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_item_action_requested(
        self, message: LibraryNoteImportCanvas.ItemActionRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_uncertain_match_confirmed(
        self, message: LibraryNoteImportCanvas.UncertainMatchConfirmed
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_import_requested(
        self, message: LibraryNoteImportCanvas.ImportRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_cancel_requested(
        self, message: LibraryNoteImportCanvas.CancelRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_retry_requested(
        self, message: LibraryNoteImportCanvas.RetryRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_page_requested(
        self, message: LibraryNoteImportCanvas.PageRequested
    ) -> None:
        self.messages.append(message)

    def on_library_note_import_canvas_view_imported_notes_requested(
        self, message: LibraryNoteImportCanvas.ViewImportedNotesRequested
    ) -> None:
        self.messages.append(message)


async def test_file_selection_accumulates_literal_names_and_requires_destination() -> (
    None
):
    snapshot = _snapshot(
        selected_names=("draft[1].md", "notes.md"),
        selection_kind="files",
        status_line="2 files selected.",
        can_check=False,
        check_disabled_reason="Choose a Notes destination.",
    )
    app = _CanvasApp(snapshot)

    async with app.run_test(size=(80, 28)) as pilot:
        await pilot.pause()
        assert _plain(app.query_one("#note-import-source-summary", Static)) == (
            "2 files selected: draft[1].md, notes.md"
        )
        assert app.query_one("#note-import-add-source", Button).label.plain == (
            "Add another file"
        )
        assert app.query_one("#note-import-destination-label", Static)
        assert app.query_one("#note-import-destination", Input).value == ""

        check = app.query_one("#note-import-check", Button)
        assert check.disabled is True
        assert "Choose a Notes destination" in str(check.tooltip)
        assert "unavailable" in check.label.plain


async def test_folder_selection_is_exclusive_and_needs_no_destination() -> None:
    app = _CanvasApp(
        _snapshot(
            selected_names=("Research[2026]",),
            selection_kind="folder",
            status_line="1 folder selected.",
            can_check=True,
            check_disabled_reason="",
        )
    )

    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        assert not app.query("#note-import-add-source")
        assert not app.query("#note-import-destination")
        assert "Research[2026]" in _plain(
            app.query_one("#note-import-source-summary", Static)
        )
        assert app.query_one("#note-import-check", Button).disabled is False


async def test_folder_selection_summary_shows_absolute_path_with_basename_intact() -> (
    None
):
    """task-32122 Step 3: the folder confirmation must show a real path, not a

    basename -- and a long absolute path must middle-elide rather than lose
    the trailing folder name a user actually recognizes their pick by.
    """
    long_path = "/Users/robert/Documents/deeply/nested/somewhere/notes-review-vault"
    app = _CanvasApp(
        _snapshot(
            selected_names=(long_path,),
            selection_kind="folder",
            status_line="1 folder selected.",
            can_check=True,
            check_disabled_reason="",
        )
    )

    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        summary = _plain(app.query_one("#note-import-source-summary", Static))
        assert summary.startswith("1 folder selected: ")
        assert "notes-review-vault" in summary
        assert "…" in summary
        assert "/Users/robert/Documents/deeply/nested/somewhere" not in summary


async def test_long_bare_filename_in_files_list_head_truncates_not_tail() -> None:
    """Review round 2 escalated minor: a bare filename (no "/") has no

    basename/prefix split for elide_path_middle to preserve, so it used to
    silently fall through to keeping the *tail* instead of the *head* --
    changing the pre-existing files-list truncation direction. Must still
    head-truncate, matching every name a user actually recognizes a file by
    (the start, not whatever happens to be 47 characters before the end).
    """
    long_name = "a" * 60 + ".md"
    app = _CanvasApp(
        _snapshot(
            selected_names=(long_name,),
            selection_kind="files",
            destination="Inbox",
            can_check=True,
            check_disabled_reason="",
        )
    )

    async with app.run_test(size=(80, 28)) as pilot:
        await pilot.pause()
        summary = _plain(app.query_one("#note-import-source-summary", Static))
        assert summary == f"1 file selected: {long_name[:47]}…"


async def test_folder_selection_summary_middle_elides_windows_paths_too() -> None:
    """Qodo review round 4 ("Windows users lose folder confirmation"): a

    folder selection is projected as a native ``str(Path)``, which on
    Windows uses backslash separators. The path/bare-filename branch (and
    ``elide_path_middle``'s own basename extraction) must recognize those
    too, or a long Windows folder path falls into the bare-filename
    head-truncate branch and loses its basename instead of keeping it.
    """
    long_path = r"C:\Users\robert\Documents\deeply\nested\somewhere\notes-review-vault"
    app = _CanvasApp(
        _snapshot(
            selected_names=(long_path,),
            selection_kind="folder",
            status_line="1 folder selected.",
            can_check=True,
            check_disabled_reason="",
        )
    )

    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        summary = _plain(app.query_one("#note-import-source-summary", Static))
        assert summary.startswith("1 folder selected: ")
        assert "notes-review-vault" in summary
        assert "…" in summary
        assert r"Documents\deeply\nested\somewhere" not in summary


async def test_select_controls_post_typed_physical_messages() -> None:
    app = _CanvasApp(
        _snapshot(
            selected_names=("draft.md",),
            selection_kind="files",
            destination="Inbox",
            can_check=True,
            check_disabled_reason="",
        )
    )

    async with app.run_test(size=(80, 28)) as pilot:
        assert await pilot.click("#note-import-add-source")
        destination = app.query_one("#note-import-destination", Input)
        destination.focus()
        await pilot.press("end", "space", "2")
        await pilot.pause()
        assert await pilot.click("#note-import-check")
        await pilot.pause()

    assert isinstance(app.messages[0], LibraryNoteImportCanvas.AddSourceRequested)
    changed = next(
        message
        for message in reversed(app.messages)
        if isinstance(message, LibraryNoteImportCanvas.DestinationChanged)
    )
    assert changed.destination == "Inbox 2"
    assert isinstance(app.messages[-1], LibraryNoteImportCanvas.CheckRequested)


async def test_checking_state_names_work_and_offers_cancel() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="checking",
            status_line="◌ Checking 18 selected files…",
            can_cancel=True,
        )
    )

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        status = _plain(app.query_one("#note-import-status", Static))
        assert status == "◌ Checking 18 selected files…"
        assert (
            app.query_one("#note-import-cancel", Button).label.plain == "Cancel check"
        )
        assert not app.query("#note-import-check")


@pytest.mark.parametrize(
    ("classification", "label"),
    (
        ("new", "New"),
        ("unchanged_repeat", "Unchanged repeat"),
        ("changed_repeat", "Changed repeat"),
        ("uncertain_match", "Uncertain match"),
        ("unsupported", "Unsupported"),
        ("skipped", "Skipped"),
        ("empty", "Empty"),
        ("failed", "Failed"),
    ),
)
async def test_review_groups_every_planner_classification(
    classification: str, label: str
) -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            status_line="Review 1 item before import.",
            preview_items=(_item(classification=classification),),
        )
    )

    async with app.run_test(size=(80, 28)) as pilot:
        await pilot.pause()
        assert label in _plain(app.query_one(".note-import-group-heading", Static))
        # task-32135: name, effect and destination now share one row.
        assert "draft.md" in _plain(app.query_one(".note-import-row-text", Static))


async def test_collision_review_exposes_three_explicit_choices_and_name_input() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            collision_kind="root",
            collision_name="Work",
            collision_choice="",
            collision_reason="Choose how to handle the existing Work folder.",
        )
    )

    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        assert app.query_one("#note-import-collision-use-existing", Button)
        assert app.query_one("#note-import-collision-unique", Button)
        assert app.query_one("#note-import-collision-rename", Button)
        assert app.query_one("#note-import-collision-name", Input)
        reason = _plain(app.query_one("#note-import-collision-reason", Static))
        assert "Choose how" in reason


async def test_collision_controls_post_choice_and_proposed_name() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            collision_kind="root",
            collision_name="Work",
            # task-32262: the field renders the rename input alone, so an
            # untouched panel shows its placeholder rather than a name with
            # an error already painted under it.
            collision_rename_input="Work",
            collision_reason="Choose how to handle the existing Work folder.",
        )
    )

    async with app.run_test(size=(80, 30)) as pilot:
        assert await pilot.click("#note-import-collision-unique")
        collision_name = app.query_one("#note-import-collision-name", Input)
        collision_name.focus()
        await pilot.press("end", "space", "2")
        await pilot.pause()

    choice = next(
        message
        for message in app.messages
        if isinstance(message, LibraryNoteImportCanvas.CollisionChoiceRequested)
    )
    name = next(
        message
        for message in reversed(app.messages)
        if isinstance(message, LibraryNoteImportCanvas.CollisionNameChanged)
    )
    assert choice.choice == "unique_sibling"
    assert name.name == "Work 2"


@pytest.mark.parametrize(
    ("box_id", "field"),
    (
        ("note-import-destination", "destination"),
        ("note-import-collision-name", "collision_rename_input"),
    ),
)
async def test_a_name_box_and_the_state_agree_when_the_state_is_letters_behind(
    box_id: str, field: str
) -> None:
    """TASK-49587: an older text written into the box counted as typing."""
    app = _CanvasApp(
        _snapshot(phase="destination", selection_kind="files")
        if field == "destination"
        else _snapshot(phase="review", collision_kind="root", collision_name="Work")
    )

    def told() -> list[str]:
        return [
            message.destination if field == "destination" else message.name
            for message in app.messages
        ]

    async with app.run_test(size=(80, 30)) as pilot:
        page = app.query_one(LibraryNoteImportCanvas)
        box = app.query_one(f"#{box_id}", Input)
        box.focus()
        app.screen.focus_place = box  # which the real screens keep by themselves
        await pilot.press("a", "b")
        page.sync_state(replace(page.snapshot, **{field: "a"}))
        await pilot.pause()
        assert (box.value, told()) == ("ab", ["a", "ab"])

        # The new box takes the text over, and tells, in case the old one could not.
        await page.recompose()
        await pilot.pause()
        assert app.query_one(f"#{box_id}", Input) is not box
        box = app.query_one(f"#{box_id}", Input)
        assert (box.value, told()) == ("ab", ["a", "ab", "ab"])

        # The user has gone on: what the page writes now does not count as typed.
        app.screen.focus_place = None
        for text in ("a", "ab"):
            page.sync_state(replace(page.snapshot, **{field: text}))
        await page.recompose()
        await pilot.pause()
        box = app.query_one(f"#{box_id}", Input)
        assert (box.value, told()) == ("ab", ["a", "ab", "ab"])


@pytest.mark.parametrize(
    "changes",
    (
        dict(
            phase="review",
            preview_items=tuple(
                _item(item_id=f"item-{n}", name=f"{n}.md")
                for n in range(UNIFORM_RUN_MIN)
            ),
        ),
        dict(phase="receipt", skipped_count=1, skipped_items=(("a.bin", "No note."),)),
    ),
    ids=("equal rows", "skipped files"),
)
async def test_a_repaint_can_find_the_title_of_a_fold_by_its_id(changes) -> None:
    """TASK-49587: Textual does not find an id that was set after mounting."""
    app = _CanvasApp(_snapshot(**changes))
    async with app.run_test(size=(80, 30)):
        title = app.query_one("CollapsibleTitle")
        assert app.query_one(f"#{title.id}") is title


async def test_uncertain_update_requires_explicit_match_confirmation() -> None:
    item = _item(
        classification="uncertain_match",
        action="create_new",
        can_update=False,
        uncertain=True,
        confirmed=False,
        reason="Possible match; confirm before updating.",
    )
    app = _CanvasApp(_snapshot(phase="review", preview_items=(item,)))

    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        update = app.query_one("#note-import-action-item-1-update", Button)
        assert update.disabled is True
        assert "Confirm the match" in str(update.tooltip)
        assert await pilot.click("#note-import-confirm-item-1")
        await pilot.pause()

    message = app.messages[-1]
    assert isinstance(message, LibraryNoteImportCanvas.UncertainMatchConfirmed)
    assert message.item_id == "item-1"


@pytest.mark.parametrize(
    ("columns", "compact", "action_label"),
    [
        (48, True, "Folder only"),
        (60, True, "Folder only"),
        (120, False, "Update existing — folder only"),
    ],
)
async def test_folder_only_review_posts_one_item_scoped_action(
    columns: int, compact: bool, action_label: str
) -> None:
    item = _item(
        classification="changed_repeat",
        action="update_existing",
        can_update=True,
    )
    app = _CanvasApp(_snapshot(phase="review", preview_items=(item,)), compact=compact)

    async with app.run_test(size=(columns, 34)) as pilot:
        await pilot.pause()
        assert not app.query(
            "#note-import-replace-item-1, #note-import-membership-item-1"
        )
        assert "adds a folder placement" in _plain(
            app.query_one("#note-import-folder-only", Static)
        )
        update = app.query_one("#note-import-action-item-1-update", Button)
        assert update.label.plain == f"{LIBRARY_GLYPH_SELECTED} {action_label}"
        assert await pilot.click(update)
        await pilot.pause()

    message = app.messages[-1]
    assert isinstance(message, LibraryNoteImportCanvas.ItemActionRequested)
    assert (message.item_id, message.action) == ("item-1", "update_existing")


async def test_review_pages_are_bounded_and_navigation_posts_direction() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            preview_items=(_item(),),
            page=2,
            page_count=4,
        )
    )

    async with app.run_test(size=(70, 28)) as pilot:
        await pilot.pause()
        assert _plain(app.query_one("#note-import-page", Static)) == "Page 2 of 4"
        assert await pilot.click("#note-import-page-next")
        await pilot.pause()

    message = app.messages[-1]
    assert isinstance(message, LibraryNoteImportCanvas.PageRequested)
    assert message.delta == 1


async def test_import_gate_carries_disabled_reason_in_label_and_tooltip() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            can_import=False,
            import_disabled_reason="Resolve the folder collision first.",
        )
    )

    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        import_button = app.query_one("#note-import-import", Button)
        assert import_button.disabled is True
        # task-32257: the reason is the label's own text, not the tooltip's
        # alone -- the control used to read "unavailable" and nothing else.
        assert import_button.label.plain == (
            "Import selected items unavailable — Resolve the folder collision first"
        )
        assert import_button.tooltip == "Resolve the folder collision first."


async def test_review_action_and_import_post_typed_physical_messages() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            preview_items=(_item(),),
            can_import=True,
            import_disabled_reason="",
        )
    )

    async with app.run_test(size=(70, 26)) as pilot:
        assert await pilot.click("#note-import-action-item-1-skip")
        assert await pilot.click("#note-import-import")
        await pilot.pause()

    action = next(
        message
        for message in app.messages
        if isinstance(message, LibraryNoteImportCanvas.ItemActionRequested)
    )
    assert (action.item_id, action.action) == ("item-1", "skip")
    assert isinstance(app.messages[-1], LibraryNoteImportCanvas.ImportRequested)


async def test_importing_shows_bounded_progress_and_cooperative_cancel() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="importing",
            status_line="Importing notes…",
            progress_completed=7,
            progress_total=12,
            progress_detail="7 imported · 1 skipped · 0 failed",
            can_cancel=True,
        )
    )

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert _plain(app.query_one("#note-import-progress", Static)) == (
            "7 of 12 planned changes complete · 7 imported · 1 skipped · 0 failed"
        )
        assert await pilot.click("#note-import-cancel")
        await pilot.pause()

        canvas = app.query_one("#import-canvas", LibraryNoteImportCanvas)
        canvas.sync_state(
            replace(
                canvas.snapshot,
                status_line="Stopping after the current item…",
                can_cancel=False,
            )
        )
        await pilot.pause()
        cancel = app.query_one("#note-import-cancel", Button)
        assert cancel.disabled is True
        assert cancel.label.plain == "Stopping…"
        message_count = len(app.messages)
        await pilot.click("#note-import-cancel")
        await pilot.pause()
        assert len(app.messages) == message_count

    assert isinstance(app.messages[-1], LibraryNoteImportCanvas.CancelRequested)


async def test_receipt_is_truthful_about_partial_cancel_and_retryable_failures() -> (
    None
):
    app = _CanvasApp(
        _snapshot(
            phase="receipt",
            status_line="Import stopped after the current item.",
            receipt_line="7 imported · 2 updated · 1 skipped · 2 failed",
            receipt_detail="Partial completion. Finished items were not rolled back.",
            retryable_failures=2,
            retry_available=True,
            retry_label="Retry 2 failures",
        )
    )

    async with app.run_test(size=(65, 24)) as pilot:
        await pilot.pause()
        assert "2 failed" in _plain(app.query_one("#note-import-receipt", Static))
        assert "not rolled back" in _plain(
            app.query_one("#note-import-receipt-detail", Static)
        )
        assert await pilot.click("#note-import-retry")
        await pilot.pause()

    assert isinstance(app.messages[-1], LibraryNoteImportCanvas.RetryRequested)


async def test_a_click_survives_an_unchanged_receipt_resync() -> None:
    """A Library refresh between MouseDown and MouseUp keeps the click (TASK-46511).

    Library refreshes (tree pages, trash, entry state) re-sync the canvas with
    an unchanged snapshot. Textual makes a Click only when MouseUp lands on the
    very widget MouseDown did, so recomposing in between lost it.
    """
    app = _CanvasApp(
        _snapshot(
            phase="receipt",
            status_line="Import complete.",
            receipt_line="10 notes created",
            notes_created=10,
            reveals_created_note=True,
        )
    )

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        canvas = app.query_one("#import-canvas", LibraryNoteImportCanvas)
        view = app.query_one("#note-import-view-notes", Button)
        x, y = view.region.offset
        mouse = dict(
            widget=None,
            x=x,
            y=y,
            delta_x=0,
            delta_y=0,
            button=1,
            shift=False,
            meta=False,
            ctrl=False,
            screen_x=x,
            screen_y=y,
        )
        # Through App.on_event, as the driver sends them (pilot bypasses it).
        app.post_message(events.MouseDown(**mouse))
        await pilot.pause()
        canvas.sync_state(replace(canvas.snapshot))
        await pilot.pause()
        app.post_message(events.MouseUp(**mouse))

        def viewed() -> bool:
            return any(
                isinstance(message, LibraryNoteImportCanvas.ViewImportedNotesRequested)
                for message in app.messages
            )

        # Click -> Pressed -> the canvas message is App-routed: poll, as
        # lessons-textual.md records a single pause flaking under load.
        for _ in range(100):
            if viewed():
                break
            await pilot.pause(0.02)
        assert viewed(), "the click between MouseDown and MouseUp was lost"
        assert app.query_one("#note-import-view-notes", Button) is view

        # ``compact`` does not shape the receipt: a flip keeps View in place.
        canvas.compact = not canvas.compact
        canvas.sync_state(replace(canvas.snapshot))
        await pilot.pause()
        assert app.query_one("#note-import-view-notes", Button) is view

        # A real change still re-renders the receipt.
        canvas.sync_state(replace(canvas.snapshot, notes_created=11))
        await pilot.pause()
        changed = app.query_one("#note-import-view-notes", Button)
        assert changed.label.plain == "View 11 imported notes"


async def test_a_compact_flip_re_renders_an_unchanged_review() -> None:
    """An unchanged review still picks up the compact destination line."""
    app = _CanvasApp(
        _snapshot(
            phase="review",
            status_line="Review the plan.",
            preview_items=(_item(membership_summary="→ Notes/Drafts"),),
            can_import=True,
            import_disabled_reason="",
        )
    )

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        canvas = app.query_one("#import-canvas", LibraryNoteImportCanvas)
        assert not app.query(".note-import-row-destination")
        canvas.compact = True
        canvas.sync_state(replace(canvas.snapshot))
        await pilot.pause()
        assert app.query(".note-import-row-destination")


async def test_dynamic_user_names_are_plain_text_not_markup() -> None:
    app = _CanvasApp(
        _snapshot(
            selected_names=("[bold]not-bold[/bold].md",),
            selection_kind="files",
        )
    )

    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        source = app.query_one("#note-import-source-summary", Static)
        assert source._render_markup is False
        assert "[bold]not-bold[/bold].md" in _plain(source)


async def test_valid_opaque_item_id_never_becomes_a_dom_identifier() -> None:
    item = _item(item_id="item:1.2")
    app = _CanvasApp(_snapshot(phase="review", preview_items=(item,)))

    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        skip = next(
            button
            for button in app.query(".note-import-item-action")
            if isinstance(button, Button)
            if button.name == "item:1.2:skip"
        )
        skip.press()
        await pilot.pause()

    message = app.messages[-1]
    assert isinstance(message, LibraryNoteImportCanvas.ItemActionRequested)
    assert (message.item_id, message.action) == ("item:1.2", "skip")


class _ProductionCssCanvasApp(ConsolidatedCSSApp):
    # The real app registers the consolidated widget defaults through
    # `_get_default_css`; a bare `App` under-approximates it and would size
    # the one-line review rows differently from production (task-32135).
    CSS_PATH = TldwCli.CSS_PATH

    def __init__(self, snapshot: LibraryNoteImportSnapshot) -> None:
        super().__init__()
        self.snapshot = snapshot

    def compose(self) -> ComposeResult:
        with Container(id="library-main"):
            with Container(id="library-canvas", classes="library-notes-compact"):
                yield LibraryNoteImportCanvas(
                    self.snapshot,
                    id="library-note-import-canvas",
                )


async def test_review_is_scrollable_and_paints_next_action_at_60_columns() -> None:
    # Each row sits in its own folder, so the uniform-run collapse
    # (task-32250) leaves 24 individual rows to scroll.
    items = tuple(
        _item(item_id=f"item-{index}", name=f"folder-{index}/draft [{index}].md")
        for index in range(1, 25)
    )
    snapshot = _snapshot(
        phase="review",
        status_line="Review 24 items before import.",
        preview_items=items,
        can_import=True,
        import_disabled_reason="",
    )
    app = _ProductionCssCanvasApp(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        body = app.query_one("#note-import-body", VerticalScroll)
        assert body.allow_vertical_scroll is True
        assert body.virtual_size.height > body.container_size.height

        import_button = app.query_one("#note-import-import", Button)
        visible = app.screen._compositor.visible_widgets
        assert app.query_one("#note-import-heading", Static) in visible
        assert app.query_one("#note-import-status", Static) in visible
        assert import_button in visible
        assert app.query_one("#note-import-overflow-hint", Static) in visible
        body.focus()
        await pilot.press("end")
        await pilot.pause()
        assert body.scroll_y > 0
        frame = app.export_screenshot()
        assert "Import selected items" in frame.replace("&#160;", " ")
        assert import_button.region.x + import_button.region.width <= 60


async def test_destination_burst_typing_retains_every_character_and_inline_error() -> (
    None
):
    class EchoApp(_CanvasApp):
        def on_library_note_import_canvas_destination_changed(
            self, message: LibraryNoteImportCanvas.DestinationChanged
        ) -> None:
            canvas = self.query_one(LibraryNoteImportCanvas)
            error = (
                "Remove the empty folder between separators."
                if "//" in message.destination
                else ""
            )
            canvas.sync_state(
                replace(
                    canvas.snapshot,
                    destination=message.destination,
                    destination_error=error,
                    can_check=not error and bool(message.destination),
                    check_disabled_reason=error,
                )
            )

    app = EchoApp(
        _snapshot(
            phase="destination",
            selected_names=("one.md",),
            selection_kind="files",
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        field = app.query_one("#note-import-destination", Input)
        field.focus()
        await pilot.press("i", "n", "b", "o", "x")
        await pilot.pause()
        current = app.query_one("#note-import-destination", Input)
        assert current is field
        assert current.value == "inbox"

        current.value = "Inbox//Archive"
        await pilot.pause()
        assert app.query_one("#note-import-destination", Input) is field
        assert _plain(app.query_one("#note-import-destination-error", Static)) == (
            "Remove the empty folder between separators."
        )
        assert app.query_one("#note-import-check", Button).disabled is True


async def test_wrapper_handler_keeps_destination_input_mounted_during_burst_typing() -> (
    None
):
    class WrapperApp(ConsolidatedCSSApp):
        def __init__(self) -> None:
            super().__init__()
            self.snapshot = _snapshot(
                phase="destination",
                selected_names=("one.md",),
                selection_kind="files",
            )

        def compose(self) -> ComposeResult:
            yield LibraryNotesCanvas(
                mode="import",
                import_snapshot=self.snapshot,
                id="notes-canvas",
            )

        def on_library_note_import_canvas_destination_changed(
            self, message: LibraryNoteImportCanvas.DestinationChanged
        ) -> None:
            error = (
                "Remove the empty folder between separators."
                if "//" in message.destination
                else ""
            )
            self.snapshot = replace(
                self.snapshot,
                destination=message.destination,
                destination_error=error,
                can_check=not error and bool(message.destination),
                check_disabled_reason=error,
            )
            self.query_one(LibraryNotesCanvas).sync_state(
                list_state=None,
                sort_mode="newest",
                filter_value="",
                mode="import",
                presentation_state=None,
                import_snapshot=self.snapshot,
                import_receipt_available=False,
                tree_projection=None,
                tree_selected_placement_id="",
                tree_deleted_folder_available=False,
                title_placeholder_only=False,
                compact=True,
                create_running=False,
                create_status="",
                load_state="loading",
                load_message="",
            )

    app = WrapperApp()
    async with app.run_test(size=(60, 20)) as pilot:
        field = app.query_one("#note-import-destination", Input)
        field.focus()
        await pilot.press("r", "e", "s", "e", "a", "r", "c", "h")
        await pilot.pause()

        current = app.query_one("#note-import-destination", Input)
        assert current is field
        assert current.value == "research"


async def test_wrapper_keeps_applied_collision_rename_focused_when_edit_clears_choice() -> (
    None
):
    class WrapperApp(ConsolidatedCSSApp):
        def __init__(self) -> None:
            super().__init__()
            self.snapshot = _snapshot(
                phase="review",
                collision_kind="root",
                collision_name="Fresh",
                collision_choice="renamed_root",
                collision_rename_input="Fresh",
                collision_rename_available=True,
                can_import=True,
                import_disabled_reason="",
            )

        def compose(self) -> ComposeResult:
            yield LibraryNotesCanvas(mode="import", import_snapshot=self.snapshot)

        def on_library_note_import_canvas_collision_name_changed(
            self, message: LibraryNoteImportCanvas.CollisionNameChanged
        ) -> None:
            self.snapshot = replace(
                self.snapshot,
                collision_name="Inbox",
                collision_choice="",
                collision_rename_input=message.name,
                collision_rename_available=True,
                can_import=False,
                import_disabled_reason="Choose how to handle the folder name collision.",
            )
            self.query_one(LibraryNotesCanvas).sync_state(
                list_state=None,
                sort_mode="newest",
                filter_value="",
                mode="import",
                presentation_state=None,
                import_snapshot=self.snapshot,
                import_receipt_available=False,
                tree_projection=None,
                tree_selected_placement_id="",
                tree_deleted_folder_available=False,
                title_placeholder_only=False,
                compact=True,
                create_running=False,
                create_status="",
                load_state="loading",
                load_message="",
            )

    app = WrapperApp()
    async with app.run_test(size=(60, 20)) as pilot:
        field = app.query_one("#note-import-collision-name", Input)
        field.focus()
        await pilot.press("end", "space", "2")
        await pilot.pause()

        assert app.query_one("#note-import-collision-name", Input) is field
        assert app.focused is field
        assert field.value == "Fresh 2"
        assert app.query_one("#note-import-import", Button).disabled is True


async def test_collision_rename_is_disabled_with_specific_inline_error() -> None:
    app = _CanvasApp(
        _snapshot(
            phase="review",
            collision_kind="root",
            collision_name="Inbox",
            collision_rename_input="Inbox",
            collision_rename_error=(
                "That folder name already exists. Enter a different name."
            ),
            collision_rename_available=False,
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        rename = app.query_one("#note-import-collision-rename", Button)
        assert rename.disabled is True
        error = app.query_one("#note-import-collision-rename-error", Static)
        assert "already exists" in _plain(error)
        assert error.has_class("note-import-error")
        # TASK-21115: the class CSS rides the consolidated bundle now, so the
        # source-text pin reads BUNDLED_CSS (DEFAULT_CSS would resolve to the
        # inherited Vertical defaults via normal attribute lookup).
        assert (
            "LibraryNoteImportCanvas .note-import-error"
            in LibraryNoteImportCanvas.BUNDLED_CSS
        )
        assert "color: $ds-status-error-readable" in LibraryNoteImportCanvas.BUNDLED_CSS


async def test_review_item_shows_source_target_membership_and_content_effect() -> None:
    item = _item(
        name="alpha/draft.md",
        classification="changed_repeat",
        action="update_existing",
        target_label="Existing note: Draft (version 4).",
        effect_summary="Keep existing content.",
        membership_summary="Folder placement: add Imported / Alpha.",
        can_update=True,
    )
    app = _CanvasApp(
        _snapshot(
            phase="review",
            preview_items=(item,),
            can_import=True,
            import_disabled_reason="",
        )
    )
    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        text = "\n".join(
            _plain(widget)
            for widget in app.query(".note-import-row-text, .note-import-quiet")
        )
        assert "Existing note: Draft" in text
        assert "Keep existing content" in text
        assert "Imported / Alpha" in text
        assert "only adds a folder placement" in text
        assert "Replace note content" not in text


@pytest.mark.parametrize(("created", "filed"), [(1, 0), (0, 1), (2, 1)])
async def test_created_or_filed_receipt_offers_view_notes(
    created: int, filed: int
) -> None:
    app = _CanvasApp(
        _snapshot(phase="receipt", notes_created=created, existing_notes_filed=filed)
    )
    async with app.run_test(size=(60, 24)) as pilot:
        button = app.query_one("#note-import-view-notes", Button)
        assert button.label.plain == "View Notes"
        assert await pilot.click(button)
        await pilot.pause()
    assert isinstance(
        app.messages[-1], LibraryNoteImportCanvas.ViewImportedNotesRequested
    )


async def test_canvas_module_has_no_planner_storage_or_filesystem_dependencies() -> (
    None
):
    canvas = Path("tldw_chatbook/Widgets/Library/library_note_import_canvas.py")
    source = await asyncio.to_thread(canvas.read_text, encoding="utf-8")

    assert "note_import_planner" not in source
    assert "note_import_receipts" not in source
    assert "sqlite" not in source.lower()
    assert "pathlib" not in source
    assert "open(" not in source


async def test_library_widgets_package_exports_import_canvas() -> None:
    from tldw_chatbook.Widgets import Library as library_widgets

    assert library_widgets.LibraryNoteImportCanvas is LibraryNoteImportCanvas
    assert "LibraryNoteImportCanvas" in library_widgets.__all__
