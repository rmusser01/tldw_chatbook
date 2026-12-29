"""Physical-message and production-CSS tests for Add from files."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import time
from typing import ClassVar

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, Static, TextArea

from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncApplyBlocker,
    LastingSyncHistory,
    LastingSyncHistoryRow,
    LastingSyncReceiptRow,
    LastingSyncReview,
    LastingSyncReviewRow,
    LastingSyncSetup,
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictComparison,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.app import TldwCli

pytestmark = pytest.mark.asyncio


class _Host(App[None]):
    #: "Production CSS" now means two loads, not one. TASK-25812 moved the
    #: Library rules -- including `.library-notes-sync-history-row`'s
    #: `height: auto` -- out of the boot bundle into
    #: `screen_agentic_library.tcss`, which the real app parses on first
    #: visit via `LibraryScreen.CSS_PATH`. With the bundle alone the history
    #: rows kept Vertical's default `height: 1fr`, overlapped each other
    #: inside the scroller, and the body never gained a scroll extent.
    CSS_PATH: ClassVar[list[str]] = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

    def __init__(self, snapshot) -> None:
        super().__init__()
        self.snapshot = snapshot
        self.messages: list[object] = []

    def compose(self) -> ComposeResult:
        yield LibraryNotesAddFromFilesCanvas(self.snapshot)

    def on_library_notes_add_from_files_canvas_relationship_requested(
        self, message
    ) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_setup_changed(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_folder_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_check_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_apply_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_page_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_back_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_attention_choice_requested(
        self, message
    ) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_choice_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_view_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_return_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_undo_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_dismiss_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_history_requested(self, message) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_history_page_requested(
        self, message
    ) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_history_return_requested(
        self, message
    ) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_activate_requested(
        self, message
    ) -> None:
        self.messages.append(message)

    def on_library_notes_add_from_files_canvas_manage_roots_requested(
        self, message
    ) -> None:
        self.messages.append(message)


class _HostWithExternalControl(_Host):
    def compose(self) -> ComposeResult:
        yield Button("External control", id="external-control")
        yield LibraryNotesAddFromFilesCanvas(self.snapshot)


def _frame(app: App[None]) -> str:
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


async def _wait_for(pilot, predicate, *, message: str) -> None:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError(message)


def _conflict_review(
    *, selected: NotesSyncConflictChoice | None = None
) -> LastingSyncReview:
    label = {
        None: "",
        NotesSyncConflictChoice.KEEP_FILE: "Selected: Keep file",
        NotesSyncConflictChoice.KEEP_NOTE: "Selected: Keep note",
        NotesSyncConflictChoice.KEEP_BOTH: "Selected: Keep both",
        NotesSyncConflictChoice.SKIP: "Selected: Skip for now",
    }[selected]
    blocker = (
        LastingSyncApplyBlocker.NOTHING_SELECTED
        if selected in {None, NotesSyncConflictChoice.SKIP}
        else LastingSyncApplyBlocker.NONE
    )
    return LastingSyncReview(
        root_id="root-1",
        observation_token="c" * 64,
        attention_count=1,
        rows=(
            LastingSyncReviewRow(
                "bind-1",
                "attention",
                "Both file and note changed",
                ("Keep file", "Keep note", "Keep both", "Skip for now"),
                conflict_eligible=True,
                selected_choice=selected,
                selected_label=label,
                conflict_title="Release [red]note[/red]",
                conflict_relative_path="notes/release.md",
            ),
        ),
        can_apply=blocker is LastingSyncApplyBlocker.NONE,
        apply_blocker=blocker,
        source="root",
    )


async def test_chooser_explains_relationship_before_any_folder_input_and_posts_messages() -> (
    None
):
    app = _Host(initial_lasting_sync_snapshot())
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert not app.query("Input")
        assert "Later changes" in _frame(app)
        assert await pilot.click("#notes-add-import-once")
        assert await pilot.click("#notes-add-keep-synced")
        await pilot.pause()

    assert [message.relationship for message in app.messages] == [
        "import_once",
        "keep_synced",
    ]


async def test_configure_keeps_server_option_readable_but_disabled_and_preserves_brackets() -> (
    None
):
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        server = app.query_one("#notes-sync-destination-server", Button)
        assert server.disabled is True
        assert "Unavailable — server sync-folder capability not installed" in _frame(
            app
        )
        name = app.query_one("#notes-sync-display-name", Input)
        name.focus()
        await pilot.press(*"Research[2026]")
        await pilot.pause()

    changed = [message for message in app.messages if hasattr(message, "field")]
    assert changed[-1].value == "Research[2026]"


async def test_configure_posts_folder_direction_and_local_destination_messages() -> (
    None
):
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    app = _Host(snapshot)
    async with app.run_test(size=(80, 28)) as pilot:
        assert await pilot.click("#notes-sync-folder-choose")
        assert await pilot.click("#notes-sync-direction-folder-to-notes")
        assert await pilot.click("#notes-sync-destination-local")
        await pilot.pause()
        painted = _frame(app)

    values = [
        (message.field, message.value)
        for message in app.messages
        if hasattr(message, "field")
    ]
    assert ("direction", "folder_to_notes") in values
    assert ("destination", "local") in values
    assert any(type(message).__name__ == "FolderRequested" for message in app.messages)
    assert "Local Library notes (selected)" in painted
    assert "Local destination ID" not in painted
    assert "✓ ⇄ Both ways" in painted


async def test_configure_folder_summary_shows_absolute_path_with_basename_intact() -> (
    None
):
    """task-32122 Step 3: the Keep-synced canvas must show the real path a

    long selected folder middle-elides to, keeping the trailing folder name
    (the part a user recognizes their pick by) intact.
    """
    long_folder = (
        "/Users/robert/Documents/deeply/nested/somewhere/notes-review-vault"
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="configure",
        setup=replace(initial_lasting_sync_snapshot().setup, folder=long_folder),
    )
    app = _Host(snapshot)
    async with app.run_test(size=(70, 24)) as pilot:
        await pilot.pause()
        summary = app.query_one("#notes-sync-folder-summary", Static)
        text = getattr(summary.renderable, "plain", str(summary.renderable))
        assert "notes-review-vault" in text
        assert "…" in text
        assert "/Users/robert/Documents/deeply/nested/somewhere" not in text


@pytest.mark.parametrize("phase", ("checking", "activating"))
async def test_running_phases_show_honest_wait_status_without_dead_cancel(
    phase: str,
) -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase=phase,
        status_line=f"{phase.title()}…",
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert phase.title() in _frame(app)
        assert not app.query("#notes-sync-cancel")
        wait = app.query_one("#notes-sync-wait-status", Static)
        assert "Wait for the current step" in str(wait.renderable)


async def test_receipt_keeps_durable_status_and_back_visible() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="receipt",
        status_line="Finished.",
        # task-32545 AC#3: was "1 applied · durable receipt recorded", a string
        # no producer emits any more -- so the substring below asserted nothing.
        receipt_line="1 applied · listed under Receipts",
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert "1 applied · listed under Receipts" in _frame(app)
        assert app.query_one("#notes-sync-back", Button)


@pytest.mark.parametrize("size", ((60, 20), (120, 36)))
async def test_an_unhandled_phase_renders_the_chooser_with_a_way_back(
    size: tuple[int, int],
) -> None:
    """TASK-34000.17 AC#5/AC#3: ``roots`` (and any phase the body chain does
    not name) is the chooser, never a heading over nothing.

    The review's capture verify/nl-v-n-17/13: after a check that ended in
    "Nothing to review." the page was "Add files to Library notes." and the
    status line -- no Import once, no Keep synced, no ‹ Notes, nothing
    focused.
    """

    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="roots",
        status_line="Nothing to review.",
    )
    app = _Host(snapshot)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        for selector in ("#notes-add-import-once", "#notes-add-keep-synced", "#notes-sync-back"):
            assert app.query(selector), f"{selector} missing for phase roots:\n{_frame(app)}"
        # Availability is the label: the inert chooser's button stays pressable
        # (so it can explain the gate) and wears a "○" prefix instead.
        assert str(app.query_one("#notes-add-import-once", Button).label) == "Import once"
        assert (
            str(app.query_one("#notes-add-keep-synced", Button).label)
            == "Keep a folder synced"
        )
        frame = _frame(app)
        assert "Import once" in frame
        assert "Keep a folder synced" in frame
        assert "‹ Notes" in frame
        app.query_one(LibraryNotesAddFromFilesCanvas).focus_first_safe_control()
        await _wait_for(
            pilot,
            lambda: getattr(app.focused, "id", None) == "notes-add-import-once",
            message=f"phase roots focused {app.focused!r}, not Import once",
        )


async def test_the_history_page_offers_notes_and_the_receipt_offers_manage_sync_folders() -> (
    None
):
    """TASK-34000.17 AC#3/AC#4: every settled bar has ‹ Notes; the receipt
    routes onward to Manage sync folders."""

    history = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="history",
        review=_conflict_review(),
        history=LastingSyncHistory("root-1", (), 1, False, False),
    )
    app = _Host(history)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        assert app.query_one("#notes-sync-history-return", Button)
        assert app.query_one("#notes-sync-back", Button), (
            f"the history bar has no ‹ Notes:\n{_frame(app)}"
        )
        app.query_one(LibraryNotesAddFromFilesCanvas).focus_first_safe_control()
        await _wait_for(
            pilot,
            lambda: getattr(app.focused, "id", None) == "notes-sync-history-return",
            message=f"phase history focused {app.focused!r}, not Return",
        )

    receipt = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="receipt",
        review=_conflict_review(),
        status_line="Sync root activated.",
        receipt_line="3 applied · listed under Receipts",
    )
    app = _Host(receipt)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        manage = app.query_one("#notes-sync-manage-roots", Button)
        assert str(manage.label) == "Manage sync folders"
        assert "Manage sync folders" in _frame(app)
        assert app.query_one("#notes-sync-back", Button)
        manage.press()
        await _wait_for(
            pilot,
            lambda: any(
                isinstance(m, LibraryNotesAddFromFilesCanvas.ManageRootsRequested)
                for m in app.messages
            ),
            message="Manage sync folders posted no ManageRootsRequested",
        )


@pytest.mark.parametrize("size", ((60, 20), (120, 36)))
async def test_conflict_choices_are_keyboard_reachable_and_update_in_place(
    size: tuple[int, int],
) -> None:
    review = _conflict_review()
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
            status_line="Review changes.",
        )
    )
    async with app.run_test(size=size) as pilot:
        await _wait_for(
            pilot,
            lambda: len(app.query(".notes-sync-conflict-choice")) == 4,
            message="four conflict choices did not mount",
        )
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        body = app.query_one("#notes-sync-body")
        scroll_before = body.scroll_y
        keep_file = app.query_one("#notes-sync-conflict-0-keep-file", Button)
        assert keep_file.name == "bind-1"
        assert not keep_file.disabled
        assert (
            app.query_one("#notes-sync-conflict-0-keep-both", Button).label.plain
            == "Keep both"
        )
        painted = _frame(app)
        assert "preserve an unbound note copy" in painted
        assert "update the bound note" in painted
        keep_file.focus()
        await pilot.press("enter")
        await _wait_for(
            pilot,
            lambda: any(
                type(message).__name__ == "ChoiceRequested" for message in app.messages
            ),
            message="Enter did not activate the conflict choice",
        )
        choice_message = next(
            message
            for message in app.messages
            if type(message).__name__ == "ChoiceRequested"
        )
        assert (choice_message.binding_id, choice_message.choice) == (
            "bind-1",
            "Keep file",
        )
        assert (choice_message.root_id, choice_message.observation_token) == (
            "root-1",
            "c" * 64,
        )

        updated = replace(
            canvas.snapshot,
            review=_conflict_review(selected=NotesSyncConflictChoice.KEEP_FILE),
            status_line="Choice staged. No changes yet.",
        )
        canvas.sync_state(updated)
        await _wait_for(
            pilot,
            lambda: "Selected: Keep file" in _frame(app),
            message="non-color selected label did not update",
        )
        assert app.query_one("#notes-sync-conflict-0-keep-file", Button) is keep_file
        assert "✓ Keep file" in keep_file.label.plain
        assert app.focused is keep_file
        assert body.scroll_y == scroll_before
        assert app.query_one("#notes-sync-apply", Button).disabled is False
        assert "Choice staged. No changes yet." in _frame(app)

        skip = app.query_one("#notes-sync-conflict-0-skip", Button)
        skip.focus()
        await pilot.press("space")
        await _wait_for(
            pilot,
            lambda: (
                len([m for m in app.messages if type(m).__name__ == "ChoiceRequested"])
                == 2
            ),
            message="Space did not activate the conflict choice",
        )


async def test_queued_choice_keeps_button_binding_identity_across_row_replacement() -> (
    None
):
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        original = app.query_one("#notes-sync-conflict-0-keep-file", Button)
        replacement = replace(
            _conflict_review(),
            rows=(
                replace(
                    _conflict_review().rows[0],
                    item_id="bind-2",
                    conflict_title="Other note",
                    conflict_relative_path="other.md",
                ),
            ),
        )
        canvas.sync_state(
            replace(
                snapshot,
                review=replace(replacement, observation_token="d" * 64),
            )
        )
        await pilot.pause()

        canvas._button_pressed(Button.Pressed(original))  # noqa: SLF001 - queued event
        await pilot.pause()

    choice = next(
        message
        for message in app.messages
        if type(message).__name__ == "ChoiceRequested"
    )
    assert (choice.root_id, choice.observation_token, choice.binding_id) == (
        "root-1",
        "c" * 64,
        "bind-1",
    )


async def test_collapsed_conflict_labels_are_literal_and_history_stays_reachable() -> (
    None
):
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert "Release [red]note[/red]" in _frame(app)
        assert "notes/release.md" in _frame(app)
        history = app.query_one("#notes-sync-history-open", Button)
        assert history.disabled is False
        assert history.tooltip is None

        history.press()
        await pilot.pause()
        assert any(
            type(message).__name__ == "HistoryRequested" for message in app.messages
        )


async def test_unavailable_history_view_keeps_return_reachable() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="history",
        review=_conflict_review(),
        history=LastingSyncHistory("root-1", (), 1, False, True),
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()

        assert "Resolution history is unavailable. Try again." in _frame(app)
        assert app.query_one("#notes-sync-history-return", Button).disabled is False


@pytest.mark.parametrize("size", ((60, 20), (120, 36)))
async def test_conflict_comparison_is_literal_scrollable_and_return_restores_view_focus(
    size: tuple[int, int],
) -> None:
    comparison = ConflictComparison(
        binding_id="bind-1",
        note_title="Release [red]note[/red]",
        relative_path="notes/release.md",
        note_version=3,
        note_updated_at=None,
        file_modified_ns=42,
        note_character_count=12,
        note_line_count=2,
        file_character_count=20,
        file_line_count=2,
        diff="--- Note\n+++ File\n-" + "n" * 100 + "\n+file\n",
        input_elided=False,
        output_elided=False,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
        status_line="Review changes.",
    )
    app = _Host(snapshot)
    async with app.run_test(size=size) as pilot:
        await _wait_for(
            pilot,
            lambda: bool(app.query("#notes-sync-conflict-view-0")),
            message="View comparison did not mount",
        )
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        view = app.query_one("#notes-sync-conflict-view-0", Button)
        view.focus()
        view.press()
        await _wait_for(
            pilot,
            lambda: any(type(m).__name__ == "ViewRequested" for m in app.messages),
            message="View comparison message was not posted",
        )
        view_message = next(
            message
            for message in app.messages
            if type(message).__name__ == "ViewRequested"
        )
        assert (
            view_message.root_id,
            view_message.observation_token,
            view_message.binding_id,
        ) == ("root-1", "c" * 64, "bind-1")
        canvas.sync_state(replace(snapshot, comparison=comparison))
        await _wait_for(
            pilot,
            lambda: app.query_one("#notes-sync-comparison-0").display,
            message="comparison did not expand",
        )
        diff = app.query_one("#notes-sync-comparison-diff-0", TextArea)
        assert diff.read_only is True
        assert diff.language is None
        assert diff.soft_wrap is False
        summary = app.query_one("#notes-sync-comparison-summary-0", Static)
        assert "[red]note[/red]" in str(summary.renderable)
        assert diff.max_scroll_x > 0
        await _wait_for(
            pilot,
            lambda: app.focused is diff,
            message="current View provenance did not focus the comparison",
        )
        diff.scroll_visible(immediate=True)
        await pilot.pause()
        assert diff in app.screen._compositor.visible_widgets
        assert diff.region.right <= size[0]

        returned = app.query_one("#notes-sync-comparison-return-0", Button)
        returned.focus()
        returned.press()
        await _wait_for(
            pilot,
            lambda: app.focused is view,
            message="Return did not restore the originating View focus",
        )
        await _wait_for(
            pilot,
            lambda: any(type(m).__name__ == "ReturnRequested" for m in app.messages),
            message="Return message was not posted",
        )
        returned_message = next(
            message
            for message in app.messages
            if type(message).__name__ == "ReturnRequested"
        )
        assert (
            returned_message.root_id,
            returned_message.observation_token,
        ) == ("root-1", "c" * 64)


async def test_validated_return_focus_handoff_is_synchronous() -> None:
    comparison = ConflictComparison(
        "bind-1",
        "Release note",
        "notes/release.md",
        1,
        None,
        2,
        3,
        1,
        4,
        1,
        "-old\n+new\n",
        False,
        False,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
        comparison=comparison,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        back = app.query_one("#notes-sync-back", Button)
        view = app.query_one("#notes-sync-conflict-view-0", Button)
        returned = app.query_one("#notes-sync-comparison-return-0", Button)
        returned.focus()
        await pilot.pause()
        canvas._button_pressed(Button.Pressed(returned))

        assert app.focused is view
        app.screen.set_focus(back)
        await pilot.pause()
        assert app.focused is back


async def test_deferred_comparison_focus_rechecks_origin_before_moving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparison = ConflictComparison(
        "bind-1",
        "Release note",
        "notes/release.md",
        1,
        None,
        2,
        3,
        1,
        4,
        1,
        "-old\n+new\n",
        False,
        False,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        pending: list[tuple[object, tuple[object, ...]]] = []
        monkeypatch.setattr(
            canvas,
            "call_after_refresh",
            lambda callback, *args: pending.append((callback, args)),
        )
        view = app.query_one("#notes-sync-conflict-view-0", Button)
        view.focus()
        await pilot.pause()
        canvas.sync_state(replace(snapshot, comparison=comparison))
        # task-32610: _sync_review also defers a `sync_fold_hint` refresh
        # now, scheduled before the focus callback this test cares about --
        # `pending.pop()` below still reaches for the last-scheduled one.
        assert len(pending) == 2
        back = app.query_one("#notes-sync-back", Button)
        back.focus()
        await pilot.pause()

        callback, args = pending.pop()
        callback(*args)
        await pilot.pause()

        assert app.focused is back


async def test_validated_comparison_focus_handoff_is_synchronous() -> None:
    comparison = ConflictComparison(
        "bind-1",
        "Release note",
        "notes/release.md",
        1,
        None,
        2,
        3,
        1,
        4,
        1,
        "-old\n+new\n",
        False,
        False,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
        comparison=comparison,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        view = app.query_one("#notes-sync-conflict-view-0", Button)
        diff = app.query_one("#notes-sync-comparison-diff-0", TextArea)
        view.focus()
        await pilot.pause()
        canvas._focus_published_comparison("bind-1", view, diff)

        assert app.focused is diff
        app.screen.set_focus(view)
        await pilot.pause()
        assert app.focused is view


async def test_post_apply_focus_request_targets_first_remaining_conflict_once() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        back = app.query_one("#notes-sync-back", Button)
        back.focus()
        await pilot.pause()
        canvas.sync_state(replace(snapshot, conflict_focus_binding_id="bind-1"))
        await _wait_for(
            pilot,
            lambda: app.focused is app.query_one("#notes-sync-conflict-view-0", Button),
            message="post-apply focus request did not focus the remaining conflict",
        )

        back.focus()
        canvas.sync_state(
            replace(
                snapshot,
                status_line="Normal review refresh.",
                conflict_focus_binding_id="bind-1",
            )
        )
        await pilot.pause()
        assert app.focused is back


async def test_validated_conflict_request_focus_handoff_is_synchronous() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
        conflict_focus_binding_id="bind-1",
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        back = app.query_one("#notes-sync-back", Button)
        view = app.query_one("#notes-sync-conflict-view-0", Button)
        back.focus()
        await pilot.pause()
        canvas._focus_requested_conflict(("root-1", "c" * 64, "bind-1"), back, True)

        assert app.focused is view
        app.screen.set_focus(back)
        await pilot.pause()
        assert app.focused is back


async def test_conflict_focus_request_does_not_steal_newer_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        pending: list[tuple[object, tuple[object, ...]]] = []
        monkeypatch.setattr(
            canvas,
            "call_after_refresh",
            lambda callback, *args: pending.append((callback, args)),
        )
        back = app.query_one("#notes-sync-back", Button)
        back.focus()
        await pilot.pause()
        canvas.sync_state(replace(snapshot, conflict_focus_binding_id="bind-1"))

        keep_file = app.query_one("#notes-sync-conflict-0-keep-file", Button)
        keep_file.focus()
        await pilot.pause()
        assert app.focused is keep_file
        while pending:
            callback, args = pending.pop(0)
            callback(*args)
        await pilot.pause()

        assert app.focused is keep_file


async def test_initial_mount_honors_fresh_conflict_focus_request() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
        conflict_focus_binding_id="bind-1",
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await _wait_for(
            pilot,
            lambda: app.focused is app.query_one("#notes-sync-conflict-view-0", Button),
            message="initial focus request did not focus its mounted conflict",
        )


async def test_new_token_focus_request_survives_full_review_recompose() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        app.query_one("#notes-sync-conflict-view-0", Button).focus()
        await pilot.pause()
        next_snapshot = replace(
            snapshot,
            review=replace(snapshot.review, observation_token="d" * 64),
            conflict_focus_binding_id="bind-1",
        )

        canvas.sync_state(next_snapshot)

        await _wait_for(
            pilot,
            lambda: app.focused is app.query_one("#notes-sync-conflict-view-0", Button),
            message="new-token focus request was lost during full recompose",
        )


@pytest.mark.parametrize("origin_selector", ("#notes-sync-apply", "#notes-sync-back"))
async def test_new_token_focus_request_accepts_old_canvas_action_origin(
    origin_selector: str,
) -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(selected=NotesSyncConflictChoice.KEEP_FILE),
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        app.query_one(origin_selector, Button).focus()
        await pilot.pause()

        canvas.sync_state(
            replace(
                snapshot,
                review=replace(snapshot.review, observation_token="d" * 64),
                conflict_focus_binding_id="bind-1",
            )
        )

        await _wait_for(
            pilot,
            lambda: app.focused is app.query_one("#notes-sync-conflict-view-0", Button),
            message=f"focus request did not survive recompose from {origin_selector}",
        )


async def test_new_token_focus_request_does_not_steal_external_newer_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _HostWithExternalControl(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        back = app.query_one("#notes-sync-back", Button)
        back.focus()
        await pilot.pause()
        pending: list[tuple[tuple[str, str, str], object, bool]] = []
        focus_requested_conflict = canvas._focus_requested_conflict
        monkeypatch.setattr(
            canvas,
            "_focus_requested_conflict",
            lambda request, focused, focused_in_canvas: pending.append(
                (request, focused, focused_in_canvas)
            ),
        )

        canvas.sync_state(
            replace(
                snapshot,
                review=replace(snapshot.review, observation_token="d" * 64),
                conflict_focus_binding_id="bind-1",
            )
        )
        await _wait_for(
            pilot,
            lambda: bool(pending),
            message="focus request callback was not scheduled after recompose",
        )
        external = app.query_one("#external-control", Button)
        external.focus()
        await pilot.pause()

        request, focused, focused_in_canvas = pending.pop()
        focus_requested_conflict(request, focused, focused_in_canvas)
        await pilot.pause()

        assert app.focused is external


async def test_new_token_focus_request_rejects_external_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _HostWithExternalControl(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        external = app.query_one("#external-control", Button)
        external.focus()
        await pilot.pause()
        completed = False
        focus_requested_conflict = canvas._focus_requested_conflict

        def completed_focus_request(*args: object) -> None:
            nonlocal completed
            focus_requested_conflict(*args)
            completed = True

        monkeypatch.setattr(
            canvas, "_focus_requested_conflict", completed_focus_request
        )

        canvas.sync_state(
            replace(
                snapshot,
                review=replace(snapshot.review, observation_token="d" * 64),
                conflict_focus_binding_id="bind-1",
            )
        )
        await _wait_for(
            pilot,
            lambda: (
                completed
                and canvas.snapshot.review.observation_token == "d" * 64
                and getattr(
                    app.query_one("#notes-sync-conflict-view-0", Button),
                    "review_observation_token",
                    None,
                )
                == "d" * 64
            ),
            message="external-origin focus callback did not settle on the new-token DOM",
        )

        assert app.focused is external


async def test_normal_new_token_recompose_does_not_focus_a_conflict() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        settled = False

        def finish_settle() -> None:
            nonlocal settled
            settled = True

        def defer_settle() -> None:
            canvas.call_after_refresh(finish_settle)

        canvas.sync_state(
            replace(
                snapshot,
                review=replace(snapshot.review, observation_token="d" * 64),
            )
        )
        canvas.call_after_refresh(defer_settle)
        await _wait_for(
            pilot,
            lambda: (
                settled
                and canvas.snapshot.review.observation_token == "d" * 64
                and getattr(
                    app.query_one("#notes-sync-conflict-view-0", Button),
                    "review_observation_token",
                    None,
                )
                == "d" * 64
            ),
            message="normal recompose did not settle on the new-token DOM",
        )

        assert app.focused not in tuple(app.query(".notes-sync-conflict-view"))


def _page(phase: str, **changes):
    return replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase=phase, **changes
    )


def _receipt(operation_id: str) -> LastingSyncReceiptRow:
    return LastingSyncReceiptRow(
        operation_id,
        "Release note",
        NotesSyncConflictChoice.KEEP_FILE,
        "completed",
        True,
    )


_READY = LastingSyncSetup(display_name="Notes", folder="/notes", can_check=True)
_FORM = _page("configure", setup=_READY)
_REVIEW = LastingSyncReview(
    root_id="root-1",
    observation_token="c" * 64,
    source="root",
    page_count=3,
    can_apply=True,
    apply_blocker=LastingSyncApplyBlocker.NONE,
)
_SETUP_REVIEW = replace(
    _REVIEW,
    source="setup",
    activation=True,
    can_apply=False,
    apply_blocker=LastingSyncApplyBlocker.ACTIVATION_REVIEW,
)
_CONFLICT = _conflict_review(selected=NotesSyncConflictChoice.KEEP_FILE)
_RUN = replace(
    _REVIEW,
    page_count=1,
    rows=tuple(
        LastingSyncReviewRow(
            f"bind-{index}", "safe", "Update the note", relative_path=f"a/{index}.md"
        )
        for index in range(8)
    ),
)
#: What an Apply shows if a conflict is left: it asks for focus on that one.
_LEFT = _page(
    "review",
    review=replace(_CONFLICT, observation_token="d" * 64),
    receipts=(_receipt("op-1"), _receipt("op-2")),
    conflict_focus_binding_id="bind-1",
)
_HISTORY = LastingSyncHistory("root-1", (), 1, True)
_UNDO = LastingSyncHistoryRow(
    "op-1",
    "Release note",
    NotesSyncConflictChoice.KEEP_FILE,
    "completed",
    "2026-12-26T10:00:00Z",
    "2026-12-26T10:00:00Z",
    True,
)
#: Listed one by one, because no two files are in the same folder.
_LONG = replace(
    _REVIEW,
    rows=tuple(
        LastingSyncReviewRow(
            f"bind-{index}",
            "safe",
            "Update the note",
            relative_path=f"{index}/a.md",
        )
        for index in range(100, 130)
    ),
)

#: What the page shows, the control in use, what it shows next, where focus goes:
#: ``None`` if it stays on the control.
_PAGE_CHANGES = {
    "chooser to form": (
        _page("choose"),
        "#notes-add-keep-synced",
        [_FORM],
        "notes-sync-display-name",
    ),
    "a wait has only its scroll body": (
        _FORM,
        "#notes-sync-check",
        [_page("checking")],
        "notes-sync-body",
    ),
    "a check that ends in a review": (
        _FORM,
        "#notes-sync-check",
        [_page("checking"), _page("review", review=_REVIEW)],
        "notes-sync-back",
    ),
    "a check that fails": (
        _FORM,
        "#notes-sync-check",
        [_page("checking"), replace(_FORM, status_line="Check failed.")],
        "notes-sync-check",
    ),
    "a vault picked in the form": (
        _FORM,
        "#notes-sync-folder-choose",
        [_page("configure", setup=replace(_READY, obsidian_vault=True))],
        "notes-sync-folder-choose",
    ),
    "next page": (
        _page("review", review=_REVIEW),
        "#notes-sync-page-next",
        [_page("review", review=replace(_REVIEW, page=2))],
        "notes-sync-page-next",
    ),
    "last page": (
        _page("review", review=replace(_REVIEW, page=2)),
        "#notes-sync-page-next",
        [_page("review", review=replace(_REVIEW, page=3))],
        "notes-sync-page-previous",
    ),
    "back to the first page": (
        _page("review", review=replace(_REVIEW, page=2)),
        "#notes-sync-page-previous",
        [_page("review", review=_REVIEW)],
        "notes-sync-page-next",
    ),
    "apply finds the review stale": (
        _page("review", review=_REVIEW),
        "#notes-sync-apply",
        [
            _page(
                "review",
                review=replace(
                    _REVIEW,
                    stale=True,
                    can_apply=False,
                    apply_blocker=LastingSyncApplyBlocker.STALE_REVIEW,
                ),
            )
        ],
        "notes-sync-check-again",
    ),
    "apply leaves a conflict": (
        _page("review", review=_CONFLICT),
        "#notes-sync-apply",
        [_LEFT],
        "notes-sync-conflict-view-0",
    ),
    "activation": (
        _page("review", review=_SETUP_REVIEW),
        "#notes-sync-activate",
        [
            _page("activating", review=_SETUP_REVIEW),
            _page("receipt", review=replace(_SETUP_REVIEW, activated=True)),
        ],
        "notes-sync-back",
    ),
    "history opened": (
        _page("receipt", review=_REVIEW),
        "#notes-sync-history-open",
        [_page("history", review=_REVIEW, history=_HISTORY)],
        "notes-sync-history-return",
    ),
    "history closed": (
        _page("history", review=_REVIEW, history=_HISTORY),
        "#notes-sync-history-return",
        [_page("receipt", review=_REVIEW)],
        "notes-sync-history-open",
    ),
    "last page of the history": (
        _page("history", review=_REVIEW, history=_HISTORY),
        "#notes-sync-history-next",
        [
            _page(
                "history",
                review=_REVIEW,
                history=replace(_HISTORY, page=2, has_next=False),
            )
        ],
        "notes-sync-history-previous",
    ),
    # Row ids are positions: the next receipt's Dismiss now has the same id. A
    # second Enter must not dismiss that one, nor leave the review.
    "a dismissed receipt": (
        _page("receipt", review=_REVIEW, receipts=(_receipt("op-1"), _receipt("op-2"))),
        "#notes-sync-receipt-dismiss-0",
        [_page("receipt", review=_REVIEW, receipts=(_receipt("op-2"),))],
        "notes-sync-body",
    ),
    "an undone receipt": (
        _page("receipt", review=_REVIEW, receipts=(_receipt("op-1"),)),
        "#notes-sync-receipt-undo-0",
        [
            _page(
                "receipt",
                review=_REVIEW,
                receipts=(replace(_receipt("op-1"), undo_available=False),),
            )
        ],
        "notes-sync-body",
    ),
    "an undo in the history": (
        _page("history", review=_REVIEW, history=replace(_HISTORY, rows=(_UNDO,))),
        "#notes-sync-history-undo-0",
        [
            _page(
                "history",
                review=_REVIEW,
                history=replace(_HISTORY, rows=(replace(_UNDO, undo_available=False),)),
            )
        ],
        "notes-sync-body",
    ),
    "a receipt that arrives while the reader scrolls": (
        _page("review", review=_REVIEW),
        "#notes-sync-body",
        [_page("review", review=_REVIEW, receipts=(_receipt("op-1"),))],
        "notes-sync-body",
    ),
    # A collapsed run of rows is worked from a title.
    "a control that may have no id": (
        _page("review", review=_RUN),
        "CollapsibleTitle",
        [_page("review", review=replace(_RUN, observation_token="d" * 64))],
        None,
    ),
}


async def _change(pilot, canvas, snapshot) -> None:
    """Show ``snapshot`` and wait until the page has rebuilt itself."""
    old = canvas.query_one("#notes-sync-authority")
    canvas.sync_state(snapshot)
    await _wait_for(
        pilot, lambda: not old.is_attached, message="the page did not change"
    )
    await pilot.pause()


@pytest.mark.parametrize(
    ("shown", "used", "then", "lands"), _PAGE_CHANGES.values(), ids=_PAGE_CHANGES
)
async def test_a_page_change_leaves_focus_on_the_page(shown, used, then, lands) -> None:
    """TASK-50217: not on whatever Textual finds in front of the page."""
    app = _HostWithExternalControl(shown)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        control = app.query_one(used)
        app.screen.set_focus(control)
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        for snapshot in then:
            await _change(pilot, canvas, snapshot)
        await pilot.pause()
        # The title of a run has no id before TASK-49587's second part, so the
        # page cannot find it again and goes to the safe control.
        wanted = lands or control.id or "notes-sync-back"
        assert getattr(app.focused, "id", None) == wanted


@pytest.mark.parametrize(
    ("used", "then", "lands"),
    [
        (
            "#notes-sync-receipt-dismiss-0",
            [replace(_LEFT, receipts=_LEFT.receipts[1:])],
            "notes-sync-body",
        ),
        (
            "#notes-sync-history-open",
            [replace(_LEFT, phase="history", history=_HISTORY), _LEFT],
            "notes-sync-history-open",
        ),
    ],
    ids=["a-dismissed-receipt", "the-history-and-back"],
)
async def test_a_conflict_left_while_the_reader_is_elsewhere_takes_no_focus_later(
    used, then, lands
) -> None:
    """TASK-50217: the snapshot asks for that focus until the next check."""
    app = _HostWithExternalControl(_page("review", review=_CONFLICT))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app.screen.set_focus(app.query_one("#external-control"))
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        await _change(pilot, canvas, _LEFT)
        assert app.focused.id == "external-control"
        app.screen.set_focus(app.query_one(used))
        await pilot.pause()
        for snapshot in then:
            await _change(pilot, canvas, snapshot)
        await pilot.pause()
        assert app.focused.id == lands


async def test_a_conflict_left_while_the_page_rebuilds_gets_focus_from_the_next_rebuild(
    monkeypatch,
) -> None:
    """TASK-50217: the rebuild under way still mounts the rows from before."""
    shown = _page("review", review=_CONFLICT)
    app = _HostWithExternalControl(shown)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app.screen.set_focus(app.query_one("#notes-sync-apply"))
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        mount_all, late = canvas.mount_all, [_LEFT]

        def mount(*args, **kwargs):
            if late:
                canvas.sync_state(late.pop())
            return mount_all(*args, **kwargs)

        monkeypatch.setattr(canvas, "mount_all", mount)
        await _change(pilot, canvas, replace(shown, receipts=(_receipt("op-1"),)))
        await _wait_for(
            pilot,
            lambda: bool(app.query("#notes-sync-receipt-1")),
            message="the second rebuild did not end",
        )
        await pilot.pause()
        assert app.focused.id == "notes-sync-conflict-view-0"


@pytest.mark.parametrize(
    ("used", "then", "lands"),
    [
        (
            "#notes-sync-page-next",
            _page("review", review=replace(_LONG, page=2)),
            "notes-sync-page-next",
        ),
        (
            "#notes-sync-apply",
            _page(
                "review",
                review=replace(
                    _LONG, observation_token="d" * 64, rows=_LONG.rows + _CONFLICT.rows
                ),
                conflict_focus_binding_id="bind-1",
            ),
            "notes-sync-conflict-view-30",
        ),
    ],
    ids=["the-pager", "a-conflict-that-is-left"],
)
async def test_a_page_change_brings_the_focused_control_into_view(
    used, then, lands
) -> None:
    """TASK-50217: a rebuilt page shows its top, and these two are far below it."""
    app = _HostWithExternalControl(_page("review", review=_LONG))
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        app.screen.set_focus(app.query_one(used))
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        await _change(pilot, canvas, then)
        await _wait_for(
            pilot,
            lambda: canvas.query_one("#notes-sync-body").max_scroll_y > 0,
            message="the page did not get its layout",
        )
        await pilot.pause(0.2)
        assert app.focused.id == lands
        body = canvas.query_one("#notes-sync-body")
        assert app.focused.region
        assert body.region.contains_region(app.focused.region), body.scroll_offset


async def test_a_page_change_in_an_inactive_window_is_found_on_return() -> None:
    """TASK-50217: a long check ends while the reader is in another window.

    Textual clears focus for that time and then gives it back to the control
    that had it, which a page change has replaced.
    """
    app = _HostWithExternalControl(_page("checking"))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app.screen.set_focus(app.query_one("#notes-sync-body"))
        await pilot.pause()
        app.post_message(events.AppBlur())
        await _wait_for(
            pilot, lambda: app.focused is None, message="focus was not cleared"
        )
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.sync_state(_page("review", review=_REVIEW))
        await _wait_for(
            pilot,
            lambda: bool(app.query("#notes-sync-apply")),
            message="the review did not mount",
        )
        await pilot.pause()
        app.post_message(events.AppFocus())
        await pilot.pause()
        await pilot.pause()
        assert getattr(app.focused, "id", None) == "notes-sync-back"


@pytest.mark.parametrize(
    ("shown", "used", "then", "lands", "asks_for"),
    [
        (
            _FORM,
            "#notes-sync-check",
            _page("review", review=_SETUP_REVIEW),
            "notes-sync-back",
            [],
        ),
        (
            _page("review", review=replace(_REVIEW, page=2)),
            "#notes-sync-page-next",
            _page("review", review=replace(_REVIEW, page=3)),
            "notes-sync-page-previous",
            [],
        ),
        (
            _page("review", review=_REVIEW),
            "#notes-sync-page-next",
            _page("review", review=replace(_REVIEW, page=2)),
            "notes-sync-page-next",
            ["PageRequested"],
        ),
    ],
    ids=["a-review-opens", "the-last-page", "next-is-still-there"],
)
async def test_an_enter_typed_while_the_page_changes_works_only_the_same_control(
    monkeypatch, shown, used, then, lands, asks_for
) -> None:
    """TASK-50217: it waits for the page and then presses what has focus by then.

    A second Enter on Check changes left the review that had just opened, and
    with it the whole setup.
    """
    app = _HostWithExternalControl(shown)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app.screen.set_focus(app.query_one(used))
        await pilot.pause()
        app.messages.clear()  # the form has reported its values
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        mount_all = canvas.mount_all

        async def mount_after_a_key(*args, **kwargs) -> None:
            app.post_message(events.Key("enter", None).set_sender(app))
            await asyncio.sleep(0.05)
            await mount_all(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(canvas, "mount_all", mount_after_a_key)
            await _change(pilot, canvas, then)
        await pilot.pause()
        assert app.focused.id == lands
        assert [type(message).__name__ for message in app.messages] == asks_for
        # One typed now is for this control, once its last press has faded.
        await pilot.pause(0.3)
        await pilot.press("enter")
        await pilot.pause()
        assert len(app.messages) == len(asks_for) + 1


async def test_a_page_change_leaves_focus_elsewhere_alone() -> None:
    """TASK-50217: the page has no claim on focus that was not on it."""
    app = _HostWithExternalControl(_page("choose"))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        external = app.query_one("#external-control", Button)
        external.focus()
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.sync_state(_FORM)
        await _wait_for(
            pilot,
            lambda: bool(app.query("#notes-sync-display-name")),
            message="the form did not mount",
        )
        await pilot.pause()
        assert app.focused is external


async def test_a_page_change_does_not_restyle_the_page_for_its_own_focus(
    monkeypatch,
) -> None:
    """TASK-50217: the page holds focus while it rebuilds.

    Textual restyles a widget and all that is in it when focus comes or goes. A
    review of 100 rows then took over half as long again to open, and the box that
    marks a focused control flashed around the whole page.
    """
    app = _HostWithExternalControl(_page("choose"))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app.screen.set_focus(app.query_one("#notes-add-keep-synced"))
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        restyled, update_styles = [], app.update_styles

        def record(node, **kwargs) -> None:
            restyled.append(node)
            update_styles(node, **kwargs)

        monkeypatch.setattr(app, "update_styles", record)
        canvas.sync_state(_FORM)
        await _wait_for(
            pilot,
            lambda: getattr(app.focused, "id", None) == "notes-sync-display-name",
            message="the form did not get focus",
        )
        await pilot.pause()
        assert app.focused in restyled
        assert canvas not in restyled


@pytest.mark.parametrize("size", ((60, 20), (120, 36)))
async def test_receipts_and_history_render_actions_labels_and_fallback_at_60x20(
    size: tuple[int, int],
) -> None:
    receipt = LastingSyncReceiptRow(
        "operation-1",
        "Release note · notes/release.md",
        NotesSyncConflictChoice.KEEP_BOTH,
        "completed",
        True,
    )
    history = LastingSyncHistory(
        "root-1",
        (
            LastingSyncHistoryRow(
                "operation-1",
                "Release note · notes/release.md",
                NotesSyncConflictChoice.KEEP_BOTH,
                "completed",
                "2026-08-22T12:00:00+00:00",
                "2026-08-22T12:00:00+00:00",
                True,
            ),
            LastingSyncHistoryRow(
                "opaque123456",
                "opaque12",
                NotesSyncConflictChoice.KEEP_FILE,
                "completed",
                None,
                "2026-08-22T13:00:00+00:00",
                False,
                "Undo expired",
            ),
        ),
        1,
        True,
    )
    review_snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_review(),
        receipts=(receipt,),
    )
    app = _Host(review_snapshot)
    async with app.run_test(size=size) as pilot:
        await _wait_for(
            pilot,
            lambda: bool(app.query("#notes-sync-receipt-0")),
            message="receipt did not mount",
        )
        assert "Keep both" in _frame(app)
        assert app.query_one("#notes-sync-receipt-undo-0", Button).name == "operation-1"
        assert (
            app.query_one("#notes-sync-receipt-dismiss-0", Button).name == "operation-1"
        )
        history_open = app.query_one("#notes-sync-history-open", Button)
        app.query_one("#notes-sync-receipt-undo-0", Button).press()
        app.query_one("#notes-sync-receipt-dismiss-0", Button).press()
        history_open.press()
        await _wait_for(
            pilot,
            lambda: (
                {type(message).__name__ for message in app.messages}
                >= {"UndoRequested", "DismissRequested", "HistoryRequested"}
            ),
            message="receipt and history actions did not post their typed messages",
        )
        history_open.scroll_visible(immediate=True)
        await pilot.pause()
        assert history_open in app.screen._compositor.visible_widgets
        assert history_open.region.right <= size[0]

        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.sync_state(
            replace(review_snapshot, phase="history", history=history, receipts=())
        )
        await _wait_for(
            pilot,
            lambda: bool(app.query("#notes-sync-history-row-1")),
            message="history page did not mount",
        )
        painted = _frame(app)
        assert "Release note · notes/release.md" in painted
        assert "opaque12" in painted
        assert "Undo expired" in painted
        next_page = app.query_one("#notes-sync-history-next", Button)
        next_page.scroll_visible(immediate=True)
        await pilot.pause()
        assert next_page in app.screen._compositor.visible_widgets
        assert next_page.region.right <= size[0]
        app.query_one("#notes-sync-history-undo-0", Button).press()
        next_page.press()
        app.query_one("#notes-sync-history-return", Button).press()
        await _wait_for(
            pilot,
            lambda: (
                {type(message).__name__ for message in app.messages}
                >= {"HistoryPageRequested", "HistoryReturnRequested"}
            ),
            message="history paging and Return did not post their typed messages",
        )


async def test_queued_receipt_actions_keep_rendered_review_provenance() -> None:
    receipt = LastingSyncReceiptRow(
        "operation-1",
        "Release note · notes/release.md",
        NotesSyncConflictChoice.KEEP_FILE,
        "completed",
        True,
    )
    review = LastingSyncReview(
        root_id="root-1", observation_token="c" * 64, source="root"
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="receipt",
        review=review,
        receipts=(receipt,),
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        undo = app.query_one("#notes-sync-receipt-undo-0", Button)
        dismiss = app.query_one("#notes-sync-receipt-dismiss-0", Button)
        canvas.sync_state(
            replace(
                snapshot,
                review=replace(review, root_id="root-2", observation_token="d" * 64),
                receipts=(replace(receipt, operation_id="operation-2"),),
            )
        )
        await _wait_for(
            pilot,
            lambda: (
                app.query_one("#notes-sync-receipt-undo-0", Button) is not undo
                and app.query_one("#notes-sync-receipt-dismiss-0", Button)
                is not dismiss
                and not undo.is_attached
                and not dismiss.is_attached
            ),
            message="receipt actions did not detach after the newer review rendered",
        )
        canvas._button_pressed(Button.Pressed(undo))
        canvas._button_pressed(Button.Pressed(dismiss))
        await _wait_for(
            pilot,
            lambda: (
                sum(
                    type(item).__name__ in {"UndoRequested", "DismissRequested"}
                    for item in app.messages
                )
                == 2
            ),
            message="detached receipt actions did not post exactly two messages",
        )

    undo_message = next(
        item for item in app.messages if type(item).__name__ == "UndoRequested"
    )
    dismiss_message = next(
        item for item in app.messages if type(item).__name__ == "DismissRequested"
    )
    assert (
        undo_message.root_id,
        undo_message.observation_token,
        undo_message.operation_id,
        undo_message.page,
    ) == ("root-1", "c" * 64, "operation-1", None)
    assert (
        dismiss_message.root_id,
        dismiss_message.observation_token,
        dismiss_message.operation_id,
    ) == ("root-1", "c" * 64, "operation-1")


async def test_queued_history_actions_keep_rendered_page_provenance() -> None:
    row = LastingSyncHistoryRow(
        "operation-1",
        "Release note · notes/release.md",
        NotesSyncConflictChoice.KEEP_FILE,
        "completed",
        "2026-08-22T12:00:00+00:00",
        "2026-08-22T12:00:00+00:00",
        True,
    )
    review = LastingSyncReview(
        root_id="root-1", observation_token="c" * 64, source="root"
    )
    history = LastingSyncHistory("root-1", (row,), page=1, has_next=True)
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="history",
        review=review,
        history=history,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        undo = app.query_one("#notes-sync-history-undo-0", Button)
        next_page = app.query_one("#notes-sync-history-next", Button)
        history_return = app.query_one("#notes-sync-history-return", Button)
        canvas.sync_state(
            replace(
                snapshot,
                review=replace(review, root_id="root-2", observation_token="d" * 64),
                history=LastingSyncHistory(
                    "root-2",
                    (replace(row, operation_id="operation-2"),),
                    page=2,
                    has_next=True,
                ),
            )
        )
        await _wait_for(
            pilot,
            lambda: (
                app.query_one("#notes-sync-history-undo-0", Button) is not undo
                and app.query_one("#notes-sync-history-next", Button) is not next_page
                and app.query_one("#notes-sync-history-return", Button)
                is not history_return
                and not undo.is_attached
                and not next_page.is_attached
                and not history_return.is_attached
            ),
            message="history actions did not detach after the newer page rendered",
        )
        canvas._button_pressed(Button.Pressed(undo))
        canvas._button_pressed(Button.Pressed(next_page))
        canvas._button_pressed(Button.Pressed(history_return))
        await _wait_for(
            pilot,
            lambda: (
                sum(
                    type(item).__name__
                    in {
                        "UndoRequested",
                        "HistoryPageRequested",
                        "HistoryReturnRequested",
                    }
                    for item in app.messages
                )
                == 3
            ),
            message="detached history actions did not post exactly three messages",
        )

    undo_message = next(
        item for item in app.messages if type(item).__name__ == "UndoRequested"
    )
    page_message = next(
        item for item in app.messages if type(item).__name__ == "HistoryPageRequested"
    )
    return_message = next(
        item for item in app.messages if type(item).__name__ == "HistoryReturnRequested"
    )
    assert (
        undo_message.root_id,
        undo_message.observation_token,
        undo_message.operation_id,
        undo_message.page,
    ) == ("root-1", "c" * 64, "operation-1", 1)
    assert (
        page_message.root_id,
        page_message.observation_token,
        page_message.from_page,
        page_message.page,
    ) == ("root-1", "c" * 64, 1, 2)
    assert (
        return_message.root_id,
        return_message.observation_token,
        return_message.from_page,
    ) == ("root-1", "c" * 64, 1)


async def test_queued_review_page_keeps_rendered_root_token_and_page() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="c" * 64,
        safe_count=2,
        page=1,
        page_count=2,
        source="root",
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=review,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        next_page = app.query_one("#notes-sync-page-next", Button)
        canvas.sync_state(
            replace(
                snapshot,
                review=replace(review, observation_token="d" * 64),
            )
        )
        await _wait_for(
            pilot,
            lambda: (
                app.query_one("#notes-sync-page-next", Button) is not next_page
                and not next_page.is_attached
            ),
            message="review paging action did not detach after newer token rendered",
        )
        canvas._button_pressed(Button.Pressed(next_page))
        await _wait_for(
            pilot,
            lambda: (
                sum(type(item).__name__ == "PageRequested" for item in app.messages)
                == 1
            ),
            message="detached review Page did not post exactly one message",
        )

    message = next(
        item for item in app.messages if type(item).__name__ == "PageRequested"
    )
    assert (
        message.root_id,
        message.observation_token,
        message.from_page,
        message.page,
    ) == ("root-1", "c" * 64, 1, 2)


async def test_safe_review_apply_posts_only_visible_reviewed_action_ids() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="c" * 64,
        safe_count=1,
        rows=(
            LastingSyncReviewRow(
                "bind-1", "safe", "Update a Library note", action_id="act-1"
            ),
        ),
        can_apply=True,
        apply_blocker=LastingSyncApplyBlocker.NONE,
    )
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        assert await pilot.click("#notes-sync-apply")
        await pilot.pause()

    apply = next(
        message
        for message in app.messages
        if type(message).__name__ == "ApplyRequested"
    )
    assert (apply.root_id, apply.observation_token) == ("root-1", "c" * 64)


async def test_long_history_keeps_paging_actions_pinned_with_scroll_cue() -> None:
    rows = tuple(
        LastingSyncHistoryRow(
            f"operation-{index}",
            f"Resolution {index}",
            NotesSyncConflictChoice.KEEP_FILE,
            "completed",
            "2026-08-22T12:00:00+00:00",
            "2026-08-22T12:00:00+00:00",
            False,
            "Undo expired",
        )
        for index in range(10)
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="history",
        history=LastingSyncHistory("root-1", rows, 2, True),
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        body = app.query_one("#notes-sync-body")
        pinned = app.query_one("#notes-sync-pinned-actions")
        assert body.max_scroll_y > 0
        assert "Scroll history" in _frame(app)
        for selector in (
            "#notes-sync-history-previous",
            "#notes-sync-history-next",
            "#notes-sync-history-return",
        ):
            button = app.query_one(selector, Button)
            assert button in app.screen._compositor.visible_widgets
            assert pinned.region.contains_region(button.region)
            assert button.region.right <= 60


async def test_queued_apply_keeps_rendered_review_provenance() -> None:
    review = replace(
        _conflict_review(selected=NotesSyncConflictChoice.KEEP_FILE),
        can_apply=True,
        apply_blocker=LastingSyncApplyBlocker.NONE,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=review,
    )
    app = _Host(snapshot)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        original = app.query_one("#notes-sync-apply", Button)
        canvas.sync_state(
            replace(
                snapshot,
                review=replace(review, observation_token="d" * 64),
            )
        )
        await pilot.pause()

        canvas._button_pressed(Button.Pressed(original))  # noqa: SLF001
        await pilot.pause()

    apply = next(
        message
        for message in app.messages
        if type(message).__name__ == "ApplyRequested"
    )
    assert (apply.root_id, apply.observation_token) == ("root-1", "c" * 64)


async def test_activation_review_posts_distinct_activate_message() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="d" * 64,
        activation=True,
    )
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        assert await pilot.click("#notes-sync-activate")
        await pilot.pause()

    activate = next(
        message
        for message in app.messages
        if type(message).__name__ == "ActivateRequested"
    )
    assert (activate.root_id, activate.observation_token) == (
        "root-1",
        "d" * 64,
    )


async def test_queued_activate_keeps_rendered_review_provenance() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="d" * 64,
        activation=True,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=review,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        original = app.query_one("#notes-sync-activate", Button)
        canvas.sync_state(
            replace(snapshot, review=replace(review, observation_token="e" * 64))
        )
        await pilot.pause()
        canvas._button_pressed(Button.Pressed(original))
        await pilot.pause()

    activate = next(
        message
        for message in app.messages
        if type(message).__name__ == "ActivateRequested"
    )
    assert (activate.root_id, activate.observation_token) == (
        "root-1",
        "d" * 64,
    )


async def test_long_deletion_choices_stack_and_remain_visible_at_60x20() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="e" * 64,
        attention_count=1,
        rows=(
            LastingSyncReviewRow(
                "bind-1",
                "attention",
                "One side was deleted",
                (
                    "Restore missing side",
                    "Delete/archive counterpart",
                    "Disconnect item",
                ),
            ),
        ),
    )
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        last = app.query_one("#notes-sync-attention-0-2", Button)
        last.scroll_visible(immediate=True)
        await pilot.pause()
        assert last.disabled is True
        assert last in app.screen._compositor.visible_widgets
        assert last.region.right <= 60


async def test_stale_review_replaces_apply_with_check_again() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="c" * 64,
        stale=True,
        next_action="Check again",
        source="root",
    )
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
            status_line="The review is stale.",
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert not app.query("#notes-sync-apply")
        check = app.query_one("#notes-sync-check-again", Button)
        check.press()
        await pilot.pause()

    message = next(
        item for item in app.messages if type(item).__name__ == "CheckRequested"
    )
    assert (message.root_id, message.observation_token, message.source) == (
        "root-1",
        "c" * 64,
        "root",
    )


@pytest.mark.parametrize("source", ("detached", 1, type("Source", (str,), {})("root")))
async def test_review_source_rejects_values_outside_the_exact_typed_vocabulary(
    source: object,
) -> None:
    error = TypeError if type(source) is not str else ValueError

    with pytest.raises(error):
        LastingSyncReview(source=source)  # type: ignore[arg-type]


async def test_queued_check_again_keeps_rendered_review_source() -> None:
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="c" * 64,
        stale=True,
        next_action="Check again",
        source="root",
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=review,
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        original = app.query_one("#notes-sync-check-again", Button)
        canvas.sync_state(
            replace(
                snapshot,
                review=replace(review, observation_token="d" * 64, source="migration"),
            )
        )
        await _wait_for(
            pilot,
            lambda: (
                app.query_one("#notes-sync-check-again", Button) is not original
                and not original.is_attached
            ),
            message="Check again did not detach after newer provenance rendered",
        )
        canvas._button_pressed(Button.Pressed(original))
        await _wait_for(
            pilot,
            lambda: (
                sum(type(item).__name__ == "CheckRequested" for item in app.messages)
                == 1
            ),
            message="detached Check again did not post exactly one message",
        )

    message = next(
        item for item in app.messages if type(item).__name__ == "CheckRequested"
    )
    assert (message.root_id, message.observation_token, message.source) == (
        "root-1",
        "c" * 64,
        "root",
    )


async def test_empty_review_does_not_claim_hidden_scroll_content() -> None:
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
        )
    )
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        # task-32610: the hint is always mounted (task-3304/MI-08
        # convention) and display-managed from the laid-out body's real
        # overflow, rather than conditionally composed from a row-count
        # heuristic -- an empty review does not overflow this body.
        hint = app.query_one("#notes-sync-fold-hint", Static)
        assert hint.display is False


async def test_an_unchanged_snapshot_keeps_the_page_and_its_focus() -> None:
    """TASK-49587: a reload of the Notes list syncs this page with an equal
    snapshot. The rebuild took focus off its button, and the button from under
    a click."""
    snapshot = initial_lasting_sync_snapshot(lasting_available=True)
    app = _Host(snapshot)
    async with app.run_test(size=(100, 30)) as pilot:
        button = app.query_one("#notes-add-import-once", Button)
        app.screen.set_focus(button)

        app.query_one(LibraryNotesAddFromFilesCanvas).sync_state(replace(snapshot))
        await pilot.pause()

        assert app.query_one("#notes-add-import-once", Button) is button
        assert app.focused is button


async def test_same_mode_snapshot_sync_retains_live_input_identity() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    app = _Host(snapshot)
    async with app.run_test(size=(70, 22)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        before = app.query_one("#notes-sync-display-name", Input)
        before.value = "Typed draft"
        updated = replace(
            snapshot,
            setup=replace(
                snapshot.setup,
                direction="folder_to_notes",
                validation_message="Choose a folder.",
            ),
            status_line="Folder selected.",
        )
        canvas.sync_state(updated)
        await pilot.pause()
        after = app.query_one("#notes-sync-display-name", Input)

        assert after is before
        assert after.value == "Typed draft"
        assert "Choose a folder." in _frame(app)
        assert (
            app.query_one("#notes-sync-direction-folder-to-notes", Button).label.plain
            == "✓ → Folder to Notes"
        )


async def test_configure_canvas_is_contained_and_initial_focus_is_safe_at_60x20() -> (
    None
):
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        region = canvas.region
        assert region.x >= 0 and region.y >= 0
        assert region.right <= 60 and region.bottom <= 20
        assert "Keep a folder synced" in _frame(app)
        hint = app.query_one("#notes-sync-fold-hint", Static)
        # task-32610 review round 1, F8: the Static's text is the same
        # string regardless of overflow (visibility moved to `.display`),
        # so a text-presence check here is vacuous -- assert what the
        # user actually sees instead. Measured: the configure body fits
        # at 60x20 (virtual == container height), so the hint is hidden;
        # see the two tests below for a size that genuinely overflows.
        assert hint.display is False
        assert "above" not in str(hint.renderable).casefold()


async def test_configure_fold_hint_hides_once_the_body_actually_fits() -> None:
    """task-32610: "configure" used to claim overflow unconditionally.

    The old heuristic (``_expects_body_overflow``) returned True for every
    "configure" phase render regardless of terminal size, printing "More
    below — scroll." above 21 blank rows on a tall pane. The hint is now
    display-managed from the laid-out body's real virtual vs container
    size. At the very size the old bug was caught at (60x20 -- see
    ``test_configure_canvas_is_contained_and_initial_focus_is_safe_at_60x20``
    above), the initial-setup form's real content fits without scrolling:
    the hint stays hidden there, and this test pins a size wide enough to
    make that unmissable.
    """
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    app = _Host(snapshot)
    async with app.run_test(size=(100, 60)) as pilot:
        await pilot.pause()
        body = app.query_one("#notes-sync-body")
        assert body.virtual_size.height <= body.container_size.height, (
            "precondition: the configure body fits at this size"
        )
        hint = app.query_one("#notes-sync-fold-hint", Static)
        assert hint.display is False


async def test_configure_fold_hint_shows_when_the_body_actually_overflows() -> None:
    """task-32610: the mirror case -- a genuinely cramped viewport still
    gets the hint, unlike the CSS-only regression that pattern would risk."""
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    app = _Host(snapshot)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        body = app.query_one("#notes-sync-body")
        assert body.virtual_size.height > body.container_size.height, (
            "precondition: the configure body overflows at this size"
        )
        hint = app.query_one("#notes-sync-fold-hint", Static)
        assert hint.display is True


async def test_activate_is_held_with_the_blocked_line_while_a_candidate_file_is_skipped() -> None:
    """TASK-34000.16 fix round 1, I-2: the canvas paints Activate disabled and
    its tooltip says which file and what to do."""

    from tldw_chatbook.Library.library_notes_lasting_sync_state import (
        migration_activation_blocked_line,
    )

    blocker = "b.md · Mixed line endings — save it with one style"
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="d" * 64,
        activation=True,
        source="migration",
        activation_blockers=(blocker,),
    )
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
        )
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        activate = app.query_one("#notes-sync-activate", Button)
        assert activate.disabled is True
        assert activate.tooltip == migration_activation_blocked_line((blocker,))


@pytest.mark.parametrize(
    "file_name",
    [
        pytest.param("x[/]y.md", id="closing-tag"),
        pytest.param("[/draft] end.md", id="closing-named-tag"),
        pytest.param("[draft] plan.md", id="opening-tag-swallowed"),
    ],
)
async def test_the_held_activate_tooltip_paints_a_bracketed_file_name_literally(
    file_name: str,
) -> None:
    """TASK-34000.16 fix round 2 (R2-1): the tooltip is Rich markup; the file
    name is the user's. ``x[/]y.md`` raised ``MarkupError`` from the tooltip
    timer and crashed the app; ``[draft] plan.md`` painted " plan.md"."""

    from textual.widgets import Tooltip

    blocker = f"{file_name} · Mixed line endings — save it with one style"
    review = LastingSyncReview(
        root_id="root-1",
        observation_token="d" * 64,
        activation=True,
        source="migration",
        activation_blockers=(blocker,),
    )
    app = _Host(
        replace(
            initial_lasting_sync_snapshot(lasting_available=True),
            phase="review",
            review=review,
        )
    )
    app.TOOLTIP_DELAY = 0.01
    async with app.run_test(size=(120, 30), tooltips=True) as pilot:
        await pilot.pause()
        activate = app.query_one("#notes-sync-activate", Button)
        assert activate.disabled is True
        assert await pilot.hover("#notes-sync-activate")
        await pilot.pause(0.1)
        tooltip = app.screen.get_child_by_type(Tooltip)
        assert tooltip.display is True
        painted = str(tooltip.render())
        assert file_name in painted, painted
        assert "Activate is unavailable while 1 file there can't be read" in painted
