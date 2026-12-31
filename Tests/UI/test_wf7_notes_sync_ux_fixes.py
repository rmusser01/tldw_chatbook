"""Regression tests for Tier 2 · Workflow #7 (Notes Authoring & Bidirectional Sync UX).

Covers:
- WF7-01: Deterministic keyboard focus across choose, configure, review, comparison,
  receipt, and Manage sync folders transitions (never stranded on None or a pane grip,
  while respecting external focus ownership).
- WF7-02: Honest safe vs unchanged counts (NO_CHANGE excluded from safe_count),
  Attention/Conflict rows sorted first above safe/unchanged rows, comparison panels
  only mounted for conflict-eligible rows, and 80x24 comparison diff readability.
- WF7-03: Honest disabled state on `#notes-sync-apply` (`○ Apply reviewed`) plus
  inline disabled reason above the pinned action bar.
- WF7-04: Empty-Notes `#library-notes-export` disabled state (`○ Export` + inline
  reason) and non-empty Export return cue (`‹ Notes`).
- WF7-05: Context-accurate `#notes-sync-authority` heading, sync-folder wording
  (replacing developer "root" jargon), and filter-draft clearing on sync return.
"""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Input, Static

from Tests.UI.test_library_notes_wave_list import _list_state
from Tests.Widgets.Library.test_library_notes_add_from_files_canvas import (
    _Host,
    _HostWithExternalControl,
    _frame,
)
from tldw_chatbook.Library.library_export_scope import ExportScope
from tldw_chatbook.Library.library_export_state import (
    build_library_export_form_state,
)
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LASTING_SYNC_BACK_TO_ROOTS_LABEL,
    LastingSyncApplyBlocker,
    LastingSyncReview,
    LastingSyncReviewRow,
    LastingSyncReviewSource,
    LastingSyncRootRow,
    build_reconciliation_review,
    initial_lasting_sync_snapshot,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictComparison,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncAction,
    NotesSyncActionKind,
)
from tldw_chatbook.Notes.notes_sync_reconciler import (
    ReconciliationAttention,
    ReconciliationAttentionKind,
    ReconciliationPlan,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
    LIBRARY_ADAPTIVE_READER_GRIP_CLASS,
    LibraryAdaptiveReaderPaneGrip,
)
from tldw_chatbook.Widgets.Library.library_export_canvas import LibraryExportCanvas
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas
from tldw_chatbook.Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)
from tldw_chatbook.app import TldwCli

TOKEN = "a" * 64


def _conflict_and_unchanged_review(
    *,
    selected_choice: NotesSyncConflictChoice | None = None,
    can_apply: bool = False,
    apply_blocker: LastingSyncApplyBlocker = LastingSyncApplyBlocker.NOTHING_SELECTED,
    source: LastingSyncReviewSource = "root",
) -> LastingSyncReview:
    unchanged_row = LastingSyncReviewRow(
        "bind-beta",
        "safe",
        "No change",
        action_id="act-beta",
        relative_path="beta.md",
        destination="Vault",
    )
    conflict_row = LastingSyncReviewRow(
        "bind-alpha",
        "attention",
        "Both file and note changed",
        conflict_title="alpha",
        conflict_relative_path="alpha.md",
        relative_path="alpha.md",
        destination="Vault",
        choices=("Keep both", "Keep file", "Keep note", "Skip for now"),
        conflict_eligible=True,
        selected_choice=selected_choice,
        selected_label="Selected: Keep both" if selected_choice is not None else "",
    )
    return LastingSyncReview(
        root_id="root-1",
        observation_token=TOKEN,
        source=source,
        rows=(conflict_row, unchanged_row),
        safe_count=0,
        unchanged_count=1,
        attention_count=1,
        skip_count=0,
        managed_count=0,
        can_apply=can_apply,
        apply_blocker=apply_blocker,
    )


def _comparison_for_alpha() -> ConflictComparison:
    return ConflictComparison(
        binding_id="bind-alpha",
        note_title="alpha",
        relative_path="alpha.md",
        note_version=2,
        note_updated_at="2026-12-25T10:15:00Z",
        file_modified_ns=1_798_193_700_000_000_000,
        note_character_count=45,
        note_line_count=3,
        file_character_count=41,
        file_line_count=3,
        diff=(
            "--- Note\n"
            "+++ File\n"
            "@@ -1,3 +1,3 @@\n"
            " # Alpha\n"
            " \n"
            "-Edited in CHATBOOK during conflict.\n"
            "+Edited on DISK during conflict.\n"
        ),
        input_elided=False,
        output_elided=False,
    )


class _HostWithGrip(App[None]):
    CSS_PATH: ClassVar[list[str]] = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

    def __init__(self, snapshot) -> None:
        super().__init__()
        self.snapshot = snapshot

    def compose(self) -> ComposeResult:
        yield LibraryAdaptiveReaderPaneGrip(
            "items",
            open=False,
            pane_label="Notes",
            id="library-browse-items-grip",
        )
        yield LibraryNotesAddFromFilesCanvas(self.snapshot)


class _RootsHost(App[None]):
    CSS_PATH: ClassVar[list[str]] = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

    def __init__(self, snapshot) -> None:
        super().__init__()
        self.snapshot = snapshot

    def compose(self) -> ComposeResult:
        yield LibraryAdaptiveReaderPaneGrip(
            "items",
            open=False,
            pane_label="Notes",
            id="library-browse-items-grip",
        )
        yield LibraryNotesSyncRootsCanvas(self.snapshot)


# ---------------------------------------------------------------------------
# WF7-01: Deterministic focus across sync phase transitions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf7_01_focus_moves_deterministically_across_sync_phases() -> None:
    """Each sync phase lands focus on its primary control, never on None or a grip."""
    choose_snap = initial_lasting_sync_snapshot(lasting_available=True)
    app = _HostWithGrip(choose_snap)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.focus_first_safe_control()
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-add-import-once"

        # choose -> configure
        configure_snap = replace(
            choose_snap,
            phase="configure",
            status_line="Configure a local lasting sync folder.",
        )
        canvas.sync_state(configure_snap)
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-display-name"
        assert not app.focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)

        # configure -> checking -> setup review (activation)
        checking_snap = replace(
            configure_snap, phase="checking", status_line="Checking folder…"
        )
        canvas.sync_state(checking_snap)
        await pilot.pause()

        setup_review = LastingSyncReview(
            root_id="root-1",
            observation_token=TOKEN,
            source="setup",
            activation=True,
            rows=(
                LastingSyncReviewRow(
                    "bind-1",
                    "safe",
                    "Create a Library note",
                    action_id="act-1",
                    relative_path="alpha.md",
                    destination="Vault",
                ),
            ),
            safe_count=1,
            can_apply=False,
            apply_blocker=LastingSyncApplyBlocker.ACTIVATION_REVIEW,
        )
        setup_review_snap = replace(
            checking_snap,
            phase="review",
            review=setup_review,
            status_line="Review setup effects before activating this sync folder.",
        )
        canvas.sync_state(setup_review_snap)
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-activate"
        assert (
            str(app.query_one("#notes-sync-activate", Button).label)
            == "Activate sync folder"
        )

        # setup review -> receipt
        receipt_snap = replace(
            setup_review_snap,
            phase="receipt",
            status_line="Sync folder activated.",
            receipt_line="1 applied · listed under Receipts",
        )
        canvas.sync_state(receipt_snap)
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-manage-roots"

        # Re-syncing an identical snapshot must not drop focus onto the grip
        canvas.sync_state(receipt_snap)
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-manage-roots"


@pytest.mark.asyncio
async def test_wf7_01_comparison_expansion_moves_hidden_choice_focus_to_return() -> None:
    """Expanding comparison while a choice button has focus moves focus to Return to choices."""
    review = _conflict_and_unchanged_review()
    snap = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=review,
        back_label=LASTING_SYNC_BACK_TO_ROOTS_LABEL,
    )
    app = _HostWithGrip(snap)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.focus_first_safe_control()
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-conflict-0-keep-both"

        # Expand comparison (choices container becomes display=False)
        canvas.sync_state(replace(snap, comparison=_comparison_for_alpha()))
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-comparison-return-0"


@pytest.mark.asyncio
async def test_wf7_01_external_focus_is_not_stolen_on_phase_transition() -> None:
    """Phase transition focus recovery never steals focus owned outside the canvas."""
    choose_snap = initial_lasting_sync_snapshot(lasting_available=True)
    app = _HostWithExternalControl(choose_snap)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        external = app.query_one("#external-control", Button)
        external.focus()
        await pilot.pause()
        assert app.focused is external

        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.sync_state(replace(choose_snap, phase="configure"))
        await pilot.pause()
        assert app.focused is external


class _NotesSyncPageHost(App[None]):
    """The Add from files page inside the Notes canvas that syncs it."""

    CSS_PATH: ClassVar[list[str]] = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

    def __init__(self, snapshot) -> None:
        super().__init__()
        self.snapshot = snapshot

    def compose(self) -> ComposeResult:
        yield Button("Elsewhere", id="external-control")
        yield LibraryAdaptiveReaderPaneGrip(
            "items",
            open=False,
            pane_label="Notes",
            id="library-browse-items-grip",
        )
        yield LibraryNotesCanvas(
            None,
            mode="lasting_add",
            lasting_sync_snapshot=self.snapshot,
            id="library-notes-canvas",
        )

    def sync_page(self, snapshot, follow_up) -> None:
        """Sync as ``_sync_library_canvas`` does: a follow-up, then the state."""
        canvas = self.query_one(LibraryNotesCanvas)
        canvas.queue_default_after_recompose(follow_up)
        canvas.sync_state(
            list_state=None,
            sort_mode="newest",
            filter_value="",
            mode="lasting_add",
            presentation_state=None,
            lasting_sync_snapshot=snapshot,
            tree_projection=None,
            tree_selected_placement_id="",
            tree_deleted_folder_available=False,
            title_placeholder_only=False,
            compact=False,
            create_running=False,
            create_status="",
            load_state="loaded",
            load_message="",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("focus_moved_off_the_page", (False, True))
@pytest.mark.parametrize("second_sync", ("before the rebuild", "during the rebuild"))
async def test_receipt_takes_focus_when_the_same_page_is_synced_twice(
    monkeypatch: pytest.MonkeyPatch,
    second_sync: str,
    focus_moved_off_the_page: bool,
) -> None:
    """TASK-34000.127: a list reload that lands on the receipt's rebuild.

    An activation reloads the Notes tree, and each reload syncs this page with
    the snapshot it already has. Landing before or during the receipt's rebuild,
    that sync dropped the page's own "focus the first control", and focus
    stayed on the pane grip.
    """
    activating = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="activating"
    )
    receipt = replace(
        activating,
        phase="receipt",
        status_line="Sync folder activated.",
        receipt_line="1 applied · listed under Receipts",
    )
    app = _NotesSyncPageHost(activating)
    ran: list[str] = []
    reloads: list[str] = []

    def reload() -> None:
        reloads.append(second_sync)
        app.sync_page(receipt, lambda: ran.append("reload"))

    compose_phase = LibraryNotesAddFromFilesCanvas._compose_phase

    def compose_phase_then_reload(self):
        yield from compose_phase(self)
        if self.snapshot.phase == "receipt" and not reloads:
            reload()

    monkeypatch.setattr(
        LibraryNotesAddFromFilesCanvas, "_compose_phase", compose_phase_then_reload
    )

    async with app.run_test(size=(120, 40)) as pilot:
        # The running step offers no control, so focus is parked on the grip.
        app.query_one("#library-browse-items-grip").focus()
        await pilot.pause()

        app.sync_page(receipt, lambda: ran.append("receipt"))
        if focus_moved_off_the_page:
            # After the page has queued its own focus step, which must notice.
            app.screen.set_focus(app.query_one("#external-control"))
        if second_sync == "before the rebuild":
            reload()
        await pilot.pause()
        await pilot.pause()

        assert reloads == [second_sync]
        assert app.query("#notes-sync-manage-roots")
        assert app.focused is not None
        assert app.focused.id == (
            "external-control"
            if focus_moved_off_the_page
            else "notes-sync-manage-roots"
        )
        # Both syncs keep their own follow-up, the later one last.
        assert ran == ["receipt", "reload"]


@pytest.mark.asyncio
async def test_wf7_01_sync_roots_canvas_focuses_primary_action_not_grip() -> None:
    """Manage sync folders focuses first root action and survives snapshot sync."""
    snap = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="roots",
        roots=(
            LastingSyncRootRow(
                root_id="root-1",
                display_name="UAT Vault",
                status="active",
                next_action="sync_now",
                status_label="Active",
                next_action_label="Check changes",
            ),
        ),
    )
    app = _RootsHost(snap)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesSyncRootsCanvas)
        canvas.focus_first_safe_control()
        await pilot.pause()
        assert app.focused is not None
        assert app.focused.id == "notes-sync-root-check-0"

        updated = replace(snap, status_line="Checked 1 sync folder.")
        canvas.sync_state(updated)
        await pilot.pause()
        assert app.focused is not None
        assert not app.focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
        assert app.focused.id == "notes-sync-root-check-0"


# ---------------------------------------------------------------------------
# WF7-02: Conflict ordering, honest safe vs unchanged counts, 80x24 diff
# ---------------------------------------------------------------------------


def test_wf7_02_build_reconciliation_review_orders_conflicts_first_and_splits_unchanged() -> None:
    """NO_CHANGE is excluded from safe_count and conflicts sort ahead of unchanged rows."""
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-unchanged", NotesSyncActionKind.NO_CHANGE, "bind-beta"),
            NotesSyncAction("act-create", NotesSyncActionKind.CREATE_NOTE, "bind-gamma"),
        ),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                "bind-alpha",
            ),
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )
    review = build_reconciliation_review(plan, source="root")

    assert review.safe_count == 1
    assert review.unchanged_count == 1
    assert review.attention_count == 1
    assert [row.item_id for row in review.rows] == [
        "bind-alpha",
        "bind-gamma",
        "bind-beta",
    ]
    assert review.rows[0].category == "attention"
    assert review.rows[2].category == "safe"
    assert review.rows[2].effect == "No change"


@pytest.mark.asyncio
async def test_wf7_02_conflict_review_mounts_comparison_only_for_conflicts_and_readable_at_80x24() -> None:
    """Non-conflict rows do not mount hidden comparison widgets, and 80x24 shows full diff + Return."""
    review = _conflict_and_unchanged_review()
    snap = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=review,
        back_label=LASTING_SYNC_BACK_TO_ROOTS_LABEL,
        status_line="Manual check finished. 1 change to review.",
    )
    app = _Host(snap)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        summary = str(app.query_one("#notes-sync-review-summary", Static).renderable)
        assert (
            summary
            == "0 safe · 1 unchanged · 1 need attention · 0 skipped · 0 folder moves"
        )

        # Conflict group renders before No change group
        headings = [
            str(h.renderable) for h in app.query(".notes-sync-review-group-heading")
        ]
        assert headings == ["Both file and note changed (1)", "No change (1)"]

        # Only the conflict-eligible row mounts a comparison container
        assert len(list(app.query(".library-notes-sync-comparison"))) == 1

        # Expand comparison and verify both diff lines AND Return to choices are visible at 80x24
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.sync_state(replace(snap, comparison=_comparison_for_alpha()))
        await pilot.pause()
        rendered = _frame(app)
        assert "-Edited in CHATBOOK during conflict." in rendered
        assert "+Edited on DISK during conflict." in rendered
        assert "Return to choices" in rendered


# ---------------------------------------------------------------------------
# WF7-03: Honest disabled Apply reviewed label + inline reason
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf7_03_apply_reviewed_shows_disabled_marker_and_inline_reason() -> None:
    """Disabled Apply reviewed uses `○ Apply reviewed` and explains why inline."""
    unresolved = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_and_unchanged_review(),
    )
    app = _Host(unresolved)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        apply_btn = app.query_one("#notes-sync-apply", Button)
        reason = app.query_one("#notes-sync-apply-disabled-reason", Static)
        assert apply_btn.disabled is True
        assert str(apply_btn.label) == "○ Apply reviewed"
        assert reason.display is True
        assert (
            str(reason.renderable)
            == "Choose how to resolve each conflict before applying."
        )

        # Once a conflict resolution is selected and Apply becomes enabled, marker and reason clear.
        resolved_review = _conflict_and_unchanged_review(
            selected_choice=NotesSyncConflictChoice.KEEP_BOTH,
            can_apply=True,
            apply_blocker=LastingSyncApplyBlocker.NONE,
        )
        app.query_one(LibraryNotesAddFromFilesCanvas).sync_state(
            replace(unresolved, review=resolved_review)
        )
        await pilot.pause()
        assert apply_btn.disabled is False
        assert str(apply_btn.label) == "Apply reviewed"
        assert reason.display is False


# ---------------------------------------------------------------------------
# WF7-04: Empty-Notes Export disabled state + Export return cue
# ---------------------------------------------------------------------------


class _NotesCanvasHost(App[None]):
    CSS_PATH: ClassVar[list[str]] = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

    def compose(self) -> ComposeResult:
        yield LibraryNotesCanvas(
            _list_state(),
            mode="list",
            load_state="loaded",
            id="library-notes-canvas",
        )


class _ExportCanvasHost(App[None]):
    CSS_PATH: ClassVar[list[str]] = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

    def compose(self) -> ComposeResult:
        state = build_library_export_form_state(
            scope=ExportScope(kind="notes"),
            counts={"notes": 1},
            name="notes-export",
            description="",
            media_quality="standard",
            destination="",
            back_label="‹ Notes",
        )
        yield LibraryExportCanvas(state, id="library-export-canvas")


@pytest.mark.asyncio
async def test_wf7_04_empty_notes_disables_export_with_honest_reason() -> None:
    """When Notes (0) is empty, `#library-notes-export` is disabled with `○ Export` and an inline reason."""
    app = _NotesCanvasHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        export_btn = app.query_one("#library-notes-export", Button)
        assert export_btn.disabled is True
        assert str(export_btn.label) == "○ Export"
        reason = app.query_one("#library-notes-export-disabled-reason", Static)
        assert reason.display is True
        assert "create or import a note first" in str(reason.renderable).lower()


@pytest.mark.asyncio
async def test_wf7_04_export_canvas_renders_back_to_notes_button_when_launched_from_notes() -> None:
    """Export canvas shows `‹ Notes` back button when `back_label` is provided."""
    app = _ExportCanvasHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        back_btn = app.query_one("#library-export-back", Button)
        assert str(back_btn.label) == "‹ Notes"
        assert not back_btn.disabled


# ---------------------------------------------------------------------------
# WF7-05: Context-accurate authority heading and filter draft clear
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wf7_05_authority_heading_matches_review_and_history_context() -> None:
    """Existing-folder review uses 'Review sync changes.' rather than 'Add files to Library notes.'."""
    root_review = replace(
        initial_lasting_sync_snapshot(lasting_available=True),
        phase="review",
        review=_conflict_and_unchanged_review(source="root"),
        back_label=LASTING_SYNC_BACK_TO_ROOTS_LABEL,
    )
    app = _Host(root_review)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        authority = app.query_one("#notes-sync-authority", Static)
        assert str(authority.renderable) == "Review sync changes."

        # History phase uses Resolution history heading
        canvas = app.query_one(LibraryNotesAddFromFilesCanvas)
        canvas.sync_state(replace(root_review, phase="history"))
        await pilot.pause()
        assert (
            str(app.query_one("#notes-sync-authority", Static).renderable)
            == "Resolution history."
        )


@pytest.mark.asyncio
async def test_wf7_05_clear_filter_draft_resets_stale_input_value() -> None:
    """Returning from sync clears stale filter input draft when no active filter is set."""
    app = _NotesCanvasHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        canvas = app.query_one(LibraryNotesCanvas)
        filter_input = canvas.query_one("#library-notes-filter", Input)
        filter_input.value = "stale-draft"
        await pilot.pause()
        assert filter_input.value == "stale-draft"

        canvas.clear_filter_draft()
        await pilot.pause()
        assert filter_input.value == ""


def test_sync_mounted_notes_subcanvas_with_none_callback_preserves_pending_default() -> None:
    """Minor #8: callback=None does not clobber a child's pending default recompose callback."""
    from tldw_chatbook.UI.Library_Modules.library_ux_helpers import (
        sync_mounted_notes_subcanvas,
    )

    queued_calls: list[object] = []

    class _FakeChild:
        def __init__(self) -> None:
            self.compact = False
            self._recompose_required = True
            self._pending_default = lambda: None
            self.synced: list[object] = []

        def queue_after_recompose(self, callback) -> None:
            queued_calls.append(callback)
            if callback is None:
                self._pending_default = None

        def sync_state(self, snapshot) -> None:
            self.synced.append(snapshot)

    child = _FakeChild()

    class _QueryResult:
        def __bool__(self) -> bool:
            return True

        def first(self, _cls):
            return child

    class _FakeCanvas:
        authority_id = "missing-authority"
        _post_recompose_callback = None

        def query(self, _selector: str):
            return _QueryResult()

        def query_one(self, _selector: str, _cls):
            from textual.css.query import NoMatches

            raise NoMatches()

        def call_after_refresh(self, _cb) -> None:
            raise AssertionError("Should not schedule refresh callback when callback is None")

    assert (
        sync_mounted_notes_subcanvas(
            _FakeCanvas(), "#fake", _FakeChild, snapshot="snap-1"
        )
        is True
    )
    assert queued_calls == []
    assert child._pending_default is not None
    assert child.synced == ["snap-1"]
