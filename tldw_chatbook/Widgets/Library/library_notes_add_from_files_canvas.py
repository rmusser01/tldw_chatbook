"""Flat retained canvas for authority choice, reviewed effects, and recovery.

The status/authority header and nearest valid action stay outside the bounded
scroll body so a 60x20 terminal never hides what the user is about to do.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from textual import on
from textual.app import ComposeResult, ScreenStackError
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Input, Static, TextArea

from tldw_chatbook.Library.library_note_import_state import UNIFORM_RUN_MIN
from tldw_chatbook.Library.library_shell_state import (
    library_disabled_action_label,
    library_disabled_reason_line,
)
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LASTING_SYNC_BACK_TO_ROOTS_LABEL,
    LastingSyncApplyBlocker,
    LastingSyncHistoryRow,
    LastingSyncReview,
    LastingSyncReviewRow,
    LastingSyncReviewSource,
    LibraryNotesLastingSyncSnapshot,
    comparison_time_lines,
    local_minute_label,
    migration_activation_blocked_line,
    parse_sync_timestamp,
    review_group_key,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictComparison,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Notes.notes_sync_models import validate_notes_sync_opaque_id
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Utils.Utils import elide_path_middle
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
    LIBRARY_ADAPTIVE_READER_GRIP_CLASS,
)
from tldw_chatbook.Widgets.Library.library_canvas_sync import PostRecomposeCallback
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    bounded_row_name,
    group_heading,
    review_row_line,
    run_disclosure,
    uniform_runs,
)


_CHOICE_SLUGS = {
    "Keep file": "keep-file",
    "Keep note": "keep-note",
    "Keep both": "keep-both",
    "Skip for now": "skip",
}
_CHOICE_EFFECTS = {
    "Keep file": "update the Library note",
    "Keep note": "replace the folder file",
    "Keep both": "preserve an unbound note copy, then update the bound note.",
    "Skip for now": "make no changes",
}
_CHOICE_LABELS = {
    NotesSyncConflictChoice.KEEP_FILE: "Keep file",
    NotesSyncConflictChoice.KEEP_NOTE: "Keep note",
    NotesSyncConflictChoice.KEEP_BOTH: "Keep both",
    NotesSyncConflictChoice.SKIP: "Skip for now",
}


class ReviewActionButton(Button):
    """Retain the exact review provenance rendered with an action."""

    def __init__(
        self,
        label: str,
        *,
        review_root_id: str,
        review_observation_token: str,
        review_source: LastingSyncReviewSource | None = None,
        rendered_page: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize an action button with its rendered review provenance.

        Args:
            label: Text displayed by the button.
            review_root_id: Opaque identifier of the rendered root.
            review_observation_token: Token for the rendered observation.
            review_source: Optional source that produced the rendered review.
            rendered_page: Optional one-based page represented by the button.
            **kwargs: Additional arguments forwarded to ``Button``.
        """

        super().__init__(label, **kwargs)
        self.review_root_id = review_root_id
        self.review_observation_token = review_observation_token
        self.review_source = review_source
        self.rendered_page = rendered_page


class ConflictChoiceButton(ReviewActionButton):
    """Use Button semantics while adding the expected Space activation."""

    BINDINGS = [*Button.BINDINGS, Binding("space", "press", show=False)]


class LibraryNotesAddFromFilesCanvas(PostRecomposeCallback, Vertical):
    """Render one message-only Add from files workflow."""

    class RelationshipRequested(Message):
        def __init__(self, relationship: str) -> None:
            super().__init__()
            self.relationship = relationship

    class SetupChanged(Message):
        def __init__(self, field: str, value: str) -> None:
            super().__init__()
            self.field = field
            self.value = value

    class FolderRequested(Message):
        pass

    class CheckRequested(Message):
        def __init__(
            self,
            root_id: str = "",
            observation_token: str = "",
            source: LastingSyncReviewSource | None = None,
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.source = source

    class ApplyRequested(Message):
        def __init__(self, root_id: str, observation_token: str) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token

    class ChoiceRequested(Message):
        def __init__(
            self,
            root_id: str,
            observation_token: str,
            binding_id: str,
            choice: str,
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.binding_id = binding_id
            self.choice = choice

    class ViewRequested(Message):
        def __init__(
            self, root_id: str, observation_token: str, binding_id: str
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.binding_id = binding_id

    class ReturnRequested(Message):
        def __init__(
            self, root_id: str, observation_token: str, binding_id: str
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.binding_id = binding_id

    class UndoRequested(Message):
        def __init__(
            self,
            root_id: str,
            observation_token: str,
            operation_id: str,
            page: int | None,
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.operation_id = operation_id
            self.page = page

    class DismissRequested(Message):
        def __init__(
            self, root_id: str, observation_token: str, operation_id: str
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.operation_id = operation_id

    class HistoryRequested(Message):
        def __init__(self, root_id: str, observation_token: str) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token

    class HistoryPageRequested(Message):
        def __init__(
            self,
            root_id: str,
            observation_token: str,
            from_page: int,
            page: int,
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.from_page = from_page
            self.page = page

    class HistoryReturnRequested(Message):
        def __init__(
            self, root_id: str, observation_token: str, from_page: int
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.from_page = from_page

    class ActivateRequested(Message):
        def __init__(self, root_id: str, observation_token: str) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token

    class PageRequested(Message):
        def __init__(
            self,
            root_id: str,
            observation_token: str,
            from_page: int,
            page: int,
        ) -> None:
            super().__init__()
            self.root_id = root_id
            self.observation_token = observation_token
            self.from_page = from_page
            self.page = page

    class BackRequested(Message):
        pass

    class ManageRootsRequested(Message):
        """TASK-34000.17 AC#4: the receipt's own route onward to Manage sync folders."""

    def __init__(
        self, snapshot: LibraryNotesLastingSyncSnapshot, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.snapshot = snapshot
        self._handled_conflict_focus_request: tuple[str, str, str] | None = None
        self._scheduled_conflict_focus_request: tuple[str, str, str] | None = None
        self.add_class("library-notes-lasting-sync-canvas")

    def on_mount(self) -> None:
        self.call_after_refresh(self._schedule_conflict_focus_request)
        self.call_after_refresh(self.sync_fold_hint)

    def on_resize(self, _event: object) -> None:
        """A viewport change can (un)cover the fold -- re-derive the hint."""
        self.sync_fold_hint()

    def sync_fold_hint(self) -> None:
        """Show the fold indicator only while the body actually overflows.

        (task-32610) Mirrors ``LibraryIngestCanvas.sync_fold_hint`` (task-3304,
        MI-08): sizes are read from the laid-out scroll body, so this is a
        no-op until first layout. The old heuristic named "configure" as
        always-overflowing regardless of terminal height, printing the hint
        above 21 blank rows on a tall pane.
        """
        try:
            body = self.query_one("#notes-sync-body")
            hint = self.query_one("#notes-sync-fold-hint", Static)
        except NoMatches:
            return
        hint.display = body.virtual_size.height > body.container_size.height

    def _authority_heading(self) -> str:
        """Return the context-accurate top heading for the current sync view."""
        if self.snapshot.phase == "history":
            return "Resolution history."
        if self.snapshot.phase in {"review", "receipt", "checking", "activating"} and (
            self.snapshot.back_label == LASTING_SYNC_BACK_TO_ROOTS_LABEL
            or self.snapshot.review.source == "root"
        ):
            return "Review sync changes."
        return "Add files to Library notes."

    @staticmethod
    def _review_summary_text(review: LastingSyncReview) -> str:
        """Format honest review counts, keeping unchanged items out of safe."""
        parts = [
            f"{review.safe_count} safe",
            f"{review.attention_count} need attention",
            f"{review.skip_count} skipped",
            f"{review.managed_count} folder moves",
        ]
        if review.unchanged_count:
            parts.insert(1, f"{review.unchanged_count} unchanged")
        return " · ".join(parts)

    def _apply_disabled_reason(self) -> str:
        """Return the inline explanation when Apply reviewed is disabled."""
        review = self.snapshot.review
        if (
            self.snapshot.phase != "review"
            or review.activation
            or review.stale
            or review.can_apply
        ):
            return ""
        if (
            review.apply_blocker is LastingSyncApplyBlocker.NOTHING_SELECTED
            and review.attention_count > 0
        ):
            return "Choose how to resolve each conflict before applying."
        return self._apply_tooltip() or ""

    def compose(self) -> ComposeResult:
        self.set_class(
            self.snapshot.phase == "review" and self.snapshot.comparison is not None,
            "library-notes-has-comparison",
        )
        yield Static(
            self._authority_heading(),
            id="notes-sync-authority",
            classes="destination-section",
            markup=False,
        )
        yield Static(
            self.snapshot.status_line,
            id="notes-sync-status",
            classes="library-notes-lasting-status",
            markup=False,
        )
        with VerticalScroll(id="notes-sync-body"):
            yield from self._compose_phase()
        if self.snapshot.phase == "review":
            apply_reason_text = self._apply_disabled_reason()
            apply_reason_static = Static(
                apply_reason_text,
                id="notes-sync-apply-disabled-reason",
                classes="library-disabled-reason",
                markup=False,
            )
            apply_reason_static.display = bool(apply_reason_text)
            yield apply_reason_static
        if self.snapshot.phase in {"review", "receipt"} and self._root_id():
            # task-32549: "○ Resolution history" said that history was off
            # and nothing about why -- the reason was on a tooltip, which
            # does not render in a TUI. The shared `.library-disabled-reason`
            # line, above the pinned bar rather than inside the label: that
            # bar is a single `max-height: 3` row of actions, and the
            # sentence is 33 cells wider than the label it would have to fit
            # in a 50-column work pane at 60x24. Same treatment "○ Server
            # notes" has carried in this canvas since task-32257.
            #
            # task-32610: always mounted (never conditionally composed) once
            # a root exists, display-managed by ``_sync_history_reason`` --
            # the in-place review update (below) recomputes it on
            # activation instead of leaving the compose-time text stuck.
            history_reason_static = Static(
                self._history_disabled_reason(),
                id="notes-sync-history-disabled-reason",
                classes="library-disabled-reason",
                markup=False,
            )
            history_reason_static.display = bool(self._history_disabled_reason())
            yield history_reason_static
        # (task-32610) Fold indicator, task-3304/MI-08 convention: always
        # mounted, display-managed by ``sync_fold_hint`` from the laid-out
        # scroll body's real overflow -- never conditionally composed from a
        # phase heuristic, which used to print the hint above 21 blank rows
        # in "configure" regardless of whether the body actually overflowed.
        fold_hint = Static(
            "More below — scroll.",
            id="notes-sync-fold-hint",
            classes="library-disabled-reason",
            markup=False,
        )
        fold_hint.display = False
        yield fold_hint
        with Horizontal(id="notes-sync-pinned-actions", classes="ds-toolbar"):
            yield from self._compose_pinned_actions()

    def _history_disabled_reason(self) -> str:
        """Why the Resolution history opener is blocked, for the screen.

        Returns:
            The reason sentence, or ``""`` while the opener is absent or
            reachable.
        """
        if self.snapshot.phase not in {"review", "receipt"} or not self._root_id():
            return ""
        if self.snapshot.review.history_reachable:
            return ""
        return library_disabled_reason_line(
            "Resolution history", "it starts after this root is activated"
        )

    def _compose_chooser(self) -> ComposeResult:
        """The one authority chooser: Import once or Keep a folder synced.

        TASK-34000.17 AC#5: this is also what every phase the body chain
        does not name renders -- ``roots`` after "Nothing to review." or a
        failed Recovery used to fall through to NOTHING (a heading over an
        empty box, no way back), because the chain had no branch for it.
        """
        # task-32612 AC#1: this used to open with a THIRD header line --
        # "Choose the relationship before selecting a file or folder." --
        # under the pane's own "Add files to Library notes." and the
        # status line's "Choose how files should relate…": three
        # near-identical sentences over two buttons. The heading above
        # asks the question once; each option answers it.
        #
        # AC#2: the structural consequence is the largest difference
        # between the two and neither sentence named it -- Import once
        # reproduced the vault's tree (A cap 23) while lasting sync put
        # all 54 notes flat under one managed folder (A cap 51). When
        # task-32586 gives lasting sync its own folder-creation path,
        # the second sentence here is what has to change with it.
        yield Static(
            "Import once — Copy files into Notes, reproducing your folder "
            "structure as Library folders. Later changes to the originals "
            "are not tracked.",
            markup=False,
        )
        # task-32125: both relationships are one choice, so both buttons
        # belong here under their own description. Import once used to be
        # composed into the pinned bar, 36 rows below its description.
        yield Button(
            "Import once",
            id="notes-add-import-once",
            classes="library-canvas-action",
            compact=True,
        )
        yield Static(
            "Keep a folder synced — Create a lasting connection. Changes "
            "continue between the folder and Notes, and every note is "
            "collected in one managed Library folder rather than your "
            "folder structure.",
            markup=False,
        )
        lasting = self.snapshot.lasting_available
        keep = Button(
            "Keep a folder synced" if lasting else "○ Keep a folder synced",
            id="notes-add-keep-synced",
            classes="library-canvas-action",
            compact=True,
        )
        # The chooser remains physically actionable while inert so it can
        # explain the cutover gate instead of becoming unreadable.
        keep.tooltip = (
            None
            if lasting
            else "Keeping a folder synced isn't ready on this profile yet."
        )
        yield keep
        if not lasting:
            yield Static(
                "Keeping a folder synced isn't ready on this profile yet. "
                "Nearest valid action: Import once.",
                classes="library-disabled-reason",
                markup=False,
            )
        # task-32612 AC#3: the third world is not on this canvas at all,
        # and it is the one that matches "edit my vault where it is" --
        # the reason a vault owner opened this screen. It is a MODE of
        # Notes, reachable from the source strip directly above the
        # canvas, so the chooser points at it rather than offering it.
        yield Static(
            "Neither? To edit the files where they already are, switch "
            "the strip above to Folder files — it opens the folder "
            "directly and imports nothing.",
            id="notes-add-folder-files-pointer",
            classes="destination-purpose",
            markup=False,
        )

    def _compose_phase(self) -> ComposeResult:
        phase = self.snapshot.phase
        if phase == "choose":
            yield from self._compose_chooser()
            return
        if phase == "configure":
            setup = self.snapshot.setup
            yield Static(
                "Keep a folder synced",
                classes="destination-section",
                markup=False,
            )
            yield Static(
                "Chatbook watches only while running. Startup and manual checks still reconcile; conflicts and deletions pause for review. Paths and recovery data stay on this device.",
                classes="destination-purpose",
                markup=False,
            )
            yield Static("Display name", markup=False)
            yield Input(
                value=setup.display_name,
                placeholder="Folder label in Notes",
                id="notes-sync-display-name",
            )
            yield Static("Folder", markup=False)
            yield Static(
                elide_path_middle(setup.folder) if setup.folder
                else "No folder selected",
                id="notes-sync-folder-summary",
                classes="destination-purpose",
                markup=False,
            )
            yield Button(
                "Choose folder…",
                id="notes-sync-folder-choose",
                classes="library-canvas-action",
                compact=True,
            )
            # task-32535: offered only for a real vault, exactly as Import
            # once offers it -- and saying the same thing, because the two
            # paths now run the same pass over the same folder.
            if setup.obsidian_vault:
                yield Checkbox(
                    "Obsidian vault",
                    value=setup.obsidian_mode,
                    id="notes-sync-obsidian",
                )
                yield Static(
                    "Skips .obsidian/, .trash/ and Templates/, and empty files. "
                    "Note properties become the title and keywords and stay in "
                    "the note. Turning it off lasts until you quit Chatbook — "
                    "the next start offers a vault this choice again, switched on.",
                    classes="destination-purpose",
                    markup=False,
                )
            yield Static("Notes destination", markup=False)
            with Horizontal(classes="ds-toolbar"):
                yield Button(
                    "Local Library notes (selected)",
                    id="notes-sync-destination-local",
                    classes="library-canvas-action",
                    compact=True,
                )
                yield Button(
                    "○ Server notes",
                    id="notes-sync-destination-server",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=True,
                    tooltip=setup.server_disabled_reason,
                )
            yield Static(
                setup.server_disabled_reason,
                id="notes-sync-server-disabled-reason",
                classes="library-disabled-reason",
                markup=False,
            )
            yield Static("Direction", markup=False)
            with Horizontal(id="notes-sync-directions", classes="ds-toolbar"):
                for value, label in (
                    ("bidirectional", "⇄ Both ways"),
                    ("folder_to_notes", "→ Folder to Notes"),
                    ("notes_to_folder", "← Notes to folder"),
                ):
                    button = Button(
                        f"✓ {label}" if setup.direction == value else label,
                        name=value,
                        id=f"notes-sync-direction-{value.replace('_', '-')}",
                        classes="library-canvas-action",
                        compact=True,
                    )
                    yield button
            yield Static(
                setup.validation_message,
                id="notes-sync-validation",
                classes="library-disabled-reason",
                markup=False,
            )
            return
        if phase in {"checking", "activating"}:
            verb = "Checking" if phase == "checking" else "Activating"
            yield Static(
                f"◌ {verb}. No unreviewed action is being hidden.",
                classes="destination-purpose",
                markup=False,
            )
            return
        if phase == "review":
            review = self.snapshot.review
            if review.page == 1:
                yield from self._compose_receipts()
            yield Static(
                self._review_summary_text(review),
                id="notes-sync-review-summary",
                classes="library-notes-sync-review-summary",
                markup=False,
            )
            # task-32621 AC#3: this pass reads .md/.markdown/.txt only
            # (``notes_sync_runtime._SYNC_FILE_EXTENSIONS``) and says nothing
            # about the rest, so "0 need attention" covered a vault whose
            # .csv and .yaml sources Import once at least reports under
            # Failed and Skipped. Neither path has to change what it DOES --
            # each now says which it does.
            yield Static(
                "Syncs .md, .markdown and .txt only; other files are left alone.",
                id="notes-sync-review-scope",
                classes="library-notes-sync-review-scope library-disabled-reason",
                markup=False,
            )
            if review.stale:
                yield Static(
                    "⚠ This review is stale. Check again before applying.",
                    classes="library-disabled-reason",
                    markup=False,
                )
            yield from self._compose_review_rows(review)
            if review.page_count > 1:
                yield Static(
                    f"Page {review.page} of {review.page_count}",
                    id="notes-sync-page-status",
                    markup=False,
                )
                with Horizontal(classes="ds-toolbar"):
                    yield ReviewActionButton(
                        "Previous",
                        review_root_id=review.root_id,
                        review_observation_token=review.observation_token,
                        rendered_page=review.page,
                        id="notes-sync-page-previous",
                        classes="library-canvas-action",
                        compact=True,
                        disabled=review.page <= 1,
                    )
                    yield ReviewActionButton(
                        "Next",
                        review_root_id=review.root_id,
                        review_observation_token=review.observation_token,
                        rendered_page=review.page,
                        id="notes-sync-page-next",
                        classes="library-canvas-action",
                        compact=True,
                        disabled=review.page >= review.page_count,
                    )
            return
        if phase == "receipt":
            yield Static(
                self.snapshot.receipt_line or "No changes were applied.",
                id="notes-sync-receipt",
                classes="destination-purpose",
                markup=False,
            )
            yield from self._compose_receipts()
            return
        if phase == "history":
            yield from self._compose_history()
            return
        # TASK-34000.17 AC#5: ``roots`` and any phase this chain does not name
        # render the chooser -- Add from files never paints nothing.
        yield from self._compose_chooser()

    # task-32535: the review used to read "Safe item N / Create a Library
    # note" sixty times over. Rows now follow Import once's grammar (path ·
    # what happens · where), sit under a heading per effect with its count,
    # and a uniform run collapses to one summary row with a disclosure.
    def _compose_review_rows(self, review: LastingSyncReview) -> ComposeResult:
        groups: dict[tuple[str, str], list[tuple[int, LastingSyncReviewRow]]] = {}
        for index, row in enumerate(review.rows):
            groups.setdefault(review_group_key(row), []).append((index, row))
        # `review.rows` is ONE page: counting the heading off it renders
        # "Create a Library note (100)" under a "240 safe" counts line on a
        # 240-file vault. `group_totals` is counted over every page, and
        # `group_heading` says "N of M on this page" when they differ.
        totals = {
            (category, effect): total
            for category, effect, total in review.group_totals
        }
        def _group_order(entry: tuple[tuple[str, str], list[tuple[int, LastingSyncReviewRow]]]) -> int:
            category, effect = entry[0]
            if category == "attention":
                return 0
            if category == "safe" and effect != "No change":
                return 1
            if category == "skipped":
                return 2
            if category == "managed placement":
                return 3
            if category == "safe":
                return 4
            return 5

        for (category, effect), members in sorted(groups.items(), key=_group_order):
            # A plan orders its actions by binding id -- a digest -- so a
            # vault's forty-five Archive files arrive shuffled among the other
            # folders and no run is uniform. Path order both collapses them
            # and is the order the user reads a folder in.
            members.sort(key=lambda member: (member[1].relative_path, member[0]))
            yield Static(
                group_heading(
                    "Skipped" if category == "skipped" else effect,
                    rendered=len(members),
                    total=totals.get((category, effect), len(members)),
                ),
                classes="library-notes-sync-review-group-heading notes-sync-review-group-heading destination-section",
                markup=False,
            )
            for run in uniform_runs(tuple(members), key=self._run_key):
                # task-32625 AC#3, fix round 1: this branch briefly collapsed
                # EVERY skipped run to one folder line whatever its length,
                # which did not close the granularity disagreement -- it
                # inverted it under eight files, where Import once still names
                # them (review F1, proven by composing both canvases from the
                # same four-file `.trash` fixture). Both paths use one rule
                # now: same `UNIFORM_RUN_MIN`, same folder-keyed run, so a
                # skip reads the same way on both screens at every length.
                if len(run) < UNIFORM_RUN_MIN or category not in {"safe", "skipped"}:
                    for index, row in run:
                        yield from self._compose_review_row(index, row)
                    continue
                with run_disclosure(
                    self._run_summary(run),
                    dom_token=str(run[0][0]),
                    id_prefix="notes-sync-run",
                    classes="library-notes-sync-run notes-sync-run",
                ):
                    for index, row in run:
                        yield from self._compose_review_row(index, row)

    @staticmethod
    def _run_key(member: tuple[int, LastingSyncReviewRow]) -> tuple[str, ...]:
        _, row = member
        return (
            PurePosixPath(row.relative_path).parent.as_posix(),
            row.category,
            row.effect,
            row.destination,
        )

    @staticmethod
    def _run_summary(run: tuple[tuple[int, LastingSyncReviewRow], ...]) -> str:
        _, first = run[0]
        folder = PurePosixPath(first.relative_path).parent.as_posix()
        where = bounded_row_name(folder) if folder != "." else "top level"
        count = f"{len(run)} file" if len(run) == 1 else f"{len(run)} files"
        return review_row_line(where, count, first.effect, first.destination)

    @staticmethod
    def _review_row_line(row: LastingSyncReviewRow) -> str:
        path = row.relative_path or row.conflict_relative_path
        name = bounded_row_name(path) if path else ""
        if row.reason == "nested_unsafe_name":
            # `visible_sync_path` names the bad character; a cut may hide it.
            mark = re.search(r"<U\+[0-9A-F]{4,6}>", path)
            if mark and mark[0] not in name:
                suffix = f" ({mark[0]})"
                name = f"{bounded_row_name(path, reserve=len(suffix))}{suffix}"
        return review_row_line(
            name,
            row.effect,
            row.destination,
        )

    def _compose_review_row(
        self, index: int, row: LastingSyncReviewRow
    ) -> ComposeResult:
        # task-32625 AC#2: the row's `margin: 0 0 1 0` separates its LINE
        # from the body under it. A safe row has no body. The scoped plain
        # class stays in the Library split beside the base row, so its more
        # specific token rule wins without an inline visual assignment.
        plain = not (row.conflict_eligible or row.choices)
        comparison = self.snapshot.comparison
        expanded = comparison is not None and comparison.binding_id == row.item_id
        review_row = Vertical(
            id=f"notes-sync-review-row-{index}",
            classes="library-notes-sync-review-row"
            + (" -plain library-notes-sync-review-plain" if plain else "")
            + (" library-notes-has-open-comparison" if expanded else ""),
        )
        with review_row:
            yield Static(
                self._review_row_line(row),
                classes="library-notes-sync-review-line notes-sync-review-line",
                markup=False,
            )
            yield from self._compose_review_row_body(index, row)

    def _compose_review_row_body(
        self, index: int, row: LastingSyncReviewRow
    ) -> ComposeResult:
        comparison = self.snapshot.comparison
        shown_comparison = (
            comparison
            if comparison is not None and comparison.binding_id == row.item_id
            else None
        )
        expanded = shown_comparison is not None
        if row.conflict_eligible:
            yield Static(
                row.conflict_title,
                id=f"notes-sync-conflict-title-{index}",
                classes="library-notes-sync-conflict-title notes-sync-conflict-title",
                markup=False,
            )
            yield ReviewActionButton(
                "View comparison",
                review_root_id=self.snapshot.review.root_id,
                review_observation_token=self.snapshot.review.observation_token,
                name=row.item_id,
                id=f"notes-sync-conflict-view-{index}",
                classes="library-canvas-action notes-sync-conflict-view",
                compact=True,
            )
        choices_panel = Vertical(
            id=f"notes-sync-conflict-choices-{index}",
            classes="library-notes-sync-conflict-choices",
        )
        # task-32625 AC#2: this panel is empty for every safe row, and its
        # `min-height: 1` still charged the page a row for it -- one of the
        # three a one-line safe row cost (A cap 49). Shown only when it has
        # something in it.
        choices_panel.display = not expanded and (
            row.conflict_eligible or bool(row.choices)
        )
        with choices_panel:
            if row.conflict_eligible:
                yield Static(
                    row.selected_label or "No choice selected.",
                    id=f"notes-sync-conflict-selected-{index}",
                    classes="notes-sync-conflict-selected",
                    markup=False,
                )
                with Vertical(classes="library-notes-sync-attention-actions"):
                    ordered_choices = sorted(
                        row.choices, key=lambda choice: choice != "Keep both"
                    )
                    for choice in ordered_choices:
                        selected = _CHOICE_LABELS.get(row.selected_choice) == choice
                        effect = _CHOICE_EFFECTS[choice]
                        yield ConflictChoiceButton(
                            f"✓ {choice}" if selected else choice,
                            review_root_id=self.snapshot.review.root_id,
                            review_observation_token=(
                                self.snapshot.review.observation_token
                            ),
                            name=row.item_id,
                            id=(f"notes-sync-conflict-{index}-{_CHOICE_SLUGS[choice]}"),
                            classes=(
                                "library-canvas-action notes-sync-conflict-choice"
                                + (" is-selected" if selected else "")
                            ),
                            compact=True,
                            tooltip=effect,
                        )
                        yield Static(
                            (
                                "preserve an unbound note copy\n"
                                "then update the bound note."
                                if choice == "Keep both"
                                else effect
                            ),
                            id=(
                                f"notes-sync-conflict-effect-{index}-"
                                f"{_CHOICE_SLUGS[choice]}"
                            ),
                            classes="notes-sync-conflict-effect",
                            markup=False,
                        )
            elif row.choices:
                unavailable = (
                    "Resolution unavailable for this item. No changes can be staged."
                )
                yield Static(
                    unavailable,
                    classes="library-disabled-reason",
                    markup=False,
                )
                with Vertical(classes="library-notes-sync-attention-actions"):
                    for choice_index, choice in enumerate(row.choices):
                        yield Button(
                            f"○ {choice}",
                            name=row.item_id,
                            id=f"notes-sync-attention-{index}-{choice_index}",
                            classes="library-canvas-action",
                            compact=True,
                            disabled=True,
                            tooltip=unavailable,
                        )

        if row.conflict_eligible:
            comparison_panel = Vertical(
                id=f"notes-sync-comparison-{index}",
                classes="library-notes-sync-comparison",
            )
            comparison_panel.display = expanded
            with comparison_panel:
                yield Static(
                    (
                        self._comparison_summary(shown_comparison)
                        if shown_comparison is not None
                        else "Comparison"
                    ),
                    id=f"notes-sync-comparison-summary-{index}",
                    classes="destination-purpose",
                    markup=False,
                )
                yield TextArea(
                    shown_comparison.diff if shown_comparison is not None else "",
                    language=None,
                    soft_wrap=False,
                    read_only=True,
                    show_cursor=False,
                    id=f"notes-sync-comparison-diff-{index}",
                    classes="library-notes-sync-comparison-diff notes-sync-comparison-diff",
                )
                yield ReviewActionButton(
                    "Return to choices",
                    review_root_id=self.snapshot.review.root_id,
                    review_observation_token=self.snapshot.review.observation_token,
                    name=row.item_id,
                    id=f"notes-sync-comparison-return-{index}",
                    classes="library-canvas-action",
                    compact=True,
                )

    @staticmethod
    def _comparison_summary(comparison: ConflictComparison | None) -> str:
        if comparison is None:
            return "Comparison"
        omitted = (
            " · Diff omitted because an input exceeds the display limit."
            if comparison.input_elided
            else ""
        )
        clipped = (
            " · Diff shortened to the display limit."
            if comparison.output_elided
            else ""
        )
        # TASK-34000.30 (N-35, AC#4): both times in one local minute form, the
        # newer side marked -- was a raw ISO string beside a nanosecond count.
        note_time, file_time = comparison_time_lines(comparison)
        return (
            f"{comparison.note_title} · {comparison.relative_path}\n"
            f"Note v{comparison.note_version}, {note_time} · "
            f"{comparison.note_line_count} lines/{comparison.note_character_count} chars\n"
            f"File {file_time} · "
            f"{comparison.file_line_count} lines/{comparison.file_character_count} chars"
            f"{omitted}{clipped}"
        )

    def _root_id(self) -> str:
        return self.snapshot.review.root_id or self.snapshot.history.root_id

    def _compose_receipts(self) -> ComposeResult:
        if self.snapshot.receipts_unavailable:
            yield Static(
                "Per-change receipts aren't available here. Open Resolution history.",
                classes="library-disabled-reason",
                markup=False,
            )
        for index, receipt in enumerate(self.snapshot.receipts):
            with Vertical(
                id=f"notes-sync-receipt-{index}",
                classes="library-notes-sync-receipt",
            ):
                yield Static(
                    f"Resolved · {receipt.item_label}",
                    classes="destination-section",
                    markup=False,
                )
                yield Static(
                    f"Choice: {_CHOICE_LABELS[receipt.choice]} · State: {receipt.state}",
                    markup=False,
                )
                with Horizontal(classes="ds-toolbar notes-sync-receipt-actions"):
                    if receipt.undo_available:
                        yield ReviewActionButton(
                            "Undo",
                            review_root_id=self.snapshot.review.root_id,
                            review_observation_token=self.snapshot.review.observation_token,
                            name=receipt.operation_id,
                            id=f"notes-sync-receipt-undo-{index}",
                            classes="library-canvas-action",
                            compact=True,
                        )
                    else:
                        yield ReviewActionButton(
                            self._undo_label(receipt.undo_reason, receipt.state),
                            review_root_id=self.snapshot.review.root_id,
                            review_observation_token=self.snapshot.review.observation_token,
                            name=receipt.operation_id,
                            id=f"notes-sync-receipt-undo-{index}",
                            classes="library-canvas-action",
                            compact=True,
                            disabled=True,
                            tooltip=receipt.undo_reason or "Undo unavailable",
                        )
                    yield ReviewActionButton(
                        "Dismiss",
                        review_root_id=self.snapshot.review.root_id,
                        review_observation_token=self.snapshot.review.observation_token,
                        name=receipt.operation_id,
                        id=f"notes-sync-receipt-dismiss-{index}",
                        classes="library-canvas-action",
                        compact=True,
                    )

    @staticmethod
    def _undo_label(reason: str | None, state: str) -> str:
        normalized = f"{reason or ''} {state}".casefold().replace("_", " ")
        if "undone" in normalized:
            return "Undone"
        if "expired" in normalized:
            return "Undo expired"
        if "changed since" in normalized:
            return "Changed since resolution"
        return reason or "Undo unavailable"

    def _compose_history(self) -> ComposeResult:
        history = self.snapshot.history
        yield Static("Resolution history", classes="destination-section", markup=False)
        yield Static(
            "Scroll history for more entries; paging controls stay below.",
            id="notes-sync-history-scroll-cue",
            classes="library-disabled-reason",
            markup=False,
        )
        if history.unavailable:
            yield Static(
                "Resolution history is unavailable. Try again.",
                classes="library-disabled-reason",
                markup=False,
            )
        elif not history.rows:
            yield Static(
                "No conflict resolutions are recorded for this sync folder.",
                classes="destination-purpose",
                markup=False,
            )
        for index, row in enumerate(history.rows):
            yield from self._compose_history_row(index, row)

    def _compose_history_actions(self) -> ComposeResult:
        history = self.snapshot.history
        yield Static(
            f"Page {history.page}",
            id="notes-sync-history-page",
            classes="notes-sync-history-page",
            markup=False,
        )
        yield ReviewActionButton(
            "Previous",
            review_root_id=history.root_id,
            review_observation_token=self.snapshot.review.observation_token,
            rendered_page=history.page,
            name=history.root_id,
            id="notes-sync-history-previous",
            classes="library-canvas-action",
            compact=True,
            disabled=history.page <= 1,
        )
        yield ReviewActionButton(
            "Next",
            review_root_id=history.root_id,
            review_observation_token=self.snapshot.review.observation_token,
            rendered_page=history.page,
            name=history.root_id,
            id="notes-sync-history-next",
            classes="library-canvas-action",
            compact=True,
            disabled=not history.has_next,
        )
        yield ReviewActionButton(
            "Return",
            review_root_id=history.root_id,
            review_observation_token=self.snapshot.review.observation_token,
            rendered_page=history.page,
            id="notes-sync-history-return",
            classes="library-canvas-action",
            compact=True,
        )

    def _compose_history_row(
        self, index: int, row: LastingSyncHistoryRow
    ) -> ComposeResult:
        history = self.snapshot.history
        with Vertical(
            id=f"notes-sync-history-row-{index}",
            classes="library-notes-sync-history-row",
        ):
            yield Static(row.item_label, classes="destination-section", markup=False)
            # TASK-34000.30 (N-35): the same local minute form as Receipts --
            # was the stored ISO-8601 text as it is.
            when = parse_sync_timestamp(row.completed_at or row.updated_at)
            yield Static(
                f"{_CHOICE_LABELS[row.choice]} · "
                f"{local_minute_label(when) if when is not None else 'time unknown'} · "
                f"{row.state}",
                markup=False,
            )
            if row.undo_available:
                yield ReviewActionButton(
                    "Undo",
                    review_root_id=history.root_id,
                    review_observation_token=self.snapshot.review.observation_token,
                    rendered_page=history.page,
                    name=row.operation_id,
                    id=f"notes-sync-history-undo-{index}",
                    classes="library-canvas-action",
                    compact=True,
                )
            else:
                yield Static(
                    self._undo_label(row.undo_reason, row.state),
                    classes="library-disabled-reason",
                    markup=False,
                )

    def _compose_pinned_actions(self) -> ComposeResult:
        phase = self.snapshot.phase
        if phase == "choose":
            yield Button(
                self.snapshot.back_label,
                id="notes-sync-back",
                classes="library-canvas-action",
                compact=True,
            )
        elif phase == "configure":
            setup = self.snapshot.setup
            yield Button(
                "Check changes" if setup.can_check else "○ Check changes",
                id="notes-sync-check",
                classes="library-canvas-action",
                compact=True,
                disabled=not setup.can_check,
                tooltip=setup.validation_message or None,
            )
            yield Button(
                # task-32624: was a bare "Back" -- the one spelling left
                # unconverted when task-32553 unified every other back
                # control on this canvas (and the app) to back_cue_label(); the
                # snapshot carries its words (TASK-34000.40: back_label).
                self.snapshot.back_label,
                id="notes-sync-back",
                classes="library-canvas-action",
                compact=True,
            )
        elif phase in {"checking", "activating"}:
            yield Static(
                "Wait for the current step to finish.",
                id="notes-sync-wait-status",
                classes="library-disabled-reason",
                markup=False,
            )
        elif phase == "review":
            if self.snapshot.review.stale:
                yield ReviewActionButton(
                    "Check again",
                    review_root_id=self.snapshot.review.root_id,
                    review_observation_token=self.snapshot.review.observation_token,
                    review_source=self.snapshot.review.source,
                    id="notes-sync-check-again",
                    classes="library-canvas-action",
                    compact=True,
                )
            else:
                if self.snapshot.review.activation:
                    yield ReviewActionButton(
                        "Activate sync folder",
                        review_root_id=self.snapshot.review.root_id,
                        review_observation_token=self.snapshot.review.observation_token,
                        id="notes-sync-activate",
                        classes="library-canvas-action",
                        compact=True,
                        disabled=not self.snapshot.review.can_activate,
                        # TASK-34000.16 fix round 1 (I-2): a migrated candidate
                        # the walk could not read holds Activate; the tooltip
                        # names the file and the fix. Fix round 2 (R2-1): the
                        # file name is the USER'S and a tooltip is Rich markup
                        # -- `x[/]y.md` raised MarkupError from the tooltip
                        # timer and crashed the app, `[draft] plan.md` painted
                        # " plan.md". Escaped here, at the tooltip site only:
                        # the same lines feed the markup=False status line,
                        # which must not show backslashes (TASK-1513 rule).
                        tooltip=(
                            escape_markup(
                                migration_activation_blocked_line(
                                    self.snapshot.review.activation_blockers
                                )
                            )
                            if self.snapshot.review.activation_blockers
                            else None
                        ),
                    )
                else:
                    apply_disabled = not self.snapshot.review.can_apply
                    yield ReviewActionButton(
                        library_disabled_action_label("Apply reviewed", apply_disabled),
                        review_root_id=self.snapshot.review.root_id,
                        review_observation_token=(
                            self.snapshot.review.observation_token
                        ),
                        id="notes-sync-apply",
                        classes="library-canvas-action",
                        compact=True,
                        disabled=apply_disabled,
                        tooltip=self._apply_tooltip(),
                    )
            root_id = self._root_id()
            if root_id:
                history_reachable = self.snapshot.review.history_reachable
                yield ReviewActionButton(
                    library_disabled_action_label(
                        "Resolution history", not history_reachable
                    ),
                    review_root_id=root_id,
                    review_observation_token=self.snapshot.review.observation_token,
                    name=root_id,
                    id="notes-sync-history-open",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=not history_reachable,
                    tooltip=(
                        None
                        if history_reachable
                        else "Resolution history starts after this root is activated."
                    ),
                )
            yield Button(
                # task-32624: was a bare "Back" -- the one spelling left
                # unconverted when task-32553 unified every other back
                # control on this canvas (and the app) to back_cue_label(); the
                # snapshot carries its words (TASK-34000.40: back_label).
                self.snapshot.back_label,
                id="notes-sync-back",
                classes="library-canvas-action",
                compact=True,
            )
        elif phase == "receipt":
            root_id = self._root_id()
            if root_id:
                history_reachable = self.snapshot.review.history_reachable
                yield ReviewActionButton(
                    library_disabled_action_label(
                        "Resolution history", not history_reachable
                    ),
                    review_root_id=root_id,
                    review_observation_token=self.snapshot.review.observation_token,
                    name=root_id,
                    id="notes-sync-history-open",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=not history_reachable,
                    tooltip=(
                        None
                        if history_reachable
                        else "Resolution history starts after this root is activated."
                    ),
                )
            # TASK-34000.17 AC#4: the receipt had no route onward -- Resolution
            # history is disabled after a setup activation, so the only control
            # was ‹ Notes, and a second folder meant finding the toolbar again.
            # The toolbar's own label, so one name for one place.
            # TASK-34000.40 fix round 1 (review R0 M-1): a review opened from
            # Manage sync folders already goes back there ("‹ Sync folders"),
            # so the receipt does not offer a second door to the same place.
            if self.snapshot.back_label != LASTING_SYNC_BACK_TO_ROOTS_LABEL:
                yield Button(
                    "Manage sync folders",
                    id="notes-sync-manage-roots",
                    classes="library-canvas-action",
                    compact=True,
                )
            yield Button(
                self.snapshot.back_label,
                id="notes-sync-back",
                classes="library-canvas-action",
                compact=True,
            )
        elif phase == "history":
            yield from self._compose_history_actions()
            # TASK-34000.17 AC#3: Previous/Next/Return alone left this page
            # without the way back every other settled page offers.
            yield Button(
                self.snapshot.back_label,
                id="notes-sync-back",
                classes="library-canvas-action",
                compact=True,
            )
        else:
            # TASK-34000.17 AC#3/AC#5: the chooser bar, for ``roots`` and any
            # phase this chain does not name -- never a page without ‹ Notes.
            yield Button(
                self.snapshot.back_label,
                id="notes-sync-back",
                classes="library-canvas-action",
                compact=True,
            )

    def _apply_tooltip(self) -> str | None:
        blocker = self.snapshot.review.apply_blocker
        return {
            LastingSyncApplyBlocker.NONE: None,
            LastingSyncApplyBlocker.NOTHING_SELECTED: (
                "Choose a mutating conflict resolution or review a safe action."
            ),
            LastingSyncApplyBlocker.STALE_REVIEW: "Check again before applying.",
            LastingSyncApplyBlocker.ACTIVATION_REVIEW: (
                "Use Activate sync folder for this setup review."
            ),
            LastingSyncApplyBlocker.DELETION_REVIEW: (
                "Deletion review is unavailable in this release."
            ),
            LastingSyncApplyBlocker.MANAGED_PLACEMENT: (
                "Managed placement review is unavailable in this release."
            ),
            LastingSyncApplyBlocker.ROOT_OR_CAPABILITY: (
                "Resolve the root or capability blocker before applying."
            ),
            LastingSyncApplyBlocker.UNSUPPORTED_ATTENTION: (
                "This attention item cannot be resolved here."
            ),
        }[blocker]

    def sync_state(self, snapshot: LibraryNotesLastingSyncSnapshot) -> None:
        """Apply a snapshot while retaining live fields in the same form mode."""

        previous_phase = self.snapshot.phase
        previous_snapshot = self.snapshot
        if self.is_mounted and snapshot == previous_snapshot:
            return
        self.snapshot = snapshot
        if (
            previous_phase == snapshot.phase == "configure"
            # task-32535: this fast path patches the form's fields in place so
            # a snapshot cannot eat what the user is typing. It can only do
            # that while the form's SHAPE is unchanged -- the Obsidian row
            # exists for a vault and not for a plain folder, so a pick that
            # flips that answer has to rebuild.
            and previous_snapshot.setup.obsidian_vault
            == snapshot.setup.obsidian_vault
            # TASK-34000.40: the fast paths patch fields, never the back
            # control; a new route's words need the rebuild.
            and previous_snapshot.back_label == snapshot.back_label
        ):
            status = self.query("#notes-sync-status")
            if status:
                status.first(Static).update(snapshot.status_line)
            check = self.query("#notes-sync-check")
            if check:
                button = check.first(Button)
                button.disabled = not snapshot.setup.can_check
                button.label = (
                    "Check changes" if snapshot.setup.can_check else "○ Check changes"
                )
                button.tooltip = snapshot.setup.validation_message or None
            validation = self.query("#notes-sync-validation")
            if validation:
                validation.first(Static).update(snapshot.setup.validation_message)
            folder = self.query("#notes-sync-folder-summary")
            if folder:
                folder.first(Static).update(
                    elide_path_middle(snapshot.setup.folder)
                    if snapshot.setup.folder
                    else "No folder selected"
                )
            server = self.query("#notes-sync-server-disabled-reason")
            if server:
                server.first(Static).update(snapshot.setup.server_disabled_reason)
            for value, label in (
                ("bidirectional", "⇄ Both ways"),
                ("folder_to_notes", "→ Folder to Notes"),
                ("notes_to_folder", "← Notes to folder"),
            ):
                controls = self.query(
                    f"#notes-sync-direction-{value.replace('_', '-')}"
                )
                if controls:
                    controls.first(Button).label = (
                        f"✓ {label}" if snapshot.setup.direction == value else label
                    )
            self.call_after_refresh(self.sync_fold_hint)
            return
        if (
            previous_phase == snapshot.phase == "review"
            and previous_snapshot.review.root_id == snapshot.review.root_id
            and previous_snapshot.review.observation_token
            == snapshot.review.observation_token
            and previous_snapshot.review.stale == snapshot.review.stale
            and previous_snapshot.review.page == snapshot.review.page
            and tuple(row.item_id for row in previous_snapshot.review.rows)
            == tuple(row.item_id for row in snapshot.review.rows)
            and previous_snapshot.receipts == snapshot.receipts
            and previous_snapshot.receipts_unavailable == snapshot.receipts_unavailable
            and previous_snapshot.back_label == snapshot.back_label
        ):
            self._sync_review(snapshot, previous_snapshot)
            return
        if snapshot == previous_snapshot:
            # TASK-49587: no rebuild with nothing new, like the import canvas
            # (TASK-46511). A reload of the Notes list syncs this page too, and
            # it took focus off its control, and the button from under a click.
            self._schedule_conflict_focus_request()
            return
        focused_before = None
        if self.is_attached:
            try:
                focused_before = self.screen.focused
            except (ScreenStackError, NoMatches, QueryError):
                focused_before = None
        restore_phase_focus = (
            previous_phase != snapshot.phase
            or focused_before is self
            or (focused_before is not None and self in focused_before.ancestors)
            or (
                focused_before is not None
                and focused_before.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            )
        ) and self._focus_owned_by_canvas_or_stranded(focused_before)
        self.set_class(
            snapshot.phase == "review" and snapshot.comparison is not None,
            "library-notes-has-comparison",
        )
        self.refresh(recompose=True)
        self._schedule_conflict_focus_request()
        if (
            restore_phase_focus
            and self.is_attached
            and self._current_conflict_focus_request() is None
        ):
            target_phase = snapshot.phase
            self.queue_default_after_recompose(
                lambda: self._focus_after_phase_transition(target_phase)
            )

    def _focus_owned_by_canvas_or_stranded(
        self, focused: Widget | None, *, include_hidden_choices: Widget | None = None
    ) -> bool:
        """Whether focus belongs to this canvas or is stranded on None/a grip."""
        if focused is None or not focused.is_attached:
            return True
        if focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS):
            return True
        if focused is self or self in focused.ancestors:
            return True
        if include_hidden_choices is not None and (
            focused is include_hidden_choices
            or include_hidden_choices in focused.ancestors
        ):
            return True
        return False

    def _focus_after_phase_transition(self, expected_phase: str) -> None:
        """Focus the new phase's primary control without stealing external focus."""
        if not self.is_attached or not self.is_mounted or self.snapshot.phase != expected_phase:
            return
        if self._current_conflict_focus_request() is not None:
            return
        try:
            focused = self.screen.focused
        except (ScreenStackError, NoMatches, QueryError):
            return
        if (
            focused is not None
            and focused.is_attached
            and not focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            and not (self in focused.ancestors and focused.disabled)
        ):
            return
        self.focus_first_safe_control()

    def _focus_comparison_return(self, binding_id: str, index: int) -> None:
        """Focus the comparison return control when View did not already own focus."""
        if not self.is_attached or not self.is_mounted:
            return
        comparison = self.snapshot.comparison
        if comparison is None or comparison.binding_id != binding_id:
            return
        try:
            screen = self.screen
        except (ScreenStackError, NoMatches, QueryError):
            return
        focused = screen.focused
        focused_hidden = focused is not None and any(
            not node.display
            for node in (focused, *focused.ancestors)
            if node is self or self in node.ancestors
        )
        if (
            focused is not None
            and focused.is_attached
            and not focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            and not focused_hidden
        ):
            return
        try:
            returned = self.query_one(
                f"#notes-sync-comparison-return-{index}", Button
            )
        except NoMatches:
            return
        if returned.display and not returned.disabled:
            screen.set_focus(returned)

    def _sync_review(
        self,
        snapshot: LibraryNotesLastingSyncSnapshot,
        previous_snapshot: LibraryNotesLastingSyncSnapshot,
    ) -> None:
        self.set_class(snapshot.comparison is not None, "library-notes-has-comparison")
        authority = self.query("#notes-sync-authority")
        if authority:
            authority.first(Static).update(self._authority_heading())
        status = self.query("#notes-sync-status")
        if status:
            status.first(Static).update(snapshot.status_line)
        summary = self.query("#notes-sync-review-summary")
        if summary:
            summary.first(Static).update(self._review_summary_text(snapshot.review))
        apply = self.query("#notes-sync-apply")
        if apply:
            apply_button = apply.first(Button)
            apply_disabled = not snapshot.review.can_apply
            apply_button.disabled = apply_disabled
            apply_button.label = library_disabled_action_label(
                "Apply reviewed", apply_disabled
            )
            apply_button.tooltip = self._apply_tooltip()
        apply_reason_line = self.query("#notes-sync-apply-disabled-reason")
        if apply_reason_line:
            apply_reason_widget = apply_reason_line.first(Static)
            new_apply_reason = self._apply_disabled_reason()
            apply_reason_widget.update(new_apply_reason)
            apply_reason_widget.display = bool(new_apply_reason)
        history = self.query("#notes-sync-history-open")
        if history:
            history_button = history.first(Button)
            history_reachable = snapshot.review.history_reachable
            history_button.disabled = not history_reachable
            history_button.label = (
                "Resolution history" if history_reachable else "○ Resolution history"
            )
            history_button.tooltip = (
                None
                if history_reachable
                else "Resolution history starts after this root is activated."
            )
        # task-32610: the in-place review update above already recomputed
        # the button's own label/tooltip -- it never touched the visible
        # `.library-disabled-reason` line, which then stuck on its
        # pre-activation text (a disabled control with a stale reason on
        # screen). This fast path only runs when root_id is unchanged
        # from the previous snapshot (the guard above in sync_state), so
        # the Static was already composed at whatever full recompose
        # first gave this root a non-empty root_id; it is never absent
        # here.
        reason_line = self.query("#notes-sync-history-disabled-reason")
        if reason_line:
            reason_widget = reason_line.first(Static)
            new_reason = self._history_disabled_reason()
            reason_widget.update(new_reason)
            reason_widget.display = bool(new_reason)
        self.call_after_refresh(self.sync_fold_hint)

        comparison = snapshot.comparison
        for index, row in enumerate(snapshot.review.rows):
            if not row.conflict_eligible:
                continue
            selected_label = _CHOICE_LABELS.get(row.selected_choice)
            for choice in row.choices:
                slug = _CHOICE_SLUGS[choice]
                button = self.query_one(f"#notes-sync-conflict-{index}-{slug}", Button)
                selected = choice == selected_label
                button.label = f"✓ {choice}" if selected else choice
                button.set_class(selected, "is-selected")
            selected = self.query_one(f"#notes-sync-conflict-selected-{index}", Static)
            selected.update(row.selected_label or "No choice selected.")

            expanded = comparison is not None and comparison.binding_id == row.item_id
            was_expanded = (
                previous_snapshot.comparison is not None
                and previous_snapshot.comparison.binding_id == row.item_id
            )
            view = self.query_one(f"#notes-sync-conflict-view-{index}", Button)
            move_focus = expanded and self.screen.focused is view
            choices = self.query_one(f"#notes-sync-conflict-choices-{index}")
            comparison_panel = self.query_one(f"#notes-sync-comparison-{index}")
            review_row = self.query(f"#notes-sync-review-row-{index}")
            if review_row:
                review_row.first().set_class(
                    expanded, "library-notes-has-open-comparison"
                )
            choices.display = not expanded
            comparison_panel.display = expanded
            if comparison is not None and expanded:
                self.query_one(
                    f"#notes-sync-comparison-summary-{index}", Static
                ).update(self._comparison_summary(comparison))
                diff = self.query_one(f"#notes-sync-comparison-diff-{index}", TextArea)
                diff.load_text(comparison.diff)
                if move_focus:
                    self.call_after_refresh(
                        self._focus_published_comparison,
                        row.item_id,
                        view,
                        diff,
                    )
                elif not was_expanded and self._focus_owned_by_canvas_or_stranded(
                    self.screen.focused, include_hidden_choices=choices
                ):
                    self.call_after_refresh(
                        self._focus_comparison_return,
                        row.item_id,
                        index,
                    )
        self._schedule_conflict_focus_request()

    def _focus_published_comparison(
        self,
        binding_id: str,
        view: Button,
        diff: TextArea,
    ) -> None:
        """Focus a published diff only while its exact View still owns focus."""

        if not self.is_mounted or self.screen.focused is not view:
            return
        comparison = self.snapshot.comparison
        if comparison is None or comparison.binding_id != binding_id:
            return
        views = tuple(self.query(".notes-sync-conflict-view"))
        diffs = tuple(self.query(".notes-sync-comparison-diff"))
        if (
            view not in views
            or view.name != binding_id
            or diff not in diffs
            or not diff.display
        ):
            return
        self.screen.set_focus(diff)

    def _current_conflict_focus_request(self) -> tuple[str, str, str] | None:
        review = self.snapshot.review
        binding_id = self.snapshot.conflict_focus_binding_id
        if (
            self.snapshot.phase != "review"
            or not review.root_id
            or not review.observation_token
            or binding_id is None
        ):
            return None
        return review.root_id, review.observation_token, binding_id

    def _requested_conflict_view(self, request: tuple[str, str, str]) -> Button | None:
        if not self.is_mounted or self._current_conflict_focus_request() != request:
            return None
        binding_id = request[2]
        if not any(
            row.item_id == binding_id and row.conflict_eligible
            for row in self.snapshot.review.rows
        ):
            return None
        for view in self.query(".notes-sync-conflict-view"):
            if (
                isinstance(view, Button)
                and view.is_mounted
                and not view.disabled
                and view.name == binding_id
            ):
                return view
        return None

    def _schedule_conflict_focus_request(self) -> None:
        request = self._current_conflict_focus_request()
        if request is None:
            self._scheduled_conflict_focus_request = None
            return
        if request in {
            self._handled_conflict_focus_request,
            self._scheduled_conflict_focus_request,
        }:
            return
        self._scheduled_conflict_focus_request = request
        focused = self.screen.focused
        focused_in_canvas = focused is self or (
            focused is not None and self in focused.ancestors
        )
        self.call_after_refresh(
            self._defer_requested_conflict_focus,
            request,
            focused,
            focused_in_canvas,
        )

    def _defer_requested_conflict_focus(
        self,
        request: tuple[str, str, str],
        focused: Widget | None,
        focused_in_canvas: bool,
    ) -> None:
        self.call_after_refresh(
            self._focus_requested_conflict,
            request,
            focused,
            focused_in_canvas,
        )

    def _focus_requested_conflict(
        self,
        request: tuple[str, str, str],
        focused: Widget | None,
        focused_in_canvas: bool,
    ) -> None:
        """Honor one fresh focus request without stealing newer user focus."""

        view = self._requested_conflict_view(request)
        current_focus = self.screen.focused
        same_canvas_origin = (
            focused_in_canvas
            and focused is not None
            and focused.is_attached
            and current_focus is focused
        )
        no_initial_origin = focused is None and current_focus is None
        old_canvas_origin_lost_focus = (
            focused_in_canvas
            and focused is not None
            and not focused.is_attached
            and current_focus is None
        )
        if view is None or not (
            same_canvas_origin or no_initial_origin or old_canvas_origin_lost_focus
        ):
            return
        self.screen.set_focus(view)
        self._handled_conflict_focus_request = request

    def focus_first_safe_control(self) -> None:
        """Focus the primary actionable control for the current phase."""
        if not self.is_attached:
            return
        try:
            screen = self.screen
        except (ScreenStackError, NoMatches, QueryError):
            return
        phase = self.snapshot.phase
        if phase == "review":
            if self.snapshot.review.stale:
                target = self._first_focusable("#notes-sync-check-again")
            elif self.snapshot.comparison is not None:
                target = self._first_comparison_return_button()
            else:
                target = self._first_focusable(".notes-sync-conflict-choice")
                if target is None and self.snapshot.review.activation:
                    target = self._first_focusable("#notes-sync-activate")
                if target is None and not self.snapshot.review.activation:
                    target = self._first_focusable("#notes-sync-apply")
            if target is None:
                target = self._first_focusable("#notes-sync-back")
            if target is not None:
                screen.set_focus(target)
            return
        if phase == "receipt":
            target = (
                self._first_focusable("#notes-sync-manage-roots")
                or self._first_focusable("#notes-sync-back")
            )
            if target is not None:
                screen.set_focus(target)
            return
        selectors = {
            "choose": "#notes-add-import-once",
            "configure": "#notes-sync-display-name",
            # TASK-34000.17 AC#3: ``roots`` renders the chooser, so it focuses
            # what the chooser focuses; history lands on its own Return.
            "roots": "#notes-add-import-once",
            "history": "#notes-sync-history-return",
        }
        selector = selectors.get(phase)
        if selector is None:
            return
        target = self._first_focusable(selector)
        if target is not None:
            # Callers already run after mount/recompose. Complete that focus
            # handoff now rather than queueing it behind another app refresh.
            screen.set_focus(target)

    def _first_focusable(self, selector: str) -> Widget | None:
        """Return the first mounted, visible, enabled widget for ``selector``."""
        for widget in self.query(selector):
            if widget.is_mounted and widget.display and not widget.disabled:
                return widget
        return None

    def _first_comparison_return_button(self) -> Widget | None:
        """Return the Return-to-choices button for the expanded comparison."""
        comparison = self.snapshot.comparison
        if comparison is None:
            return None
        for index, row in enumerate(self.snapshot.review.rows):
            if row.conflict_eligible and row.item_id == comparison.binding_id:
                return self._first_focusable(
                    f"#notes-sync-comparison-return-{index}"
                )
        return None

    @on(Input.Changed)
    def _setup_changed(self, event: Input.Changed) -> None:
        fields = {
            "notes-sync-display-name": "display_name",
        }
        field = fields.get(event.input.id or "")
        if field:
            self.post_message(self.SetupChanged(field, event.value))

    @on(Checkbox.Changed)
    def _obsidian_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "notes-sync-obsidian":
            self.post_message(
                self.SetupChanged("obsidian_mode", "on" if event.value else "off")
            )

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "notes-add-import-once":
            self.post_message(self.RelationshipRequested("import_once"))
        elif button_id == "notes-add-keep-synced":
            self.post_message(self.RelationshipRequested("keep_synced"))
        elif button_id == "notes-sync-destination-local":
            self.post_message(self.SetupChanged("destination", "local"))
        elif button_id == "notes-sync-folder-choose":
            self.post_message(self.FolderRequested())
        elif button_id.startswith("notes-sync-direction-"):
            self.post_message(self.SetupChanged("direction", event.button.name or ""))
        elif button_id == "notes-sync-check":
            self.post_message(self.CheckRequested())
        elif button_id == "notes-sync-check-again":
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.CheckRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.review_source,
                )
            )
        elif button_id == "notes-sync-apply":
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.ApplyRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                )
            )
        elif button_id == "notes-sync-activate":
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.ActivateRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                )
            )
        elif button_id.startswith("notes-sync-conflict-view-"):
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.ViewRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.name or "",
                )
            )
        elif button_id.startswith("notes-sync-conflict-"):
            parts = button_id.removeprefix("notes-sync-conflict-").split("-", 1)
            if len(parts) != 2:
                return
            choice_slug = parts[1]
            choice = next(
                (label for label, slug in _CHOICE_SLUGS.items() if slug == choice_slug),
                None,
            )
            binding_id = event.button.name
            if (
                choice is None
                or not binding_id
                or not isinstance(event.button, ReviewActionButton)
            ):
                return
            try:
                validate_notes_sync_opaque_id(binding_id, field_name="binding_id")
            except (TypeError, ValueError):
                return
            self.post_message(
                self.ChoiceRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    binding_id,
                    choice,
                )
            )
        elif button_id.startswith("notes-sync-comparison-return-"):
            if not isinstance(event.button, ReviewActionButton):
                return
            binding_id = event.button.name or ""
            current_review = self.snapshot.review
            is_current = (
                event.button.review_root_id == current_review.root_id
                and event.button.review_observation_token
                == current_review.observation_token
                and self.snapshot.comparison is not None
                and self.snapshot.comparison.binding_id == binding_id
            )
            self.post_message(
                self.ReturnRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    binding_id,
                )
            )
            if not is_current:
                return
            index = int(button_id.rsplit("-", 1)[1])
            choices = self.query_one(f"#notes-sync-conflict-choices-{index}")
            comparison = self.query_one(f"#notes-sync-comparison-{index}")
            review_row = self.query(f"#notes-sync-review-row-{index}")
            if review_row:
                review_row.first().remove_class("library-notes-has-open-comparison")
            self.remove_class("library-notes-has-comparison")
            choices.display = True
            comparison.display = False
            self.screen.set_focus(
                self.query_one(f"#notes-sync-conflict-view-{index}", Button)
            )
            self.call_after_refresh(self.sync_fold_hint)
        elif button_id.startswith("notes-sync-receipt-undo-"):
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.UndoRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.name or "",
                    None,
                )
            )
        elif button_id.startswith("notes-sync-receipt-dismiss-"):
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.DismissRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.name or "",
                )
            )
        elif button_id.startswith("notes-sync-history-undo-"):
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.UndoRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.name or "",
                    event.button.rendered_page,
                )
            )
        elif button_id == "notes-sync-history-open":
            if not isinstance(event.button, ReviewActionButton):
                return
            self.post_message(
                self.HistoryRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                )
            )
        elif button_id in {"notes-sync-history-previous", "notes-sync-history-next"}:
            if not isinstance(event.button, ReviewActionButton):
                return
            delta = -1 if button_id.endswith("previous") else 1
            if event.button.rendered_page is None:
                return
            self.post_message(
                self.HistoryPageRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.rendered_page,
                    event.button.rendered_page + delta,
                )
            )
        elif button_id == "notes-sync-history-return":
            if (
                not isinstance(event.button, ReviewActionButton)
                or event.button.rendered_page is None
            ):
                return
            self.post_message(
                self.HistoryReturnRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.rendered_page,
                )
            )
        elif button_id in {"notes-sync-page-previous", "notes-sync-page-next"}:
            if (
                not isinstance(event.button, ReviewActionButton)
                or event.button.rendered_page is None
            ):
                return
            delta = -1 if button_id.endswith("previous") else 1
            self.post_message(
                self.PageRequested(
                    event.button.review_root_id,
                    event.button.review_observation_token,
                    event.button.rendered_page,
                    event.button.rendered_page + delta,
                )
            )
        elif button_id == "notes-sync-back":
            self.post_message(self.BackRequested())
        elif button_id == "notes-sync-manage-roots":
            self.post_message(self.ManageRootsRequested())


__all__ = ["LibraryNotesAddFromFilesCanvas"]
