"""Library prompts canvas: list mode (rows + filter + sort).

Structural template copy of ``library_notes_canvas.py``'s list-view
``compose`` -- prompts and notes diverge (two-part editor, no sync), so only
the list shape (header count line, filter Input, fixed-button
``ds-toolbar`` rows, row Buttons with escaped labels) is mirrored here.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from tldw_chatbook.Utils.input_validation import escape_markup
from textual import events, on
from textual.app import ComposeResult
from textual.css.query import NoMatches
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Static, TextArea

from tldw_chatbook.Library.library_prompts_state import (
    LibraryPromptDeleteReceipt,
    PromptBrowseResult,
    PromptEditorState,
    PromptHistoryState,
    PromptMembershipState,
    PromptsListState,
    coerce_prompt_editor_mode,
    definition_state_display_label,
    prompt_editor_meta_line,
)
from tldw_chatbook.Library.library_pager_state import (
    LibraryPagerDisplay,
    library_pager_layout,
)
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_EDITOR_SAVE_BUSY_COPY,
    LIBRARY_PROMPT_SAVE_BULK_PREVIEW_COPY,
    LIBRARY_PROMPT_SAVE_NOT_LOADED_COPY,
    library_choice_label,
    library_choice_tooltip,
    library_disabled_action_label,
)
from tldw_chatbook.Prompt_Management.prompt_batch_models import (
    PromptBatchDeleteResult,
)
from tldw_chatbook.Prompt_Management.prompt_variables import (
    escaped_variable_names,
    literal_brace_hint,
)
from tldw_chatbook.Widgets.Library.library_choice_strip import (
    compose_library_choice_strip,
)
from tldw_chatbook.UI.Library_Modules.prompt_history_region import (
    LibraryPromptHistoryRegion,
)
from tldw_chatbook.Widgets.prune_safe_select import PruneSafeSelect
from tldw_chatbook.Widgets.Prompts.prompt_block_editor import (
    UPDATE_ORIGINAL_UNAVAILABLE_COPY,
    PromptBlockEditor,
)
from tldw_chatbook.Widgets.Prompts.prompt_block_editor_state import (
    PromptBlockEditorState,
    add_block,
    update_block,
)
from tldw_chatbook.Widgets.Library.library_canvas_sync import (
    PostRecomposeCallback,
    library_row_button,
)

_SORT_LABELS = {"newest": "Newest", "name": "Name"}
_EMPTY_PROMPTS_COPY = "No prompts yet."
_EMPTY_PROMPTS_FILTER_COPY = "No prompts match your filter."
_EMPTY_PROMPT_LIBRARY_COPY = "No prompts yet. Create or import a prompt to begin."
_EMPTY_PROMPT_COLLECTION_COPY = (
    "This collection has no prompts. Choose another collection or add prompts."
)
# Task 8c U7: one-line dim hints under the System/User prompt labels,
# explaining the two-part prompt model to a new user.
_SYSTEM_PROMPT_HINT = "Instructions the model always follows."
_USER_PROMPT_HINT = "The message inserted into the composer."
_NOTHING_TO_SELECT = "Nothing here to select yet."
_SELECT_FIRST = "Select one or more items first."
_SELECTION_EMPTY_REASON = "Select one or more items to use bulk actions."
_PAGE_UNAVAILABLE = "Current page is unavailable."
_PAGE_UNAVAILABLE_REASON = (
    "Current page is unavailable; selected items remain available for Export or Delete."
)
_MUTATION_PROGRESS = "Updating selected items…"
_STALE_PAGE_ACTIONS = "List may be out of date. Retry or change the scope."
PROMPT_DISCARD_TOOLTIP_CLEAN = "No unsaved Prompt changes to discard."
PROMPT_DISCARD_TOOLTIP_DIRTY = "Return to the Prompt list without saving these changes."
PROMPT_DISCARD_TOOLTIP_BUSY = (
    "Prompt changes are still in progress. Try again when they finish."
)


def _compact_receipt_name(value: str, limit: int = 42) -> str:
    """Keep an untrusted artifact name literal and bounded in the action row."""
    normalized = " ".join(value.splitlines()).strip() or "Untitled"
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


from ..Prompts.prompt_mixin_editor import PromptMixinEditor


class LibraryPromptsListCanvas(PostRecomposeCallback, Vertical):
    """Render the Library prompts canvas: the list view, or the prompt editor.

    Attributes:
        state: List-view display state (rows, count, sort). ``None``
            renders nothing (mirrors ``LibraryNotesCanvas``'s guard for a
            not-yet-available list state). Only used when ``mode == "list"``.
        sort_mode: Current prompts sort mode key (``"newest"``/``"name"``),
            used to label the sort control.
        filter_value: Current prompts filter text, prefilled into the
            filter ``Input``.
        browse_result: Exact immutable service-backed page and request state.
            When omitted, the legacy ``state``-only rendering remains available
            to existing widget callers; the Library screen always supplies it.
        mode: ``"list"`` renders the prompts list; ``"editor"`` renders the
            in-canvas prompt editor for ``editor_state``.
        editor_state: The prompt to render in editor mode. Required when
            ``mode == "editor"``.
        conflict: When ``True`` (editor mode only), renders the save
            conflict banner -- a quiet explanatory line plus Save-as-new/
            Reload actions -- in place of the normal action row. Mirrors
            ``LibraryNotesCanvas.conflict``. ``editor_state`` must already
            reflect the user's kept text (never the stale server detail)
            when this is set.
        status: Save-outcome status text shown below the meta line (e.g.
            ``"Saved."`` or a name-conflict explanation), or ``""`` when
            idle. Not shown while ``conflict`` is set -- the conflict
            banner communicates the outcome instead.
        show_open_existing: Editor mode only. When ``True``, renders the
            "Open existing" action (Task 8b D3) directly under the status
            line -- shown only while ``status`` is the name-in-use outcome,
            giving that status copy's "...or open the existing prompt" a
            real affordance. Never shown together with ``conflict``.
        dirty: Editor mode only (Task 8c U6). Whether the open prompt has
            unsaved in-progress edits -- threaded into the meta line's
            trailing "Unsaved changes" marker via ``prompt_editor_meta_line``
            on this initial compose. Per-keystroke updates never recompose
            this widget at all (the screen updates ``#library-prompt-meta``
            in place instead -- see the prompts controller's
            ``_update_library_prompt_meta_static``); this
            constructor argument only matters for the handful of flows that
            already do a full recompose while dirty (initial load, Duplicate,
            conflict entry/resolution).
        write_in_flight: Editor mode only. Keeps Discard disabled while an
            admitted Prompt writer may still persist the working copy.
        import_open: List-view only. When ``True``, renders the inline
            Import row (a path ``Input`` for a file OR folder, plus
            Import/Cancel actions) below the Sort/Import…/Export… toolbar.
        import_path: The Import row's path ``Input`` prefilled value.
            Only meaningful while ``import_open`` is ``True``.
        import_status: Muted outcome line shown below the Import row
            (e.g. ``"2 imported · 1 skipped (duplicate name)"``), or
            ``""`` when idle/not yet run.
        identity_mismatch: Whether the selected Items identity differs from
            the last successfully loaded Work identity. The editor remains
            visible but read-only until the selection loads or is retried.
        detail_notice: Truthful selected-versus-loaded loading or failure copy.
        detail_retryable: Whether the current detail failure exposes Retry.
    """

    def __init__(
        self,
        state: PromptsListState | None = None,
        *,
        sort_mode: str = "newest",
        filter_value: str = "",
        browse_result: PromptBrowseResult | None = None,
        browse_loading: bool = False,
        pager: LibraryPagerDisplay | None = None,
        mode: str = "list",
        selected_prompt_id: int | None = None,
        editor_state: PromptEditorState | None = None,
        editor_mode: str = "basic",
        basic_unavailable_reason: str = "",
        conflict: bool = False,
        status: str = "",
        show_open_existing: bool = False,
        import_open: bool = False,
        import_path: str = "",
        import_status: str = "",
        mutation_status: str = "",
        dirty: bool = False,
        can_update_original: bool = False,
        include_starter_content: bool = False,
        history_state: PromptHistoryState | None = None,
        history_current_compatible: bool = True,
        collection_label: str = "All prompts",
        membership_state: PromptMembershipState | None = None,
        sort_choices_visible: bool = False,
        delete_receipt: LibraryPromptDeleteReceipt
        | PromptBatchDeleteResult
        | None = None,
        mutation_in_flight: bool = False,
        page_actions_disabled: bool = False,
        write_in_flight: bool = False,
        bulk_read_only: bool = False,
        bulk_included: bool | None = None,
        identity_mismatch: bool = False,
        detail_notice: str = "",
        detail_retryable: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # The Basic lane texts the {{name}} hint last scanned. One keystroke
        # reaches _sync_escape_hint up to three times; only new text rescans.
        self._escape_hint_lanes: tuple[str, str] | None = None
        self.state = state
        self.sort_mode = sort_mode
        self.sort_choices_visible = sort_choices_visible
        self.filter_value = filter_value
        self.browse_result = browse_result
        self.browse_loading = browse_loading
        self.pager = pager
        self.mode = mode
        self.selected_prompt_id = selected_prompt_id
        self.editor_state = editor_state
        self.editor_mode = coerce_prompt_editor_mode(editor_mode)
        self.basic_unavailable_reason = basic_unavailable_reason
        self.conflict = conflict
        self.status = status
        self.show_open_existing = show_open_existing
        self.import_open = import_open
        self.import_path = import_path
        self.import_status = import_status
        self.mutation_status = mutation_status
        self.dirty = dirty
        self.can_update_original = can_update_original
        self.include_starter_content = include_starter_content
        self.history_state = history_state
        self.history_current_compatible = history_current_compatible
        self.collection_label = collection_label
        self.membership_state = membership_state
        self.delete_receipt = delete_receipt
        self.mutation_in_flight = mutation_in_flight
        self.page_actions_disabled = page_actions_disabled
        self.write_in_flight = write_in_flight
        self.bulk_read_only = bulk_read_only
        self.bulk_included = bulk_included
        self.identity_mismatch = identity_mismatch
        self.detail_notice = detail_notice
        self.detail_retryable = detail_retryable
        self.more_actions_open = False
        self.add_class("w-fill")
        self.styles.min_width = 40

    def compose(self) -> ComposeResult:
        if self.mode == "loading":
            yield Static(
                self.detail_notice or "Loading prompt…",
                id="library-prompt-loading",
                classes="destination-purpose",
                markup=False,
            )
            if self.detail_retryable:
                yield Button(
                    "Retry",
                    id="library-prompt-detail-retry",
                    classes="library-canvas-action",
                    compact=True,
                )
            return
        if self.mode == "editor":
            yield from self._compose_editor()
            return
        yield from self._compose_list()

    def sync_state(
        self,
        *,
        state: PromptsListState | None,
        sort_mode: str,
        filter_value: str,
        browse_result: PromptBrowseResult | None,
        browse_loading: bool = False,
        pager: LibraryPagerDisplay | None,
        mode: str,
        editor_state: PromptEditorState | None,
        conflict: bool,
        status: str,
        show_open_existing: bool,
        import_open: bool,
        import_path: str,
        import_status: str,
        dirty: bool,
        can_update_original: bool,
        include_starter_content: bool,
        history_state: PromptHistoryState | None,
        history_current_compatible: bool,
        collection_label: str,
        membership_state: PromptMembershipState | None,
        sort_choices_visible: bool,
        page_actions_disabled: bool,
        mutation_status: str = "",
        delete_receipt: LibraryPromptDeleteReceipt
        | PromptBatchDeleteResult
        | None = None,
        editor_mode: str = "basic",
        basic_unavailable_reason: str = "",
        mutation_in_flight: bool = False,
        write_in_flight: bool = False,
        bulk_read_only: bool = False,
        bulk_included: bool | None = None,
        identity_mismatch: bool = False,
        detail_notice: str = "",
        detail_retryable: bool = False,
        selected_prompt_id: int | None = None,
    ) -> None:
        """Apply a complete prompt snapshot within the mounted canvas.

        Args:
            state: Prompt list snapshot, or ``None`` outside list mode.
            sort_mode: Active prompt sort identifier.
            filter_value: Current prompt filter text.
            browse_result: Paginated prompt browse result.
            pager: Controller-derived Prompt pager presentation.
            mode: Canvas surface to render.
            editor_state: Prompt editor snapshot.
            conflict: Whether the open prompt has an edit conflict.
            status: Current prompt editor status copy.
            show_open_existing: Whether to offer opening an existing prompt.
            import_open: Whether the prompt import form is expanded.
            import_path: Current prompt import path.
            import_status: Current prompt import outcome copy.
            dirty: Whether the prompt editor has unsaved changes.
            can_update_original: Whether save may update the original prompt.
            include_starter_content: Whether create mode uses starter content.
            history_state: Prompt version-history snapshot.
            history_current_compatible: Whether history matches the open prompt.
            collection_label: Collection membership label for the prompt.
            membership_state: Prompt collection-membership snapshot.
            sort_choices_visible: Whether the sort chooser is expanded.
            page_actions_disabled: Whether stale retained rows and bulk actions
                are read-only until an authoritative refresh succeeds.
            mutation_status: Current list mutation outcome copy.
            delete_receipt: Current single- or batch-delete receipt.
        """
        self.preserve_same_id_focus_after_recompose()
        self.state = state
        self.sort_mode = sort_mode
        self.filter_value = filter_value
        self.browse_result = browse_result
        self.browse_loading = browse_loading
        self.pager = pager
        self.mode = mode
        # `compose()` only builds #library-prompt-more-actions-region in
        # editor mode, so the flag must not outlive it: a recompose into list
        # mode used to leave it set, and the next Escape dereferenced a region
        # that was no longer there -- NoMatches into App._exception, i.e. the
        # app exited (TASK-32800.2). This is the controller's only state
        # funnel, so it is where the "open implies editor mode" invariant is
        # restored.
        if mode != "editor":
            self.more_actions_open = False
        self.selected_prompt_id = selected_prompt_id
        self.editor_state = editor_state
        self.editor_mode = coerce_prompt_editor_mode(editor_mode)
        self.basic_unavailable_reason = basic_unavailable_reason
        self.conflict = conflict
        self.status = status
        self.show_open_existing = show_open_existing
        self.import_open = import_open
        self.import_path = import_path
        self.import_status = import_status
        self.dirty = dirty
        self.can_update_original = can_update_original
        self.include_starter_content = include_starter_content
        self.history_state = history_state
        self.history_current_compatible = history_current_compatible
        self.collection_label = collection_label
        self.membership_state = membership_state
        self.sort_choices_visible = sort_choices_visible
        self.page_actions_disabled = page_actions_disabled
        self.mutation_status = mutation_status
        self.delete_receipt = delete_receipt
        self.mutation_in_flight = mutation_in_flight
        self.write_in_flight = write_in_flight
        self.bulk_read_only = bulk_read_only
        self.bulk_included = bulk_included
        self.identity_mismatch = identity_mismatch
        self.detail_notice = detail_notice
        self.detail_retryable = detail_retryable
        for button in self.query("#library-prompts-new-mixin"):
            button.disabled = True
        self.queue_default_after_recompose(self._sync_new_mixin_action)
        self.refresh(recompose=True)

    def on_mount(self) -> None:
        self._sync_new_mixin_action()

    def _sync_new_mixin_action(self) -> None:
        if getattr(self, "_recompose_required", False):
            return
        for button in self.query("#library-prompts-new-mixin"):
            button.disabled = self.mutation_in_flight or self.browse_loading

    def _show_lane_text(self, mode: str, *, is_mixin: bool) -> bool:
        """Show editable Basic lanes or a foreign artifact's read-only Advanced text."""
        return not is_mixin and (
            mode == "basic"
            or (
                mode == "advanced"
                and self.editor_state is not None
                and bool(self.editor_state.compatibility_reason)
            )
        )

    async def set_editor_mode(self, mode: str) -> None:
        """Switch mounted Prompt presentations without rebuilding either draft."""
        is_mixin = (
            self.editor_state is not None
            and self.editor_state.artifact_type == "mixin"
            and (
                self.editor_state.mixin_definition is not None
                or self.editor_state.mixin_draft is not None
            )
        )
        requested = coerce_prompt_editor_mode(mode)
        effective = (
            "advanced"
            if is_mixin or (requested == "basic" and self.basic_unavailable_reason)
            else requested
        )
        show_text = self._show_lane_text(effective, is_mixin=is_mixin)
        focused = self.app.focused
        basic_region = self.query_one("#library-prompt-basic-region")
        advanced_region = self.query_one("#library-prompt-advanced-region")
        advanced_extras = self.query_one("#library-prompt-advanced-extras")
        info_region = self.query_one("#library-prompt-info-region")
        focused_will_hide = bool(
            focused is not None
            and (
                (not show_text and basic_region in focused.ancestors_with_self)
                or (
                    requested == "basic"
                    and (
                        advanced_region in focused.ancestors_with_self
                        or info_region in focused.ancestors_with_self
                        or advanced_extras in focused.ancestors_with_self
                    )
                )
            )
        )
        if focused_will_hide:
            self.screen.set_focus(None)
        self.editor_mode = requested
        basic_region.display = show_text
        self.query_one("#library-prompt-advanced-region").display = (
            effective == "advanced" and not is_mixin
        )
        self.query_one("#library-prompt-info-region").display = effective == "info"
        self.query_one("#library-prompt-artifact-status").display = (
            effective == "advanced"
        )
        self.query_one("#library-prompt-keywords").display = effective == "advanced"
        self.query_one("#library-prompt-author").display = effective == "advanced"
        self.query_one("#library-prompt-author-label").display = effective == "advanced"
        self.query_one("#library-prompt-advanced-extras").display = effective in {
            "advanced",
            "info",
        }
        for selector in ("#library-prompt-system", "#library-prompt-user"):
            self.query_one(selector, TextArea).read_only = (
                effective != "basic"
                or self.editor_state is None
                or self.editor_state.block_editor_state is None
                or self.bulk_read_only
                or self.identity_mismatch
            )
        for btn_id, mode_key, active_label, inactive_label in (
            ("#library-prompt-mode-basic", "basic", "✓ Basic", "Basic"),
            ("#library-prompt-mode-advanced", "advanced", "✓ Advanced", "Advanced"),
            ("#library-prompt-mode-info", "info", "✓ Info", "Info"),
        ):
            for button in self.query(btn_id):
                if isinstance(button, Button):
                    active = effective == mode_key
                    button.label = active_label if active else inactive_label
                    button.set_class(active, "is-active")
        if focused_will_hide:
            self.call_after_refresh(
                self._restore_editor_mode_focus,
                focused,
                effective,
            )

    def _restore_editor_mode_focus(self, prior_focus, effective_mode: str) -> None:
        """Use a bounded fallback without overriding newer user focus."""
        live_focus = self.app.focused
        mode_control_ids = {
            "library-prompt-mode-basic",
            "library-prompt-mode-advanced",
            "library-prompt-mode-info",
        }
        live_focus_is_hidden = bool(
            live_focus is not None
            and (
                (
                    not self.query_one("#library-prompt-basic-region").display
                    and self.query_one("#library-prompt-basic-region")
                    in live_focus.ancestors_with_self
                )
                or (
                    effective_mode == "basic"
                    and (
                        self.query_one("#library-prompt-advanced-region")
                        in live_focus.ancestors_with_self
                        or self.query_one("#library-prompt-info-region")
                        in live_focus.ancestors_with_self
                        or self.query_one("#library-prompt-advanced-extras")
                        in live_focus.ancestors_with_self
                    )
                )
            )
        )
        if (
            live_focus is not None
            and live_focus is not prior_focus
            and live_focus.id not in mode_control_ids
            and not live_focus_is_hidden
        ):
            return
        target = self.query_one(
            "#library-prompt-mode-basic"
            if effective_mode == "basic"
            else "#library-prompt-mode-info"
            if effective_mode == "info"
            else "#library-prompt-mode-advanced",
            Button,
        )
        self.screen.set_focus(target, scroll_visible=False)

    async def sync_saved_editor_state(
        self, editor_state: PromptEditorState
    ) -> PromptBlockEditorState | None:
        """Adopt saved status and block markers without replacing text fields.

        Args:
            editor_state: Projection of the successfully persisted Prompt.
        """
        self.editor_state = editor_state
        state = editor_state.block_editor_state
        editors = self.query(PromptBlockEditor)
        if state is not None and editors:
            editor = editors.first()
            for lane in state.definition.lanes:
                for block in lane.blocks:
                    await editor.replace_block_state(block.id, state)
            # Structural reconciliation can await a mount even during Save.
            # Keep input accepted in either presentation while that await ran.
            state = self.capture_live_block_state()
            while state != editor.state:
                for lane in state.definition.lanes:
                    for block in lane.blocks:
                        await editor.replace_block_state(block.id, state)
                state = self.capture_live_block_state()
            self._sync_block_preview(state)
        source = editor_state.source.title()
        kind = (
            "Mix-in"
            if editor_state.artifact_type == "mixin"
            else editor_state.artifact_type.title()
        )
        format_label = definition_state_display_label(editor_state.definition_state)
        self.query_one("#library-prompt-artifact-status", Static).update(
            f"{kind} · {source} · {format_label}"
        )
        self.query_one("#library-prompt-info-provenance", Static).update(
            f"Persisted source: {source} · {kind} · {format_label}"
        )
        return state

    def sync_lifecycle_actions(
        self,
        *,
        dirty: bool,
        conflict: bool | None = None,
        mutation_in_flight: bool | None = None,
        write_in_flight: bool | None = None,
    ) -> None:
        """Patch lifecycle-valid actions without replacing editor fields."""
        self.dirty = bool(dirty)
        if conflict is not None:
            self.conflict = bool(conflict)
        if mutation_in_flight is not None:
            self.mutation_in_flight = bool(mutation_in_flight)
        if write_in_flight is not None:
            self.write_in_flight = bool(write_in_flight)
        state = self.editor_state
        if state is None:
            return
        is_new = state.prompt_id is None
        busy = self.mutation_in_flight or self.write_in_flight or self.bulk_read_only
        clean_saved = not self.conflict and not is_new and not self.dirty
        save = self.query_one("#library-prompt-save", Button)
        save.display = not self.conflict and (is_new or self.dirty)
        save.disabled = (
            busy
            or self.identity_mismatch
            or (
                not is_new
                and not (self.can_update_original or state.can_update_metadata)
            )
        )
        use_console = self.query_one("#library-prompt-insert-console", Button)
        use_console.display = clean_saved
        use_console.disabled = busy or (
            state.artifact_type == "mixin"
            and (
                state.mixin_definition is None
                or not (state.capabilities and state.capabilities.mixin_snapshot_reads)
            )
        )
        # task-32074 (fix round 2): keep the row's own display in lockstep
        # with its one control -- see the matching compose-time assignment.
        self.query_one("#library-prompt-header-actions").display = clean_saved
        more = self.query_one("#library-prompt-more-actions", Button)
        more.display = clean_saved
        more.disabled = busy
        save_new = self.query_one("#library-prompt-conflict-save-new", Button)
        save_new.display = self.conflict and not state.can_update_metadata
        save_new.disabled = busy
        reload_button = self.query_one("#library-prompt-conflict-reload", Button)
        reload_button.display = self.conflict
        reload_button.disabled = busy
        discard = self.query_one("#library-prompt-discard", Button)
        discard.display = not self.conflict and (is_new or self.dirty)
        discard.disabled = busy
        if not clean_saved:
            self.more_actions_open = False
        self.query_one("#library-prompt-more-actions-region").display = (
            clean_saved and self.more_actions_open
        )
        for button in self.query("#library-prompt-more-actions-region Button"):
            if isinstance(button, Button):
                button.disabled = busy

    def save_key_refusal(self) -> str:
        """Why Ctrl+S would not run this editor's Save now, or "".

        TASK-34000.40 (N-33): read off the live Save button -- the visible
        commit the key stands for (ADR-299 rule (a)) -- and, only while it is
        shown but held, off the flags ``sync_lifecycle_actions`` builds its
        disabled rule from. ``"conflict"`` is a marker, never painted: the
        conflict banner already says what to do.
        """
        if self.conflict:
            return "conflict"
        try:
            save = self.query_one("#library-prompt-save", Button)
        except NoMatches:
            return ""
        if not (save.display and save.disabled):
            return ""
        if self.mutation_in_flight or self.write_in_flight:
            return LIBRARY_EDITOR_SAVE_BUSY_COPY
        if self.bulk_read_only:
            return LIBRARY_PROMPT_SAVE_BULK_PREVIEW_COPY
        if self.identity_mismatch:
            return LIBRARY_PROMPT_SAVE_NOT_LOADED_COPY
        return UPDATE_ORIGINAL_UNAVAILABLE_COPY

    @on(Button.Pressed, "#library-open-prompt-studio")
    def _open_library_prompt_studio(self, event: Button.Pressed) -> None:
        """Start with the active server's Studio projects, independent of Library selection."""
        from tldw_chatbook.Widgets.Library.studio_compare_modal import (
            open_prompt_studio_modal,
        )

        event.stop()
        open_prompt_studio_modal(self.screen, self.app)

    @on(Button.Pressed, "#library-prompt-more-actions")
    def _toggle_more_actions(self, event: Button.Pressed) -> None:
        event.stop()
        if self.bulk_read_only:
            return
        self.more_actions_open = not self.more_actions_open
        self.query_one(
            "#library-prompt-more-actions-region"
        ).display = self.more_actions_open

    def on_key(self, event: events.Key) -> None:
        if event.key != "escape" or not self.more_actions_open:
            return
        event.stop()
        self.more_actions_open = False
        # Defence in depth behind `sync_state`'s invariant: an Escape arriving
        # after the region has gone must close the flag, not the application.
        # `mode` is a plain attribute, so a future path that changes it without
        # going through `sync_state` would otherwise re-open TASK-32800.2.
        region = self.query("#library-prompt-more-actions-region")
        if not region:
            return
        region.first().display = False
        opener = self.query("#library-prompt-more-actions")
        if opener:
            opener.first(Button).focus()

    def _compose_list(self) -> ComposeResult:
        state = self.state
        if state is None:
            return
        browse_result = self.browse_result
        pager = self.pager
        total: int | str | None = (
            pager.title_count if pager is not None else state.count
        )
        if pager is None and browse_result is not None:
            total = (
                "…"
                if browse_result.status in {"loading", "error"}
                else browse_result.total_items
            )
        with Horizontal(classes="h-auto"):
            yield Static(
                "Prompts" if total is None else f"Prompts ({total})",
                id="library-prompts-header",
                classes="destination-section w-fill",
                markup=False,
            )
            yield Button(
                "Open Prompt Studio",
                id="library-open-prompt-studio",
                classes="library-canvas-action",
                compact=True,
            )
        # TASK-41502: prune-safe, because the Library snapshot reconcile can
        # replace this canvas while a recompose's new filter is still composing.
        type_filter = PruneSafeSelect(
            (
                ("All types", "all"),
                ("Prompts", "prompt"),
                ("Recipes", "recipe"),
                ("Mix-ins", "mixin"),
            ),
            value=(browse_result.scope.artifact_type or "all")
            if browse_result is not None
            else "all",
            allow_blank=False,
            id="library-prompts-type-filter",
            classes="form-select",
            disabled=self.mutation_in_flight,
        )
        type_filter._library_type_value = (
            (browse_result.scope.artifact_type or "all")
            if browse_result is not None
            else "all"
        )
        yield type_filter
        yield Button(
            "New mix-in",
            id="library-prompts-new-mixin",
            classes="library-canvas-action",
            compact=True,
            disabled=True,
            tooltip="Prompt list is refreshing." if self.browse_loading else None,
        )
        fresh_empty_status = (
            browse_result.status
            if browse_result is not None
            and pager is not None
            and pager.title_count == 0
            and not state.rows
            and not state.select_mode
            and self.delete_receipt is None
            and not self.mutation_in_flight
            and not self.mutation_status
            and not self.import_open
            and not pager.status_copy
            and not pager.retry_visible
            else None
        )
        if fresh_empty_status in {"empty_library", "empty_collection", "no_matches"}:
            if fresh_empty_status == "no_matches":
                yield Input(
                    placeholder="Filter prompts… (Enter)",
                    id="library-prompts-filter",
                    value=self.filter_value,
                )
                empty_copy = "No items match this search and type. Clear the filter or choose another type."
                action_label = "Clear filter"
                action_id = "library-prompts-empty-clear-filter"
            elif fresh_empty_status == "empty_collection":
                yield Static(
                    library_choice_label("collection", self.collection_label),
                    id="library-prompts-empty-collection-label",
                    markup=False,
                )
                empty_copy = _EMPTY_PROMPT_COLLECTION_COPY
                action_label = "All prompts"
                action_id = "library-prompts-empty-all-prompts"
            else:
                empty_copy = _EMPTY_PROMPT_LIBRARY_COPY
                action_label = "New prompt"
                action_id = "library-prompts-empty-new"
            yield Static(
                empty_copy,
                id="library-prompts-empty",
                markup=False,
            )
            yield Button(
                action_label,
                id=action_id,
                classes=(
                    "library-canvas-action console-action-primary"
                    if fresh_empty_status == "empty_library"
                    else "library-canvas-action"
                ),
                compact=True,
            )
            if fresh_empty_status == "empty_library":
                yield Button(
                    "Import…",
                    id="library-prompts-import",
                    classes="library-canvas-action",
                    compact=True,
                )
            return
        if self.delete_receipt is not None:
            receipt = self.delete_receipt
            if isinstance(receipt, PromptBatchDeleteResult):
                if len(receipt.entries) == 1:
                    entry = receipt.entries[0]
                    entry_label = (
                        "Mix-in"
                        if entry.artifact_type == "mixin"
                        else entry.artifact_type.title()
                    )
                    receipt_copy = (
                        f"✓ deleted · {entry_label} · "
                        f"{_compact_receipt_name(entry.title)}"
                    )
                else:
                    receipt_copy = f"✓ deleted · {len(receipt.entries)} items"
            else:
                receipt_label = (
                    "Mix-in"
                    if receipt.artifact_type == "mixin"
                    else receipt.artifact_type.title()
                )
                receipt_copy = (
                    f"✓ deleted · {receipt_label} · "
                    f"{_compact_receipt_name(receipt.title)}"
                )
            receipt_copy_row = Horizontal(
                id="library-prompts-delete-receipt", classes="ds-toolbar"
            )
            receipt_copy_row.add_class("h-auto")
            with receipt_copy_row:
                yield Static(
                    receipt_copy,
                    id="library-prompts-delete-receipt-copy",
                    classes="library-toolbar-count",
                    markup=False,
                )
            receipt_actions = Horizontal(
                id="library-prompts-delete-receipt-actions",
                classes="ds-toolbar",
            )
            receipt_actions.add_class("h-auto")
            with receipt_actions:
                yield Button(
                    library_disabled_action_label("Undo", self.mutation_in_flight),
                    id="library-prompts-delete-undo",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=self.mutation_in_flight,
                    tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
                )
                yield Button(
                    library_disabled_action_label("Dismiss", self.mutation_in_flight),
                    id="library-prompts-delete-receipt-dismiss",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=self.mutation_in_flight,
                    tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
                )
        yield Input(
            placeholder="Filter prompts… (Enter)",
            id="library-prompts-filter",
            value=self.filter_value,
            disabled=self.mutation_in_flight,
            tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
        )
        collection_label = library_choice_label(
            "collection", escape_markup(self.collection_label)
        )
        yield Button(
            # task-14902: a chooser, not a cycler -- pressing opens the
            # collection manager modal (browse lane: the full, unbounded
            # collection set with a direct pick), so the label must not
            # carry the press-advances "⇄" glyph.
            library_disabled_action_label(collection_label, self.mutation_in_flight),
            id="library-prompts-collection",
            classes="library-canvas-action",
            compact=True,
            disabled=self.mutation_in_flight,
            # The collection set is user-data (dynamic), so the tooltip
            # names the pick's shape rather than a stale enumeration.
            tooltip=(
                _MUTATION_PROGRESS
                if self.mutation_in_flight
                else "Press to pick the prompt scope: All prompts, or one collection."
            ),
        )
        page_unavailable = bool(
            browse_result is not None and browse_result.status in {"loading", "error"}
        )
        page_actions_disabled = self.mutation_in_flight or self.page_actions_disabled
        page_action_reason = (
            _MUTATION_PROGRESS
            if self.mutation_in_flight
            else _STALE_PAGE_ACTIONS
            if self.page_actions_disabled
            else None
        )
        page_selectable = bool(state.rows) and not page_unavailable
        selection_reason = ""
        if state.select_mode:
            yield Static(
                f"{state.total_selected} selected · "
                f"{state.selected_on_page} on this page",
                id="library-prompts-selection-summary",
                classes="library-toolbar-count",
                markup=False,
            )
            select_page_disabled = not page_selectable or page_actions_disabled
            zero_selection = state.total_selected == 0
            clear_disabled = zero_selection or self.mutation_in_flight
            selection_disabled = zero_selection or page_actions_disabled
            management_toolbar = Horizontal(
                id="library-prompts-selection-management-actions",
                classes="ds-toolbar",
            )
            management_toolbar.add_class("h-auto")
            with management_toolbar:
                yield Button(
                    # task-31959 (batch-3 review, minor 3): padded too --
                    # it sits auto-width LEFT of "Clear all" in this row, so
                    # its own flip moved its padded neighbours two cells.
                    library_disabled_action_label(
                        "Select page", select_page_disabled, align=True
                    ),
                    id="library-prompts-select-page",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=select_page_disabled,
                    tooltip=(
                        page_action_reason
                        if page_actions_disabled
                        else (
                            _PAGE_UNAVAILABLE
                            if page_unavailable
                            else _NOTHING_TO_SELECT
                        )
                        if select_page_disabled
                        else None
                    ),
                )
                yield Button(
                    # task-31959: the enabled spelling reserves the "○"
                    # marker's own width, so the word holds its column when
                    # the first selection enables this action.
                    library_disabled_action_label(
                        "Clear all", clear_disabled, align=True
                    ),
                    id="library-prompts-clear-selection",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=clear_disabled,
                    tooltip=(
                        _MUTATION_PROGRESS
                        if self.mutation_in_flight
                        else _SELECT_FIRST
                        if clear_disabled
                        else None
                    ),
                )
            done_toolbar = Horizontal(classes="ds-toolbar")
            done_toolbar.add_class("h-auto")
            with done_toolbar:
                yield Button(
                    library_disabled_action_label("Done", self.mutation_in_flight),
                    id="library-prompts-selection-done",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=self.mutation_in_flight,
                    tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
                )
            for label, action_id in (
                ("Export selected", "library-prompts-export-selected"),
                ("Delete selected", "library-prompts-delete-selected"),
            ):
                selection_toolbar = Horizontal(classes="ds-toolbar")
                selection_toolbar.add_class("h-auto")
                with selection_toolbar:
                    yield Button(
                        # task-31959: same marker-width reservation as
                        # "Clear all" above -- these flip with the count too.
                        library_disabled_action_label(
                            label, selection_disabled, align=True
                        ),
                        id=action_id,
                        classes="library-canvas-action",
                        compact=True,
                        disabled=selection_disabled,
                        tooltip=(
                            page_action_reason
                            if page_actions_disabled
                            else _SELECT_FIRST
                            if selection_disabled
                            else None
                        ),
                    )
            if not self.mutation_in_flight:
                if zero_selection:
                    selection_reason = _SELECTION_EMPTY_REASON
                elif page_unavailable:
                    selection_reason = _PAGE_UNAVAILABLE_REASON
                elif not state.rows:
                    selection_reason = _NOTHING_TO_SELECT
        else:
            select_disabled = not page_selectable or page_actions_disabled
            sort_label = library_choice_label(
                "sort", _SORT_LABELS.get(self.sort_mode, "Newest")
            )
            management_toolbar = Horizontal(classes="ds-toolbar")
            management_toolbar.add_class("h-auto")
            # task-14902: the sort choice strip replaces only this row;
            # Import/Export remain available below it.
            management_toolbar.display = not self.sort_choices_visible
            with management_toolbar:
                yield Button(
                    library_disabled_action_label(sort_label, self.mutation_in_flight),
                    id="library-prompts-sort",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=self.mutation_in_flight,
                    tooltip=(
                        _MUTATION_PROGRESS
                        if self.mutation_in_flight
                        else library_choice_tooltip(
                            "the sort order", tuple(_SORT_LABELS.values())
                        )
                    ),
                )
                yield Button(
                    library_disabled_action_label("Select", select_disabled),
                    id="library-prompts-select",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=select_disabled,
                    tooltip=(
                        page_action_reason
                        if page_actions_disabled
                        else _NOTHING_TO_SELECT
                        if select_disabled
                        else None
                    ),
                )
            if self.sort_choices_visible:
                yield from compose_library_choice_strip(
                    strip_id="library-prompts-sort-choices",
                    choice_class="library-prompts-sort-choice",
                    options=tuple(
                        (f"library-prompts-sort-{mode}", mode, label)
                        for mode, label in _SORT_LABELS.items()
                    ),
                    active_value=self.sort_mode,
                    disabled=self.mutation_in_flight,
                )
            transfer_toolbar = Horizontal(classes="ds-toolbar")
            transfer_toolbar.add_class("h-auto")
            with transfer_toolbar:
                for label, action_id in (
                    ("Import…", "library-prompts-import"),
                    ("Export…", "library-prompts-export"),
                ):
                    disabled = self.mutation_in_flight or (
                        self.page_actions_disabled
                        and action_id == "library-prompts-export"
                    )
                    yield Button(
                        library_disabled_action_label(label, disabled),
                        id=action_id,
                        classes="library-canvas-action",
                        compact=True,
                        disabled=disabled,
                        tooltip=(page_action_reason if disabled else None),
                    )
            if not page_actions_disabled and select_disabled:
                selection_reason = _NOTHING_TO_SELECT
        if self.mutation_in_flight:
            yield Static(
                _MUTATION_PROGRESS,
                id="library-prompts-mutation-progress",
                classes="destination-purpose",
                markup=False,
            )
        elif self.mutation_status:
            yield Static(
                self.mutation_status,
                id="library-prompts-mutation-status",
                classes="destination-purpose",
                markup=False,
            )
        elif selection_reason:
            yield Static(
                selection_reason,
                id="library-prompts-selection-reason",
                classes="destination-purpose",
                markup=False,
            )
        if self.import_open and not state.select_mode:
            yield from self._compose_import_row()
        if (
            pager is None
            and browse_result is not None
            and browse_result.status == "loading"
        ):
            yield Static(
                "Loading prompts…",
                id="library-prompts-loading",
                classes="destination-purpose",
                markup=False,
            )
            return
        if (
            pager is None
            and browse_result is not None
            and browse_result.status == "error"
        ):
            yield Static(
                browse_result.error,
                id="library-prompts-error",
                classes="destination-purpose",
                markup=False,
            )
            yield Button(
                library_disabled_action_label("Retry", self.mutation_in_flight),
                id="library-prompts-retry",
                classes="library-canvas-action",
                compact=True,
                disabled=self.mutation_in_flight,
                tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
            )
            return
        if (
            pager is None
            and browse_result is not None
            and browse_result.total_pages > 1
        ):
            yield from self._compose_paging(browse_result)
        if not state.rows:
            if pager is not None and pager.title_count is None:
                yield from self._compose_pager(pager)
                return
            if browse_result is not None:
                if browse_result.status == "empty_collection":
                    empty_copy = _EMPTY_PROMPT_COLLECTION_COPY
                elif browse_result.status == "no_matches":
                    empty_copy = (
                        f'No prompts match "{browse_result.scope.query}". '
                        "Clear the search or try different words."
                    )
                else:
                    empty_copy = _EMPTY_PROMPT_LIBRARY_COPY
            else:
                empty_copy = (
                    _EMPTY_PROMPTS_FILTER_COPY
                    if self.filter_value
                    else _EMPTY_PROMPTS_COPY
                )
            yield Static(
                empty_copy,
                id="library-prompts-empty",
                markup=False,
            )
            if pager is not None:
                yield from self._compose_pager(pager)
            return
        with VerticalScroll(id="library-prompts-list"):
            for row in state.rows:
                # Button labels are parsed as Rich markup: escape the
                # user-supplied name AND secondary line (details/description)
                # so "[draft] Q3 plan [wip]" renders verbatim instead of
                # eating bracketed segments as tags (or crashing on an
                # unmatched closing tag) -- same fix class as the notes list
                # row / search-history Button labels. The secondary line is
                # equally user-controlled (the prompt's free-text
                # description) and must be escaped too, not just the name.
                name = escape_markup(row.name)
                secondary = escape_markup(row.secondary) if row.secondary else ""
                # task-32364: the canvas is already titled Prompts, so a
                # leading "Prompt · " on every row spent cells telling the
                # reader where they already are. The other artifact types
                # (Recipe, Template) still name themselves -- they are the
                # ones the canvas title does NOT cover.
                summary_parts = [
                    part
                    for part in (
                        "" if row.artifact_type == "prompt" else row.type_label,
                        row.source_label,
                        row.lane_summary,
                    )
                    if part
                ]
                artifact_summary = escape_markup(" · ".join(summary_parts))
                selected_id = (
                    self.selected_prompt_id
                    if self.selected_prompt_id is not None
                    else (
                        self.editor_state.prompt_id
                        if self.editor_state is not None
                        else None
                    )
                )
                is_selected = selected_id is not None and selected_id == row.prompt_id
                selection_prefix = ""
                if state.select_mode:
                    selection_prefix = "☑ " if row.checked else "☐ "
                elif is_selected:
                    selection_prefix = "› "
                label_parts = (
                    f"{selection_prefix}{name}",
                    artifact_summary,
                    secondary,
                )
                # task-31945: shared row press behaviour (no 0.2s flash
                # swallowing the next click on the same row).
                button = library_row_button(
                    library_disabled_action_label(
                        "\n".join(part for part in label_parts if part),
                        page_actions_disabled,
                    ),
                    id=f"library-prompt-row-{row.prompt_id}",
                    classes=(
                        "library-prompt-row is-selected"
                        if is_selected
                        else "library-prompt-row"
                    ),
                    compact=True,
                    disabled=page_actions_disabled,
                    tooltip=page_action_reason,
                )
                button.prompt_id = row.prompt_id
                button.prompt_version = row.version
                button.artifact_type = row.artifact_type
                button.prompt_name = row.name
                yield button
        if pager is not None:
            yield from self._compose_pager(pager)

    def _compose_pager(self, pager: LibraryPagerDisplay) -> ComposeResult:
        """Render the controller-derived Prompt pager without recalculation."""
        # task-32067: Media's one-page rule (task-28016 + task-31237), applied
        # here too -- from the ONE helper that states it (task-32104).
        layout = library_pager_layout(pager)
        # TASK-34000.35 (L-32): content height, like Skills/Media/Conversations; the list takes the rest.
        with Vertical(id="library-prompts-pager", classes="library-source-pager"):
            yield Static(
                " · ".join(layout.status_parts),
                id="library-prompts-page-label",
                markup=False,
            )
            yield Static(
                " · ".join((pager.status_copy, *layout.boundary_reasons)).strip(" ·"),
                id="library-prompts-page-status",
                classes="destination-purpose",
                markup=False,
            )
            if layout.controls_hidden:
                return
            previous_disabled = pager.previous_disabled or self.mutation_in_flight
            next_disabled = pager.next_disabled or self.mutation_in_flight
            toolbar = Horizontal(classes="ds-toolbar")
            toolbar.add_class("h-auto")
            with toolbar:
                yield Button(
                    library_disabled_action_label("Previous", previous_disabled),
                    id="library-prompts-page-previous",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=previous_disabled,
                    tooltip=(
                        _MUTATION_PROGRESS
                        if self.mutation_in_flight
                        else pager.previous_reason or None
                    ),
                )
                yield Button(
                    library_disabled_action_label("Next", next_disabled),
                    id="library-prompts-page-next",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=next_disabled,
                    tooltip=(
                        _MUTATION_PROGRESS
                        if self.mutation_in_flight
                        else pager.next_reason or None
                    ),
                )
            if pager.retry_visible:
                yield Button(
                    library_disabled_action_label("Retry", self.mutation_in_flight),
                    id="library-prompts-retry",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=self.mutation_in_flight,
                    tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
                )

    def _compose_paging(self, result: PromptBrowseResult) -> ComposeResult:
        """Render the minimal bounded page controls required for exact browse."""
        first = (result.page - 1) * result.scope.page_size + 1
        last = min(result.total_items, first + len(result.items) - 1)
        page_label = Static(
            f"Page {result.page} of {result.total_pages} · "
            f"showing {first}–{last} of {result.total_items}",
            id="library-prompts-page-label",
            markup=False,
        )
        page_label.add_class("h-auto")
        yield page_label
        toolbar = Horizontal(classes="ds-toolbar")
        toolbar.add_class("h-auto")
        with toolbar:
            yield Button(
                library_disabled_action_label("Previous", self.mutation_in_flight),
                id="library-prompts-page-previous",
                classes="library-canvas-action",
                compact=True,
                disabled=result.page <= 1 or self.mutation_in_flight,
                tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
            )
            yield Button(
                library_disabled_action_label("Next", self.mutation_in_flight),
                id="library-prompts-page-next",
                classes="library-canvas-action",
                compact=True,
                disabled=result.page >= result.total_pages or self.mutation_in_flight,
                tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
            )

    def _compose_import_row(self) -> ComposeResult:
        """Render the inline Import row: a path Input, then a Run/Cancel
        action toolbar, then the outcome line.

        The path ``Input`` is its own full-width sibling -- NOT packed into
        a ``Horizontal`` alongside the action Buttons -- mirroring
        ``LibraryIngestCanvas``'s documented render-safe shape for this
        canvas family: a ``Horizontal`` mixing a 1fr-width Input with
        fixed-width compact Buttons is this family's known non-rendering
        failure mode. The Run/Cancel Buttons instead get their own
        ``ds-toolbar`` row underneath, the same fixed-width-only shape as
        the sort/Import… toolbar above.
        """
        yield Input(
            placeholder="File or folder path…",
            id="library-prompts-import-path",
            value=self.import_path,
            disabled=self.mutation_in_flight,
        )
        toolbar = Horizontal(classes="ds-toolbar")
        toolbar.add_class("h-auto")
        with toolbar:
            # Task 8b D4: Browse… picks a FILE via the same FileOpen dialog
            # the media-ingest form's Browse action uses -- that dialog has
            # no directory-selection mode, so a folder import still has to
            # be typed by hand into the path Input above; this only covers
            # the file case (see handle_library_prompts_import_browse).
            yield Button(
                library_disabled_action_label("Browse…", self.mutation_in_flight),
                id="library-prompts-import-browse",
                classes="library-canvas-action",
                compact=True,
                disabled=self.mutation_in_flight,
                tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
            )
            yield Button(
                library_disabled_action_label("Import", self.mutation_in_flight),
                id="library-prompts-import-run",
                classes="library-canvas-action",
                compact=True,
                disabled=self.mutation_in_flight,
                tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
            )
            yield Button(
                library_disabled_action_label("Cancel", self.mutation_in_flight),
                id="library-prompts-import-cancel",
                classes="library-canvas-action",
                compact=True,
                disabled=self.mutation_in_flight,
                tooltip=(_MUTATION_PROGRESS if self.mutation_in_flight else None),
            )
        yield Static(
            self.import_status,
            id="library-prompts-import-status",
            markup=False,
        )

    def _compose_editor(self) -> ComposeResult:
        """Render the prompt editor with a scrolling body and fixed actions.

        The shell has one vertical scroll owner for the editable content and
        an intrinsically sized action region below it. This keeps the action
        controls reachable without covering the final editor field.

        Field order (Task 8b U2): Name, Description, System prompt, User
        prompt, Keywords, Author -- Author is demoted from 2nd position to
        last, beside Keywords (ids unchanged; only compose order moved).

        Task 8c: each of System prompt/User prompt now gets a one-line dim
        hint Static right under its label (U7); the meta line's initial
        render threads ``self.dirty`` through so a full recompose while
        dirty (initial load, Duplicate, conflict entry/resolution) still
        shows the unsaved marker (U6 -- per-keystroke dirty updates instead
        patch ``#library-prompt-meta`` in place, never recomposing this
        widget).
        """
        editor_state = self.editor_state
        if editor_state is None:
            return
        is_mixin = editor_state.artifact_type == "mixin" and (
            editor_state.mixin_definition is not None
            or editor_state.mixin_draft is not None
        )
        effective_mode = (
            "advanced"
            if is_mixin
            or (self.editor_mode == "basic" and self.basic_unavailable_reason)
            else self.editor_mode
        )
        item_locked = (
            self.mutation_in_flight or self.bulk_read_only or self.identity_mismatch
        )
        with Vertical(id="library-prompt-editor-shell"):
            with VerticalScroll(id="library-prompt-editor-content"):
                if self.mutation_in_flight:
                    yield Static(
                        _MUTATION_PROGRESS,
                        id="library-prompts-mutation-progress",
                        classes="destination-purpose",
                        markup=False,
                    )
                bulk_status = Static(
                    (
                        "Read-only preview · Included in bulk selection"
                        if self.bulk_included
                        else "Read-only preview · Not included in bulk selection"
                    ),
                    id="library-prompt-bulk-status",
                    classes="destination-purpose",
                    markup=False,
                )
                bulk_status.display = self.bulk_read_only
                yield bulk_status
                detail_status = Static(
                    self.detail_notice,
                    id="library-prompt-detail-status",
                    classes="destination-purpose",
                    markup=False,
                )
                detail_status.display = self.identity_mismatch
                yield detail_status
                if self.identity_mismatch and self.detail_retryable:
                    yield Button(
                        "Retry",
                        id="library-prompt-detail-retry",
                        classes="library-canvas-action",
                        compact=True,
                    )
                yield Button(
                    library_disabled_action_label("‹ Back to list", item_locked),
                    id="library-prompt-back",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=item_locked,
                )
                if is_mixin:
                    mixin_editor = PromptMixinEditor(
                        editor_state.name, editor_state.mixin_definition
                    )
                    if editor_state.mixin_draft is not None:
                        mixin_editor.draft = editor_state.mixin_draft
                    mixin_editor.disabled = item_locked
                    yield mixin_editor
                else:
                    yield Static(
                        "Name", classes="library-prompt-field-label", markup=False
                    )
                    yield Input(
                        value=editor_state.name,
                        id="library-prompt-name",
                        disabled=item_locked,
                    )
                # Task 8b U4: rendered label only -- the DB/record field name
                # (``details``, ``#library-prompt-details``) is untouched.
                yield Static(
                    "Description", classes="library-prompt-field-label", markup=False
                )
                yield Input(
                    value=editor_state.details,
                    id="library-prompt-details",
                    disabled=item_locked,
                )
                modes = Horizontal(id="library-prompt-mode-controls")
                modes.display = not is_mixin
                with modes:
                    basic_active = effective_mode == "basic"
                    advanced_active = effective_mode == "advanced"
                    info_active = effective_mode == "info"
                    basic_mode = Button(
                        "✓ Basic" if basic_active else "Basic",
                        id="library-prompt-mode-basic",
                        classes=(
                            "library-canvas-action is-active"
                            if basic_active
                            else "library-canvas-action"
                        ),
                        compact=True,
                        disabled=(
                            self.mutation_in_flight
                            or bool(self.basic_unavailable_reason)
                        ),
                    )
                    basic_mode.tooltip = self.basic_unavailable_reason or None
                    yield basic_mode
                    yield Button(
                        "✓ Advanced" if advanced_active else "Advanced",
                        id="library-prompt-mode-advanced",
                        classes=(
                            "library-canvas-action is-active"
                            if advanced_active
                            else "library-canvas-action"
                        ),
                        compact=True,
                        disabled=self.mutation_in_flight,
                    )
                    yield Button(
                        "✓ Info" if info_active else "Info",
                        id="library-prompt-mode-info",
                        classes=(
                            "library-canvas-action is-active"
                            if info_active
                            else "library-canvas-action"
                        ),
                        compact=True,
                        disabled=self.mutation_in_flight,
                    )
                # task-32074: the prompt's primary outbound action, in the
                # header directly under the mode tabs -- the same place the
                # Media Reader keeps its own "Use in Console" (its action row
                # sits beside the Read/Analysis/Highlights/Info row, not in
                # it). At the bottom of the editor (row 49 of 52 live) it was
                # below every field and the whole history region.
                #
                # Fix round 1: its OWN row, not a fourth control inside
                # ``#library-prompt-mode-controls``. That row is a bare
                # Horizontal with no overflow rule, and the prompts work pane
                # floors at 48 cells: measured, a fourth ~16-cell control
                # starts at column 48 and lands entirely outside a 44-cell
                # canvas. Same ruling as task-30043 on the media canvas, where
                # a fourth action got its own row for exactly this reason.
                header_actions = Horizontal(
                    id="library-prompt-header-actions", classes="ds-toolbar"
                )
                header_actions.add_class("h-auto")
                with header_actions:
                    use_console = Button(
                        "Enable in current chat"
                        if editor_state.artifact_type == "mixin"
                        else "Use in Console",
                        id="library-prompt-insert-console",
                        classes="library-canvas-action console-action-primary",
                        compact=True,
                        disabled=item_locked
                        or (
                            editor_state.artifact_type == "mixin"
                            and (
                                not is_mixin
                                or not (
                                    editor_state.capabilities
                                    and editor_state.capabilities.mixin_snapshot_reads
                                )
                            )
                        ),
                    )
                    use_console.display = (
                        not self.conflict
                        and editor_state.prompt_id is not None
                        and not self.dirty
                    )
                    if is_mixin and use_console.disabled:
                        use_console.tooltip = "This source does not support revision-qualified mix-in reads."
                    yield use_console
                # task-32074 (fix round 2): the row itself carries
                # ``ds-toolbar`` (min-height 1, a raised background), so with
                # the button hidden -- every dirty edit, every new prompt,
                # the conflict state -- it still painted a bare full-width
                # strip under the mode tabs. Only ONE control lives in this
                # row today, so its display always follows the button's.
                header_actions.display = use_console.display
                yield Static(
                    self.basic_unavailable_reason,
                    id="library-prompt-mode-reason",
                    classes="destination-purpose",
                    markup=False,
                )
                artifact_status = Static(
                    (
                        f"{'Mix-in' if editor_state.artifact_type == 'mixin' else editor_state.artifact_type.title()} · "
                        f"{editor_state.source.title()} · "
                        f"{definition_state_display_label(editor_state.definition_state)}"
                    ),
                    id="library-prompt-artifact-status",
                    classes="destination-purpose",
                    markup=False,
                )
                artifact_status.display = effective_mode == "advanced"
                yield artifact_status
                block_state = editor_state.block_editor_state
                basic_system = editor_state.compiled_system_preview
                basic_user = editor_state.compiled_user_preview
                if block_state is not None:
                    system, user = block_state.definition.lanes
                    basic_system = (
                        system.blocks[0].content if len(system.blocks) == 1 else ""
                    )
                    basic_user = user.blocks[0].content if len(user.blocks) == 1 else ""
                advanced_region = Vertical(id="library-prompt-advanced-region")
                advanced_region.display = effective_mode == "advanced" and not is_mixin
                with advanced_region:
                    if block_state is not None:
                        block_editor = PromptBlockEditor(
                            block_state,
                            can_update_original=self.can_update_original,
                            allow_apply_system=False,
                            apply_system_unavailable_reason=(
                                "System apply is unavailable in Library; use the Console "
                                "prompt workbench to apply it to the session."
                            ),
                            embedded=True,
                            host_owned_lifecycle=True,
                            id="library-prompt-block-editor",
                        )
                        block_editor.disabled = item_locked
                        yield block_editor
                        yield Checkbox(
                            "Include current text as starter content",
                            value=self.include_starter_content,
                            id="library-prompt-recipe-starter",
                            disabled=item_locked,
                        )
                    else:
                        yield Static(
                            editor_state.compatibility_reason,
                            id="library-prompt-compatibility",
                            classes="destination-purpose",
                            markup=False,
                        )
                        convert = Button(
                            "Convert and save as new Prompt",
                            id="library-prompt-convert",
                            classes="library-canvas-action",
                            compact=True,
                            disabled=(
                                item_locked or not editor_state.can_convert_as_new
                            ),
                        )
                        if convert.disabled:
                            convert.tooltip = (
                                "Conversion unavailable — this artifact has no compatible "
                                "System or User text."
                            )
                        yield convert
                basic_region = Vertical(id="library-prompt-basic-region")
                basic_region.display = self._show_lane_text(
                    effective_mode, is_mixin=is_mixin
                )
                lanes_read_only = (
                    effective_mode != "basic" or block_state is None or item_locked
                )
                with basic_region:
                    yield Static(
                        "Instructions",
                        id="library-prompt-basic-instructions-label",
                        classes="library-prompt-field-label",
                        markup=False,
                    )
                    yield Static(
                        _SYSTEM_PROMPT_HINT,
                        classes="library-prompt-field-hint",
                        markup=False,
                    )
                    yield TextArea(
                        basic_system,
                        read_only=lanes_read_only,
                        id="library-prompt-system",
                    )
                    yield Static(
                        "Message template",
                        id="library-prompt-basic-message-label",
                        classes="library-prompt-field-label",
                        markup=False,
                    )
                    yield Static(
                        _USER_PROMPT_HINT,
                        classes="library-prompt-field-hint",
                        markup=False,
                    )
                    yield TextArea(
                        basic_user,
                        read_only=lanes_read_only,
                        id="library-prompt-user",
                    )
                    # TASK-34000.35 (L-26, ruling R8): say what {{name}} does
                    # while either lane holds one.
                    escaped_names = escaped_variable_names(basic_system, basic_user)
                    self._escape_hint_lanes = (basic_system, basic_user)
                    escape_hint = Static(
                        literal_brace_hint(escaped_names),
                        id="library-prompt-escape-hint",
                        classes="library-prompt-field-hint",
                        markup=False,
                    )
                    escape_hint.display = bool(escaped_names)
                    yield escape_hint
                keywords = Input(
                    value=editor_state.keywords_csv,
                    placeholder="Keywords (comma-separated)",
                    id="library-prompt-keywords",
                    disabled=item_locked,
                )
                keywords.display = effective_mode == "advanced"
                yield keywords
                author_label = Static(
                    "Author",
                    id="library-prompt-author-label",
                    classes="library-prompt-field-label",
                    markup=False,
                )
                author_label.display = effective_mode == "advanced"
                yield author_label
                author = Input(
                    value=editor_state.author,
                    id="library-prompt-author",
                    disabled=item_locked,
                )
                author.display = effective_mode == "advanced"
                yield author
                yield Static(
                    prompt_editor_meta_line(editor_state, dirty=self.dirty),
                    id="library-prompt-meta",
                    markup=False,
                )
                info_region = Vertical(id="library-prompt-info-region")
                info_region.display = effective_mode == "info" and not is_mixin
                with info_region:
                    yield Static(
                        (
                            f"Persisted source: {editor_state.source.title()} · "
                            f"{'Mix-in' if editor_state.artifact_type == 'mixin' else editor_state.artifact_type.title()} · "
                            f"{definition_state_display_label(editor_state.definition_state)}"
                        ),
                        id="library-prompt-info-provenance",
                        classes="destination-purpose",
                        markup=False,
                    )
                    yield Static(
                        "History and collection memberships describe the saved Prompt; "
                        "unsaved Basic or Advanced edits remain draft-only until Save.",
                        id="library-prompt-info-lifecycle",
                        classes="destination-purpose",
                        markup=False,
                    )
                if self.conflict:
                    yield Static(
                        (
                            "This item changed elsewhere. Reload its current metadata."
                            if editor_state.can_update_metadata
                            else "This item changed elsewhere — Reload the current version or "
                            "save your kept blocks as a new item."
                        ),
                        id="library-prompt-conflict-copy",
                        classes="destination-purpose",
                        markup=False,
                    )
                else:
                    yield Static(
                        self.status,
                        id="library-prompt-save-status",
                        markup=False,
                    )
                    if self.show_open_existing:
                        # Task 8b D3: makes the status copy's "...or open the
                        # existing prompt" a real affordance -- only shown in the
                        # name-in-use state (never alongside the conflict banner
                        # above, which has its own Save-as-new/Reload actions).
                        yield Button(
                            "Open existing",
                            id="library-prompt-open-existing",
                            classes="library-canvas-action",
                            compact=True,
                            disabled=item_locked,
                        )
                advanced_extras = Vertical(id="library-prompt-advanced-extras")
                advanced_extras.display = (
                    effective_mode in {"advanced", "info"} and not is_mixin
                )
                with advanced_extras:
                    if self.membership_state is not None:
                        yield Static(
                            "Collections",
                            classes="library-prompt-field-label",
                            markup=False,
                        )
                        yield Static(
                            self._membership_summary(self.membership_state),
                            id="library-prompt-memberships-summary",
                            classes="destination-purpose",
                            markup=False,
                        )
                        yield Button(
                            self._membership_manage_label(self.membership_state),
                            id="library-prompt-memberships-manage",
                            classes="library-canvas-action",
                            compact=True,
                            disabled=not (
                                not item_locked
                                and (
                                    self.membership_state.can_manage
                                    or self.membership_state.can_retry_load
                                )
                            ),
                        )
                        yield Button(
                            "Apply memberships",
                            id="library-prompt-memberships-apply",
                            classes="library-canvas-action",
                            compact=True,
                            disabled=(
                                item_locked or not self.membership_state.can_apply
                            ),
                        )
                        yield Static(
                            self._membership_status(self.membership_state),
                            id="library-prompt-memberships-status",
                            classes="destination-purpose",
                            markup=False,
                        )
                    # Keep the empty region mounted for an unsaved editor so its
                    # first successful create can reveal history without
                    # remounting the editor fields or persistent action strip.
                    history_region = LibraryPromptHistoryRegion(
                        self.history_state,
                        dirty=self.dirty,
                        current_compatible=self.history_current_compatible,
                        id="library-prompt-history-region",
                    )
                    history_region.disabled = item_locked
                    yield history_region

            with Vertical(id="library-prompt-editor-actions"):
                is_new = editor_state.prompt_id is None
                save = Button(
                    (
                        ("Save mix-in" if is_mixin else "Save prompt")
                        if is_new
                        else "Save changes"
                    ),
                    id="library-prompt-save",
                    classes="library-canvas-action console-action-primary",
                    compact=True,
                    disabled=(
                        item_locked
                        or self.write_in_flight
                        or (
                            not is_new
                            and not (
                                editor_state.can_update_metadata
                                or (
                                    self.can_update_original
                                    and (block_state is not None or is_mixin)
                                )
                            )
                        )
                    ),
                )
                save.display = not self.conflict and (is_new or self.dirty)
                yield save
                # task-32074: "Use in Console" moved up into
                # ``#library-prompt-mode-controls`` -- see the header above.
                more = Button(
                    "More actions",
                    id="library-prompt-more-actions",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=item_locked,
                )
                more.display = not self.conflict and not is_new and not self.dirty
                yield more
                save_new = Button(
                    "Save as new",
                    id="library-prompt-conflict-save-new",
                    classes="library-canvas-action console-action-primary",
                    compact=True,
                    disabled=item_locked,
                )
                save_new.display = self.conflict and not editor_state.can_update_metadata
                yield save_new
                reload_button = Button(
                    "Reload",
                    id="library-prompt-conflict-reload",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=item_locked,
                )
                reload_button.display = self.conflict
                yield reload_button
                discard = Button(
                    "Cancel" if is_new else "Discard changes",
                    id="library-prompt-discard",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=(item_locked or self.write_in_flight),
                    tooltip=(
                        PROMPT_DISCARD_TOOLTIP_BUSY
                        if self.mutation_in_flight or self.write_in_flight
                        else (
                            PROMPT_DISCARD_TOOLTIP_DIRTY
                            if self.dirty
                            else PROMPT_DISCARD_TOOLTIP_CLEAN
                        )
                    ),
                )
                discard.display = not self.conflict and (is_new or self.dirty)
                yield discard
                more_region = Vertical(id="library-prompt-more-actions-region")
                more_region.display = (
                    self.more_actions_open
                    and not self.conflict
                    and not is_new
                    and not self.dirty
                )
                more_items = (
                    (
                        ("Export…", "library-prompt-export", "library-canvas-action"),
                        (
                            "Copy Markdown",
                            "library-prompt-copy",
                            "library-canvas-action",
                        ),
                        (
                            "Duplicate",
                            "library-prompt-duplicate",
                            "library-canvas-action",
                        ),
                        (
                            "History",
                            "library-prompt-more-history",
                            "library-canvas-action",
                        ),
                        (
                            "Delete",
                            "library-prompt-delete",
                            "library-canvas-action library-media-action-danger",
                        ),
                    )
                    if is_mixin
                    else (
                        ("Export…", "library-prompt-export", "library-canvas-action"),
                        (
                            "Copy Markdown",
                            "library-prompt-copy",
                            "library-canvas-action",
                        ),
                        (
                            "Duplicate",
                            "library-prompt-duplicate",
                            "library-canvas-action",
                        ),
                        (
                            "Collections",
                            "library-prompt-more-collections",
                            "library-canvas-action",
                        ),
                        (
                            "History",
                            "library-prompt-more-history",
                            "library-canvas-action",
                        ),
                        (
                            "Delete",
                            "library-prompt-delete",
                            "library-canvas-action library-media-action-danger",
                        ),
                    )
                )
                with more_region:
                    for label, widget_id, classes in more_items:
                        yield Button(
                            label,
                            id=widget_id,
                            classes=classes,
                            compact=True,
                            disabled=item_locked,
                        )

    @staticmethod
    def _membership_ids_summary(
        state: PromptMembershipState, collection_ids: tuple[int, ...]
    ) -> str:
        labels = dict(state.labels)
        if not collection_ids:
            return "No collections"
        return ", ".join(
            labels.get(collection_id, f"Collection #{collection_id}")
            for collection_id in collection_ids
        )

    @classmethod
    def _membership_summary(cls, state: PromptMembershipState) -> str:
        if state.status == "disabled":
            return "Memberships unavailable"
        if state.status == "loading":
            return "Loading memberships…"
        if state.status == "load_error":
            return "Memberships not loaded"
        current = cls._membership_ids_summary(state, state.applied_ids)
        if state.staged_ids == state.applied_ids:
            return current
        staged = cls._membership_ids_summary(state, state.staged_ids)
        return f"Current: {current} · Staged: {staged}"

    @staticmethod
    def _membership_status(state: PromptMembershipState) -> str:
        if state.status == "disabled":
            return state.disabled_reason
        if state.status == "loading":
            return "Loading memberships…"
        if state.status == "applying":
            return "Applying memberships…"
        if state.outcome:
            return state.outcome
        if state.can_apply:
            return "Membership changes staged — apply separately from Prompt Save."
        return "Memberships are current."

    @staticmethod
    def _membership_manage_label(state: PromptMembershipState) -> str:
        return "Retry memberships" if state.can_retry_load else "Manage collections"

    def sync_memberships(self, state: PromptMembershipState) -> None:
        """Patch only membership controls, preserving every editor field widget."""
        self.membership_state = state
        self.query_one("#library-prompt-memberships-summary", Static).update(
            self._membership_summary(state)
        )
        self.query_one("#library-prompt-memberships-status", Static).update(
            self._membership_status(state)
        )
        manage = self.query_one("#library-prompt-memberships-manage", Button)
        manage.label = self._membership_manage_label(state)
        interaction_locked = self.mutation_in_flight or self.bulk_read_only
        manage.disabled = interaction_locked or not (
            state.can_manage or state.can_retry_load
        )
        self.query_one("#library-prompt-memberships-apply", Button).disabled = (
            interaction_locked or not state.can_apply
        )

    def on_prompt_block_editor_block_field_changed(
        self, event: PromptBlockEditor.BlockFieldChanged
    ) -> None:
        """Patch compiled previews in place while the child editor stays mounted."""
        editor = self.query_one("#library-prompt-block-editor", PromptBlockEditor)
        if event.state is not editor.state:
            event.stop()
            return
        self._sync_block_preview(event.state)

    def on_prompt_block_editor_block_action_requested(
        self, event: PromptBlockEditor.BlockActionRequested
    ) -> None:
        """Patch previews after add/move/duplicate/delete without recomposition."""
        editor = self.query_one("#library-prompt-block-editor", PromptBlockEditor)
        if event.state is not editor.state:
            event.stop()
            return
        self._sync_block_preview(event.state)

    def capture_live_block_state(self) -> PromptBlockEditorState:
        """Read accepted Basic input even before its Changed message is handled."""
        editor = self.query_one("#library-prompt-block-editor", PromptBlockEditor)
        state = editor.state
        if self.editor_mode != "basic" or self.basic_unavailable_reason:
            return editor.capture_live_state()
        for lane_id in ("system", "user"):
            lane = state.definition.lanes[0 if lane_id == "system" else 1]
            if len(lane.blocks) > 1:
                continue
            text = self.query_one(f"#library-prompt-{lane_id}", TextArea).text
            if lane.blocks:
                state = update_block(state, lane.blocks[0].id, content=text)
            elif text:
                preferred_id = "instructions" if lane_id == "system" else "message"
                existing_ids = {
                    block.id for ln in state.definition.lanes for block in ln.blocks
                }
                block_id = (
                    preferred_id
                    if preferred_id not in existing_ids
                    else f"basic-{lane_id}"
                )
                state = add_block(
                    state,
                    lane_id,
                    title="Instructions" if lane_id == "system" else "Message template",
                    content=text,
                    block_id=block_id,
                )
        return state

    @on(TextArea.Changed, "#library-prompt-system")
    @on(TextArea.Changed, "#library-prompt-user")
    async def _basic_prompt_text_changed(self, event: TextArea.Changed) -> None:
        """Reconcile live Basic lanes without replaying pre-mount text."""
        event.stop()
        self._sync_escape_hint()
        if self.editor_mode != "basic" or self.basic_unavailable_reason:
            return
        if self.editor_state is None or self.editor_state.block_editor_state is None:
            return
        editor = self.query_one("#library-prompt-block-editor", PromptBlockEditor)
        state = self.capture_live_block_state()
        if state == editor.state:
            return
        lane_id = "system" if event.text_area.id == "library-prompt-system" else "user"
        lane = state.definition.lanes[0 if lane_id == "system" else 1]
        if not lane.blocks:
            return
        block_id = lane.blocks[0].id
        # First-block reconciliation awaits a mount. Re-read both enabled
        # children afterward; their Changed messages can still be queued here.
        while state != editor.state:
            for live_lane in state.definition.lanes:
                for block in live_lane.blocks:
                    await editor.replace_block_state(block.id, state)
            state = self.capture_live_block_state()
        self._sync_block_preview(state)
        self.post_message(
            PromptBlockEditor.BlockFieldChanged(
                block_id, "content", event.text_area.text, state
            )
        )

    def _sync_escape_hint(self) -> None:
        """Re-read both Basic lanes and update the ``{{name}}`` authoring hint."""
        try:
            hint = self.query_one("#library-prompt-escape-hint", Static)
            system = self.query_one("#library-prompt-system", TextArea).text
            user = self.query_one("#library-prompt-user", TextArea).text
        except NoMatches:
            return
        if (system, user) == self._escape_hint_lanes:
            return
        self._escape_hint_lanes = (system, user)
        names = escaped_variable_names(system, user)
        hint.update(literal_brace_hint(names))
        hint.display = bool(names)

    def _sync_block_preview(self, state: PromptBlockEditorState) -> None:
        current = self.editor_state
        if current is not None:
            self.editor_state = replace(
                current,
                block_editor_state=state,
                artifact_type=state.artifact_type,
                compiled_system_preview=state.compiled_system,
                compiled_user_preview=state.compiled_user,
                system_prompt=state.compiled_system,
                user_prompt=state.compiled_user,
            )
        for selector, lane in (
            ("#library-prompt-system", state.definition.lanes[0]),
            ("#library-prompt-user", state.definition.lanes[1]),
        ):
            try:
                preview = self.query_one(selector, TextArea)
            except NoMatches:
                continue
            value = lane.blocks[0].content if len(lane.blocks) == 1 else ""
            if preview.text != value:
                with preview.prevent(TextArea.Changed):
                    preview.load_text(value)
        # The loads above suppress Changed, so an Advanced edit reaches the
        # Basic lanes without passing _basic_prompt_text_changed.
        self._sync_escape_hint()
