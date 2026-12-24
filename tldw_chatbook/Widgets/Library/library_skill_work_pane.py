"""Permanent Skills work pane for Overview, Edit, Trust, Files, and import."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Markdown, Static

from tldw_chatbook.Library.library_skills_state import (
    SkillEditorState,
    SkillReaderMode,
    coerce_skill_reader_mode,
    skill_invocation_copy,
    skill_review_identity_line,
)

from .library_skills_canvas import (
    SKILL_REPLACES_BUILTIN_COPY,
    SKILL_RESET_BUILTIN_LABEL,
    LibrarySkillsListCanvas,
    skill_builtin_customize_consequence,
    skill_builtin_enabled_label,
    skill_builtin_reset_confirm_copy,
    skill_supporting_files_text,
)

#: What ``sync_builtin_reset`` shows, hides and focuses (TASK-34000.36 L-28).
_RESET_ARM_ID = "library-skill-reset-builtin"
_RESET_CANCEL_ID = "library-skill-reset-builtin-cancel"
_RESET_CONFIRM_PARTS = (
    "#library-skill-reset-builtin-confirm-copy",
    "#library-skill-reset-builtin-confirm-row",
)


class LibrarySkillWorkPane(LibrarySkillsListCanvas):
    """Render non-list Skills content while the concrete list stays mounted."""

    # TASK-34000.36 L-28: Escape withdraws an armed "Reset to built-in…"
    # (it presses Cancel); otherwise ``check_action`` lets it fall through
    # to the screen's own Escape (Back to the skills list).
    BINDINGS = [
        Binding("escape", "cancel_builtin_reset", "Cancel reset", show=False),
    ]

    def __init__(
        self,
        *,
        reader_mode: SkillReaderMode | str = "overview",
        **kwargs: Any,
    ) -> None:
        """Initialize the retained Skills work pane.

        Args:
            reader_mode: Initial Overview, Edit, Trust, or Files projection.
            **kwargs: Additional arguments forwarded to the Skills list canvas.
        """
        super().__init__(
            show_editor_trust=False,
            show_editor_files=False,
            **kwargs,
        )
        self.reader_mode = coerce_skill_reader_mode(reader_mode)
        self.remove_class("library-adaptive-reader-items")
        self.styles.min_width = 0

    def compose(self) -> ComposeResult:
        """Compose the active task, load state, or explicit reader mode.

        Returns:
            The widgets for import, loading, empty, or active reader content.
        """
        if self.import_open:
            yield Static(
                "Import skills",
                id="library-skill-import-heading",
                classes="destination-section",
                markup=False,
            )
            yield from self._compose_import_row()
            return
        if self.mode == "loading":
            yield from super().compose()
            return
        if self.mode == "preview" and self.builtin_preview is not None:
            yield from self._compose_builtin_preview(self.builtin_preview)
            return
        if self.mode != "editor" or self.editor_state is None:
            yield Static(
                "Select a skill to inspect it here.",
                id="library-skill-work-empty",
                classes="destination-purpose",
                markup=False,
            )
            return

        yield from self._compose_mode_strip()
        state = self.editor_state
        yield from self._compose_builtin_replacement(state)
        if self.reader_mode == "overview":
            region = Vertical(id="library-skill-overview-region")
            region.add_class("h-auto")
            with region:
                yield Static(state.name, classes="destination-section", markup=False)
                yield Static(
                    state.description or "No description set.",
                    classes="destination-purpose",
                    markup=False,
                )
                yield Static(
                    skill_invocation_copy(
                        state.user_invocable,
                        state.disable_model_invocation,
                    ),
                    id="library-skill-overview-invocation",
                    markup=False,
                )
                yield Static(
                    f"Version: {state.version if state.version is not None else 'unknown'}",
                    id="library-skill-overview-version",
                    markup=False,
                )
                yield Static(
                    f"Trust: {state.trust_status.replace('_', ' ')}",
                    id="library-skill-overview-trust",
                    markup=False,
                )
            return
        if self.reader_mode == "edit":
            region = Vertical(id="library-skill-edit-region")
            region.add_class("h-auto")
            with region:
                yield from self._compose_editor()
            return
        if self.reader_mode == "trust":
            region = Vertical(id="library-skill-trust-region")
            region.add_class("h-auto")
            with region:
                review_identity = skill_review_identity_line(self.active_review)
                yield Static(
                    review_identity,
                    id="library-skill-trust-review-identity",
                    markup=False,
                )
                yield from self._compose_trust_panel(state)
            return
        region = Vertical(id="library-skill-files-region")
        region.add_class("h-auto")
        with region:
            yield Static(
                "Supporting files", classes="destination-section", markup=False
            )
            yield Static(
                "Read-only in Library. File contents are not editable here.",
                id="library-skill-files-read-only",
                classes="destination-purpose",
                markup=False,
            )
            yield Static(
                skill_supporting_files_text(state.supporting_files),
                id="library-skill-supporting",
                markup=False,
            )

    def _compose_builtin_preview(self, preview: Mapping[str, Any]) -> ComposeResult:
        """Render a built-in skill read-only (TASK-32954, spec §3.5).

        Never the editor: a built-in has no draft to save or discard. The
        only actions are Customize (copy to the user's skills) and Enabled.
        TASK-34000.36 L-28 (AC#3): the line under them says what Customize
        will do; a preview that has not said whether the copy needs review
        warns (ruling R2).
        """
        region = Vertical(id="library-skill-builtin-preview")
        region.add_class("h-auto")
        with region:
            yield Static(
                f"{preview.get('name', '')} · Built-in (read-only)",
                classes="destination-section",
                markup=False,
            )
            back_row = Horizontal(classes="ds-toolbar")
            back_row.add_class("h-auto")
            with back_row:
                yield Button(
                    "‹ Back",
                    id="library-skill-builtin-back",
                    classes="library-canvas-action",
                    compact=True,
                )
            actions = Horizontal(classes="ds-toolbar")
            actions.add_class("h-auto")
            with actions:
                yield Button(
                    "Customize",
                    id="library-skill-builtin-customize",
                    classes="library-canvas-action",
                    compact=True,
                )
                # TASK-34000.36 L-11: the value in words; a Switch painted
                # both states alike apart from colour.
                yield Button(
                    skill_builtin_enabled_label(bool(preview.get("enabled", True))),
                    id="library-skill-builtin-enabled",
                    classes="library-canvas-action",
                    compact=True,
                )
            yield Static(
                skill_builtin_customize_consequence(
                    bool(preview.get("copy_needs_review", True))
                ),
                id="library-skill-builtin-consequence",
                classes="destination-purpose",
                markup=False,
            )
            yield Markdown(str(preview.get("content") or ""))

    def _compose_builtin_replacement(self, state: SkillEditorState) -> ComposeResult:
        """Say an open copy replaces its built-in, and offer the way back.

        TASK-34000.36 L-28 (ruling Q2 (a), TASK-45400.27): "Reset to
        built-in…" arms an inline confirm, Cancel left and Reset right. The
        arm and the confirm are both composed; ``sync_builtin_reset`` flips
        which one shows, in place, so typed text and focus survive.

        Args:
            state: The open skill's editor state.

        Returns:
            Nothing unless ``state`` is a user copy that replaces a built-in.
        """
        if not state.overrides_builtin or state.plugin_owned or self.is_create:
            return
        confirming = bool(self.builtin_reset_confirming)
        row = Horizontal(id="library-skill-replacement-row", classes="ds-toolbar")
        row.add_class("h-auto")
        with row:
            note = Static(
                SKILL_REPLACES_BUILTIN_COPY,
                id="library-skill-replaces-builtin",
                markup=False,
            )
            note.add_class("w-auto")
            yield note
            arm = Button(
                SKILL_RESET_BUILTIN_LABEL,
                id=_RESET_ARM_ID,
                classes="library-canvas-action library-skill-reset-builtin-action",
                compact=True,
            )
            arm.display = not confirming
            yield arm
        copy = Static(
            skill_builtin_reset_confirm_copy(
                state.name,
                tuple(item.name for item in state.supporting_files),
                builtin_off=bool(self.replaced_builtin_off),
            ),
            id="library-skill-reset-builtin-confirm-copy",
            classes="destination-purpose",
            markup=False,
        )
        copy.display = confirming
        yield copy
        confirm_row = Horizontal(
            id="library-skill-reset-builtin-confirm-row", classes="ds-toolbar"
        )
        confirm_row.add_class("h-auto")
        confirm_row.display = confirming
        with confirm_row:
            yield Button(
                "Cancel",
                id=_RESET_CANCEL_ID,
                classes="library-canvas-action library-skill-reset-builtin-action",
                compact=True,
            )
            yield Button(
                "Reset",
                id="library-skill-reset-builtin-confirm",
                classes="library-canvas-action library-skill-reset-builtin-action",
                compact=True,
            )

    def sync_builtin_reset(self, confirming: bool, *, focus: bool = False) -> None:
        """Arm or withdraw the Reset-to-built-in confirm in place.

        Records the value first, so the next canvas sync sees no change and
        does not recompose. With ``focus``, the target takes focus before the
        control it replaces is hidden, so the hide never hands focus to a
        neighbour (Cancel when arming: the safe default).

        Args:
            confirming: Show the confirm (``True``) or the arm (``False``).
            focus: Focus Cancel when arming, else "Reset to built-in…".
        """
        self.builtin_reset_confirming = confirming
        arms = self.query(f"#{_RESET_ARM_ID}")
        parts = [widget for selector in _RESET_CONFIRM_PARTS for widget in self.query(selector)]
        for widget in (parts if confirming else arms):
            widget.display = True
        if focus:
            target = self.query(f"#{_RESET_CANCEL_ID if confirming else _RESET_ARM_ID}")
            if target:
                self.screen.set_focus(target.first())
        for widget in (arms if confirming else parts):
            widget.display = False

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Claim Escape only while the Reset confirm row is on screen.

        Gated on the mounted, displayed confirm row (Cancel's), not the flag
        alone, so Escape is never consumed by a confirm that is not there.
        """
        if action == "cancel_builtin_reset":
            return bool(self.builtin_reset_confirming) and any(
                row.display for row in self.query(_RESET_CONFIRM_PARTS[1])
            )
        return super().check_action(action, parameters)

    def action_cancel_builtin_reset(self) -> None:
        """Escape on an armed Reset: the same as pressing its Cancel."""
        cancel = self.query(f"#{_RESET_CANCEL_ID}")
        if cancel:
            cancel.first().press()

    def release_owned_focus(self) -> None:
        """Drop focus held inside this pane before a recompose removes it.

        A removed focused child would otherwise hand focus to a neighbour,
        and ``restore_workflow_focus`` (which acts only when focus is gone or
        inside the pane) would never run. Today ``sync_state``'s same-ID
        preservation also blurs it on the way to a recompose; this keeps the
        Reset success path from depending on that.
        """
        focused = self.app.focused
        if focused is not None and self in focused.ancestors:
            self.screen.set_focus(None)

    def _compose_mode_strip(self) -> ComposeResult:
        """Render the four explicit Skills work modes."""
        toolbar = Horizontal(id="library-skill-mode-strip", classes="ds-toolbar")
        toolbar.add_class("h-auto")
        with toolbar:
            for mode, label, active_label in (
                ("overview", "Overview", "✓ Overview"),
                ("edit", "Edit", "✓ Edit"),
                ("trust", "Trust", "✓ Trust"),
                ("files", "Files", "✓ Files"),
            ):
                is_active = self.reader_mode == mode
                classes = "library-canvas-action"
                if is_active:
                    classes = f"{classes} -active is-active"
                yield Button(
                    active_label if is_active else label,
                    id=f"library-skill-mode-{mode}",
                    classes=classes,
                    compact=True,
                    disabled=self.is_create and mode != "edit",
                )

    def sync_state(
        self,
        *,
        reader_mode: SkillReaderMode | str = "overview",
        **kwargs: Any,
    ) -> None:
        """Apply the current work projection and recompose only on change.

        Args:
            reader_mode: Requested Overview, Edit, Trust, or Files projection.
            **kwargs: Additional state forwarded to the Skills list canvas.
        """
        requested = coerce_skill_reader_mode(reader_mode)
        if requested == self.reader_mode and all(
            getattr(self, key, object()) == value for key, value in kwargs.items()
        ):
            return
        if kwargs.get("import_in_flight") and not self.import_in_flight:
            focused = self.app.focused
            if focused is not None and self in focused.ancestors:
                # The accepted import disables every form control. Detach its
                # outgoing focus before same-ID preservation can retain one.
                self.screen.set_focus(None)
        self.reader_mode = requested
        super().sync_state(**kwargs)

    def _after_recompose(self) -> None:
        super()._after_recompose()
        self.call_after_refresh(self.restore_workflow_focus)

    def restore_workflow_focus(self) -> None:
        """Keep the current workflow reachable without replacing newer focus."""
        if (
            not self.is_attached
            or self.app.screen is not self.screen
            or not self.is_on_screen
            or self._recompose_required
        ):
            return
        focused = self.app.focused
        if focused is not None:
            if self not in focused.ancestors or not focused.is_attached:
                return
            if not focused.disabled:
                focused.scroll_visible(animate=False)
                return
            # A trust transition can disable the modal's return target.
            self.screen.set_focus(None)
        if self.import_open:
            if self.import_in_flight:
                return
            selector = (
                "#library-skills-import-review"
                if self.import_review_name
                else "#library-skills-import-path"
            )
        elif self.mode == "editor" and self.reader_mode == "trust":
            selector = "#library-skill-trust-review"
            candidates = self.query(selector)
            if not candidates or candidates.first().disabled:
                selector = "#library-skill-mode-trust"
        elif self.mode == "editor":
            selector = f"#library-skill-mode-{self.reader_mode}"
            candidates = self.query(selector)
            if not candidates or candidates.first().disabled:
                selector = "#library-skill-mode-overview"
        elif self.mode == "preview":
            # TASK-34000.36 L-28: Reset to built-in lands on the built-in's
            # own first action.
            selector = "#library-skill-builtin-customize"
        else:
            return
        candidates = self.query(selector)
        if candidates:
            # Synchronous, not ``focus()``: a deferred focus left the next
            # recompose's restore seeing no focus and writing it again.
            self.screen.set_focus(candidates.first())
