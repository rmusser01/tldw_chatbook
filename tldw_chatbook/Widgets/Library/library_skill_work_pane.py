"""Permanent Skills work pane for Overview, Edit, Trust, Files, and import."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Markdown, Static, Switch

from tldw_chatbook.Library.library_skills_state import (
    SkillReaderMode,
    coerce_skill_reader_mode,
    skill_invocation_copy,
    skill_review_identity_line,
)

from .library_skills_canvas import (
    LibrarySkillsListCanvas,
    skill_supporting_files_text,
)


class LibrarySkillWorkPane(LibrarySkillsListCanvas):
    """Render non-list Skills content while the concrete list stays mounted."""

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
                "Read-only in Library's Files view. Author text supporting files and scripts in Edit mode; binary files remain view-only.",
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
        """
        region = Vertical(id="library-skill-builtin-preview")
        region.add_class("h-auto")
        with region:
            yield Static(
                f"{preview.get('name', '')} · Built-in (read-only)",
                classes="destination-section",
                markup=False,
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
                label = Static(" Enabled ", markup=False)
                label.add_class("w-auto")
                yield label
                yield Switch(
                    value=bool(preview.get("enabled", True)),
                    id="library-skill-builtin-enabled",
                )
            yield Markdown(str(preview.get("content") or ""))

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
            if (
                self._post_recompose_callback is not None
                and not getattr(self, "_recompose_required", False)
            ):
                callback = self._post_recompose_callback
                self._post_recompose_callback = None
                self.call_after_refresh(callback)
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
        else:
            return
        candidates = self.query(selector)
        if candidates:
            candidates.first().focus()
