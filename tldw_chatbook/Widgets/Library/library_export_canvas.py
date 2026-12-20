"""Library export canvas: in-canvas chatbook export form (render-from-state)."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Static

from tldw_chatbook.Library.library_export_scope import ExportScope

from tldw_chatbook.Library.library_export_state import (
    CHOOSE_DESTINATION_COPY,
    DESTINATION_PLACEHOLDER_COPY,
    EXPORT_BUTTON_COPY,
    EXPORT_HEADER_COPY,
    EXPORT_RETRY_BUTTON_COPY,
    LibraryExportFormState,
    export_button_tooltip,
    media_quality_helper_copy,
)
from tldw_chatbook.Library.library_shell_state import (
    library_disabled_action_label,
)
from tldw_chatbook.Widgets.Library.library_canvas_sync import (
    PostRecomposeCallback,
)


def apply_library_export_submit_gate(
    submit_button: Button, state: LibraryExportFormState
) -> None:
    """Apply the Export submit gate: disabled, tooltip, AND marker label.

    task-4023 AC#1 (RC-07): the disabled marker lives in the label, so
    every code path that flips ``disabled`` must rebuild the label too --
    ``compose`` below plus the screen's two in-place patchers
    (``_apply_library_export_counts`` / the completion updater), which
    deliberately avoid recomposing the canvas. One shared helper keeps
    the three call sites from drifting (the recompose-discipline rule:
    any conditional a compose branch owns, the in-place updater must own
    too).

    Args:
        submit_button: The mounted ``#library-export-submit`` Button.
        state: The current export form state.

    Returns:
        None.
    """
    submit_button.disabled = not state.export_enabled
    # task-32232 AC#3: after a failed run the same button IS the retry --
    # say so, rather than leaving "Export bundle (.zip)" to be re-pressed
    # on faith (the ingest queue's "Retry this batch" grammar).
    submit_button.label = library_disabled_action_label(
        EXPORT_RETRY_BUTTON_COPY if state.error_line else EXPORT_BUTTON_COPY,
        submit_button.disabled,
    )
    # task-2858 AC#3 (LIB-11): F-018 -- the tooltip always explains either
    # what pressing Export will do or the SAME blocker ``disabled``
    # reflects.
    submit_button.tooltip = export_button_tooltip(state)
    # task-32362: the inline reason under the button is a fourth thing that
    # flips with ``disabled``, so it flips here too -- otherwise the
    # counts-landing patcher (which never recomposes) leaves it stale.
    # ``parent`` is None during ``compose``, where the caller sets it
    # directly; once mounted, ``query`` finds it without raising.
    if submit_button.parent is not None:
        for reason in submit_button.parent.query("#library-export-submit-reason"):
            reason.update(state.submit_blocked_reason)
            reason.display = bool(state.submit_blocked_reason)


class LibraryExportCanvas(PostRecomposeCallback, VerticalScroll):
    """Render the Library export canvas: scope summary + chatbook export form.

    ``VerticalScroll`` root (the L3a clipping lesson -- a plain ``Vertical``
    canvas clips content past the fold); every child is a stacked, full-
    width Button/Input/Static, mirroring ``LibraryIngestCanvas``. No
    ``Select`` -- the media-quality control opens a one-row choice strip
    (task-14902, ``library_choice_strip.py``) with ``✓`` on the active
    option, like the media canvas's type filter, since a plain ``Select``
    widget did not render reliably in the deployed TUI.

    Attributes:
        state: The canvas's full display state (built by
            ``build_library_export_form_state``): the scope summary, the
            form echo, and the Export gate.
    """

    def __init__(self, state: LibraryExportFormState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state = state
        self.add_class("w-fill")
        self.styles.min_width = 40

    def sync_state(self, state: LibraryExportFormState) -> None:
        """Rebuild only the mounted export canvas from a complete snapshot.

        Args:
            state: Complete export form state to render.
        """
        self.state = state
        self.refresh(recompose=True)

    def compose(self) -> ComposeResult:
        state = self.state
        yield Static(
            EXPORT_HEADER_COPY,
            id="library-export-header",
            classes="destination-section",
            markup=False,
        )
        with Horizontal(id="library-export-scope-switcher", classes="ds-toolbar"):
            for scope_kind, inactive_label, active_label in (
                ("everything", "Everything", "✓ Everything"),
                ("media", "Media", "✓ Media"),
                ("conversations", "Conversations", "✓ Conversations"),
                ("notes", "Notes", "✓ Notes"),
                ("prompts", "Prompts", "✓ Prompts"),
            ):
                active = state.scope.kind == scope_kind and not state.scope.ids
                btn = Button(
                    active_label if active else inactive_label,
                    id=f"library-export-scope-{scope_kind}",
                    classes=(
                        "library-canvas-action library-export-scope-choice is-active"
                        if active
                        else "library-canvas-action library-export-scope-choice"
                    ),
                    compact=True,
                    disabled=bool(state.running),
                )
                btn.export_scope_kind = scope_kind
                yield btn
        yield Static(
            state.scope_line,
            id="library-export-scope-line",
            markup=False,
        )
        exclusion_note = Static(
            "Skills, Collections, and Artifacts are exported separately from their own views.",
            id="library-export-exclusion-note",
            classes="library-export-quiet-line",
            markup=False,
        )
        exclusion_note.display = state.scope.kind == "everything"
        yield exclusion_note
        # Always composed (display-toggled, never conditionally yielded):
        # the empty-scope helper is the one widget whose presence can
        # change when the counts worker lands, and counts landing must
        # update this canvas IN PLACE -- a recompose would destroy a form
        # Input mid-keystroke, dropping keyboard focus (the typed text
        # survives via the screen's form dict; focus does not). See
        # ``LibraryScreen._apply_library_export_counts``.
        empty_line = Static(
            state.empty_scope_line,
            id="library-export-empty-line",
            classes="library-export-quiet-line",
            markup=False,
        )
        empty_line.display = bool(state.empty_scope_line)
        yield empty_line
        yield Static("Export name", classes="form-label", markup=False)
        yield Input(
            value=state.name,
            placeholder="Export name",
            id="library-export-name",
            classes="library-export-field",
        )
        yield Static("Description (optional)", classes="form-label", markup=False)
        yield Input(
            value=state.description,
            placeholder="Description (optional)",
            id="library-export-description",
            classes="library-export-field",
        )
        if state.show_media_fields:
            # TASK-45400.6 (LIB-06): local chatbook .zip exports write each
            # media item's text + keywords only and never package binary media
            # files. Omit the inert interactive quality knob and surface one
            # honest read-only note instead.
            yield Static(
                media_quality_helper_copy(state.media_quality),
                id="library-export-quality-helper",
                classes="library-export-quiet-line",
                markup=False,
            )
        yield Button(
            CHOOSE_DESTINATION_COPY,
            id="library-export-destination",
            classes="library-canvas-action",
            compact=True,
        )
        # task-32251 AC#3: a refused destination says why HERE, on the row
        # under the button that was just pressed -- not as a toast that has
        # already gone by the time the eye gets back.
        yield Static(
            state.destination
            or state.destination_error
            or DESTINATION_PLACEHOLDER_COPY,
            id="library-export-destination-line",
            classes="destination-purpose" if state.destination_error else "",
            markup=False,
        )
        if state.overwrite_line:
            yield Static(
                state.overwrite_line,
                id="library-export-overwrite-line",
                classes="library-export-quiet-line",
                markup=False,
            )
        # Always composed (display-toggled, never conditionally yielded) --
        # same reasoning as the empty-scope helper above: a running export's
        # completion (success or failure) updates these two lines IN PLACE
        # (never a recompose), so both must already be mounted for that
        # targeted update to find them. See
        # ``LibraryScreen._update_library_export_canvas_after_run``.
        status_line = Static(
            state.status_line,
            id="library-export-status-line",
            classes="library-export-quiet-line",
            markup=False,
        )
        status_line.display = bool(state.status_line)
        yield status_line
        error_line = Static(
            state.error_line,
            id="library-export-error-line",
            classes="library-export-error-line",
            markup=False,
        )
        error_line.display = bool(state.error_line)
        yield error_line
        # task-2858 AC#3 (LIB-12): the durable "Last export: ..." receipt --
        # always mounted (display-toggled), same discipline as the three
        # quiet lines above, since the screen's in-place completion
        # handler (``_update_library_export_canvas_after_run``) patches
        # this widget's text after a run finishes without a recompose.
        last_export_line = Static(
            state.last_export_line,
            id="library-export-last-line",
            classes="library-export-quiet-line",
            markup=False,
        )
        last_export_line.display = bool(state.last_export_line)
        yield last_export_line
        # task-32353 AC#2: what the button will actually write, stated
        # directly above it. Display-toggled rather than conditionally
        # yielded for the same reason as the quiet lines above -- the
        # counts-landing patcher updates it in place, never by recompose.
        consequence_line = Static(
            state.consequence_line,
            id="library-export-consequence-line",
            classes="library-export-quiet-line",
            markup=False,
        )
        consequence_line.display = bool(state.consequence_line)
        yield consequence_line
        contents = Static(
            "\n".join(state.contents_lines),
            id="library-export-contents",
            classes="library-export-quiet-line",
            markup=False,
        )
        contents.display = bool(state.contents_lines)
        yield contents
        submit_button = Button(
            EXPORT_BUTTON_COPY,
            id="library-export-submit",
            classes="library-canvas-action",
            compact=True,
        )
        # Disabled + marker label + F-018 reason tooltip in one place,
        # shared with the screen's in-place patchers (see
        # ``apply_library_export_submit_gate``).
        apply_library_export_submit_gate(submit_button, state)
        yield submit_button
        # task-32362: the reason reaches a keyboard-first user on the next
        # line, not only a hover tooltip -- the same inline-reason grammar
        # task-31981 gave the Reader's blocked Generate. Always mounted, so
        # the in-place gate patchers can toggle it alongside `disabled`.
        submit_reason = Static(
            state.submit_blocked_reason,
            id="library-export-submit-reason",
            classes="library-media-action-reason",
            markup=False,
        )
        submit_reason.display = bool(state.submit_blocked_reason)
        yield submit_reason
        cancel_button = Button(
            "Cancel",
            id="library-export-cancel",
            classes="library-canvas-action",
            compact=True,
        )
        cancel_button.display = bool(state.running)
        yield cancel_button

    def _sync_scope_switcher_layout(self) -> None:
        """Stack scope switcher vertically when horizontal buttons (~67 cols) would clip."""
        width = self.content_size.width or getattr(getattr(self.screen, "size", None), "width", 0)
        if width <= 0:
            return
        for switcher in self.query("#library-export-scope-switcher"):
            switcher.set_class(width < 70, "library-is-narrow")

    def on_mount(self) -> None:
        self._sync_scope_switcher_layout()

    def on_resize(self) -> None:
        self._sync_scope_switcher_layout()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle in-place Export scope switching without re-navigating (LIB-25)."""
        scope_kind = getattr(event.button, "export_scope_kind", None)
        if not scope_kind or self.state.running:
            return
        event.stop()
        if scope_kind == self.state.scope.kind and not self.state.scope.ids:
            return
        opener = getattr(self.screen, "_open_library_export_canvas", None)
        if callable(opener):
            self.screen.run_worker(opener(ExportScope(scope_kind)), exclusive=False)
