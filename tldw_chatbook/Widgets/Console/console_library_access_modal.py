"""Per-conversation Console Library authority editor."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, RadioButton, RadioSet, Static

from tldw_chatbook.Chat.console_display_state import (
    ConsoleLibraryPolicyDisplayState,
)
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleAutoRetrieve,
    ConsoleLibraryPolicyCandidate,
    ConsoleLibraryPolicySnapshot,
)
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_GLYPH_RADIO_SELECTED,
    LIBRARY_GLYPH_RADIO_UNSELECTED,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


@dataclass(frozen=True, slots=True)
class ConsoleLibraryPolicySaveOutcome:
    """Bounded result returned to the modal by its persistence controller."""

    status: Literal["saved", "conflict", "unavailable", "error"]
    snapshot: ConsoleLibraryPolicySnapshot
    copy: str


class ConsoleAccessRadioButton(RadioButton):
    """RadioButton whose selected state is structural, not colour-only.

    TASK-25831, mirroring the wizard's SetupRadioButton (TASK-1497): stock
    ToggleButton renders ONE constant BUTTON_INNER glyph and conveys on/off
    purely through that glyph's colour. Measured live in this modal, the off
    state painted 1.42:1 against its track -- indistinguishable in a
    monochrome terminal, in any text capture, and to anyone reading the
    plain-text layer, which is WCAG 1.4.1 (use of colour). The glyph itself
    switches here, from the Library legend's radio pair.

    task-32464: that pair used to be two literals here, which is how this
    surface kept painting the legend's "blocked" glyph on an unselected
    radio while task-32303 moved the RAG modal's toggles onto the shared
    constants. Radios stay carved out of the ☑/☐ selection pair (a radio
    offers one choice, not many -- see ``library_shell_state``), but they
    read their glyphs from the same one place, so a legend change cannot
    pass this surface by again.
    """

    @property
    def _button(self):
        # BUTTON_INNER is ToggleButton's documented per-instance glyph seam;
        # set immediately before the parent property renders so it shadows
        # the class attribute per state. Same technique as SetupRadioButton.
        self.BUTTON_INNER = (
            LIBRARY_GLYPH_RADIO_SELECTED
            if self.value
            else LIBRARY_GLYPH_RADIO_UNSELECTED
        )
        return super()._button


class ConsoleLibraryAccessModal(SafeModalDismissMixin, ModalScreen[None]):
    """Edit automatic retrieval and assistant access as independent axes."""

    SAFE_MODAL_CONTENT = "#console-library-access"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    BUNDLED_CSS = """
    ConsoleLibraryAccessModal {
        align: center middle;
    }

    #console-library-access {
        width: 76;
        max-width: 96%;
        height: auto;
        max-height: 96%;
        border: tall $border;
        background: $surface;
        padding: 0 2;
    }

    #console-library-access-body {
        height: auto;
        min-height: 0;
        max-height: 16;
        border: none;
        scrollbar-gutter: stable;
    }

    .console-library-access-axis {
        height: auto;
        margin: 0;
    }

    .console-library-access-local,
    .console-library-access-axis-copy {
        height: auto;
        color: $text-muted;
    }

    .console-library-access-local {
        margin-bottom: 0;
    }

    .console-library-access-axis-title {
        height: auto;
        text-style: bold;
    }

    .console-library-access-actions {
        height: 1;
        min-height: 1;
        max-height: 1;
        margin-top: 1;
    }

    #console-library-access .console-library-access-actions Button {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        max-height: 1;
        border: none;
        padding: 0;
        margin-right: 1;
    }

    #library-access-feedback {
        color: $text-muted;
        margin-top: 1;
    }
    """

    def __init__(
        self,
        *,
        snapshot: ConsoleLibraryPolicySnapshot,
        state: ConsoleLibraryPolicyDisplayState,
        save_policy: Callable[
            [ConsoleLibraryPolicyCandidate],
            Awaitable[ConsoleLibraryPolicySaveOutcome],
        ],
        reload_policy: Callable[[], Awaitable[ConsoleLibraryPolicySnapshot]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._snapshot = snapshot
        self._state = state
        self._save_policy = save_policy
        self._reload_policy = reload_policy
        self._operation_pending = False
        self._suppress_changes = False
        self._dirty = False

    def on_mount(self) -> None:
        """Focus the first usable policy choice.

        No super().on_mount(): the dispatcher already invokes
        SafeModalDismissMixin.on_mount (which captures the opener's focus)
        separately for this Mount event (TASK-31822).
        """
        self.call_after_refresh(self._focus_initial_control)

    def _focus_initial_control(self) -> None:
        feedback = self.query_one("#library-access-feedback", Static)
        if feedback.can_focus:
            feedback.focus()
            return
        if self._state.editing_enabled:
            self.query_one("#library-auto-policy", RadioSet).focus()

    def compose(self) -> ComposeResult:
        with Vertical(id="console-library-access"):
            yield Static("Library access", classes="console-modal-header")
            yield Static(
                self._state.source_status,
                id="library-access-status",
                markup=False,
            )
            yield Static(
                "Stored only on this device. This conversation policy is not synced.",
                classes="console-library-access-local",
                markup=False,
            )
            with VerticalScroll(id="console-library-access-body"):
                yield Static(
                    "Automatic retrieval",
                    classes="console-library-access-axis-title",
                )
                yield Static(
                    "Choose whether the app searches your Library before each send.",
                    classes="console-library-access-axis-copy",
                    markup=False,
                )
                with RadioSet(
                    id="library-auto-policy",
                    classes="console-library-access-axis",
                ):
                    yield ConsoleAccessRadioButton(
                        "Never",
                        value=(
                            self._snapshot.auto_retrieve is ConsoleAutoRetrieve.NEVER
                        ),
                        id="library-auto-never",
                        disabled=not self._state.editing_enabled,
                    )
                    yield ConsoleAccessRadioButton(
                        "Automatic",
                        value=(
                            self._snapshot.auto_retrieve
                            is ConsoleAutoRetrieve.AUTOMATIC
                        ),
                        id="library-auto-automatic",
                        disabled=not self._state.editing_enabled,
                    )
                yield Static(
                    "Agent Library access",
                    classes="console-library-access-axis-title",
                )
                yield Static(
                    "Choose whether the agent may access your Library during work.",
                    classes="console-library-access-axis-copy",
                    markup=False,
                )
                with RadioSet(
                    id="library-agent-policy",
                    classes="console-library-access-axis",
                ):
                    yield ConsoleAccessRadioButton(
                        "Blocked",
                        value=(
                            self._snapshot.assistant_access
                            is ConsoleAssistantLibraryAccess.BLOCKED
                        ),
                        id="library-agent-blocked",
                        disabled=not self._state.editing_enabled,
                    )
                    yield ConsoleAccessRadioButton(
                        "Allowed",
                        value=(
                            self._snapshot.assistant_access
                            is ConsoleAssistantLibraryAccess.ALLOWED
                        ),
                        id="library-agent-allowed",
                        disabled=not self._state.editing_enabled,
                    )
                yield Static(
                    self._state.provider_intent_label,
                    id="library-access-provider",
                    classes="console-library-access-axis-copy",
                    markup=False,
                )
                yield Static(
                    self._state.resolved_destination_label,
                    id="library-access-destination",
                    classes="console-library-access-axis-copy",
                    markup=False,
                )
                feedback = Static(
                    self._state.feedback_copy,
                    id="library-access-feedback",
                    markup=False,
                )
                feedback.display = bool(self._state.feedback_copy)
                feedback.can_focus = self._state.feedback in {
                    "conflict",
                    "unavailable",
                    "error",
                }
                yield feedback
            with Horizontal(classes="console-library-access-actions"):
                yield Button(
                    "Save",
                    id="library-access-save",
                    variant="primary",
                    disabled=not self._state.save_enabled,
                )
                yield Button("Cancel", id="library-access-cancel")
                reload_button = Button("Reload", id="library-access-reload")
                reload_button.display = self._state.feedback == "conflict"
                yield reload_button
                retry_button = Button(
                    "Compare / Retry",
                    id="library-access-compare-retry",
                )
                retry_button.display = self._state.feedback == "conflict"
                yield retry_button
                discard = Button(
                    "Discard changes",
                    id="library-access-discard",
                    variant="warning",
                )
                discard.display = False
                yield discard

    def _candidate(self) -> ConsoleLibraryPolicyCandidate:
        automatic = self.query_one("#library-auto-automatic", RadioButton).value
        allowed = self.query_one("#library-agent-allowed", RadioButton).value
        return ConsoleLibraryPolicyCandidate(
            auto_retrieve=(
                ConsoleAutoRetrieve.AUTOMATIC
                if automatic
                else ConsoleAutoRetrieve.NEVER
            ),
            assistant_access=(
                ConsoleAssistantLibraryAccess.ALLOWED
                if allowed
                else ConsoleAssistantLibraryAccess.BLOCKED
            ),
        )

    def _refresh_dirty_state(self) -> None:
        if self._suppress_changes:
            return
        candidate = self._candidate()
        self._dirty = (
            candidate.auto_retrieve is not self._snapshot.auto_retrieve
            or candidate.assistant_access is not self._snapshot.assistant_access
        )
        self.query_one("#library-access-save", Button).disabled = (
            not self._dirty
            or self._operation_pending
            or not self._state.editing_enabled
        )
        # TASK-25824 / Qodo review (PR #2256): the cancel control is relabelled
        # "Keep editing" when a dirty close is refused. Returning to a clean
        # state -- a successful save, or the user reverting by hand -- makes a
        # cancel dismiss immediately, so the label and the discard option have
        # to come back with it. Leaving "Keep editing" on a button that
        # dismisses recreates exactly the ambiguity this relabel removed.
        if not self._dirty:
            self.query_one("#library-access-cancel", Button).label = "Cancel"
            self.query_one("#library-access-discard", Button).display = False

    @on(RadioSet.Changed)
    def _policy_changed(self, event: RadioSet.Changed) -> None:
        event.stop()
        self._refresh_dirty_state()

    def _set_feedback(
        self,
        copy: str,
        *,
        conflict: bool = False,
        focus: bool = False,
    ) -> None:
        feedback = self.query_one("#library-access-feedback", Static)
        feedback.update(copy)
        feedback.display = bool(copy)
        feedback.can_focus = focus
        self.query_one("#library-access-reload", Button).display = conflict
        self.query_one("#library-access-compare-retry", Button).display = conflict
        if focus:
            feedback.focus()

    def _set_snapshot_controls(
        self,
        snapshot: ConsoleLibraryPolicySnapshot,
    ) -> None:
        self._suppress_changes = True
        try:
            self.query_one("#library-auto-never", RadioButton).value = (
                snapshot.auto_retrieve is ConsoleAutoRetrieve.NEVER
            )
            self.query_one("#library-auto-automatic", RadioButton).value = (
                snapshot.auto_retrieve is ConsoleAutoRetrieve.AUTOMATIC
            )
            self.query_one("#library-agent-blocked", RadioButton).value = (
                snapshot.assistant_access is ConsoleAssistantLibraryAccess.BLOCKED
            )
            self.query_one("#library-agent-allowed", RadioButton).value = (
                snapshot.assistant_access is ConsoleAssistantLibraryAccess.ALLOWED
            )
        finally:
            self._suppress_changes = False

    async def _save(self) -> None:
        if self._operation_pending or not self._dirty:
            return
        self._operation_pending = True
        save = self.query_one("#library-access-save", Button)
        save.disabled = True
        self._set_feedback("Saving…")
        try:
            outcome = await self._save_policy(self._candidate())
        except Exception:
            self._operation_pending = False
            self._set_feedback(
                "Save failed. Your unsaved choices are still here.",
                focus=True,
            )
            self._refresh_dirty_state()
            return
        finally:
            self._operation_pending = False

        if outcome.status == "saved":
            self._snapshot = outcome.snapshot
            self._dirty = False
            self._set_feedback(outcome.copy)
        elif outcome.status == "conflict":
            self._set_feedback(outcome.copy, conflict=True, focus=True)
        else:
            self._set_feedback(outcome.copy, focus=True)
        self._refresh_dirty_state()

    async def _reload(self, *, preserve_candidate: bool) -> None:
        if self._operation_pending:
            return
        candidate = self._candidate()
        self._operation_pending = True
        self._set_feedback("Reloading…")
        try:
            snapshot = await self._reload_policy()
        except Exception:
            self._set_feedback(
                "Reload failed. Your unsaved choices are still here.",
                conflict=True,
                focus=True,
            )
            return
        finally:
            self._operation_pending = False
        self._snapshot = snapshot
        self._set_snapshot_controls(snapshot)
        if preserve_candidate:
            self._set_snapshot_controls(
                ConsoleLibraryPolicySnapshot(
                    auto_retrieve=candidate.auto_retrieve,
                    assistant_access=candidate.assistant_access,
                    policy_revision=snapshot.policy_revision,
                    source=snapshot.source,
                    error_code=snapshot.error_code,
                )
            )
        self._set_feedback(
            "Reloaded the latest saved policy."
            if not preserve_candidate
            else "Compared with the latest policy; retrying your choices."
        )
        self._refresh_dirty_state()
        if preserve_candidate:
            await self._save()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if self._dirty:
            self._set_feedback(
                "Unsaved changes. Save them or choose Discard changes.",
                focus=True,
            )
            self.query_one("#library-access-discard", Button).display = True
            # TASK-25824: with Discard on screen, "Cancel" stops meaning
            # "abandon my edits" and starts meaning "stay here" -- the same
            # word for two different outcomes. Name the outcome instead, so
            # the pair reads Keep editing / Discard changes.
            self.query_one("#library-access-cancel", Button).label = "Keep editing"
            return
        self.dismiss_safe_once(None)

    async def confirm_quit(self) -> bool:
        """Ask before Ctrl+Q discards unsaved policy choices (TASK-33622.10).

        Returns:
            True to let the quit proceed; False to keep editing.
        """
        if not self._dirty:
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Your Library access choices are not saved."
        )

    @on(Button.Pressed)
    async def _button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if not button_id or not button_id.startswith("library-access-"):
            return
        event.stop()
        if button_id == "library-access-save":
            await self._save()
        elif button_id == "library-access-cancel":
            await self.request_safe_cancel(source="cancel")
        elif button_id == "library-access-discard":
            self._dirty = False
            self.dismiss_safe_once(None)
        elif button_id == "library-access-reload":
            await self._reload(preserve_candidate=False)
        elif button_id == "library-access-compare-retry":
            await self._reload(preserve_candidate=True)


__all__ = [
    "ConsoleLibraryAccessModal",
    "ConsoleLibraryPolicySaveOutcome",
]
