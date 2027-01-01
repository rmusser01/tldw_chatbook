"""Literal Textual projection for store-owned Console dispatch recovery."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleDispatchRecoveryState,
    ConsoleRunStatus,
)


@dataclass(frozen=True, slots=True)
class ConsoleDispatchRecoveryActionPresentation:
    """One model-owned action projected without changing its vocabulary."""

    action_id: str
    label: str
    enabled: bool
    disabled_reason: str


@dataclass(frozen=True, slots=True)
class ConsoleDispatchRecoveryPresentation:
    """Markup-neutral immutable input for the recovery widget."""

    visible: bool
    visible_copy: str
    warning: str
    actions: tuple[ConsoleDispatchRecoveryActionPresentation, ...]
    markup: bool = False
    #: TASK-34100.3.1 AC#7: why an offered action is unavailable, drawn on
    #: the panel. A disabled button's tooltip was its only explanation, and
    #: a click on a disabled button does nothing at all.
    reason: str = ""


DISPATCH_RECOVERY_BUSY_COPY = "Working… actions are disabled until it finishes."


def derive_dispatch_recovery_presentation(
    recovery: ConsoleDispatchRecoveryState | None,
) -> ConsoleDispatchRecoveryPresentation:
    """Project only literal UI-neutral state; never infer an action in Textual."""

    if recovery is None:
        return ConsoleDispatchRecoveryPresentation(False, "", "", ())
    # TASK-34100.5 AC#3: a turn refused before dispatch reads "Not sent".
    from tldw_chatbook.Chat.console_predispatch_block import presented_owner

    recovery = presented_owner(recovery) or recovery
    # In flight, every action shares the busy reason the warning line shows.
    reason = (
        ""
        if recovery.in_flight
        else " ".join(
            dict.fromkeys(
                action.disabled_reason
                for action in recovery.actions
                if not action.enabled and action.disabled_reason
            )
        )
    )
    return ConsoleDispatchRecoveryPresentation(
        visible=True,
        visible_copy=recovery.visible_copy,
        # TASK-33621.6 AC#4: a claimed action says it is running.
        warning=DISPATCH_RECOVERY_BUSY_COPY if recovery.in_flight else recovery.warning,
        actions=tuple(
            ConsoleDispatchRecoveryActionPresentation(
                action_id=action.action_id.value,
                label=action.label,
                enabled=action.enabled,
                disabled_reason=action.disabled_reason,
            )
            for action in recovery.actions
        ),
        reason=reason,
    )


class ConsoleDispatchRecoveryRegion(Widget):
    """Small recovery surface whose repeated in-flight intents are inert."""

    # TASK-34100.3.1 AC#7: in the Console, ``.ds-panel``'s padding (one row
    # top and bottom) outranks this region's own, so border and padding took
    # four of the 8 rows: at 80 columns the copy, the two-line duplicate
    # warning and the buttons, and no room for the two lines an unavailable
    # Retry anyway's reason wraps to. ``#console-dispatch-recovery`` drops
    # that vertical padding in ``css/features/_console_panels.tcss`` (a
    # class-default rule here cannot outrank the app sheet's ``.ds-panel``),
    # and the cap stays 8, so the transcript keeps its rows at 80x24 (a cap
    # of 10 left it none, re-review item 3). The buttons' row is
    # ``height: auto`` (it was 3): Console buttons are one row tall, and a
    # fixed 3 made every panel overflow its cap with a scroll thumb.
    BUNDLED_CSS = """
    ConsoleDispatchRecoveryRegion {
        display: none;
        height: auto;
        max-height: 8;
        padding: 0 1;
        overflow-y: auto;
    }

    ConsoleDispatchRecoveryRegion.-visible {
        display: block;
    }

    ConsoleDispatchRecoveryRegion Static {
        height: auto;
        width: 1fr;
    }

    ConsoleDispatchRecoveryRegion #console-dispatch-recovery-warning {
        color: $warning;
    }

    ConsoleDispatchRecoveryRegion #console-dispatch-recovery-actions {
        height: auto;
        width: 1fr;
    }

    ConsoleDispatchRecoveryRegion Button {
        min-width: 16;
        margin-right: 1;
    }
    """

    def __init__(
        self,
        recovery: ConsoleDispatchRecoveryState | None = None,
        *,
        session_id: str = "",
        on_action: Callable[[str, str, str, Callable[[], None]], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._session_id = session_id
        self._recovery_snapshot = recovery
        self._presentation = derive_dispatch_recovery_presentation(recovery)
        self._on_action = on_action
        self._assistant_message_id = (
            recovery.assistant_message_id if recovery is not None else ""
        )
        self._model_in_flight = recovery.in_flight if recovery is not None else False
        self._pending_intent: object | None = None
        self.set_class(self._presentation.visible, "-visible")

    def compose(self) -> ComposeResult:
        presentation = self._presentation
        yield Static(
            presentation.visible_copy,
            id="console-dispatch-recovery-copy",
            markup=False,
        )
        yield Static(
            self._warning_line(),
            id="console-dispatch-recovery-warning",
            markup=False,
        )
        buttons: list[Button] = []
        for action in presentation.actions:
            button = Button(
                action.label,
                id=f"console-dispatch-recovery-{action.action_id}",
                disabled=not action.enabled,
            )
            button.tooltip = action.disabled_reason or action.label
            buttons.append(button)
        # The reason is drawn whole, in the model's words, on a line above
        # the buttons: on the warning line when the panel has no warning (see
        # ``_warning_line``), else on a line of its own under the warning.
        # Beside the buttons it had 38 cells at 80 columns, too few for the
        # model's reason (review of 7ec429702b).
        if presentation.reason and presentation.warning:
            yield Static(
                presentation.reason,
                id="console-dispatch-recovery-reason",
                markup=False,
            )
        yield Horizontal(*buttons, id="console-dispatch-recovery-actions")

    def sync_recovery(
        self,
        session_id: str,
        recovery: ConsoleDispatchRecoveryState | None,
    ) -> bool:
        """Replace one immutable projection and recompose only when changed."""

        updated = derive_dispatch_recovery_presentation(recovery)
        assistant_message_id = (
            recovery.assistant_message_id if recovery is not None else ""
        )
        dropped_pending = False
        if session_id != self._session_id or recovery is not self._recovery_snapshot:
            dropped_pending = self._pending_intent is not None
            self._pending_intent = None
        self._recovery_snapshot = recovery
        self._model_in_flight = recovery.in_flight if recovery is not None else False
        presentation_changed = updated != self._presentation
        if (
            session_id == self._session_id
            and assistant_message_id == self._assistant_message_id
            and not presentation_changed
        ):
            if dropped_pending:  # no recompose follows: release the busy state
                self._show_pending(None)
            return False
        self._session_id = session_id
        self._assistant_message_id = assistant_message_id
        self._presentation = updated
        self.set_class(updated.visible, "-visible")
        if self.is_mounted and (updated.visible or presentation_changed):
            self.refresh(recompose=True, layout=True)
        return True

    def sync_from_store(self, store: Any, session_id: str) -> bool:
        """``sync_recovery`` with ``store``'s owner for ``session_id``.

        ChatScreen's composer sync calls this (TASK-33621.195 moved the read
        here from ``ChatScreen._sync_console_composer_action_state``).
        """
        return self.sync_recovery(
            session_id, store.dispatch_recovery_for_presentation(session_id)
        )

    def _warning_line(self) -> str:
        """The warning line's idle text: the warning, else the reason.

        TASK-34100.3.1 AC#7 (review r1): a panel with no warning of its own
        (an accepted or not-sent turn) says why on that line, which it would
        otherwise leave blank.
        """
        return self._presentation.warning or self._presentation.reason

    def _show_pending(self, action_id: str | None) -> None:
        """Acknowledge a pressed action at once, until its outcome arrives.

        TASK-33621.6 AC#4: Retry anyway left its row byte-identical for
        seconds until the reply came. The buttons now disable and the warning
        line says what is running; the model's own projection (in-flight
        reason, or the settled owner) replaces this on its next sync.
        """
        with contextlib.suppress(NoMatches):
            for action in self._presentation.actions:
                self.query_one(
                    f"#console-dispatch-recovery-{action.action_id}", Button
                ).disabled = action_id is not None or not action.enabled
            self.query_one("#console-dispatch-recovery-warning", Static).update(
                self._warning_line()
                if action_id is None
                else "Discarding…"
                if action_id == "discard"
                else "Retrying… actions are disabled until it finishes."
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Forward one enabled intent; repeated presses are ignored."""

        prefix = "console-dispatch-recovery-"
        button_id = event.button.id or ""
        if not button_id.startswith(prefix):
            return
        if self._model_in_flight:
            # TASK-34100.3.1 AC#7: the owner went in flight before this panel
            # repainted. Show the busy state now instead of ignoring the press.
            event.stop()
            self._show_pending(None)
            return
        if self._pending_intent is not None:
            return
        action_id = button_id.removeprefix(prefix)
        action = next(
            (
                item
                for item in self._presentation.actions
                if item.action_id == action_id and item.enabled
            ),
            None,
        )
        if action is None:
            return
        event.stop()
        if self._on_action is not None:
            token = self._pending_intent = object()
            self._show_pending(action_id)

            def complete() -> None:
                # A stale worker must not release a newer owner's/click's claim.
                if self._pending_intent is token:
                    self._pending_intent = None
                    self._show_pending(None)

            try:
                self._on_action(
                    self._session_id,
                    self._assistant_message_id,
                    action_id,
                    complete,
                )
            except Exception:
                complete()
                raise


#: How often a card for a reply another window is writing re-probes its lock.
DISPATCH_LIVENESS_PROBE_SECONDS = 1.0


def poll_dispatch_liveness(screen: Any) -> bool:
    """Re-probe a reply another Console window is writing (TASK-33621.195).

    Runs from the screen's existing send-controls poll. It does nothing unless
    an open chat's card says the reply is being written elsewhere, and then
    probes at most once a second. When that window lets go -- the reply
    settled, or the window died -- the owner is re-read from SQLite. The active
    chat is repainted: the card clears and the row shows the saved reply, or the
    crashed reply is offered for recovery. Any other chat announces such an
    offer (TASK-49402).

    Returns:
        Whether the active chat's owner changed and a repaint was scheduled.
    """
    controller = getattr(screen, "_console_chat_controller", None)
    store = getattr(controller, "store", None)
    held = [
        session.id
        for session in (store.sessions() if store is not None else ())
        if store.dispatch_recovery_held_elsewhere(session.id)
    ]
    if not held:
        return False
    now = time.monotonic()
    if now - getattr(screen, "_dispatch_liveness_probed_at", 0.0) < (
        DISPATCH_LIVENESS_PROBE_SECONDS
    ):
        return False
    screen._dispatch_liveness_probed_at = now
    repaint = False
    for session_id in held:
        if not store.refresh_dispatch_recovery_liveness(session_id):
            continue
        if session_id == store.active_session_id:
            repaint = True
        else:
            from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
                publish_background_recovery,
            )

            publish_background_recovery(
                controller, session_id, ConsoleRunStatus.BLOCKED
            )
    if not repaint:
        return False
    screen.call_after_refresh(screen._sync_native_console_chat_ui)
    return True


__all__ = [
    "DISPATCH_LIVENESS_PROBE_SECONDS",
    "DISPATCH_RECOVERY_BUSY_COPY",
    "ConsoleDispatchRecoveryActionPresentation",
    "ConsoleDispatchRecoveryPresentation",
    "ConsoleDispatchRecoveryRegion",
    "derive_dispatch_recovery_presentation",
    "poll_dispatch_liveness",
]
