"""Composer overflow menu: the composer ``Menu`` button's action list.

task-1680: the composer's action row is width-bounded, so new actions go
behind one menu button rather than growing the row. Each entry returns a
stable action id; the screen owns what each id does. task-2154.14: the
button is labeled "Menu" in words (DS-01) -- a bare ☰ glyph had a
tooltip-only identity.
"""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.UI.Console_Modules.composer_menu_entries import (  # noqa: F401
    ACTION_ATTACH_CONTEXT,
    ACTION_BUDDY,
    ACTION_DICTATE,
    ACTION_GENERATE_CAPTION,
    ACTION_GENERATE_IMAGE,
    ACTION_GENERATE_VIDEO,
    ACTION_IMPERSONATE,
    ACTION_IMPROVE_CURRENT_DRAFT,
    ACTION_LIBRARY_ACCESS,
    ACTION_PASTE_IMAGE,
    ACTION_PROMPTS,
    ACTION_SAVE_CHAT,
    ACTION_SAVE_CHATBOOK,
    ACTION_SAVE_PROMPT_DRAFT,
    ACTION_SEARCH_LIBRARY,
    ACTION_SIDE_QUESTION,
    ACTION_TOGGLE_AUTO_SPEAK,
    ACTION_TOGGLE_HANDS_FREE,
    ACTION_UNDO_PROMPT_IMPROVEMENT,
    ComposerMenuEntry,
    _save_chat_copy,
    build_composer_menu_entries,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


class ConsoleComposerMenuModal(SafeModalDismissMixin, ModalScreen["str | None"]):
    """Pick one composer action; dismisses with its action id."""

    DEFAULT_CSS = """
    ConsoleComposerMenuModal {
        align: center middle;
    }

    #console-composer-menu {
        width: 56;
        height: auto;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    /* Height only. Alignment and spacing live in the app stylesheet
       (_agentic_terminal.tcss) -- Button's own rules outrank this block,
       so stating them here would measurably do nothing (TASK-25825). */
    .console-composer-menu-item {
        width: 100%;
        height: 3;
    }

    .console-composer-menu-hint {
        color: $text-muted;
    }

    /* Sits directly under the disabled row it explains. `$warning` rather
       than `$text-muted`: the earlier live pass measured disabled-label
       contrast at ~1.1:1, so muting the explanation too would make the
       reason as unreadable as the state it explains. */
    .console-composer-menu-reason {
        color: $text-warning;
        margin: 0 0 1 2;
        width: 100%;
    }
    """

    SAFE_MODAL_CONTENT = "#console-composer-menu"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    def __init__(
        self,
        *,
        attachment_kind: str = "none",
        ephemeral: bool = False,
        can_save_chatbook: bool = False,
        draft_available: bool = False,
        improvement_undo_available: bool = False,
        save_enables_capture: bool | None = None,
        next_send_capture: bool | None = None,
        mixin_count: int | None = 0,
        voice_folded: bool = False,
        dictation_state: str = "idle",
        auto_speak_enabled: bool = False,
        auto_speak_paused: bool = False,
        hands_free_active: bool = False,
        hands_free_starting: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the menu.

        Args:
            attachment_kind: ``"image"``, ``"other"`` or ``"none"``, which
                decides whether Generate Caption is actionable and what its
                disabled row explains.
            ephemeral: Whether the active session is temporary, which
                decides whether the Save chat row is offered at all.
            can_save_chatbook: Whether a Chatbook artifact is available,
                which decides whether the Save as Chatbook row is actionable.
            draft_available: Whether the active composer has a nonblank draft.
            improvement_undo_available: Whether a Prompt change can be undone.
            save_enables_capture: Whether saving the temporary chat turns
                capture on, which decides the Save chat row's wording; None
                when unknown.
            next_send_capture: The one-time Next send Capture choice, which
                the Save chat hint names when it differs.
            voice_folded: Whether `Dictate ▾` is folded behind Menu at narrow active runs.
            **kwargs: Forwarded to ``ModalScreen``.
        """
        super().__init__(**kwargs)
        self._entries = build_composer_menu_entries(
            attachment_kind=attachment_kind,
            ephemeral=ephemeral,
            can_save_chatbook=can_save_chatbook,
            draft_available=draft_available,
            improvement_undo_available=improvement_undo_available,
            save_enables_capture=save_enables_capture,
            next_send_capture=next_send_capture,
            mixin_count=mixin_count,
            voice_folded=voice_folded,
            dictation_state=dictation_state,
            auto_speak_enabled=auto_speak_enabled,
            auto_speak_paused=auto_speak_paused,
            hands_free_active=hands_free_active,
            hands_free_starting=hands_free_starting,
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="console-composer-menu"):
            yield Static("Composer actions", classes="console-modal-header")
            for entry in self._entries:
                button = Button(
                    entry.label,
                    id=f"console-composer-menu-{entry.action_id}",
                    classes="console-composer-menu-item",
                )
                button.disabled = not entry.enabled
                button.tooltip = entry.description
                yield button
                # A disabled row must SAY why on screen. The tooltip alone
                # made "disabled with a stated reason" a promise the TUI
                # never kept -- hovering is not a gesture keyboard users
                # make, and the dimming alone reads as "broken". Only
                # disabled rows carry the line, so the menu stays compact
                # in the common case where everything is available.
                if not entry.enabled:
                    yield Static(
                        entry.description,
                        classes="console-composer-menu-reason",
                        markup=False,
                    )
            yield Static(
                "Esc closes without changing your draft.",
                classes="console-composer-menu-hint",
                markup=False,
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        prefix = "console-composer-menu-"
        if not button_id.startswith(prefix):
            return
        event.stop()
        self.dismiss(button_id[len(prefix) :])
