"""Console screen command and inspector jump actions kept out of ``ChatScreen``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...Chat.console_command_grammar import (
    KIND_COMMAND,
    REWIND_COMMAND_NAME,
    CommandParse,
)
from ...Constants import TAB_SETTINGS
from ...state.settings_config_models import SettingsCategoryId
from ...Widgets.Console.console_composer_menu_modal import ACTION_SIDE_QUESTION
from ..Navigation.main_navigation import NavigateToScreen
from . import composer_run_controls as run_controls

if TYPE_CHECKING:
    from ..Screens.chat_screen import ChatScreen


def open_console_side_question(screen: ChatScreen) -> None:
    """Open the side-question modal for the active conversation (``/side``)."""
    if screen._console_setup_modal_blocking():
        return
    screen._dismiss_console_conversation_action_menus()
    run_controls.run_composer_menu_action(screen, ACTION_SIDE_QUESTION)


def export_console_conversation_markdown(screen: ChatScreen) -> None:
    """Export the active conversation as Markdown (``/export``)."""
    if screen._console_setup_modal_blocking():
        return
    if not screen._console_may_open_dialog():
        return
    screen._dismiss_console_conversation_action_menus()
    session = screen._session._active_native_console_session()
    if session is None:
        screen.app_instance.notify(
            "Open a conversation to export it as Markdown.",
            severity="warning",
        )
        return
    from ...Chat.console_conversation_actions import ConversationMenuTarget
    from . import markdown_export

    target = ConversationMenuTarget(
        conversation_id=session.conversation_id,
        title=str(getattr(session, "title", "") or ""),
        native_session_id=session.id,
        has_messages=screen._console_target_has_messages(
            session.id, session.conversation_id
        ),
    )
    screen.run_worker(
        markdown_export.save_conversation_markdown(screen, target),
        exclusive=True,
        group=markdown_export.SAVE_MARKDOWN_WORKER_GROUP,
    )


def open_console_rewind(screen: ChatScreen) -> None:
    """Open the rewind modal for the active conversation (``/rewind``)."""
    if screen._console_setup_modal_blocking():
        return
    if not screen._console_may_open_dialog():
        return
    screen._dismiss_console_conversation_action_menus()
    screen.run_worker(
        screen._console_command_rewind(
            CommandParse(
                kind=KIND_COMMAND,
                name=REWIND_COMMAND_NAME,
                args="",
            )
        ),
        exclusive=True,
        group="console-rewind",
    )


def open_subagent_settings(screen: ChatScreen) -> None:
    """Jump directly to Settings ▸ Agents from the Console Run Inspector."""
    screen.post_message(
        NavigateToScreen(
            TAB_SETTINGS,
            screen_context={"category": SettingsCategoryId.AGENTS.value},
        )
    )
