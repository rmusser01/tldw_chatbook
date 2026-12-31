"""Land a qualified Research workspace after Console finishes attaching."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...app_services import read_workspace_registry
from ..Navigation.conversation_settings_navigation import ConsoleProviderReturnTarget
from ..Navigation.pending_handoff_store import HandoffChannel

if TYPE_CHECKING:
    from ..Screens.chat_screen import ChatScreen


async def queue_workspace_handoff(
    screen: ChatScreen,
    ref: object,
    *,
    create_chat: bool,
) -> None:
    """Keep the asked workspace until Console has attached.

    Navigation calls this before Console is shown, so a chat link that an
    earlier visit left unopened is dropped before it could open over this one.
    """
    from ...Research_Workspace.contracts import (
        QualifiedWorkspaceRef,
        WorkspaceDataSource,
    )

    if (
        not isinstance(ref, QualifiedWorkspaceRef)
        or ref.data_source is not WorkspaceDataSource.LOCAL
    ):
        return
    await screen._retire_resume_navigation_startup()
    older = [
        HandoffChannel.CONSOLE_CONVERSATION_RESUME,
        HandoffChannel.CONSOLE_FLEET_COMPLETION,
    ]
    # Settings' way back to the chat that opened provider setup.
    if isinstance(screen._pending_console_provider_return, ConsoleProviderReturnTarget):
        screen._pending_console_provider_return = None
        older.append(HandoffChannel.CONVERSATION_SETTINGS_RETURN)
    for channel in older:
        screen.app_instance.pending_handoffs.clear_pending(channel)
    screen._pending_research_console_workspace = (ref.workspace_id, create_chat)


def consume_workspace_handoff(screen: ChatScreen) -> None:
    pending = screen._pending_research_console_workspace
    if (
        pending is None
        or not screen._console_attach_reconciled
        or not screen._is_active_console_screen()
    ):
        return
    screen._pending_research_console_workspace = None
    workspace_id, create_chat = pending
    registry = read_workspace_registry(screen.app_instance)
    record = registry.get_workspace(workspace_id) if registry is not None else None
    if record is None or record.archived:
        screen.app_instance.notify(
            "Choose an active Local workspace in Research.", severity="warning"
        )
        return
    if create_chat:
        screen.run_worker(
            screen._create_console_chat_in_workspace(workspace_id),
            exclusive=True,
            group="console-workspace-new-chat",
        )
    elif not record.active:
        screen._workspace.activate_workspace_id(workspace_id)
