"""Existing owned operations, loaded only on their actual execution path."""

from __future__ import annotations

from typing import Any

import tldw_chatbook.UI.Console_Modules.workspace as host
from tldw_chatbook.UI.Console_Modules.session import request_console_repaint


async def refresh_resumed_session(self, store: Any, session: Any) -> None:
    """Give a freshly loaded saved chat its agent markers and live names.

    Safe to repeat: a joined load may be refreshed by more than one opener.

    Args:
        store: Console chat store that owns the session.
        session: Restored session, before its first presentation.
    """
    # Re-derive display-only agent TOOL markers from AgentRunsDB and
    # overlay them onto the restored active-path view.
    store.apply_resume_marker_overlay(
        session.id,
        self._inject_resume_agent_markers(
            store.messages_for_session(session.id), session.persisted_conversation_id
        ),
    )
    # Live identity re-resolution on resume (task-32481, ADR-346):
    # refresh the display name from the live card/profile. Dev's
    # hydration already set the label from the persisted snapshot,
    # which stays as the fallback when live resolution fails.
    if (
        session.runtime_backend == "local"
        and session.assistant_kind == "character"
        and session.character_id is not None
    ):
        resolved_character_name = await self._resolve_resumed_character_name(
            session.character_id
        )
        if resolved_character_name:
            session.character_name = resolved_character_name
            if session.settings is not None:
                session.settings = host.replace(
                    session.settings,
                    character_label=resolved_character_name,
                )
    elif session.assistant_kind == "persona" and session.assistant_id:
        # Persona sessions carry no local projection; the display name
        # is re-resolved from the live profile on every resume
        # (ADR-346), for local and server backends alike.
        persona_name = await self._resolve_resumed_persona_name(
            session.assistant_id, session.runtime_backend
        )
        session.assistant_name = persona_name or None
        if persona_name:
            # One-name invariant: a persona session never shows a
            # stale character label.
            session.character_name = None
        if session.settings is not None:
            session.settings = host.replace(session.settings, character_label="")
    elif session.settings is not None:
        session.settings = host.replace(session.settings, character_label="")


async def undo_failed_open(
    self, store: Any, prior_session_id: str | None, opened_id: str | None = None
) -> None:
    """Go back to the chat before a failed open, unless the user has moved on.

    Args:
        store: Console chat store the open worked on.
        prior_session_id: Chat that was in front when the open began.
        opened_id: The opened chat, once this open may have put it in front.
    """
    if store.active_session_id in (None, prior_session_id, opened_id):
        await self._restore_console_session_after_failed_open(store, prior_session_id)
    else:
        request_console_repaint(self._screen)


def remove_restored_row(
    self,
    store: Any,
    session: Any,
    cleanup_owner: object,
    prior_active_session_id: str | None = None,
) -> bool:
    """Undo one opener's saved chat, and take a tab it already had off the strip.

    Pressing a tab whose chat is gone would end the Console screen.

    Args:
        store: Console chat store that owns the session.
        session: The exact row to remove.
        cleanup_owner: This opener's claim on the row.
        prior_active_session_id: Chat to show if the row is in front.

    Returns:
        True when the row was removed; False if it is kept for someone else.
    """
    removed = store.rollback_restored_session(
        session.id,
        expected_session=session,
        prior_active_session_id=prior_active_session_id,
        cleanup_owner=cleanup_owner,
    )
    # With no chat in front, a sync pass makes a blank one at once (the app runs
    # tasks eagerly). The restore that follows a failed open repaints instead.
    if removed and store.active_session_id is not None:
        request_console_repaint(self._screen)
    return removed


def character_activation_start(self) -> tuple[str | None, int]:
    """Return the chat in front and the store's activation epoch."""
    store = self._ensure_console_chat_store()
    return store.active_session_id, store.active_session_epoch()


def user_left_character_activation(
    self,
    request: host.LocalCharacterConversationTarget
    | host.CharacterConversationActivationRequest,
    start: tuple[str | None, int],
) -> bool:
    """Tell a user who went to another chat apart from an open that failed.

    Only a chat that was still there at the last switch can have been left: a
    Console mounting for the first time makes a blank chat, and closing the tab
    in front shows its neighbour.

    Args:
        request: The chat being activated.
        start: ``character_activation_start`` when the activation began.

    Returns:
        True when the user went to another chat; a failed open that put the
        starting chat back does not count.
    """
    from ...Chat.console_conversation_activation import (
        CharacterConversationActivationRequest,
    )

    target = (
        request.target
        if isinstance(request, CharacterConversationActivationRequest)
        else request
    )
    store = self._ensure_console_chat_store()
    prior_session_id, start_epoch = start
    epoch = store.active_session_epoch()
    if epoch == start_epoch or (
        store.active_session_id == prior_session_id
        and (store.failed_open_left or (None, None))[1] == epoch
    ):
        return False
    chats = {row.id: row.persisted_conversation_id for row in store.sessions()}
    return (
        prior_session_id in store._session_mru
        and store.active_session_id in chats
        and chats[store.active_session_id] != target.conversation_id
    )


def keep_superseded_activation(self, owned_runtime: object) -> None:
    """Leave the opened chat in its tab, unless the user has closed it already.

    Args:
        owned_runtime: This activation's handle, or None if it opened nothing.
    """
    from ...Chat.console_chat_store import ConsoleSavedSessionCleanup

    store = self._ensure_console_chat_store()
    if (
        isinstance(owned_runtime, ConsoleSavedSessionCleanup)
        and owned_runtime.matches(store._sessions.get(owned_runtime.session.id))
        and store.restored_cleanup_session(owned_runtime.owner) is owned_runtime.session
    ):
        store.publish_restored_session(
            owned_runtime.session, cleanup_owner=owned_runtime.owner
        )


async def settle_superseded_activation(
    self, owned_runtime: object, *, failed: bool, finalize_visible: Any
) -> None:
    """Leave the user in the chat they went to, on this Console.

    Args:
        owned_runtime: This activation's handle, or None if it opened nothing.
        failed: The open also failed: remove its chat and say so here.
        finalize_visible: Promotes this Console over its caller, or None.
    """
    if failed:
        try:
            await self._rollback_character_conversation_activation(owned_runtime)
        except Exception:  # noqa: BLE001 - the user keeps their chat either way
            host.logger.opt(exception=True).error(
                "Could not remove a failed character chat after the user moved"
            )
        self.app_instance.notify(
            "The conversation could not be opened.", severity="warning"
        )
    else:
        keep_superseded_activation(self, owned_runtime)
    # On another screen by now, the user is not in this Console to be kept.
    if (
        finalize_visible is not None
        and getattr(self._screen, "is_attached", True)
        and self._screen.app.screen is self._screen
    ):
        await finalize_visible()


async def _open_character_conversation_activation(
    self,
    request: host.LocalCharacterConversationTarget
    | host.CharacterConversationActivationRequest,
) -> host.ConsoleActivationCommit:
    """Open a target and capture only this call's claim on its runtime session."""
    from ...Chat.console_conversation_activation import (
        CharacterConversationActivationRequest,
        ConsoleActivationCommit,
    )

    target = (
        request.target
        if isinstance(request, CharacterConversationActivationRequest)
        else request
    )
    from .research_workspace_handoff import drop_for_newer_choice

    drop_for_newer_choice(self._screen)
    store = self._ensure_console_chat_store()
    from ...Chat.console_chat_store import ConsoleSavedSessionCleanup

    cleanup_owner = object()
    start = character_activation_start(self)
    try:
        opened = bool(
            await self.open_console_workspace_conversation(
                target.conversation_id,
                resume_if=lambda: (
                    not user_left_character_activation(self, target, start)
                ),
                restore_cleanup_owner=cleanup_owner,
            )
        )
    except BaseException:
        # The caller has no handle yet, so release a claim on a joined load here.
        joined = store.restored_cleanup_session(cleanup_owner)
        if joined is not None:
            remove_restored_row(self, store, joined, cleanup_owner)
        raise
    session = next(
        (
            row
            for row in store.sessions()
            if row.persisted_conversation_id == target.conversation_id
        ),
        None,
    )
    owned = (
        ConsoleSavedSessionCleanup(session, cleanup_owner)
        if session is not None
        else None
    )
    if not opened and owned is not None:
        # Never shown: release this claim on a row another opener may still hold.
        await _rollback_character_conversation_activation(self, owned)
        owned = None
    if opened:
        # Widget.focus() is queued by Textual. This committed Character
        # boundary must establish focus before the immediate exact-visible
        # proof, including when activation began in a Context row.
        try:
            epoch = store.active_session_epoch()
            projected = await self._screen._sync_native_console_transcript()
            await host.asyncio.sleep(host._CHARACTER_PRESENTATION_YIELD_SECONDS)
            from ..Screens.chat_screen import _console_screen_is_torn_down as torn_down

            if (
                projected is False
                or not self._screen_running_accessor()
                or torn_down(self._screen)
                or self._ensure_console_chat_store() is not store
                or store.active_session_epoch() != epoch
            ):
                return ConsoleActivationCommit(opened=False, owned_runtime_token=owned)
            self._screen.set_focus(self._screen.query_one("#console-native-composer"))
        except host.asyncio.CancelledError:
            # The caller has not received ownership yet. Settle only this
            # exact cold runtime synchronously, then let it restore prior UI.
            if owned is not None and owned.matches(
                store._sessions.get(owned.session.id)
            ):
                remove_restored_row(self, store, owned.session, owned.owner)
            raise
        except Exception:  # noqa: BLE001 - preserve the owned token for rollback
            host.logger.opt(exception=True).warning(
                "Could not focus the committed character conversation"
            )
            opened = False
    return ConsoleActivationCommit(opened=opened, owned_runtime_token=owned)


async def _rollback_character_conversation_activation(
    self, owned_runtime: object
) -> bool:
    """Remove only the exact hydrated runtime owned by this activation."""

    from ...Chat.console_chat_store import ConsoleSavedSessionCleanup

    if not isinstance(owned_runtime, ConsoleSavedSessionCleanup):
        return False
    store = self._ensure_console_chat_store()
    if not owned_runtime.matches(store._sessions.get(owned_runtime.session.id)):
        return False
    return remove_restored_row(self, store, owned_runtime.session, owned_runtime.owner)


def _commit_character_conversation_activation(self, owned_runtime: object) -> None:
    """Publish only after the outer exact visibility/focus attempt commits."""
    from ...Chat.console_chat_store import ConsoleSavedSessionCleanup

    if isinstance(owned_runtime, ConsoleSavedSessionCleanup):
        store = self._ensure_console_chat_store()
        if not owned_runtime.matches(store._sessions.get(owned_runtime.session.id)):
            raise RuntimeError(
                "Character conversation owner changed before publication."
            )
        store.publish_restored_session(
            owned_runtime.session, cleanup_owner=owned_runtime.owner
        )
