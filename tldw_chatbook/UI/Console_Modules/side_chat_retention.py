"""Explicit transfers from one disposable side question to its original Console."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ...Chat.console_ephemeral import blocked_reason
from ...Utils.input_validation import escape_markup, validate_text_input
from ...Widgets.Console.console_selection_menu import ConsoleSelectionNoteRequested
from .review_selection import SideAnswerNoteSource


def _app_value(read: Callable[[], Any]) -> Any:
    """``read()`` of one public app attribute, or None when the app lacks it.

    The side question reads the app's services by attribute, not by name
    (TASK-46540); an owner without one (a test double) reads None, as the
    by-name reads' defaults did.
    """
    try:
        return read()
    except AttributeError:
        return None


def _source_stamp(screen: Any, store: Any) -> tuple[Any, ...] | None:
    """Read resident ownership only, including changes away and back."""
    if store is None or not store.active_session_id:
        return None
    session_id = store.active_session_id
    session = store._sessions.get(session_id)
    if session is None or store.has_pending_workspace_projection(session_id):
        return None
    app = screen.app_instance
    policy = _app_value(lambda: app.runtime_policy)
    destination = session.library_destination_runtime.resolved_destination
    return (
        session_id,
        session.incarnation_id,
        session.conversation_binding_revision,
        session.ephemeral,
        session.runtime_backend,
        destination,
        getattr(destination, "history_disclosure_fingerprint", ""),
        store.sync_v2_server_profile_id,
        store.sync_v2_authenticated_principal_id,
        store.sync_v2_workspace_scope,
        store.persistence,
        getattr(store.persistence, "db", None),
        session.workspace_id,
        store.workspace_context.active_workspace_id,
        store.active_session_epoch(),
        store.conversation_context_epoch(session_id),
        store.session_settings_revision(session_id),
        policy.snapshot() if policy is not None else None,
        _app_value(lambda: app.current_runtime_backend),
        _app_value(lambda: app.active_server_id),
    )


@dataclass(frozen=True, eq=False)
class _NotesDestination:
    service: Any
    local: Any
    template: Any
    path: str
    owner: str
    cached_database: Any

    @classmethod
    def capture(cls, screen: Any) -> _NotesDestination | None:
        """Pin even a cold first-use route without opening SQLite on the UI loop."""
        app = screen.app_instance
        service = _app_value(lambda: app.notes_scope_service)
        local = getattr(service, "local_notes_service", None)
        template = getattr(local, "unified_db_template", None)
        path = getattr(template, "db_path_str", None)
        if not path or not callable(getattr(service, "save_note", None)):
            return None
        owner = screen._message._console_notes_owner_id()
        database = getattr(local, "_db_instances", {}).get(owner)
        if database is not None and database.db_path_str != path:
            return None
        return cls(service, local, template, path, owner, database)

    def is_current(self, screen: Any) -> bool:
        current = self.capture(screen)
        return (
            current is not None
            and current.service is self.service
            and current.local is self.local
            and current.template is self.template
            and current.path == self.path
            and current.owner == self.owner
            and (
                self.cached_database is None
                or current.cached_database is self.cached_database
            )
        )


class SideChatRetention:
    """Keep deliberate side-answer transfers bound to the Console that opened them."""

    def __init__(self, screen: Any) -> None:
        self._screen = screen
        self._store = screen._console_chat_store
        self._origin = _source_stamp(screen, self._store)
        self._session_id = self._store.active_session_id if self._store else None
        self._composer = screen._console_composer_or_none()
        self._notes = _NotesDestination.capture(screen)
        self._note_to_open: str | None = None

    def origin_is_current(self) -> bool:
        """Check the captured chat, branch, workspace, source and selection visit."""
        return (
            self._origin is not None
            and self._screen.is_mounted
            and self._screen._console_chat_store is self._store
            and self._origin == _source_stamp(self._screen, self._store)
        )

    async def _parent_available(self) -> bool:
        # A Library/browser delete can tombstone a durable conversation while
        # its native tab still exists. Ordinary stream updates need no DB read.
        session = self._store._sessions.get(self._session_id)
        if session is None:
            return False
        conversation_id = session.persisted_conversation_id
        if conversation_id is None:
            return True
        from ...DB.base_db import run_owned_db_call

        persistence = self._store.persistence
        reader = getattr(persistence, "get_conversation_version", None)
        if not callable(reader):
            return False
        try:
            version = await run_owned_db_call(
                getattr(persistence, "db", None),
                reader,
                conversation_id,
                _read_only=True,
            )
        except Exception:
            return False
        return (
            type(version) is int
            and version > 0
            and session.persisted_conversation_id == conversation_id
        )

    def _notes_current(self) -> bool:
        return self._notes is not None and self._notes.is_current(self._screen)

    async def retain(
        self,
        action: str,
        answer: str,
        partial: bool,
        is_current: Callable[[], bool],
    ) -> bool:
        """Stage or persist exactly the requested visible answer.

        Args:
            action: Explicit modal destination.
            answer: Answer text for this response only.
            partial: Whether the response ended before completion.
            is_current: Whether this modal and answer still own the request.

        Returns:
            True once the original destination accepted the answer.

        Raises:
            ValueError: The answer or its original destination is unavailable.
        """

        def current() -> bool:
            return is_current() and self.origin_is_current()

        if not current() or not await self._parent_available() or not current():
            raise ValueError(
                "The originating chat or its context changed. Reopen the side question."
            )
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or not validate_text_input(answer, max_length=len(answer), allow_html=True)
        ):
            raise ValueError("This answer cannot be retained.")
        if action == "add-to-draft":
            composer = self._screen._console_composer_or_none()
            if (
                composer is None
                or composer is not self._composer
                or not composer.is_mounted
                or self._screen._console_visible_draft_session_id != self._session_id
                or composer._shows_draft_being_sent()
                or composer.raw_cli_draft_authority() is not None
            ):
                raise ValueError(
                    "The originating message draft is unavailable. Try again when it is editable."
                )
            text = f"[Partial side answer]\n{answer}" if partial else answer
            if not self._screen._insert_prompt_text_into_composer(text, replace=False):
                raise ValueError("The originating message draft is unavailable.")
            return True
        if action not in {"create-note", "create-and-go"}:
            raise ValueError("Unknown side-answer action.")
        reason = blocked_reason(
            "save-as-note", ephemeral=self._store.session_is_ephemeral(self._session_id)
        )
        if reason:
            raise ValueError(reason)
        if not self._notes_current():
            raise ValueError(
                "The original Notes destination changed or is unavailable."
            )

        def may_save() -> bool:
            return current() and self._notes_current()

        request = ConsoleSelectionNoteRequested(
            answer,
            source_session_id=self._session_id,
            open_note=action == "create-and-go",
        )
        worker = self._screen._review_selection.request_selection_action(
            request, side_answer=SideAnswerNoteSource(partial, may_save)
        )
        # Dismissing the modal retires its waiter. An already-issued Console
        # write still owns its result and its in-flight deduplication latch.
        note_id = await asyncio.shield(worker.wait()) if worker is not None else None
        if not note_id:
            raise ValueError(
                "The answer could not be saved to the original Notes destination."
            )
        if action == "create-and-go":
            if current() and not await self._parent_available():
                self._show_saved_receipt(note_id)
            else:
                self._note_to_open = note_id
        return True

    def open_saved_note(self) -> None:
        """Handoff the exact saved ID once the requesting modal has dismissed."""
        note_id, self._note_to_open = self._note_to_open, None
        if not note_id:
            return
        if (
            self.origin_is_current()
            and self._screen.app.screen is self._screen
            and self._notes_current()
            and self._screen._message.open_console_selection_note(
                note_id,
                destination_current=lambda: (
                    self.origin_is_current() and self._notes_current()
                ),
            )
        ):
            return
        self._show_saved_receipt(note_id)

    def _show_saved_receipt(self, note_id: str) -> None:
        self._screen.notify(
            f"Note saved ({escape_markup(note_id)}). Open it in Library > Notes.",
            severity="warning",
        )
