"""Saved-conversations controller for the Personas workbench screen.

Owns the conversations feature block extracted from ``PersonasScreen``:
listing a character's saved conversations, opening one in the read-only
center view, and the Send-to-Console-draft / Open-in-Library actions. The
screen keeps the compose chrome, ``_show_center``, ``_stage_handoff``, and
the thin ``@on`` handlers that delegate here, mirroring the
``CCPCharacterHandler`` pattern (a class holding a reference to its screen).
"""

# ruff: noqa: BLE001

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.css.query import QueryError
from textual.widgets import Button, Input

from ...Character_Chat.Character_Chat_Lib import (
    process_db_messages_to_ui_history,
    retrieve_conversation_messages_for_ui,
)
from ...Character_Chat.character_conversation_navigation import (
    CharacterConversationCursor,
    CharacterConversationNavigationService,
    CharacterKeywordSnapshot,
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
)
from ...Constants import (
    CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID,
    LIBRARY_MODE_CONVERSATIONS,
    LIBRARY_NAV_CONTEXT_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_MODE,
    PERSONAS_CONVERSATIONS_PAGE_SIZE,
    TAB_CHAT,
    TAB_LIBRARY,
)
from ...Widgets.Persona_Widgets.personas_conversation_transcript_widget import (
    PersonasConversationTranscriptWidget,
)
from ...Widgets.Persona_Widgets.personas_inspector_pane import PersonasInspectorPane
from ..Navigation.main_navigation import NavigateToScreen

if TYPE_CHECKING:
    from ...Chat.console_conversation_activation import (
        CharacterConversationActivationRequest,
    )
    from ..Navigation.character_conversation_navigation import (
        RoleplayCharacterConversationLink,
    )
    from ..Screens.personas_screen import PersonasScreen


logger = logger.bind(module="PersonasConversationsController")

#: The read-only transcript view (PersonasConversationTranscriptWidget's own id).
_CONVERSATION_VIEW_ID = "#personas-conversation-transcript-view"

#: Cap on the transcript text staged into a Console handoff body.
_HANDOFF_TRANSCRIPT_CHAR_LIMIT = 6000

#: One extra fetched row is the pagination sentinel.
_CONVERSATIONS_FETCH_LIMIT = PERSONAS_CONVERSATIONS_PAGE_SIZE + 1
#: Duplicate-only seek continuations allowed before yielding to another user action.
_CONVERSATIONS_MAX_AUTO_HOPS = 4


class PersonasConversationsController:
    """Handles the saved-conversations region for ``PersonasScreen``."""

    def __init__(self, screen: PersonasScreen) -> None:
        self.screen = screen
        # Conversations listed for the selected character (id -> title) and
        # the conversation currently open in the read-only center view.
        self._conversation_rows: dict[str, str] = {}
        self._conversation_activation_requests: dict[
            str, CharacterConversationActivationRequest
        ] = {}
        self._open_character_id: str | None = None
        self._open_conversation_id: str | None = None
        self._open_conversation_title: str = ""
        self._open_conversation_transcript: str = ""
        self._open_conversation_truncated: bool = False
        # Id of the conversation whose transcript actually finished loading;
        # set only by show_conversation_view so the Send-to-Console-draft
        # handler can tell an in-flight load from a completed one.
        self._loaded_conversation_id: str | None = None
        self._failed_conversation_id: str | None = None
        self._preview_attempt: object | None = None
        self._resume_in_flight_attempts: dict[str, object] = {}
        self._resume_cancellation: object | None = None
        self._list_character_id: str | None = None
        self._loaded_conversation_ids: set[str] = set()
        self._next_conversation_cursor: (
            CharacterConversationCursor | tuple[Any, str] | int | None
        ) = None
        self._conversation_query = ""
        self._conversation_total = 0
        self._requested_conversation_id: str | None = None
        self._has_more_conversations = False
        self._conversation_list_phase: str | None = None
        self._conversation_list_attempt: object | None = None
        self._conversation_page_revision: int | None = None
        self._conversation_keyword_snapshot: CharacterKeywordSnapshot | None = None
        self._conversation_attempt_boundaries: list[
            CharacterConversationCursor | tuple[Any, str] | int | None
        ] = []

    def reset(self) -> None:
        try:
            self.screen.query_one(
                PersonasInspectorPane
            ).invalidate_conversation_render()
        except QueryError:
            pass
        self._reset_conversation_browse()
        self._resume_in_flight_attempts = {}

    # ===== Listing =====

    async def load_conversations(self, character_id: str) -> None:
        """Reset browsing for ``character_id`` and schedule its first page."""
        self._hide_shown_preview()
        self._reset_conversation_browse(str(character_id))
        attempt = self._claim_conversation_page(initial=True)
        if attempt is None:
            return
        rendered = False
        try:
            rendered = await self.screen.query_one(
                PersonasInspectorPane
            ).show_conversations_loading(attempt)
        except Exception:
            logger.opt(exception=True).warning(
                "Could not render the conversations loading state."
            )
        if rendered and self._owns_conversation_page(str(character_id), None, attempt):
            self._schedule_conversation_page(initial=True, attempt=attempt)
        elif not rendered:
            await self._recover_owned_conversation_render_failure(
                str(character_id), None, True, attempt
            )

    async def search_conversations(self, query: str) -> None:
        """Start a new exact-character Keyword generation for the current card."""

        # An explicit new query abandons the old exact-row seek, not its identity
        # in favor of a substitute row. Ordinary browsing owns the new results.
        if (
            getattr(self.screen, "_pending_character_conversation_link", None)
            is not None
        ):
            self.screen._pending_character_conversation_link = None
        self._requested_conversation_id = None
        self._conversation_query = str(query or "").strip()
        character_id = self._list_character_id
        if character_id is not None:
            await self.load_conversations(character_id)

    def adopt_typed_query(self) -> None:
        """Use the search box's text, in case opening a chat dropped its search."""
        if getattr(self.screen, "_pending_character_conversation_link", None) is None:
            try:
                search = self.screen.query_one("#personas-conversations-search", Input)
            except QueryError:
                return
            self._conversation_query = search.value.strip()

    def synchronize_deep_link_query(self, query: str) -> None:
        """Synchronize controller and visible query without duplicate search."""

        value = str(query or "").strip()
        self._conversation_query = value
        try:
            search = self.screen.query_one("#personas-conversations-search", Input)
        except QueryError:
            return
        if search.value != value:
            with search.prevent(Input.Changed):
                search.value = value

    def request_conversation_focus(self, conversation_id: str) -> None:
        """Focus a deep-linked row after its owned page commits."""

        self._requested_conversation_id = str(conversation_id).strip() or None

    def exact_link_problem(self, link: RoleplayCharacterConversationLink) -> str | None:
        """Re-fence one exact link using only authoritative SQLite metadata.

        Returns:
            Recovery copy for a stale/unavailable target, otherwise None.
        """

        db = self.screen._character_db()
        with db.transaction() as connection:
            authority = db.get_local_authority_id()
            if authority != link.character.data_authority_id:
                return "The active Data Profile changed."
            row = connection.execute(
                "SELECT c.deleted, c.runtime_backend, c.assistant_kind, "
                "c.assistant_authority_id, c.character_id, card.deleted AS card_deleted "
                "FROM conversations AS c LEFT JOIN character_cards AS card "
                "ON card.id = c.character_id WHERE c.id = ?",
                (link.conversation_id,),
            ).fetchone()
            if row is None or row["deleted"]:
                return "The exact conversation is no longer available."
            if (
                row["runtime_backend"] != "local"
                or row["assistant_kind"] != "character"
                or row["assistant_authority_id"] != authority
                or row["character_id"] != link.character.character_id
                or row["card_deleted"] is None
                or row["card_deleted"]
            ):
                return (
                    "The exact conversation no longer belongs to this saved character."
                )
            if db.get_character_conversation_search_revision() != link.data_revision:
                return "Results changed. Retry to refresh this exact conversation."
        return None

    def reveal_deep_link_row(self, link: RoleplayCharacterConversationLink) -> None:
        """Reveal a proved exact row after compact pane layout has settled."""

        request = self._conversation_activation_requests.get(link.conversation_id)
        if (
            not self.screen.is_mounted
            or self.screen.app.screen is not self.screen
            or request is None
            or request.target.character != link.character
            or request.data_revision != link.data_revision
            or self._conversation_query != link.query.strip()
        ):
            return
        try:
            self.screen.query_one(PersonasInspectorPane).focus_conversation(
                link.conversation_id
            )
        except (QueryError, ValueError):
            pass

    async def request_older_conversations(self) -> None:
        """Handle the actionable Load/Retry tail without starting duplicates."""
        if self._conversation_list_attempt is not None:
            return
        phase = self._conversation_list_phase
        if phase == "initial-retry":
            initial = True
        elif phase == "append-retry" or (
            phase == "ready" and self._has_more_conversations
        ):
            initial = False
        else:
            return

        attempt = self._claim_conversation_page(initial=initial)
        if attempt is None:
            return
        character_id = self._list_character_id
        cursor = self._next_conversation_cursor
        if character_id is None:
            return
        rendered = False
        try:
            inspector = self.screen.query_one(PersonasInspectorPane)
            if initial:
                rendered = await inspector.show_conversations_loading(attempt)
            else:
                rendered = await inspector.show_older_conversations_loading(attempt)
        except Exception:
            logger.opt(exception=True).warning(
                "Could not render the conversations loading state."
            )
        if rendered and self._owns_conversation_page(character_id, cursor, attempt):
            self._schedule_conversation_page(initial=initial, attempt=attempt)
        elif not rendered:
            await self._recover_owned_conversation_render_failure(
                character_id, cursor, initial, attempt
            )

    def _reset_conversation_browse(self, character_id: str | None = None) -> None:
        """Invalidate an active list read and clear memory-only browse state."""
        self.close_conversation_preview()
        self._conversation_list_attempt = None
        self._conversation_page_revision = None
        self._conversation_keyword_snapshot = None
        self._list_character_id = character_id
        self._conversation_rows = {}
        self._conversation_activation_requests = {}
        self._loaded_conversation_ids = set()
        self._next_conversation_cursor = None
        self._has_more_conversations = False
        self._conversation_list_phase = None
        self._conversation_attempt_boundaries = []

    def _claim_conversation_page(self, *, initial: bool) -> object | None:
        character_id = self._list_character_id
        if character_id is None or self._conversation_list_attempt is not None:
            return None
        attempt = object()
        self._conversation_list_attempt = attempt
        self._conversation_list_phase = (
            "initial-loading" if initial else "append-loading"
        )
        self._conversation_attempt_boundaries = [self._next_conversation_cursor]
        return attempt

    def _schedule_conversation_page(self, *, initial: bool, attempt: object) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        character_id = self._list_character_id
        if character_id is None or self._conversation_list_attempt is not attempt:
            return
        cursor = self._next_conversation_cursor
        self.screen.run_worker(
            partial(
                run_finite_local_worker,
                self._load_conversations_sync,
                character_id,
                cursor,
                initial,
                attempt,
            ),
            name="_load_conversations_sync",
            thread=True,
            exclusive=True,
            group="personas-conversations",
        )

    def _load_conversations_sync(
        self,
        character_id: str,
        cursor: CharacterConversationCursor | tuple[Any, str] | int | None,
        initial: bool,
        attempt: object,
    ) -> None:
        """Fetch one saved-conversation page off the UI thread."""
        try:
            db = self.screen._character_db()
            if hasattr(db, "get_local_authority_id"):
                service = CharacterConversationNavigationService(db)
                key = ResolvedLocalCharacterKey(
                    db.get_local_authority_id(), int(character_id)
                )
                if self._conversation_query:
                    service.ensure_keyword_index()
                    page = service.keyword_search(
                        self._conversation_query,
                        character=key,
                        offset=cursor if isinstance(cursor, int) else 0,
                        limit=PERSONAS_CONVERSATIONS_PAGE_SIZE,
                    )
                else:
                    typed_cursor = (
                        cursor
                        if isinstance(cursor, CharacterConversationCursor)
                        else None
                    )
                    page = service.page_for_character(
                        key,
                        cursor=typed_cursor,
                        limit=PERSONAS_CONVERSATIONS_PAGE_SIZE,
                    )
                records = tuple(
                    {
                        "id": row.target.conversation_id,
                        "title": row.title,
                        "last_modified": row.last_modified,
                        "created_at": row.created_at,
                        "target": row.target,
                        "data_revision": page.data_revision,
                    }
                    for row in page.rows
                    if row.target is not None
                )
                page_offset = cursor if isinstance(cursor, int) else 0
                if (
                    page.next_cursor is not None
                    or page_offset + len(records) < page.total
                ):
                    records += ({"_page_sentinel": True},)
                self.screen.app.call_from_thread(
                    self.apply_conversation_page,
                    character_id,
                    cursor,
                    initial,
                    attempt,
                    records,
                    page.total,
                    page.keyword_snapshot,
                    page.next_cursor,
                )
                return
            if cursor is None:
                records = db.get_conversations_for_character(
                    int(character_id), limit=_CONVERSATIONS_FETCH_LIMIT
                )
            else:
                records = db.get_conversations_for_character(
                    int(character_id),
                    limit=_CONVERSATIONS_FETCH_LIMIT,
                    before_last_modified=cursor[0],
                    before_id=cursor[1],
                )
            records = tuple(records or ())
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not list conversations for character {character_id}.",
            )
            self.screen.app.call_from_thread(
                self.apply_conversation_page_failure,
                character_id,
                cursor,
                initial,
                attempt,
            )
            return
        self.screen.app.call_from_thread(
            self.apply_conversation_page,
            character_id,
            cursor,
            initial,
            attempt,
            records,
            None,
        )

    def _owns_conversation_page(
        self,
        character_id: str,
        cursor: CharacterConversationCursor | tuple[Any, str] | int | None,
        attempt: object,
    ) -> bool:
        """Return whether a list continuation still owns the visible context."""
        screen = self.screen
        return bool(
            screen.is_mounted
            and screen.state.active_mode == "characters"
            and screen.state.runtime_source == "local"
            and screen.state.selected_entity_kind == "character"
            and str(screen.state.selected_entity_id) == str(character_id)
            and self._list_character_id == str(character_id)
            and self._next_conversation_cursor == cursor
            and self._conversation_list_attempt is attempt
        )

    def _owns_conversation_retry(
        self,
        character_id: str,
        cursor: CharacterConversationCursor | tuple[Any, str] | int | None,
        initial: bool,
    ) -> bool:
        """Return whether a released attempt still owns its retry context."""
        screen = self.screen
        return bool(
            screen.is_mounted
            and screen.state.active_mode == "characters"
            and screen.state.runtime_source == "local"
            and screen.state.selected_entity_kind == "character"
            and str(screen.state.selected_entity_id) == str(character_id)
            and self._list_character_id == str(character_id)
            and self._next_conversation_cursor == cursor
            and self._conversation_list_attempt is None
            and self._conversation_list_phase
            == ("initial-retry" if initial else "append-retry")
        )

    async def _recover_owned_conversation_render_failure(
        self,
        character_id: str,
        cursor: CharacterConversationCursor | tuple[Any, str] | int | None,
        initial: bool,
        attempt: object,
        *,
        restore_append_rows: bool = False,
    ) -> None:
        """Release one owned attempt and make a bounded retry presentation."""
        if not self._owns_conversation_page(character_id, cursor, attempt):
            return

        self._conversation_list_attempt = None
        self._conversation_list_phase = "initial-retry" if initial else "append-retry"
        preserved_rows = (
            tuple(self._conversation_rows.items())
            if restore_append_rows and not initial
            else None
        )
        try:
            rendered = await self.screen.query_one(
                PersonasInspectorPane
            ).show_conversations_failure(
                initial=initial,
                render_attempt=attempt,
                preserved_rows=preserved_rows,
            )
        except Exception:
            rendered = False
            logger.bind(
                character_id=str(character_id),
                cursor=cursor,
                phase=self._conversation_list_phase,
                operation="render-owned-retry",
            ).opt(exception=True).warning(
                "Could not render the conversations retry state."
            )
        if rendered or not self._owns_conversation_retry(character_id, cursor, initial):
            return
        try:
            rendered = await self.screen.query_one(
                PersonasInspectorPane
            ).show_conversations_failure(
                initial=initial,
                preserved_rows=preserved_rows,
            )
        except Exception:
            logger.bind(
                character_id=str(character_id),
                cursor=cursor,
                phase=self._conversation_list_phase,
                operation="render-fallback-retry",
            ).opt(exception=True).error(
                "Conversation retry presentation failed after bounded fallback."
            )
            return
        if not rendered and self._owns_conversation_retry(
            character_id, cursor, initial
        ):
            logger.bind(
                character_id=str(character_id),
                cursor=cursor,
                phase=self._conversation_list_phase,
                operation="render-fallback-retry",
            ).error(
                "Conversation retry presentation was rejected after bounded fallback."
            )

    async def apply_conversation_page_failure(
        self,
        character_id: str,
        cursor: CharacterConversationCursor | tuple[Any, str] | int | None,
        initial: bool,
        attempt: object,
    ) -> None:
        """Render a retry tail when the exact failed attempt still owns it."""
        await self._recover_owned_conversation_render_failure(
            character_id, cursor, initial, attempt
        )

    async def apply_conversation_page(
        self,
        character_id: str,
        cursor: CharacterConversationCursor | tuple[Any, str] | int | None,
        initial: bool,
        attempt: object,
        records: tuple[object, ...],
        total: int | None = None,
        keyword_snapshot: CharacterKeywordSnapshot | None = None,
        page_cursor: CharacterConversationCursor | None = None,
    ) -> None:
        """Validate, present, and then commit one still-owned page."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from ...Chat.console_conversation_activation import (
            CharacterConversationActivationRequest,
        )

        if not self._owns_conversation_page(character_id, cursor, attempt):
            return

        link = getattr(self.screen, "_pending_character_conversation_link", None)
        if link is not None and link.conversation_id is not None:
            problem = await asyncio.to_thread(
                run_finite_local_worker, self.exact_link_problem, link
            )
            if not self._owns_conversation_page(character_id, cursor, attempt):
                return
            if problem is not None:
                self._conversation_list_attempt = None
                self.screen._show_character_link_recovery(problem)
                return

        durable_page: list[
            tuple[
                str,
                str,
                Any,
                CharacterConversationActivationRequest | None,
            ]
        ] = []
        for record in records:
            if not isinstance(record, Mapping):
                continue
            raw_id = record.get("id")
            last_modified = record.get("last_modified")
            if raw_id is None or last_modified is None:
                continue
            conversation_id = str(raw_id).strip()
            if not conversation_id:
                continue
            target = record.get("target")
            revision = record.get("data_revision")
            activation_request = None
            if (
                isinstance(target, LocalCharacterConversationTarget)
                and isinstance(revision, int)
                and not isinstance(revision, bool)
            ):
                activation_request = CharacterConversationActivationRequest(
                    target=target,
                    data_authority_id=target.character.data_authority_id,
                    data_revision=revision,
                )
            durable_page.append(
                (
                    conversation_id,
                    str(record.get("title") or "Untitled conversation"),
                    last_modified,
                    activation_request,
                )
            )
            if len(durable_page) == PERSONAS_CONVERSATIONS_PAGE_SIZE:
                break

        page_revisions = {
            request.data_revision
            for _conversation_id, _title, _modified, request in durable_page
            if request is not None
        }
        page_revision = next(iter(page_revisions)) if len(page_revisions) == 1 else None
        if (
            not initial
            and self._conversation_query
            and hasattr(self.screen._character_db(), "get_local_authority_id")
            and (
                page_revision is None
                or self._conversation_page_revision is None
                or page_revision != self._conversation_page_revision
                or keyword_snapshot != self._conversation_keyword_snapshot
            )
        ):
            # Keyword OFFSET cursors are valid only inside the generation that
            # produced page one.  A changed revision restarts rather than
            # mixing ranks and skipping/repeating otherwise stable rows.
            self._conversation_list_attempt = None
            await self.load_conversations(character_id)
            return

        raw_cursor = (
            (cursor if isinstance(cursor, int) else 0) + len(durable_page)
            if self._conversation_query and durable_page
            else page_cursor
            if hasattr(self.screen._character_db(), "get_local_authority_id")
            and durable_page
            else (durable_page[-1][2], durable_page[-1][0])
            if durable_page
            else None
        )
        accepted: list[
            tuple[
                str,
                str,
                Any,
                CharacterConversationActivationRequest | None,
            ]
        ] = []
        page_ids: set[str] = set()
        for conversation_id, title, last_modified, activation_request in durable_page:
            if (
                conversation_id in self._loaded_conversation_ids
                or conversation_id in page_ids
            ):
                continue
            page_ids.add(conversation_id)
            accepted.append((conversation_id, title, last_modified, activation_request))

        has_more = len(records) > PERSONAS_CONVERSATIONS_PAGE_SIZE
        if not accepted and has_more:
            advances = raw_cursor is not None and not any(
                raw_cursor == boundary
                for boundary in self._conversation_attempt_boundaries
            )
            auto_hops = len(self._conversation_attempt_boundaries) - 1
            if advances and auto_hops < _CONVERSATIONS_MAX_AUTO_HOPS:
                self._next_conversation_cursor = raw_cursor
                self._conversation_attempt_boundaries.append(raw_cursor)
                self._schedule_conversation_page(initial=initial, attempt=attempt)
                return
            if not advances:
                logger.warning(
                    f"Conversation page for character {character_id} contained "
                    "no new rows and no advancing durable boundary; treating it as "
                    "exhausted."
                )
                has_more = False

        rows = tuple(
            (conversation_id, title)
            for conversation_id, title, _last_modified, _request in accepted
        )
        if initial:
            proposed_rows = dict(rows)
            proposed_requests = {
                conversation_id: request
                for conversation_id, _title, _modified, request in accepted
                if request is not None
            }
            proposed_ids = {conversation_id for conversation_id, _ in rows}
            proposed_cursor = raw_cursor
        else:
            proposed_rows = dict(self._conversation_rows)
            proposed_rows.update(rows)
            proposed_requests = dict(self._conversation_activation_requests)
            proposed_requests.update(
                {
                    conversation_id: request
                    for conversation_id, _title, _modified, request in accepted
                    if request is not None
                }
            )
            proposed_ids = set(self._loaded_conversation_ids)
            proposed_ids.update(conversation_id for conversation_id, _ in rows)
            proposed_cursor = raw_cursor or self._next_conversation_cursor

        rendered = False
        try:
            inspector = self.screen.query_one(PersonasInspectorPane)
            if initial:
                rendered = await inspector.show_conversations(
                    rows,
                    empty_copy="No saved conversations.",
                    has_more=has_more,
                    render_attempt=attempt,
                )
            else:
                rendered = await inspector.append_conversations(
                    rows, has_more=has_more, render_attempt=attempt
                )
        except Exception:
            logger.opt(exception=True).warning(
                "Could not render the conversations panel."
            )
        if not rendered:
            await self._recover_owned_conversation_render_failure(
                character_id,
                cursor,
                initial,
                attempt,
                restore_append_rows=not initial,
            )
            return
        if not self._owns_conversation_page(character_id, cursor, attempt):
            return
        if link is not None and link.conversation_id is not None:
            problem = await asyncio.to_thread(
                run_finite_local_worker, self.exact_link_problem, link
            )
            if not self._owns_conversation_page(character_id, cursor, attempt):
                return
            if problem is not None:
                self._conversation_list_attempt = None
                self.screen._show_character_link_recovery(problem)
                return
        self._conversation_rows = proposed_rows
        self._conversation_activation_requests = proposed_requests
        self._loaded_conversation_ids = proposed_ids
        self._next_conversation_cursor = proposed_cursor
        self._has_more_conversations = has_more
        self._conversation_list_phase = "ready"
        self._conversation_list_attempt = None
        if initial:
            self._conversation_page_revision = page_revision
            self._conversation_keyword_snapshot = keyword_snapshot
        if total is not None:
            self._conversation_total = total
            try:
                inspector.set_conversation_total(total)
                if keyword_snapshot is not None:
                    inspector.set_conversation_snapshot(keyword_snapshot.completed_at)
                else:
                    inspector.set_conversation_snapshot("")
            except QueryError:
                pass
        visible_total = total if total is not None else len(proposed_rows)
        try:
            self.screen.query_one("#ccp-character-card-view").set_conversation_total(
                visible_total
            )
        except (AttributeError, QueryError):
            pass
        if (
            self._requested_conversation_id is not None
            and link is None
            and getattr(self.screen.focused, "id", None)
            != "personas-conversations-list"
        ):
            # Only a deep link may take focus from where the user now is.
            self._requested_conversation_id = None
        if self._requested_conversation_id in self._conversation_rows:
            requested = self._requested_conversation_id
            try:
                inspector.focus_conversation(requested)
            except (QueryError, ValueError):
                if link is not None:
                    self.screen._show_character_link_recovery(
                        "The exact conversation could not be focused. Retry."
                    )
            else:
                self._requested_conversation_id = None
                if (
                    link is not None
                    and self.screen._pending_character_conversation_link is link
                ):
                    self.screen._pending_character_conversation_link = None
        elif self._requested_conversation_id is not None and has_more:
            # A deep link may target any row in the character's complete
            # history, not only the first page. Continue the owned keyset walk
            # until the exact durable id is rendered or history is exhausted.
            await self.request_older_conversations()
        elif self._requested_conversation_id is not None:
            self._requested_conversation_id = None
            if link is not None:
                self.screen._show_character_link_recovery(
                    "The exact conversation is not in these results. "
                    "Retry after refreshing the source, or change the search."
                )

    # ===== Read-only view =====

    async def open_conversation(self, conversation_id: str) -> None:
        """Row-selected continuation: open the conversation read-only.

        The transcript view opens IMMEDIATELY with a loading placeholder so
        the click has instant feedback; the message worker's continuation
        replaces it with the content (or a newer selection supersedes it).
        """
        screen = self.screen
        request = self._conversation_activation_requests.get(conversation_id)
        if request is None and hasattr(
            screen._character_db(), "get_local_authority_id"
        ):
            screen._notify(
                "This conversation is no longer available. Refresh conversations and "
                "try again.",
                "warning",
            )
            return
        # A search still waiting to start would close the chat being opened.
        # `_return_to_conversations` runs it once the list is back.
        screen._cancel_conversation_search_debounce()
        preview_attempt = object()
        self._preview_attempt = preview_attempt
        self._open_character_id = (
            str(screen.state.selected_entity_id).strip()
            if screen.state.selected_entity_id is not None
            else None
        )
        screen._edit_mode = "view"
        self._open_conversation_id = conversation_id
        self._open_conversation_title = self._conversation_rows.get(
            conversation_id, "Untitled conversation"
        )
        self._open_conversation_transcript = ""
        self._open_conversation_truncated = False
        self._loaded_conversation_id = None
        self._failed_conversation_id = None
        target_id = str(conversation_id).strip()
        self._set_resume_button_busy(target_id in self._resume_in_flight_attempts)
        try:
            view = screen.query_one(PersonasConversationTranscriptWidget)
            view.set_title(self._open_conversation_title or "Conversation")
            rendered = await view.show_loading(preview_attempt)
            if not rendered or not self._owns_preview(conversation_id, preview_attempt):
                return
            screen._show_center(_CONVERSATION_VIEW_ID)
            # Sync header title and console actions for the open transcript.
            screen._sync_title_and_console_actions()
        except QueryError:
            logger.warning("Conversation transcript widget is not mounted.")
        if not self._owns_preview(conversation_id, preview_attempt):
            return
        self.load_conversation_messages(
            conversation_id,
            screen.state.selected_entity_name or "Character",
            preview_attempt,
            request,
        )

    def load_conversation_messages(
        self,
        conversation_id: str,
        character_name: str,
        preview_attempt: object,
        request: CharacterConversationActivationRequest | None,
    ) -> None:
        """Schedule the transcript fetch on the screen's worker pool.

        Args:
            conversation_id: Durable conversation selected for preview.
            character_name: Historical speaker label used while shaping messages.
            preview_attempt: Exact ownership token for this preview load.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        self.screen.run_worker(
            partial(
                run_finite_local_worker,
                self._load_conversation_messages_sync,
                conversation_id,
                character_name,
                preview_attempt,
                request,
            ),
            name="_load_conversation_messages_sync",
            thread=True,
            exclusive=True,
            group="personas-conversation-view",
        )

    def _load_conversation_messages_sync(
        self,
        conversation_id: str,
        character_name: str,
        preview_attempt: object,
        request: CharacterConversationActivationRequest | None,
    ) -> None:
        """Fetch and shape the conversation's messages off the UI thread."""
        configured_user_name: str | None = None
        try:
            from collections.abc import Mapping as _Mapping

            from ...app_services import read_app_config
            from ...Chat.console_roleplay_identity import normalize_chat_display_name

            raw_config = read_app_config(self.screen.app_instance) or {}
            chat_defaults = (
                raw_config.get("chat_defaults", {})
                if isinstance(raw_config, _Mapping)
                else {}
            )
            raw_user_name = (
                chat_defaults.get("user_display_name")
                if isinstance(chat_defaults, _Mapping)
                else None
            )
            configured_user_name = normalize_chat_display_name(
                raw_user_name, blank_means_none=True
            )
        except Exception:
            configured_user_name = None
        transcript_user_label = configured_user_name or "User"
        speaker_user_label = configured_user_name or "You"
        try:
            db = self.screen._character_db()
            if request is not None:
                raw_messages = CharacterConversationNavigationService(
                    db
                ).validated_preview_messages(
                    request.target,
                    data_revision=request.data_revision,
                    limit=200,
                )
                if raw_messages is None:
                    self.screen.app.call_from_thread(
                        self.show_conversation_unavailable,
                        conversation_id,
                        preview_attempt,
                    )
                    return
                history = process_db_messages_to_ui_history(
                    list(raw_messages),
                    char_name_from_card=character_name,
                    user_name_for_placeholders=configured_user_name,
                    actual_user_sender_id_in_db="User",
                    actual_char_sender_id_in_db=character_name,
                )
            elif not hasattr(db, "get_local_authority_id"):
                history = (
                    retrieve_conversation_messages_for_ui(
                        db,
                        conversation_id,
                        character_name,
                        configured_user_name,
                        limit=200,
                    )
                    or []
                )
            else:
                self.screen.app.call_from_thread(
                    self.show_conversation_unavailable,
                    conversation_id,
                    preview_attempt,
                )
                return
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not load messages for conversation {conversation_id}.",
            )
            self.screen.app.call_from_thread(
                self.show_conversation_error, conversation_id, preview_attempt
            )
            return
        messages: list[dict] = []
        transcript_lines: list[str] = []
        for user_message, bot_message in history:
            if user_message:
                messages.append({"role": "user", "content": user_message})
                transcript_lines.append(f"{transcript_user_label}: {user_message}")
            if bot_message:
                messages.append({"role": "assistant", "content": bot_message})
                transcript_lines.append(f"{character_name}: {bot_message}")
        full_transcript = "\n".join(transcript_lines)
        truncated = len(full_transcript) > _HANDOFF_TRANSCRIPT_CHAR_LIMIT
        transcript = full_transcript[:_HANDOFF_TRANSCRIPT_CHAR_LIMIT]
        self.screen.app.call_from_thread(
            self.show_conversation_view,
            conversation_id,
            messages,
            transcript,
            truncated,
            preview_attempt,
            # The on-screen transcript names speakers (configured display name
            # or "You" / the character), matching the staged handoff body above.
            {"user": speaker_user_label, "assistant": character_name},
        )

    async def show_conversation_view(
        self,
        conversation_id: str,
        messages: list[dict],
        transcript: str,
        truncated: bool,
        preview_attempt: object,
        speaker_names: dict[str, str] | None = None,
    ) -> None:
        """Display the read-only transcript when this continuation still owns it.

        Args:
            conversation_id: Durable conversation being rendered.
            messages: Transcript messages shaped for the read-only widget.
            transcript: Bounded plain-text transcript for the draft handoff.
            truncated: Whether the draft handoff transcript was truncated.
            preview_attempt: Exact ownership token for this preview load.
            speaker_names: Optional role-to-display-name mapping.
        """
        if not self._owns_preview(conversation_id, preview_attempt):
            return
        screen = self.screen
        try:
            view = screen.query_one(PersonasConversationTranscriptWidget)
        except QueryError:
            logger.warning("Conversation transcript widget is not mounted.")
            return
        rendered = await view.load_messages(
            messages,
            speaker_names=speaker_names,
            render_attempt=preview_attempt,
        )
        if not rendered or not self._owns_preview(conversation_id, preview_attempt):
            return
        self._open_conversation_transcript = transcript
        self._open_conversation_truncated = truncated
        self._loaded_conversation_id = conversation_id
        screen._show_center(_CONVERSATION_VIEW_ID)
        # Sync header title and actions without moving focus away from the
        # conversations list the user is browsing.
        screen._sync_title_and_console_actions()

    async def show_conversation_error(
        self, conversation_id: str, preview_attempt: object
    ) -> None:
        """Display a recoverable error for the current preview only.

        Args:
            conversation_id: Durable conversation whose preview failed.
            preview_attempt: Exact ownership token for this preview load.
        """
        if not self._owns_preview(conversation_id, preview_attempt):
            return
        screen = self.screen
        try:
            view = screen.query_one(PersonasConversationTranscriptWidget)
        except QueryError:
            return
        rendered = await view.show_error(preview_attempt)
        if not rendered or not self._owns_preview(conversation_id, preview_attempt):
            return
        self._loaded_conversation_id = None
        self._failed_conversation_id = conversation_id
        self._open_conversation_transcript = ""
        self._open_conversation_truncated = False
        screen._show_center(_CONVERSATION_VIEW_ID)
        screen._sync_title_and_console_actions()

    async def show_conversation_unavailable(
        self, conversation_id: str, preview_attempt: object
    ) -> None:
        """Render a fail-closed state when the listed identity changed."""

        if not self._owns_preview(conversation_id, preview_attempt):
            return
        screen = self.screen
        try:
            view = screen.query_one(PersonasConversationTranscriptWidget)
        except QueryError:
            return
        rendered = await view.show_unavailable(preview_attempt)
        if not rendered or not self._owns_preview(conversation_id, preview_attempt):
            return
        self._loaded_conversation_id = None
        self._failed_conversation_id = conversation_id
        self._open_conversation_transcript = ""
        self._open_conversation_truncated = False
        screen._show_center(_CONVERSATION_VIEW_ID)
        screen._sync_title_and_console_actions()

    def close_conversation_preview(self) -> None:
        """Invalidate the open preview so delayed continuations lose ownership."""
        preview_attempt = self._preview_attempt
        try:
            self.screen.query_one(
                PersonasConversationTranscriptWidget
            ).invalidate_render(preview_attempt)
        except QueryError:
            pass
        self._preview_attempt = None
        self._open_character_id = None
        self._open_conversation_id = None
        self._open_conversation_title = ""
        self._open_conversation_transcript = ""
        self._open_conversation_truncated = False
        self._loaded_conversation_id = None
        self._failed_conversation_id = None

    def _preview_shown(self) -> bool:
        """Return whether a chat's preview is on screen."""
        try:
            return self.screen.query_one(PersonasConversationTranscriptWidget).display
        except QueryError:
            return False  # The screen is being removed.

    def _hide_shown_preview(self, *, focus_list: bool = False) -> None:
        """Swap a preview that is on screen for the card; touch nothing else.

        A list refresh closes the preview, after which its buttons act on nothing.

        Args:
            focus_list: Also reveal and focus the conversation list, unless the
                user is typing in a text box.
        """
        if not self._preview_shown():
            return
        screen = self.screen
        try:
            if focus_list and not screen._focus_steal_blocked():
                screen._return_to_conversations()
                return
            self.close_conversation_preview()
            screen._show_center("#ccp-character-card-view")
            screen._sync_title_and_console_actions()
        except QueryError:
            pass  # The screen is being removed.

    def _owns_preview(self, conversation_id: str, preview_attempt: object) -> bool:
        """Return whether an async continuation still owns the open preview."""
        screen = self.screen
        return bool(
            self._preview_attempt is preview_attempt
            and self._open_character_id is not None
            and self._open_character_id
            == (
                str(screen.state.selected_entity_id).strip()
                if screen.state.selected_entity_id is not None
                else None
            )
            and self._open_conversation_id == conversation_id
            and screen.is_mounted
            and screen.state.active_mode == "characters"
            and screen.state.selected_entity_kind == "character"
        )

    # ===== Conversation actions =====

    def continue_in_console(self) -> None:
        """Stage the open conversation's transcript into Console."""
        screen = self.screen
        conversation_id = self._open_conversation_id
        if not conversation_id:
            screen._notify(
                "Open a conversation before sending it to the Console draft.",
                "warning",
            )
            return
        if self._loaded_conversation_id != conversation_id:
            # The transcript worker has not delivered this conversation yet
            # (or a newer selection superseded the loaded one).
            if self._failed_conversation_id == conversation_id:
                screen._notify("Conversation preview couldn't load.", "warning")
            else:
                screen._notify("Conversation is still loading.", "warning")
            return
        character_name = screen.state.selected_entity_name or "Character"
        title = self._open_conversation_title or "Untitled conversation"
        staged = screen._stage_handoff(
            item_type="character-conversation",
            title=f"{character_name}: {title}",
            body=self._open_conversation_transcript or "",
            body_truncated=self._open_conversation_truncated,
            source_id=conversation_id,
            extra_metadata={"conversation_id": conversation_id},
        )
        if staged:
            screen._notify("Conversation staged in Console.", "information")

    def resume_in_console(self) -> None:
        """Start one source-owned activation worker without duplicate attempts."""

        self.screen.run_worker(
            self._resume_in_console(),
            exclusive=True,
            group="roleplay-console-activation",
        )

    async def _resume_in_console(self) -> None:
        """Ask the app-owned Console service to open one exact typed target."""
        from ...Chat.console_conversation_activation import (
            ConsoleActivationResultKind,
        )

        target_id = str(self._open_conversation_id or "").strip()
        if not target_id or target_id not in self._conversation_rows:
            self.screen._notify(
                "This conversation is no longer available. Refresh conversations and "
                "try again.",
                "warning",
            )
            return
        if target_id in self._resume_in_flight_attempts:
            return
        if not await self.screen.confirm_navigation():
            return
        attempt = object()
        set_phase = partial(self._set_resume_phase, target_id)
        title = self._open_conversation_title or "Conversation"

        def report(copy: str) -> None:
            """Warn about this chat, by name when it is not the one on screen."""
            if self._open_conversation_id != target_id or not self._preview_shown():
                copy = f"{title}: {copy}"
            self.screen._notify(copy, "warning")

        self._resume_in_flight_attempts[target_id] = attempt
        app = self.screen.app_instance
        activate_descriptor = getattr(
            type(app), "activate_character_conversation_from_roleplay", None
        )
        if not callable(activate_descriptor):
            # Compatibility for deliberately minimal test/adaptor apps. The
            # real app always owns the typed activation method below.
            self._set_resume_button_busy(True)
            self.screen.post_message(
                NavigateToScreen(
                    TAB_CHAT,
                    {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: target_id},
                )
            )
            self.screen.set_timer(
                1.0, partial(self._restore_resume_button, target_id, attempt)
            )
            return
        set_phase("opening")
        try:
            request = self._conversation_activation_requests[target_id]
        except KeyError:
            self._resume_in_flight_attempts.pop(target_id, None)
            set_phase("failure")
            return
        cancellation = asyncio.Event()
        self._resume_cancellation = cancellation
        activate = (
            activate_descriptor.__get__(app, type(app))
            if callable(activate_descriptor)
            else None
        )
        if not callable(activate):
            self._resume_in_flight_attempts.pop(target_id, None)
            set_phase("failure")
            return
        try:
            result = await activate(request, cancellation, set_phase)
        except Exception:
            logger.opt(exception=True).warning(
                "Character conversation activation failed unexpectedly."
            )
            set_phase("failure")
            report("The conversation could not be opened. Retry.")
            return
        finally:
            if self._resume_cancellation is cancellation:
                self._resume_cancellation = None
            if self._resume_in_flight_attempts.get(target_id) is attempt:
                self._resume_in_flight_attempts.pop(target_id, None)
        if result.kind in (
            ConsoleActivationResultKind.OPENED,
            ConsoleActivationResultKind.SUPERSEDED,
        ):
            return
        if result.kind is ConsoleActivationResultKind.FAILED:
            # FAILED is the closed-union recovery for a stale global search
            # generation as well as an unexpected Console failure. Never
            # retry its immutable request in place: return to a freshly-read
            # result set, whose rows bind the current authority/revision.
            # Do so only while its character is still selected and no other
            # chat is open: the user can move on during "Opening…".
            character_id = self._list_character_id
            if (
                character_id is not None
                and character_id == str(self.screen.state.selected_entity_id)
                and target_id in self._conversation_rows
                and self._open_conversation_id in (None, target_id)
            ):
                self.adopt_typed_query()
                self._hide_shown_preview(focus_list=True)
                self.request_conversation_focus(target_id)
                await self.load_conversations(character_id)
                report(
                    "The conversation could not be opened. "
                    "The list was refreshed; open it again to retry."
                )
                return
        set_phase("failure")
        copy = {
            ConsoleActivationResultKind.CANCELLED_PRECOMMIT: "Opening cancelled. Retry when ready.",
            ConsoleActivationResultKind.DATA_PROFILE_CHANGED: "The active Data Profile changed.",
            ConsoleActivationResultKind.CHARACTER_UNAVAILABLE: "The saved character is unavailable.",
            ConsoleActivationResultKind.NOT_FOUND: "Conversation is no longer available.",
            ConsoleActivationResultKind.CONSOLE_UNAVAILABLE: "Console can't open in this window. The Console tab says why.",
        }.get(result.kind, "The conversation could not be opened. Retry.")
        report(copy)

    def cancel_resume(self) -> bool:
        """Cancel the caller-owned opening phase before Console commit."""

        cancellation = self._resume_cancellation
        if cancellation is None:
            return False
        cancellation.set()
        return True

    def _set_resume_button_busy(self, busy: bool) -> None:
        """Paint the shared Resume button's local source-side state."""
        try:
            button = self.screen.query_one("#personas-conversation-resume", Button)
        except QueryError:
            return
        button.disabled = busy
        button.label = "Opening Console…" if busy else "Resume chat"

    def _set_resume_phase(self, target_id: str, phase: str) -> None:
        """Paint ``target_id``'s phase or retry state while that chat is open."""

        if str(self._open_conversation_id or "").strip() != target_id:
            return
        try:
            button = self.screen.query_one("#personas-conversation-resume", Button)
        except QueryError:
            return
        button.disabled = phase in {"opening", "finishing"}
        button.label = {
            "opening": "Opening…",
            "finishing": "Finishing…",
            "failure": "Retry",
        }.get(phase, "Resume chat")

    def _restore_resume_button(self, target_id: str, attempt: object) -> None:
        """Release the exact target when navigation leaves Roleplay mounted."""
        screen = self.screen
        if (
            self._resume_in_flight_attempts.get(target_id) is not attempt
            or not screen.is_mounted
            or screen.app.screen is not screen
        ):
            return
        del self._resume_in_flight_attempts[target_id]
        if str(self._open_conversation_id or "").strip() == target_id:
            self._set_resume_button_busy(False)

    def open_in_library(self) -> None:
        """Route the open conversation to Library.

        Returns:
            None. Posts a navigation message when a conversation is open;
            otherwise warns the user and leaves the current screen in place.
        """
        conversation_id = str(self._open_conversation_id or "").strip()
        if not conversation_id:
            self.screen._notify(
                "Open a conversation before opening it in Library.", "warning"
            )
            return
        self.screen.post_message(
            NavigateToScreen(
                TAB_LIBRARY,
                {
                    LIBRARY_NAV_CONTEXT_MODE: LIBRARY_MODE_CONVERSATIONS,
                    LIBRARY_NAV_CONTEXT_CONVERSATION_ID: conversation_id,
                },
            )
        )
