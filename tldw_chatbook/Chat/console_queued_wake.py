"""Keep a queued agent's news on the branch that asked for it (TASK-41283).

A queued request is a row of one branch. Its result, and whatever a wake it
caused starts, is only delivered while the chat shows that row and the replies
in between. News for another branch waits, uncharged, for the chat to return.
After a restart, news that has no such row left, and work whose end nobody
confirmed, is kept for the user to review (TASK-41284).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_chat_models import ConsoleRunState
from tldw_chatbook.DB.base_db import run_owned_db_call

if TYPE_CHECKING:
    from tldw_chatbook.Agents.automatic_work_runtime import QueuedWakeSource

#: Why a queued agent's news is held when its request cannot be found.
REQUEST_MISSING = "queued_request_missing"
BRANCH_LEFT_COPY = (
    "The chat moved to another branch. The agent's result is saved on the branch "
    "that asked for it."
)


def shows(store: Any, session_id: str, sources: Collection[str] | None) -> bool:
    """Whether the chat shows every message in ``sources`` (None: never)."""
    if sources is None:
        return False
    if not sources:
        return True
    shown: set[str | None] = set()
    for row in store._messages_by_session.get(session_id, ()):
        shown.update((row.id, row.persisted_message_id))
    return shown.issuperset(sources)


def off_branch_runs(store: Any, session_id: str) -> set[str]:
    """The runs whose queued request is on a branch the chat does not show."""

    def runs(rows: Iterable[Any]) -> set[str]:
        return {
            row.metadata.delegated_run_id
            for row in rows
            if row.metadata is not None and row.metadata.delegated_run_id
        }

    every = runs(store._nodes_by_session.get(session_id, {}).values())
    return every - runs(store._messages_by_session.get(session_id, ()))


def wake_source(
    sources: Mapping[str, frozenset[str] | None],
    message_ids: Iterable[str],
    shown: Callable[[frozenset[str]], bool],
) -> QueuedWakeSource | None:
    """The branch guard for one selected batch, or None for ordinary work."""
    from tldw_chatbook.Agents.automatic_work_runtime import QueuedWakeSource

    rows = frozenset().union(*(found or () for found in sources.values()))
    return QueuedWakeSource(rows, frozenset(message_ids), shown) if rows else None


async def review_after_restart(
    wake: Any, database: Any, conversation_ids: Collection[str]
) -> None:
    """Hold what an earlier app run left unfinished, before anything is delivered.

    Args:
        wake: The recovering coordinator; its ledger audit is already done.
        database: The agent runs it recovers.
        conversation_ids: Chats with undelivered results.
    """
    owner = wake.runtime_owner_id
    unconfirmed = await run_owned_db_call(
        database, database.unconfirmed_queued_work, owner
    )
    for conversation_id, chain_id in unconfirmed:
        wake._paused[(conversation_id, chain_id)] = "interrupted_work"
    owed = await run_owned_db_call(
        database, database.owed_queued_requests, conversation_ids, owner
    )
    if owed:
        chat = getattr(wake._controller.store.persistence, "db", None)
        lost = (
            {(item.conversation_id, item.chain_id) for item in owed}
            if chat is None
            else await run_owned_db_call(chat, _without_messages, chat, owed)
        )
        for conversation_id, chain_id in sorted(lost):
            await wake._pause(conversation_id, chain_id, REQUEST_MISSING, review=True)
    for conversation_id in dict.fromkeys(cid for cid, _ in unconfirmed):
        session_id = wake._resolve_session_id(conversation_id)
        if session_id:
            wake._notify_ui(session_id)


async def close_unconfirmed_review(
    wake: Any, conversation_id: str, listed: Mapping[str, str]
) -> None:
    """Stop announcing a chat's unconfirmed work once the user has looked at it.

    Opening the run history is what its notice asks for. Nothing about the runs
    changes and none is started; the next start just has nothing to announce
    (TASK-48452). Another pause of the chat is named first and stays.

    Args:
        wake: The coordinator showing the notice.
        conversation_id: The chat whose run history was opened.
        listed: The runs that history showed, each with the status it showed.
    """
    from tldw_chatbook.Chat.console_fleet_wake import AgentRunsClosed

    if wake.pause_reason(conversation_id) != "interrupted_work":
        return
    by_store: dict[Any, set[str]] = {}
    for held, chain_id in tuple(wake._paused):
        if held == conversation_id and chain_id is not None:
            store = wake.private.store_of(held, chain_id) or wake._runs_db()
            by_store.setdefault(store, set()).add(chain_id)
    for store, chains in by_store.items():
        if store is None:
            continue
        try:
            reviewed = await wake._agent_runs_call(
                "settlement", store, store.review_unconfirmed_queued_work,
                conversation_id, chains, listed, wake.runtime_owner_id,
            )
        except AgentRunsClosed:
            return  # The app is closing: the next start announces it again.
        with wake._registry_lock:
            # A chain whose results still wait for review keeps its notice.
            reviewed -= {
                wake._result_chains.get(run_id)
                for run_id in wake._pending.get(conversation_id) or ()
            }
            for chain_id in reviewed:
                wake._paused.pop((conversation_id, chain_id), None)
    session_id = wake._resolve_session_id(conversation_id)
    if session_id:
        wake._notify_ui(session_id)


def _without_messages(chat: Any, owed: Iterable[Any]) -> set[tuple[str, str]]:
    """The chats and chains whose request, or a reply in between, is not saved."""
    from tldw_chatbook.Chat.console_queued_projection import request_is_saved

    conn = chat.get_connection()
    return {
        (item.conversation_id, item.chain_id)
        for item in owed
        if item.receipt is None
        or item.messages is None
        or not request_is_saved(conn, item.receipt)
        or any(
            conn.execute(
                "SELECT 1 FROM messages WHERE id=? AND conversation_id=? AND deleted=0",
                (message_id, item.conversation_id),
            ).fetchone()
            is None
            for message_id in item.messages
        )
    }


def _source(authorization: Any) -> QueuedWakeSource | None:
    return getattr(getattr(authorization, "context", None), "queued_source", None)


def left_branch(authorization: Any) -> bool:
    """Whether this wake's branch was left before it could answer."""
    source = _source(authorization)
    return source is not None and source.left


def may_answer(authorization: Any) -> bool:
    """Let the reply's own model call go out; False once its branch is left.

    Asked after the memory preflight: a compaction summary is not the reply.
    """
    source = _source(authorization)
    if source is not None and not source.answer():
        return False
    context = getattr(authorization, "context", None)
    if context is not None:
        context.expect_reply()
    return True


def wake_failure_copy(copy: str) -> str:
    """A failed reply's explanation, which for a left branch is that and no error."""
    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

    source = getattr(current_automatic_work(), "queued_source", None)
    return BRANCH_LEFT_COPY if source is not None and source.left else copy


def refuse_left_branch(
    controller: Any, session_id: str, reply_id: str | None = None
) -> Any:
    """End a wake whose branch is gone without writing to the one shown now.

    ``reply_id`` is its reply row, once published on the branch that was left.
    """
    from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult

    if reply_id is not None:
        controller.store.mark_message_failed(reply_id)
    controller._set_run_state(
        ConsoleRunState.blocked(BRANCH_LEFT_COPY), session_id=session_id
    )
    return ConsoleSubmitResult(False, False, BRANCH_LEFT_COPY)
