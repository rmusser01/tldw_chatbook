"""Keep a queued agent's news on the branch that asked for it (TASK-41283).

A queued request is a row of one branch. Its result, and whatever a wake it
caused starts, is only delivered while the chat shows that row and the replies
in between. News for another branch waits, uncharged, for the chat to return.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any

from tldw_chatbook.Agents.automatic_work_runtime import (
    QueuedWakeSource,
    current_automatic_work,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleRunState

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


def wake_source(
    sources: Mapping[str, frozenset[str] | None], message_ids: Iterable[str]
) -> QueuedWakeSource | None:
    """The branch guard for one selected batch, or None for ordinary work."""
    rows = frozenset().union(*(found or () for found in sources.values()))
    return QueuedWakeSource(rows, frozenset(message_ids)) if rows else None


def _source(authorization: Any) -> QueuedWakeSource | None:
    return getattr(getattr(authorization, "context", None), "queued_source", None)


def left_branch(authorization: Any) -> bool:
    """Whether this wake's branch was left before it could answer."""
    source = _source(authorization)
    return source is not None and source.left


def may_publish(authorization: Any) -> bool:
    """Claim the transcript for a wake's rows; False once its branch is left."""
    source = _source(authorization)
    return source is None or source.publish()


def wake_failure_copy(copy: str) -> str:
    """A failed reply's explanation, which for a left branch is that and no error."""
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
