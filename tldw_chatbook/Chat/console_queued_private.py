"""Results of a Temporary Chat's queued agents, kept in its memory (TASK-41285).

Such an agent's run is in a store that lives as long as the chat stays
temporary, so the listeners that read saved runs never hear of it. The wake
coordinator looks into those stores itself whenever something may have changed:
an agent or its launch ended, the queue let go, a Save hold was released. One
lost signal is made up for by the next.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
    from tldw_chatbook.Chat.console_fleet_wake import ConsoleFleetWakeCoordinator
    from tldw_chatbook.Chat.console_queued_delegation import (
        QueuedChildStorageScope,
        StartingLaunches,
    )
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB


@dataclass(slots=True)
class _Found:
    """What was found in one chat's private store."""

    store: AgentRunsDB
    #: The runs, and the work chains they belong to.
    ids: set[str] = field(default_factory=set)


class PrivateNews:
    """Find private results for the wake coordinator, and forget them on time."""

    def __init__(self, wake: ConsoleFleetWakeCoordinator) -> None:
        self._wake = wake
        self._found: dict[str, _Found] = {}
        self._reading = self._read_again = False

    def _launches(self) -> StartingLaunches | None:
        bridge = getattr(self._wake._controller, "_agent_bridge", None)
        return getattr(bridge, "starting_launches", None)

    def store_of(self, conversation_id: str, run_or_chain_id: str) -> AgentRunsDB | None:
        """Return the private store that holds this run or chain, if one does."""
        found = self._found.get(conversation_id)
        return found.store if found is not None and run_or_chain_id in found.ids else None

    def split(
        self, conversation_id: str, bucket: Mapping[str, str]
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Separate pending results into saved ones and private ones."""
        saved: dict[str, str] = {}
        private: dict[str, str] = {}
        for run_id, status in bucket.items():
            store = self.store_of(conversation_id, run_id)
            (saved if store is None else private)[run_id] = status
        return saved, private

    # -- finding --------------------------------------------------------------

    def listen(self, bridge: Any) -> None:
        """Hear of every agent start and end on this bridge."""
        register = getattr(bridge, "on_fleet_activity", None)
        if callable(register):
            register(self._wake.NAME, self.activity)

    def activity(self, conversation_id: str) -> None:
        """Something of this chat's agents changed. Any thread may call."""
        launches = self._launches()
        if launches is not None and launches.private_scope(conversation_id) is not None:
            self._wake.retry_soon()

    def seek(self) -> None:
        """Owner loop only: read every private store once more."""
        launches = self._launches()
        if launches is None or not launches.private_scopes():
            return
        if self._reading:
            self._read_again = True
            return
        self._reading = True
        self._wake._start_intake(self._read(launches))

    async def _read(self, launches: StartingLaunches) -> None:
        wake = self._wake
        try:
            self._read_again = True
            while self._read_again:
                self._read_again = False
                for conversation_id, scope in launches.private_scopes().items():
                    try:
                        rows = await wake._agent_runs_call(
                            "intake",
                            scope.store,
                            _news,
                            scope.store,
                            conversation_id,
                        )
                    except Exception as exc:  # noqa: BLE001 - the next change retries
                        logger.debug(
                            "private results could not be read (exception_type={})",
                            type(exc).__name__,
                        )
                        continue
                    self.stage(conversation_id, scope, rows)
        finally:
            self._reading = False

    def stage(
        self,
        conversation_id: str,
        scope: QueuedChildStorageScope,
        rows: list[dict[str, Any]],
    ) -> None:
        """Offer results for delivery, unless their chat was saved or closed."""
        wake, launches = self._wake, self._launches()
        with wake._registry_lock:
            if (
                not rows
                or wake._disposed
                or conversation_id in wake._conversation_fences
                or launches is None
                or launches.private_scope(conversation_id) is not scope
            ):
                return
            found = self._found.setdefault(conversation_id, _Found(scope.store))
            bucket = wake._pending.setdefault(conversation_id, {})
            new = False
            for row in rows:
                run_id, chain_id = str(row["id"]), row["work_chain_id"]
                if row.get("unproven") and run_id in found.ids:
                    continue  # Said once; it is in review, or about to be.
                new |= run_id not in bucket
                bucket[run_id] = str(row["status"])
                found.ids.update((run_id, chain_id))
                wake._result_chains[run_id] = chain_id
            if not new:
                return
            wake._coalesce_until.setdefault(
                conversation_id, time.monotonic() + wake.COALESCE_SECONDS
            )
        wake._attempt(conversation_id)

    # -- Save and close -------------------------------------------------------

    def running(self, session: ConsoleChatSession) -> bool:
        """Whether an agent of this Temporary Chat's private store still works."""
        launches = self._launches()
        scope = launches and launches.private_scope(session.id)
        if not scope:
            return False
        # An agent's row ends a moment before its worker lets go of the store.
        bridge = self._wake._controller._agent_bridge
        fleet = bridge._fleet_coordinators.get(session.id)
        return scope.store.has_unfinished_runs() or (
            fleet is not None and fleet.private_live()
        )

    def saved(self, session: ConsoleChatSession) -> None:
        """The chat is durable now: what it did not write down is gone."""
        launches = self._launches()
        try:
            if launches is not None:
                launches.forget(session.id)
        finally:
            self.retire(session.id)

    def retire(self, conversation_id: str) -> None:
        """Drop every private result waiting for this chat."""
        wake = self._wake
        with wake._registry_lock:
            found = self._found.pop(conversation_id, None)
            if found is None:
                return
            wake._off_branch.pop(conversation_id, None)
            wake.unwritten_requests.difference_update(found.ids)
            bucket = wake._pending.get(conversation_id, {})
            for item in found.ids:
                bucket.pop(item, None)
                wake._result_chains.pop(item, None)
                wake._paused.pop((conversation_id, item), None)
            if (
                not bucket
                and not wake._pending_progress.get(conversation_id)
                and not wake._pending_reviews.get(conversation_id)
            ):
                wake._pending.pop(conversation_id, None)


def _news(store: AgentRunsDB, conversation_id: str) -> list[dict[str, Any]]:
    """Results to deliver, and ends without proof: no restart will find those."""
    return store.pending_wake_results(conversation_id) + [
        {**row, "unproven": True} for row in store.unproven_queued_ends(conversation_id)
    ]


def automatic_run_store(bridge: Any, conversation_id: str) -> AgentRunsDB:
    """Return the run store of the turn being prepared.

    A wake uses the store its result came from, whatever the chat is by now.

    Raises:
        RuntimeError: If that is a private store whose chat was saved or closed.
    """
    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

    ledger = getattr(current_automatic_work(), "ledger", None)
    store = getattr(ledger, "_db", None)
    if store is None or store is bridge._db:
        return bridge._db
    scope = bridge.starting_launches.private_scope(conversation_id)
    if scope is None or scope.store is not store:
        raise RuntimeError("private run store is no longer live")
    return store


def run_store(bridge: Any, run_id: str) -> AgentRunsDB:
    """Return the store that holds a run: a Temporary Chat's own, or the saved one."""
    return bridge.starting_launches.private_store_of(run_id) or bridge._db


def merged_runs(
    bridge: Any, conversation_id: str, read: Callable[[AgentRunsDB], list[dict]]
) -> list[dict]:
    """Read a chat's saved runs, and those only its memory holds, newest first."""
    rows = read(bridge._db)
    scope = bridge.starting_launches.private_scope(conversation_id)
    if scope is None:
        return rows
    with suppress(sqlite3.ProgrammingError):  # Saved or closed since.
        rows = rows + read(scope.store)
    return sorted(rows, key=lambda row: (row["created_at"], row["id"]), reverse=True)
