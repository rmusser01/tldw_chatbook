"""Exact launch custody and read-only recovery for queued delegation."""

from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from threading import Event, Lock
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from loguru import logger

from tldw_chatbook.DB.base_db import run_owned_db_call

if TYPE_CHECKING:
    from tldw_chatbook.Agents.agent_models import AgentDefinition, QueuedChildReceipt
    from tldw_chatbook.Agents.agent_service import AgentService
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
    from tldw_chatbook.Chat.console_prompt_queue import PromptQueueClaim
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
        QueueGenerationAuthorization,
    )
    from tldw_chatbook.Chat.console_queued_private import PrivateNews
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

TEMPORARY_SAVE_BLOCKED_COPY = (
    "Wait for background agent activity to finish before saving."
)


class TemporarySaveBlocked(RuntimeError):
    """Save must wait for queued work owned by this Temporary Chat."""

    def __init__(self) -> None:
        super().__init__(TEMPORARY_SAVE_BLOCKED_COPY)


@dataclass(frozen=True, slots=True, eq=False)
class TemporarySaveHold:
    """One reason an exact Temporary Chat cannot be saved yet."""

    session: ConsoleChatSession = field(repr=False)
    _fence: TemporarySaveFence = field(repr=False)

    def release(self) -> None:
        """Drop this hold only. Repeated calls do nothing."""
        self._fence._release(self)


class TemporarySaveFence:
    """Exclude Save while queued work still depends on a chat's private store.

    Holds are separate from child capacity: a launch whose outcome is unknown
    keeps its hold after its worker resources are gone. They share the store's
    promotion lock, so a hold and a save reservation cannot both succeed.
    """

    def __init__(self, store: ConsoleChatStore) -> None:
        self._store = store
        self._holds: set[TemporarySaveHold] = set()
        #: Told of released holds and of Save; asked what still runs.
        self.private_work: Callable[[], PrivateNews] | None = None

    def hold(self, session_id: str) -> TemporarySaveHold | None:
        """Hold the live Temporary Chat, or return None for a saved chat.

        Raises:
            KeyError: If the session is not live.
            RuntimeError: If a save of this chat is already in progress.
        """
        store = self._store
        with store._ephemeral_promotion_lock:
            session = store._sessions[session_id]
            if session_id in store._ephemeral_promotion_reservations:
                raise RuntimeError("Temporary chat save is already in progress.")
            if not session.ephemeral:
                return None
            hold = TemporarySaveHold(session, self)
            self._holds.add(hold)
            return hold

    def require_unheld(self, session: ConsoleChatSession) -> None:
        """Refuse a save while any hold names this exact session object."""
        with self._store._ephemeral_promotion_lock:
            if any(hold.session is session for hold in self._holds) or (
                self.private_work is not None and self.private_work().running(session)
            ):
                raise TemporarySaveBlocked

    def saved(self, session: ConsoleChatSession) -> None:
        """Retire the chat's private work, while its save still excludes holds."""
        if self.private_work is not None:
            self.private_work().saved(session)

    def _release(self, hold: TemporarySaveHold) -> None:
        with self._store._ephemeral_promotion_lock:
            self._holds.discard(hold)
        if self.private_work is not None:
            self.private_work().activity(hold.session.id)


@dataclass(frozen=True, slots=True)
class QueuedLaunchIdentity:
    """Fields captured by the native owner before its acceptance write."""

    entry_id: str
    run_id: str
    conversation_id: str
    runtime_owner_id: str
    definition_id: str
    definition_fingerprint: str
    owner_message_id: str
    source_parent_message_id: str | None


@dataclass(frozen=True, slots=True, eq=False)
class QueuedLaunchAttempt:
    """Process-local identity and the original writer's retirement evidence."""

    identity: QueuedLaunchIdentity
    store: AgentRunsDB = field(repr=False)
    session_incarnation: str
    cancel: Event = field(repr=False)
    save_hold: TemporarySaveHold | None = field(default=None, repr=False)
    child_hold: TemporarySaveHold | None = field(default=None, repr=False)
    #: This window's own ID for the message the request follows.
    source_leaf_id: str | None = None
    _writer_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _writer_rolled_back: bool | None = field(default=None, init=False, repr=False)

    def writer_returned(self, *, rolled_back: bool) -> None:
        """Publish retirement once. Only the original writer calls this."""
        with self._writer_lock:
            if self._writer_rolled_back is not None:
                raise RuntimeError("queued launch writer already retired")
            object.__setattr__(self, "_writer_rolled_back", rolled_back)

    def writer_rollback_observation(self) -> bool | None:
        with self._writer_lock:
            return self._writer_rolled_back


class QueuedLaunchFenced(RuntimeError):
    """The conversation is closing, so nothing new may start in it."""


@dataclass(slots=True, eq=False)
class StartingLaunch:
    """A launch no fleet owner holds yet. ``service`` appears once prepared."""

    attempt: QueuedLaunchAttempt
    service: AgentService | None = None


@dataclass(frozen=True, slots=True, eq=False)
class QueuedChildStorageScope:
    """The private run store of one live Temporary Chat's queued agents."""

    session_incarnation: str
    runtime_owner_id: str
    store: AgentRunsDB = field(repr=False)


class StartingLaunches:
    """Keep launches reachable by Stop All and close until the fleet owns them.

    Shares the bridge's admission lock and fences, so a closing conversation
    either refuses a launch or sees it.
    """

    def __init__(
        self,
        lock: Lock,
        fences: Mapping[str, int],
        on_settled: Callable[[str], None],
    ) -> None:
        self._lock = lock
        self._fences = fences
        self._on_settled = on_settled
        self._launches: list[StartingLaunch] = []
        self._stops: Counter[str] = Counter()
        self._private: dict[str, QueuedChildStorageScope] = {}
        self._private_lock = Lock()

    def private_store(
        self, conversation_id: str, session_incarnation: str, runtime_owner_id: str
    ) -> AgentRunsDB:
        """Return this live Temporary Chat's own run store, creating it once.

        Creating one builds a schema, so call this off the event loop, while a
        launch is registered for the conversation: close then waits to forget it.
        """
        from tldw_chatbook.app_services import open_agent_runs_db

        with self._private_lock:
            scope = self._private.get(conversation_id)
            if scope is not None and (
                scope.session_incarnation != session_incarnation
                or scope.runtime_owner_id != runtime_owner_id
            ):
                raise RuntimeError("private run store belongs to another chat")
            if scope is None:
                store = open_agent_runs_db(":memory:", client_id="private")
                store.automatic_work.recover(current_owner_id=runtime_owner_id)
                scope = QueuedChildStorageScope(
                    session_incarnation, runtime_owner_id, store
                )
                self._private[conversation_id] = scope
            return scope.store

    def private_scope(self, conversation_id: str) -> QueuedChildStorageScope | None:
        """Return this chat's private run store, if its queue ever used one."""
        return self._private.get(conversation_id)

    def private_scopes(self) -> dict[str, QueuedChildStorageScope]:
        """Return every live private run store by conversation."""
        with self._private_lock:
            return dict(self._private)

    def private_store_of(self, run_id: str) -> AgentRunsDB | None:
        """Return the live private store that holds this run, if one does."""
        for scope in self.private_scopes().values():
            with suppress(sqlite3.ProgrammingError):  # Closed since.
                if scope.store.get_run_metadata(run_id) is not None:
                    return scope.store
        return None

    def forget(self, conversation_id: str) -> None:
        """Discard a closed chat's private runs, once nothing is using them."""
        with self._private_lock:
            scope = self._private.pop(conversation_id, None)
        if scope is not None:
            scope.store.close()

    @contextmanager
    def register(
        self, attempt: QueuedLaunchAttempt, *, stops: int | None = None
    ) -> Iterator[StartingLaunch]:
        """Cover one launch, from before its acceptance to its handoff.

        ``stops`` is an earlier :meth:`stops` reading; a stop since then
        cancels this launch, which was not here to be told.

        Raises:
            QueuedLaunchFenced: If the conversation is closing.
        """
        conversation_id = attempt.identity.conversation_id
        launch = StartingLaunch(attempt)
        with self._lock:
            if conversation_id in self._fences:
                raise QueuedLaunchFenced(conversation_id)
            self._launches.append(launch)
            if stops not in (None, self._stops[conversation_id]):
                attempt.cancel.set()
        try:
            yield launch
        finally:
            with self._lock:
                self._launches.remove(launch)
            self._on_settled(conversation_id)

    def _of(self, conversation_id: str) -> list[StartingLaunch]:
        """A copy; list iteration is atomic, so a holder of the lock may call."""
        return [
            launch
            for launch in tuple(self._launches)
            if launch.attempt.identity.conversation_id == conversation_id
        ]

    def any(self, conversation_id: str) -> bool:
        """Return whether a launch is starting in this conversation."""
        return bool(self._of(conversation_id))

    def services(self, conversation_id: str) -> list[AgentService]:
        """Prepared services whose child may already have a fleet handle."""
        return [
            launch.service
            for launch in self._of(conversation_id)
            if launch.service is not None
        ]

    def stops(self, conversation_id: str) -> int:
        """How often this conversation's launches have been told to stop."""
        return self._stops[conversation_id]

    def cancel(self, conversation_id: str) -> int:
        """Signal every starting launch, counting those with no handle yet."""
        self._stops[conversation_id] += 1
        stopped = 0
        for launch in self._of(conversation_id):
            service = launch.service
            if not launch.attempt.cancel.is_set() and not (
                service is not None and service.live_subagent_handles()
            ):
                stopped += 1
            launch.attempt.cancel.set()
        return stopped


@dataclass(frozen=True, slots=True)
class QueuedChildLaunchResult:
    status: Literal["accepted", "already_accepted", "capacity_wait", "refused", "uncertain"]
    receipt: QueuedChildReceipt | None = None
    wait_reason: Literal["fleet", "runtime_child"] | None = None
    reason: str = ""
    attempt: QueuedLaunchAttempt | None = field(default=None, repr=False)


def read_queued_launch_outcome(attempt: QueuedLaunchAttempt) -> QueuedChildLaunchResult:
    """Resolve the exact retired writer's attempt without writing or launching.

    Proof that nothing was accepted releases the attempt's Save hold. Every
    other outcome keeps it.
    """
    uncertain = QueuedChildLaunchResult(
        "uncertain", reason="queued_launch_unconfirmed", attempt=attempt
    )
    rolled_back = attempt.writer_rollback_observation()
    if rolled_back is None:
        return uncertain
    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused

    identity = attempt.identity
    try:
        receipt = attempt.store.read_queued_child_attempt(
            entry_id=identity.entry_id,
            run_id=identity.run_id,
            conversation_id=identity.conversation_id,
            runtime_owner_id=identity.runtime_owner_id,
            definition_id=identity.definition_id,
            definition_fingerprint=identity.definition_fingerprint,
            owner_message_id=identity.owner_message_id,
            source_parent_message_id=identity.source_parent_message_id,
        )
    except (AutomaticWorkRefused, OSError, RuntimeError, ValueError, sqlite3.Error):
        return uncertain
    if receipt is not None:
        return QueuedChildLaunchResult("already_accepted", receipt=receipt, attempt=attempt)
    if rolled_back:
        if attempt.save_hold is not None:
            attempt.save_hold.release()
        return QueuedChildLaunchResult(
            "refused", reason="queued_acceptance_rolled_back", attempt=attempt
        )
    return uncertain


def settle_queued_projection(result: QueuedChildLaunchResult) -> None:
    """Let Save proceed once an accepted request's transcript row is settled.

    Settled means written, or retired by Clear with no write in flight.
    """
    if result.status not in {"accepted", "already_accepted"} or result.attempt is None:
        raise ValueError("only an accepted launch has a projection to settle")
    if result.attempt.save_hold is not None:
        result.attempt.save_hold.release()


def start_queued_child(
    service: AgentService, attempt: QueuedLaunchAttempt, **launch: Any
) -> QueuedChildLaunchResult:
    """Launch on the worker that owns ``attempt`` and classify what happened.

    ``launch`` is passed to :func:`launch_queued_child`. Both Save holds must
    already be taken: the child hold ends when its native resources are gone.
    """
    from tldw_chatbook.Agents.queued_child_launch import launch_queued_child

    child_hold = attempt.child_hold
    start = launch_queued_child(
        service,
        attempt,
        on_drained=child_hold.release if child_hold is not None else None,
        **launch,
    )
    if start.status == "unconfirmed":
        return read_queued_launch_outcome(attempt)
    if start.receipt is None and attempt.save_hold is not None:
        attempt.save_hold.release()
    return QueuedChildLaunchResult(
        start.status, start.receipt, start.wait_reason, start.reason, attempt
    )


def _abandon(attempt: QueuedLaunchAttempt, reason: str) -> QueuedChildLaunchResult:
    """Refuse a launch whose writer was never entered, freeing Save."""
    attempt.writer_returned(rolled_back=True)
    for hold in (attempt.child_hold, attempt.save_hold):
        if hold is not None:
            hold.release()
    return QueuedChildLaunchResult("refused", reason=reason, attempt=attempt)


def launch_queued_child_on_bridge(
    bridge: ConsoleAgentBridge,
    attempt: QueuedLaunchAttempt,
    *,
    task: str,
    definition: AgentDefinition,
    still_current: Callable[[], bool],
    **resources: Any,
) -> QueuedChildLaunchResult:
    """Prepare and start one named child on the calling worker.

    The child gets its session's tools, hooks and folders through the same
    preparation as a reply, but no reply is made: Main may be answering.

    Args:
        bridge: The Console bridge whose fleet the child joins.
        attempt: The attempt, with both Save holds already taken.
        task: The user's queued text, the only chat content sent.
        definition: The named agent the user chose.
        still_current: Asked once, before the acceptance write, whether the
            queue still authorizes this launch.
        **resources: The session's ``run_reply`` resources (providers, gates,
            workspace and callbacks), without history or a system prompt.

    Returns:
        The classified outcome. A refusal or capacity wait has written nothing.
    """
    from tldw_chatbook.Agents.automatic_work_runtime import manual_work_scope
    from tldw_chatbook.Agents.execution_capacity import bind_ordinary_tree
    from tldw_chatbook.Agents.project_instruction_runtime import consent_decision
    from tldw_chatbook.Agents.queued_child_launch import background_agents_enabled
    from tldw_chatbook.DB.base_db import operation_owned_connection

    from .console_agent_preparation import _prepare_native_reply

    if not background_agents_enabled():
        return _abandon(attempt, "background_agents_off")
    identity = attempt.identity
    result: QueuedChildLaunchResult | None = None
    try:
        with (
            manual_work_scope(),
            bind_ordinary_tree(None),
            operation_owned_connection(bridge._db),
            operation_owned_connection(attempt.store),
            bridge.starting_launches.register(attempt) as launch,
            _prepare_native_reply(
                bridge,
                conversation_id=identity.conversation_id,
                assistant_message_id=identity.run_id,
                session_system_prompt="",
                agent_messages=[{"role": "user", "content": task}],
                should_cancel=attempt.cancel.is_set,
                plugin_cancel_root=attempt.cancel.set,
                _queued_launch=attempt,
                _queued_template=bool(definition.tool_allowlist),
                **resources,
            ) as prepared,
        ):
            service, plan = prepared.service, prepared.first_request_plan
            launch.service = service
            snapshot = None
            if service.startup_instruction_candidate is not None:
                _request, snapshot = service.build_project_instruction_request(
                    candidate=service.startup_instruction_candidate,
                    config=plan.config,
                    api_endpoint=plan.api_endpoint,
                    runtime_schemas=list(plan.schemas.runtime_schemas),
                    messages=plan.messages,
                    active_schemas=plan.schemas.active_schemas,
                )
                confirm = service.confirm_project_instruction_dispatch
                if consent_decision(confirm, snapshot) != "proceed":
                    result = _abandon(attempt, "project_instructions_declined")
            if result is None:
                result = start_queued_child(
                    service,
                    attempt,
                    task=task,
                    definition=definition,
                    config=plan.config,
                    api_endpoint=plan.api_endpoint,
                    parent_raw_provider=plan.selected_provider,
                    startup_instruction_snapshot=snapshot,
                    continuation_durability="ephemeral",
                    still_current=still_current,
                )
    except QueuedLaunchFenced:
        return _abandon(attempt, "conversation_closing")
    except Exception as exc:  # noqa: BLE001 - only a proved refusal is retryable
        logger.warning(
            "queued child preparation raised error_type={}", type(exc).__name__
        )
        if result is not None:
            return result  # Teardown failed after the outcome was decided.
        if attempt.writer_rollback_observation() is None:
            return _abandon(attempt, "queued_launch_failed")
        return read_queued_launch_outcome(attempt)
    return result


# --- the Console's entry point ----------------------------------------------


class _Refused(Exception):
    """Preparation found a reason to leave the queue entry where it is."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _live_session(
    controller: ConsoleChatController, session_id: str
) -> ConsoleChatSession | None:
    return next((s for s in controller.store.sessions() if s.id == session_id), None)


def _source_parent(store: ConsoleChatStore, session: ConsoleChatSession) -> str | None:
    """The message the request follows: a saved row's ID, or a private chat's own."""
    leaf_id = store.local_command_anchor_leaf(session.id)
    if leaf_id is None or session.ephemeral:
        return leaf_id
    leaf = store.get_message(leaf_id)
    return leaf.persisted_message_id or store._nearest_persisted_ancestor_id(
        session.id, leaf
    )


def _read_definition(
    bridge: ConsoleAgentBridge, definition_id: str
) -> AgentDefinition | None:
    """The enabled named agent with this exact ID, never one with its name."""
    from tldw_chatbook.Agents.agent_models import definition_from_row

    row = bridge._db.get_agent_definition(definition_id)
    definition = definition_from_row(row) if row is not None else None
    return definition if definition is not None and definition.enabled else None


def _chat_moved_on(chat: Any, conversation_id: str, leaf_id: str | None) -> bool:
    from tldw_chatbook.Chat.console_queued_projection import chat_moved_on

    return chat_moved_on(chat.get_connection(), conversation_id, leaf_id)


async def submit_queued_agent(
    controller: ConsoleChatController,
    *,
    session_id: str,
    claim: PromptQueueClaim,
    authorization: QueueGenerationAuthorization,
) -> QueuedChildLaunchResult:
    """Start the named agent of one claimed queue entry, without Main.

    The launch outlives a cancelled caller, which stops it before acceptance
    or cancels the accepted child. The claim is not settled here.

    Args:
        controller: The Console controller that owns the queue.
        session_id: The chat that owns the entry, whichever chat is on screen.
        claim: The queue's current claim, authored by the user.
        authorization: The queue's authority for this claim.

    Returns:
        The classified outcome. Only ``accepted`` means an agent was started.
    """
    from tldw_chatbook.Agents.agent_models import definition_fingerprint
    from tldw_chatbook.Agents.automatic_work_runtime import manual_work_scope
    from tldw_chatbook.Agents.execution_capacity import bind_ordinary_tree

    prompt, bridge = claim.prompt, controller._agent_bridge
    session = _live_session(controller, session_id)
    request, definition_id = prompt.custody_request, prompt.target_definition_id
    if (
        session is None
        or definition_id is None
        or request is None
        or request.session_id != session_id
    ):
        return QueuedChildLaunchResult("refused", reason="queued_claim_changed")
    if bridge is None:
        return QueuedChildLaunchResult("refused", reason="agent_runtime_off")
    if not session.ephemeral and session.persisted_conversation_id is None:
        return QueuedChildLaunchResult("refused", reason="chat_not_saved")
    temporary = session.ephemeral  # Read first: a save changes the id below.
    conversation_id = controller._agent_conversation_id(session_id)
    stops = bridge.starting_launches.stops(conversation_id)
    # The start-up audit claims the saved store for this app run. After a failed
    # one no result is delivered until the next start, in any chat.
    if not await controller._fleet_wake.wait_for_recovery():
        return QueuedChildLaunchResult("refused", reason="recovery_incomplete")
    definition = await run_owned_db_call(
        bridge._db, _read_definition, bridge, definition_id
    )
    if definition is None:
        return QueuedChildLaunchResult("refused", reason="definition_unavailable")
    if temporary and not session.ephemeral:  # Saved meanwhile, under another id.
        return QueuedChildLaunchResult("refused", reason="chat_saving")

    # Never a refusal or notice: one may appear or go while the agent starts.
    leaf_id = controller.store.local_command_anchor_leaf(session_id)
    source_parent = _source_parent(controller.store, session)
    binding = session.conversation_binding_revision
    coordinator = controller.prompt_queue_coordinator

    def claim_current() -> bool:
        """Owner loop only: the same chat, path, claim and authority as now."""
        return (
            _live_session(controller, session_id) is session
            and session.conversation_binding_revision == binding
            and not controller._teardown_refuses_turn(session_id)
            and coordinator.authorizes(authorization, session_id)
            and authorization.entry_id == prompt.entry_id
            and coordinator.registry.owns_claimed_prompt(session_id, prompt)
            and coordinator.can_delegate(session_id, prompt.entry_id)
            and controller.store.local_command_anchor_leaf(session_id) == leaf_id
        )

    chat = None if session.ephemeral else getattr(controller.store.persistence, "db", None)
    if chat is not None and await run_owned_db_call(
        chat, _chat_moved_on, chat, conversation_id, source_parent
    ):  # Its request could not be added, so no agent is started for it.
        return QueuedChildLaunchResult("refused", reason="chat_moved_on")
    if not claim_current():
        return QueuedChildLaunchResult("refused", reason="queued_claim_changed")
    fence, holds = controller.store.temporary_save_fence, []
    try:
        holds.append(fence.hold(session_id))
        holds.append(fence.hold(session_id))
        if temporary and None in holds:  # Saved since the check above.
            raise RuntimeError("Temporary chat was saved.")
    except RuntimeError:
        for hold in filter(None, holds):
            hold.release()
        return QueuedChildLaunchResult("refused", reason="chat_saving")
    attempt = QueuedLaunchAttempt(
        identity=QueuedLaunchIdentity(
            entry_id=prompt.entry_id,
            run_id=str(uuid4()),
            conversation_id=conversation_id,
            runtime_owner_id=controller._fleet_wake.runtime_owner_id,
            definition_id=definition_id,
            definition_fingerprint=definition_fingerprint(definition),
            owner_message_id=str(uuid4()),
            source_parent_message_id=source_parent,
        ),
        store=bridge._db,
        session_incarnation=session.incarnation_id,
        cancel=Event(),
        save_hold=holds[0],
        child_hold=holds[1],
        source_leaf_id=leaf_id,
    )
    # Main's finished turn may still be this task's ambient authority.
    with bind_ordinary_tree(None), manual_work_scope():
        launch = controller._retain_maintenance_task(
            _launch_claimed(
                controller, attempt, session, prompt, authorization, definition,
                claim_current, stops,
            )
        )
    try:
        return await asyncio.shield(launch)
    except asyncio.CancelledError:
        attempt.cancel.set()
        raise


async def _launch_claimed(
    controller: ConsoleChatController,
    attempt: QueuedLaunchAttempt,
    session: ConsoleChatSession,
    prompt: Any,
    authorization: QueueGenerationAuthorization,
    definition: AgentDefinition,
    claim_current: Callable[[], bool],
    stops: int,
) -> QueuedChildLaunchResult:
    """Prepare on the owner loop, then launch on a worker."""
    from .console_configuration_preparation import use_pending_mcp_witness

    bridge, identity = controller._agent_bridge, attempt.identity
    loop = asyncio.get_running_loop()

    def require_current() -> None:
        if attempt.cancel.is_set():
            raise _Refused("queued_launch_stopped")
        if not claim_current():
            raise _Refused("queued_claim_changed")

    def still_current() -> bool:
        """Worker side: reread the agent here, and the queue on its own loop."""

        async def ask() -> bool:
            return claim_current()

        try:
            current = _read_definition(bridge, identity.definition_id)
            return (
                current == definition
                and asyncio.run_coroutine_threadsafe(ask(), loop).result(30)
            )
        except Exception as exc:  # noqa: BLE001 - an unanswered check is a refusal
            logger.warning(
                "queued claim recheck raised error_type={}", type(exc).__name__
            )
            return False

    handed_off, entered = False, Event()

    def on_worker(**launch: Any) -> QueuedChildLaunchResult:
        entered.set()
        return bridge.launch_queued_child(**launch)

    try:
        # Registered from here on, so Stop All and close reach the waits below.
        with bridge.starting_launches.register(attempt, stops=stops):
            try:
                if session.ephemeral:
                    attempt = replace(
                        attempt,
                        store=await asyncio.to_thread(
                            bridge.starting_launches.private_store,
                            identity.conversation_id,
                            session.incarnation_id,
                            identity.runtime_owner_id,
                        ),
                    )
                    require_current()
                with use_pending_mcp_witness(
                    prompt.mcp_capture_witness,
                    prompt=prompt,
                    authorization=authorization,
                ):
                    resources = await _session_resources(
                        controller, session, prompt, require_current
                    )
                require_current()
            except _Refused as refused:
                return _abandon(attempt, refused.reason)
            handed_off = True
            return await controller._run_maintenance_agent_call(
                on_worker,
                attempt=attempt,
                task=prompt.custody_request.draft,
                definition=definition,
                still_current=still_current,
                **resources,
            )
    except QueuedLaunchFenced:
        return _abandon(attempt, "conversation_closing")
    except asyncio.CancelledError:
        attempt.cancel.set()
        if not handed_off:  # Afterwards only the worker knows if it accepted.
            _abandon(attempt, "queued_launch_stopped")
        raise
    except Exception as exc:  # noqa: BLE001 - classified by who had the attempt
        logger.warning("queued launch setup raised error_type={}", type(exc).__name__)
        if not entered.is_set():
            return _abandon(attempt, "queued_launch_failed")
        return read_queued_launch_outcome(attempt)


async def _session_resources(
    controller: ConsoleChatController,
    session: ConsoleChatSession,
    prompt: Any,
    require_current: Callable[[], None],
) -> dict[str, Any]:
    """Resolve the chat's own route, tools, hooks and folders for one child.

    A child has no message of its own, so the providers bound to one (Canvas,
    personal context, code review, archive recovery) are not offered.
    """
    from . import console_automatic_submission as submission
    from . import console_provider_composition as composition

    session_id = session.id
    held = await submission.emergency_stop_turn_refusal()
    require_current()
    if held is not None:
        raise _Refused("emergency_stop")
    if controller._tool_override_refusal_for_session(session_id) is not None:
        raise _Refused("tool_overrides_unavailable")
    configuration = await _finish_capture(
        controller, session, prompt.custody_request.configuration
    )
    require_current()
    if configuration.provider_selection.workspace_context.has_policy_blocks:
        raise _Refused("workspace_unavailable")
    _require_supported_skills(configuration, prompt.custody_request.draft)
    await _prepare_hooks(controller, session, configuration)
    require_current()
    resolution, turn_context = (
        await controller._capture_and_resolve_turn_execution_context(
            session_id, configuration
        )
    )
    require_current()
    if turn_context is None:
        raise _Refused("provider_unavailable")
    if turn_context.scratch_space is None or not controller._agent_dispatch_is_eligible(
        session, prefill=None, turn_context=turn_context
    ):
        raise _Refused("agent_runtime_off")

    scratch_lease = partial(
        controller._scratch_spaces.lease, turn_context.scratch_space
    )
    selection, guard, instructions = await _project_resources(
        controller, session, turn_context, resolution
    )
    require_current()
    # Without a run-owned key, SSH folders use one-shot calls, as they do for
    # any agent that outlives the turn that started it.
    tools = await composition.compose_turn_tools(
        controller,
        session=session,
        session_id=session_id,
        turn_context=turn_context,
        workspace=composition.frozen_workspace_kwargs(turn_context),
        scratch_lease=scratch_lease,
        project_selection=selection,
        project_authority_guard=guard,
        remote_session_key=None,
    )
    return dict(
        composition.session_run_kwargs(
            controller, session_id, turn_context, scratch_lease
        ),
        **tools.bridge,
        **instructions,
        session_id=session_id,
        expected_progress_owner_id=controller.store.progress_owner_id(session_id),
        resolution=resolution,
        model=getattr(resolution, "model", None) or turn_context.effective_model or "",
        thinking_policy=controller.store.session_thinking_history_policy(session_id),
    )


async def _finish_capture(
    controller: ConsoleChatController, session: ConsoleChatSession, configuration: Any
) -> Any:
    """Read what queueing deferred, from the same sources it was frozen over."""
    if not (
        configuration.mcp_capture_pending
        or configuration.change_review_capture_pending
        or configuration.skill_capture_pending
    ):
        return configuration
    from tldw_chatbook.app_services import read_mcp_service
    from tldw_chatbook.MCP.console_snapshot import (
        _capture_console_definition_selection,
        standard_console_sources,
    )

    from . import console_configuration_capture as capture
    from .console_configuration_preparation import (
        original_mcp_capture_matches,
        publish_cold_skill_trust,
    )
    from .console_turn_context import capture_change_review_admission

    if not original_mcp_capture_matches(
        controller,
        session,
        configuration,
        pending=configuration.mcp_capture_pending,
        require_complete=False,
    ):
        raise _Refused("queued_sources_changed")
    app, workspace_id = controller.app, session.workspace_id
    changes: dict[str, Any] = {}
    if configuration.mcp_capture_pending:
        service = read_mcp_service(app)
        limits = dict(
            profile_id=configuration.tool_policy_profile_id,
            persona_policy_rules=configuration.persona_policy_rules,
            _admitted=True,
        )
        selected = (
            await _capture_console_definition_selection(
                service, capture.CONSOLE_MCP_BUILTIN_RAW_NAME_EXCLUSIONS, **limits
            )
            if standard_console_sources(service)
            else capture._capture_mcp_definition_selection(app, **limits)
        )
        if read_mcp_service(app) is not service:
            raise _Refused("queued_sources_changed")
        changes.update(
            mcp_tool_maximum=frozenset(selected.definitions),
            mcp_definition_maximum=selected.definitions,
            mcp_definition_sources=selected.sources,
            mcp_definition_complete=selected.complete,
            mcp_capture_pending=False,
            mcp_definition_capture="captured",
        )
    if configuration.change_review_capture_pending:
        roots, aliases, skipped = await asyncio.to_thread(
            capture_change_review_admission, app, workspace_id
        )
        changes.update(
            workspace_roots=roots,
            change_review_root_aliases=aliases,
            change_review_skipped_roots=skipped,
            change_review_capture_pending=False,
        )
    if configuration.skill_capture_pending:
        await publish_cold_skill_trust(app)
        changes.update(
            skill_context_maximum=await asyncio.to_thread(
                capture.capture_skill_context_maximum, app, workspace_id
            ),
            skill_capture_pending=False,
        )
    return replace(configuration, **changes)


def _require_supported_skills(configuration: Any, task: str) -> None:
    """Refuse work a child could only do through Main, or past a plugin's rules."""
    from .console_skill_resolver import find_embedded_mentions

    maximum = configuration.skill_context_maximum
    available = maximum.get("available_skills", ())
    # ponytail: managed plugins bind their rules to a main turn's own run. Lift
    # this once a queued child is proved to carry them.
    if maximum.get("_plugin_requirement_ceiling") or any(
        row.get("plugin_owned") for row in available
    ):
        raise _Refused("managed_plugins_unsupported")
    names = frozenset(str(row.get("name", "")) for row in available)
    if find_embedded_mentions(task, names):
        raise _Refused("skill_task_unsupported")


async def _prepare_hooks(
    controller: ConsoleChatController, session: ConsoleChatSession, configuration: Any
) -> None:
    """Start or reuse the chat's hooks, without a turn scope or a prompt event."""
    runtime = getattr(controller, "_hooks_v2_runtime", None)
    if runtime is None:
        return
    try:
        lifecycle = await runtime.prepare_hooks_v2(
            session.id,
            configuration=configuration,
            reason="resume" if session.persisted_conversation_id else "startup",
            initiator="scheduled",
        )
        if lifecycle is not None:
            await lifecycle.wait(lifecycle.scope_id)
    except Exception as exc:  # noqa: BLE001 - a required hook fails closed
        logger.warning("queued hook setup raised error_type={}", type(exc).__name__)
        raise _Refused("hooks_unavailable") from exc


async def _project_resources(
    controller: ConsoleChatController,
    session: ConsoleChatSession,
    turn_context: Any,
    resolution: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Use the folder already chosen for this chat. Never open the picker here."""
    from tldw_chatbook.app_services import read_workspace_registry

    from . import console_chat_controller as native_host
    from .console_provider_composition import prepare_project_instructions

    project = turn_context.project_authority
    if project is None:
        if session.project_instruction_state.project_instructions_enabled:
            raise _Refused("project_binding_required")
        return None, None, {}
    if not project.enabled:
        return None, None, {}
    if project.selected is None:
        if project.working_folder_binding_id is not None or project.options:
            raise _Refused("project_binding_required")
        return None, None, {}
    selection = native_host._project_selection_from_snapshot(project.selected)
    state = session.project_instruction_state
    if state.working_folder_binding_id != selection.binding.binding_id:
        # Main records a first choice itself; do not make one on its behalf.
        raise _Refused("project_binding_required")
    startup, activated, guard, confirm = await prepare_project_instructions(
        controller,
        session_id=session.id,
        registry=read_workspace_registry(controller.app),
        project_selection=selection,
        state=state,
        resolution=resolution,
        turn_context=turn_context,
        remote_session_key=None,
    )

    def confirm_for_child(snapshot: Any) -> str:
        # Naming the destination keeps a decline off Main's current reply.
        return confirm(snapshot, resolution)

    return (
        selection,
        guard,
        dict(
            startup_instruction_candidate=startup,
            confirm_project_instruction_dispatch=confirm_for_child,
            on_project_instruction_activation=activated,
        ),
    )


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
