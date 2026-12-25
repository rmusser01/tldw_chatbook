"""Deliver child progress and results through bounded automatic attempts.

Committed report IDs and individual settlements share a fixed 250 ms window.
Each accepted wake claims one causal chain before helpers or provider work.
At most two conversations run automatic primaries, leaving one manual slot.
Only completion claims stamp child results; progress asks for a fresh report
read. Interrupted or ambiguous work stays available for review without replay.
Badges never grant delivery or recovery authority (ADR-134/135 and ADR-199).
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
import time
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from loguru import logger

from tldw_chatbook.Agents.agent_models import TERMINAL_RUN_STATUSES, RunBudget
from tldw_chatbook.Agents.agent_service import (
    AUTOWAKE_ENABLED_KEY,
    DEFAULT_AUTOWAKE_ENABLED,
    coerce_autowake_enabled,
)
from tldw_chatbook.Agents.run_log import setting as _setting
from tldw_chatbook.Chat.console_fleet_attention import (
    clear_fleet_unseen_completion,
    set_fleet_unseen_completion,
)
from tldw_chatbook.Chat.console_held_results import (
    NO_SLOT,
    HeldSend,
    end_held_notice,
    refresh_held,
    refused_copy,
)
from tldw_chatbook.Chat.console_queued_private import PrivateNews
from tldw_chatbook.Chat.console_queued_wake import (
    REQUEST_MISSING,
    left_branch,
    off_branch_runs,
    review_after_restart,
    shows,
    wake_source,
)
from tldw_chatbook.Chat.conversation_local_marks_service import (
    ConversationLocalMarksService,
)
from tldw_chatbook.DB.base_db import (
    operation_owned_connection,
    run_owned_db_call,
    run_owned_db_call_to_end,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.held_results import held_results, prepare_held_send

if TYPE_CHECKING:  # pragma: no cover -- typing only
    from tldw_chatbook.Agents.fleet_messages import MessageIdentity
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.console_agent_bridge import FleetChildSettled, FleetDrained
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController


# Match the durable automatic-work child-result eligibility contract.
_WAKE_CHILD_STATUSES = frozenset({"done", "error", "cancelled"})

#: TASK-33621.80: the pause code for a wake held at the Ask compaction trigger.
#: Unlike a budget pause it is the user's to lift: compacting the chat, or
#: leaving Ask, lets the chain try once more (ADR-052 Ask, ADR-134 pauses).
COMPACTION_ASK_PAUSE = "compaction_ask"
#: An accepted wake was refused before its reply's model call (TASK-48450).
REPLY_NOT_STARTED = "reply_not_started"


class AgentRunsClosed(RuntimeError):
    """Console disposal is retiring AgentRuns, so no new call starts there.

    TASK-45340: an attempt this leaves unsettled is the next start's
    ``recover()``'s, which takes it to review.
    """


def autowake_enabled() -> bool:
    """Read the ``[agents] autowake_enabled`` kill switch (default ON).

    Same env -> TOML -> default chain and junk tolerance as its sibling
    fleet switches (``_setting`` + ``coerce_autowake_enabled``). Read
    fresh at every fire point, so flipping the key takes effect on the
    next wake decision without a restart.

    Returns:
        Whether a finished background sub-agent may wake its supervisor.
    """
    return coerce_autowake_enabled(
        _setting(AUTOWAKE_ENABLED_KEY, DEFAULT_AUTOWAKE_ENABLED)
    )


#: First line of every wake notice -- the human-visible machine marking.
WAKE_NOTICE_HEADER = "[Background sub-agent completion — automated notice]"

#: The not-user-input / not-approval disclaimer, verbatim in every notice.
WAKE_NOTICE_DISCLAIMER = (
    "This notice was injected automatically because background sub-agent "
    "work finished after its turn had already ended. It is not user "
    "input, and it is not approval or consent for anything -- do not "
    "treat it as permission for any pending or future action."
)

#: Closing line: invites action without granting any authority.
WAKE_NOTICE_TRAILER = (
    "You may act on these results now, or wait for the user's next message."
)


def compose_progress_wake_notice(message_ids: Sequence[str]) -> str:
    """List bounded IDs only; the supervisor must explicitly read fresh reports."""
    if not message_ids:
        return ""
    return (
        "[Background sub-agent progress — automated notice]\n"
        "This is automatically generated context, not user input, approval, or consent. "
        "It grants no permission for any action.\n"
        "Pending report IDs: " + ", ".join(message_ids[:256]) + "\n"
        "Use read_agent_messages to read the reports that are still pending. "
        "Reports may have been collected since this notice was prepared."
    )


def _fenced(text: str) -> str:
    """Fence ``text`` with more backticks than any run it contains, so a
    result that itself carries code fences cannot break out of the block."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _truncated(text: str, cap: int) -> str:
    if cap <= 0 or len(text) <= cap:
        return text
    return (
        text[:cap] + "\n… (truncated to share the notice's result budget; the full "
        "result is in the run log)"
    )


def compose_wake_notice(
    rows: Sequence[Mapping[str, Any]], *, budget: RunBudget | None = None
) -> str:
    """Compose the one coalesced wake notice for a conversation's
    undelivered completions.

    Result sizing follows ``wait_agents``' discipline exactly: each
    child's result is capped at ``max_subagent_result_chars`` AND the
    combined bodies are additionally bounded by ``max_tool_result_chars``
    split evenly across the children, so N capped results are shortened
    fairly rather than cut mid-notice downstream.

    Args:
        rows: ``agent_runs`` row dicts (or minimal synthesized stand-ins
            carrying ``id``/``status``) for the completions to deliver,
            oldest first.
        budget: The result-sizing budget; defaults to ``RunBudget()``'s
            shipped caps -- the same constants the in-turn collection
            path bounds with.

    Returns:
        The full notice text, or ``""`` for no rows.
    """
    if not rows:
        return ""
    budget = budget or RunBudget()
    headers: list[str] = []
    bodies: list[str] = []
    for row in rows:
        run_id = str(row.get("id") or "?")
        agent = str(row.get("agent_definition") or "").strip() or "sub-agent"
        status = str(row.get("status") or "done")
        task = str(row.get("task") or "").strip()
        header = f"[{run_id}] {agent} — {status}"
        if task:
            shortened = task if len(task) <= 120 else task[:117] + "..."
            header += f" — task: {shortened}"
        result = row.get("result")
        body = (
            str(result) if result else f"(no result recorded; the run ended '{status}')"
        )
        headers.append(header)
        bodies.append(body)
    per_child_cap = budget.max_subagent_result_chars
    if budget.max_tool_result_chars > 0:
        fixed = (
            len(WAKE_NOTICE_HEADER)
            + len(WAKE_NOTICE_DISCLAIMER)
            + len(WAKE_NOTICE_TRAILER)
            + sum(len(header) + 1 for header in headers)
            # fences + joining blank lines, over-reserved by a constant
            # per entry (harmless; under-reserving is what must not happen)
            + 24 * len(headers)
        )
        per_child_cap = min(
            per_child_cap,
            max(200, (budget.max_tool_result_chars - fixed) // len(headers)),
        )
    blocks = [
        f"{header}\n{_fenced(_truncated(body, per_child_cap))}"
        for header, body in zip(headers, bodies)
    ]
    count = len(rows)
    plural = "s" if count != 1 else ""
    return "\n".join(
        [
            WAKE_NOTICE_HEADER,
            WAKE_NOTICE_DISCLAIMER,
            "",
            (
                f"{count} background sub-agent{plural} finished after the turn "
                "ended. Results:"
            ),
            "",
            "\n\n".join(blocks),
            "",
            WAKE_NOTICE_TRAILER,
        ]
    )


_WAKE_AUTHORIZATION_KEY = object()


class AgentWakeAuthorization:
    """Authority for one exact durable attempt; never supplied by model text."""

    __slots__ = (
        "_coordinator",
        "acceptance_started",
        "accepted",
        "attempt_id",
        "context",
        "conversation_id",
        "message_ids",
        "owner_id",
        "preflight_refused",
        "progress_owner_key",
        "session_id",
        "work_chain_id",
        "review_boundary",
    )

    def __init__(
        self,
        coordinator,
        session_id,
        *,
        _key,
        work_chain_id=None,
        conversation_id=None,
        attempt_id=None,
        owner_id=None,
        context=None,
        progress_owner_key=None,
        message_ids=(),
        review_boundary=None,
    ):
        if _key is not _WAKE_AUTHORIZATION_KEY:
            raise PermissionError("wake authority is coordinator-internal")
        self._coordinator = coordinator
        self.session_id = session_id
        self.conversation_id = conversation_id
        self.work_chain_id = work_chain_id
        self.attempt_id = attempt_id
        self.owner_id = owner_id
        self.context = context
        self.progress_owner_key = progress_owner_key
        self.message_ids = message_ids
        self.review_boundary = review_boundary
        self.acceptance_started = False
        self.accepted = False
        self.preflight_refused = False

    def __repr__(self):
        return "AgentWakeAuthorization(authority=<redacted>)"


@dataclass
class _WakeDelivery:
    session_id: str
    slot_token: object = field(default_factory=object)
    sent: HeldSend | None = None
    authorization: AgentWakeAuthorization | None = None


def owner_loop_state(wake: Any) -> tuple[Any, bool]:
    """Return the wake's owner loop and whether the caller is running on it."""
    loop = wake._loop
    try:
        return loop, asyncio.get_running_loop() is loop
    except RuntimeError:
        return loop, False


class ConsoleFleetWakeCoordinator:
    """Bounded conversation scheduling with durable, non-replayable attempts."""

    NAME = "fleet-wake"
    RETRY_DELAY_SECONDS = 1.0
    COALESCE_SECONDS = 0.25
    MAX_AUTOMATIC_PRIMARIES = 2
    #: Bound the number of child results selected for one durable wake claim.
    MAX_RESULTS_PER_ATTEMPT = 256

    def __init__(self, controller: ConsoleChatController) -> None:
        self._controller = controller
        self._app = None
        self._loop = None
        self._registry_lock = threading.RLock()
        self._pending = {}
        self._pending_reviews = {}
        self._pending_progress: dict[str, dict[str, MessageIdentity]] = {}
        self._progress_owners: dict[str, tuple[str, str]] = {}
        self._active: dict[str, _WakeDelivery] = {}
        self._owner_id = uuid4().hex
        self._automatic_primary_claims: dict[str, object] = {}
        self._paused: dict[tuple[str, str | None], str] = {}
        #: Chains of each chat with results only the user may send or dismiss.
        self._held_chains: dict[str, frozenset[str]] = {}
        self._result_chains: dict[str, str | None] = {}
        #: Per conversation, the news its last delivery left waiting for another
        #: branch, with the messages that branch must show (TASK-41283).
        self._off_branch: dict[str, dict[str, frozenset[str] | None]] = {}
        #: Queued agents whose request never reached the chat, so no branch
        #: can show it. Kept until it does, or their result says so.
        self.unwritten_requests: set[str] = set()
        #: Results that exist only in a Temporary Chat's memory (TASK-41285).
        self.private = PrivateNews(self)
        self._coalesce_until: dict[str, float] = {}
        self._retry_after = {}
        self._retry_timer = None
        self._delivery_tasks = {}
        # Deliveries a session close cancelled and dropped above. Weak, so a
        # delivery that never settles is not kept alive; quit still joins
        # the ones that are settling before AgentRuns retires (TASK-42074).
        self._fenced_delivery_tasks: weakref.WeakSet[asyncio.Task] = weakref.WeakSet()
        # Progress intakes read AgentRuns too: dispose() cancels them and
        # runtime disposal joins them beside the deliveries (TASK-45341).
        self._intake_tasks: set[asyncio.Task] = set()
        # Owners of the AgentRuns calls in flight, named if retirement is
        # refused; once closed, no new call starts (TASK-45340).
        self._agent_runs_calls: list[str] = []
        self._agent_runs_closed = False
        self._recovery_task = None
        self._recovery_requested = False
        self._recovery_failure_reason: str | None = None
        self._recovery_ready = True
        self._startup_ready: Callable[[], bool] = lambda: True
        self.delivery_ui_hook = None
        self.buddy_sink = getattr(controller, "_buddy_sink", None)
        self._disposed = False
        self._conversation_fences: dict[str, int] = {}
        self._runtime_submitter = None
        self._runtime_hold = None
        self._recovery_projection = None

    def on_review_boundary(self, receipt) -> None:
        """Stage a live host receipt for the existing finite wake owner."""
        review = getattr(self._controller, "code_review", None)
        if review is None or not review.validate_boundary(receipt):
            return
        with self._registry_lock:
            if self._disposed or receipt.conversation_id in self._conversation_fences:
                return
            self._pending_reviews.setdefault(receipt.conversation_id, {})[
                receipt.boundary_id
            ] = receipt
            self._pending.setdefault(receipt.conversation_id, {})
        self.retry_soon()

    def on_review_boundary_retired(self, receipt) -> None:
        """Remove exact superseded live eligibility without changing ledger charges."""
        conversation_id = receipt.conversation_id
        with self._registry_lock:
            reviews = self._pending_reviews.get(conversation_id, {})
            if reviews.get(receipt.boundary_id) is not receipt:
                return
            reviews.pop(receipt.boundary_id)
            if not reviews:
                self._pending_reviews.pop(conversation_id, None)
                if not self._pending.get(
                    conversation_id
                ) and not self._pending_progress.get(conversation_id):
                    self._pending.pop(conversation_id, None)

    @property
    def runtime_owner_id(self) -> str:
        """The runtime fence shared by wake and chat-start attempts."""
        return self._owner_id

    @property
    def recovery_result(self):
        """The single startup audit, shared with goal recovery projection."""
        database = self._runs_db()
        return (
            getattr(database.automatic_work, "recovery_result", None)
            if database is not None
            else None
        )

    def try_claim_automatic_primary(
        self, session_id: str, token: object, *, user_sent: bool = False
    ) -> bool:
        """Claim one shared automatic slot while retaining manual capacity.

        What the user sent is manual work, so it may use that capacity.
        """
        if (
            self._disposed
            or getattr(self._controller, "_disposed", False)
            or getattr(self._controller, "_maintenance_paused", False)
        ):
            return False
        existing = self._automatic_primary_claims.get(session_id)
        if existing is not None and existing is not token:
            return False
        if not any(s.id == session_id for s in self._controller.store.sessions()):
            return False
        claims = set(self._automatic_primary_claims)
        claims.discard(session_id)
        if not user_sent and len(claims) >= self.MAX_AUTOMATIC_PRIMARIES:
            return False
        busy = set(self._controller._live_busy_session_ids())
        busy.update(self.delivering_session_ids())
        busy.update(claims)
        busy.discard(session_id)
        if len(busy) + 1 > max(0, self._controller.max_parallel_runs - (not user_sent)):
            return False
        self._automatic_primary_claims[session_id] = token
        return True

    def release_automatic_primary(self, session_id: str, token: object) -> bool:
        """Release only the exact claim whose worker cleanup has completed."""
        if self._automatic_primary_claims.get(session_id) is not token:
            return False
        del self._automatic_primary_claims[session_id]
        queue = getattr(self._controller, "prompt_queue_coordinator", None)
        if queue is not None and self._loop is not None:
            with suppress(RuntimeError):  # The loop has closed.
                self._loop.call_soon_threadsafe(
                    queue.notify_primary_capacity_available
                )
        return True

    async def drain_automatic_primary(
        self, conversation_id: str, *, children: bool = False
    ) -> None:
        """Wait, before a release, until the conversation's executions settle.

        ADR-134: a Stop settles a run while its provider worker may still run.
        Children have their own capacity, so only a holder that owns them (a
        goal iteration) waits for them. A cancelled awaiter keeps waiting; a
        disposed runtime admits nothing, so its wait ends.
        """

        def busy() -> bool:
            try:
                capacity = self._controller._agent_bridge.runtime_capacity
                executions = capacity.snapshot().executions
            except (AttributeError, RuntimeError):
                return False
            return any(
                entry.conversation_id == conversation_id
                and (children or not entry.child)
                for entry in executions
            )

        while not self._disposed and busy():
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue

    def wire(
        self,
        *,
        app: TldwCli | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        startup_ready: Callable[[], bool] | None = None,
    ) -> None:
        """Attach runtime services and the loop used to schedule wake delivery.

        Omitted services retain their current bindings. Without an explicit
        loop, capture the caller's running loop if one exists.

        Args:
            app: Application owning durable completion marks and attention.
            loop: Explicit event loop override for delivery scheduling.
            startup_ready: Predicate allowing recovery after startup readiness;
                retained when omitted and initially always true.
        """
        if startup_ready is not None:
            self._startup_ready = startup_ready
        if app is not None:
            self._app = app
        if loop is not None:
            self._loop = loop
        else:
            self.capture_loop_if_running()

    def capture_loop_if_running(self) -> None:
        """Capture the caller's running loop and schedule requested recovery.

        Leave the existing loop unchanged when the caller has no running loop.
        If recovery was requested, create its task only when none exists;
        capturing a loop alone does not request a new recovery audit.
        """
        if self._disposed:
            return
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._recovery_requested and self._recovery_task is None:
            self._recovery_task = self._loop.create_task(self.recover())


    def bind_runtime_submitter(
        self,
        submit_wake: Callable[..., str],
        hold: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Route future wake turns through app-owned runtime custody.

        Args:
            submit_wake: Runtime callback accepting wake submission keywords
                and returning the admitted turn ID.
            hold: Awaited before each submission (TASK-43755: the one-time
                tools check); ``AutomaticWorkRefused`` refuses the attempt
                before it starts, and it is retried after the retry delay.
        """

        self._runtime_submitter = submit_wake
        self._runtime_hold = hold

    def authorizes(self, authorization: object, session_id: str) -> bool:
        """Check an opaque token against this coordinator's exact live delivery.

        Args:
            authorization: Candidate authority; arbitrary objects are refused.
            session_id: Native session that would receive the automatic turn.

        Returns:
            True only for the active token with matching coordinator, owner,
            and session while no disposal or conversation-close fence applies.
        """
        if not isinstance(authorization, AgentWakeAuthorization):
            return False
        active = self._active.get(authorization.conversation_id)
        return bool(
            not self._disposed
            and authorization.conversation_id not in self._conversation_fences
            and active
            and active.authorization is authorization
            and authorization._coordinator is self
            and active.session_id == session_id == authorization.session_id
            and authorization.owner_id == self._owner_id
            and (
                authorization.progress_owner_key is None
                or self._controller.store.progress_owner_id(session_id)
                == authorization.progress_owner_key
            )
        )

    def pending_conversation_ids(self) -> tuple[str, ...]:
        """Snapshot conversations with pending results under the registry lock.

        Returns:
            Conversation IDs in current registry order, including paused work.
        """
        with self._registry_lock:
            return tuple(self._pending)

    def has_pending(self, conversation_id: str) -> bool:
        """Check whether a conversation has any locally pending result IDs.

        Args:
            conversation_id: Durable conversation whose pending work to inspect.

        Returns:
            True when its pending bucket is nonempty, even if delivery is paused.
        """
        with self._registry_lock:
            return bool(
                self._pending.get(conversation_id)
                or self._pending_progress.get(conversation_id)
            )

    def held_for_queue(self, session_id: str) -> bool:
        """Whether results could reach Main now but for its queued prompts."""
        conversation_id = self._controller.conversation_id_for_session(session_id)
        with self._registry_lock:
            reports = self._pending_progress.get(conversation_id, {})
            waiting = {run_id: run_id for run_id in self._pending.get(conversation_id, ())}
            waiting.update((mid, sender.run_id) for mid, sender in reports.items())
        # One paused chain holds back only its own results.
        runs = {
            run_id
            for item, run_id in waiting.items()
            if (conversation_id, self._result_chains.get(item)) not in self._paused
        }
        # ``_waits_for_branch`` learns a result's branch from a delivery attempt,
        # and none is made while the queue goes first.
        # ponytail: an agent started by an agent-result reply has no request row,
        # so its branch is not seen here; ``queued_wake_sources`` could tell.
        return bool(
            runs - self.unwritten_requests
            - off_branch_runs(self._controller.store, session_id)
            and autowake_enabled()
            and session_id not in self.delivering_session_ids()
            and self._recovery_failure_reason is None
            and not self._waits_for_branch(conversation_id, session_id)
        )

    def delivering_conversation_ids(self) -> tuple[str, ...]:
        """Snapshot conversations occupying automatic delivery slots.

        Returns:
            Durable conversation IDs from scheduling through delivery cleanup.
        """
        return tuple(self._active)

    def delivering_session_ids(self) -> tuple[str, ...]:
        """Snapshot native sessions targeted by active automatic deliveries.

        Returns:
            Native session IDs used to reconcile mounted delivery UI hooks.
        """
        return tuple(item.session_id for item in self._active.values())

    def pause_reason(self, conversation_id: str) -> str | None:
        """Read the recovery failure or one stored pause for a conversation.

        Old interrupted work is named last: the user can act on the others.

        Args:
            conversation_id: Durable conversation whose pause to inspect.

        Returns:
            Recovery failure code, matching chain pause code, or None.
        """
        if self._recovery_failure_reason is not None:
            return self._recovery_failure_reason
        return min(
            (
                reason
                for (cid, _), reason in self._paused.items()
                if cid == conversation_id
            ),
            key=lambda reason: reason == "interrupted_work",
            default=None,
        )

    def holds_results(self, conversation_id: str) -> bool:
        """Whether the pause being shown is one the user may send or dismiss."""
        reason = self.pause_reason(conversation_id)
        return any(
            self._paused.get((conversation_id, chain_id)) == reason
            for chain_id in self._held_chains.get(conversation_id, ())
        )

    def on_progress_enqueued(
        self, owner_key: str, message_id: str, identity: MessageIdentity
    ) -> None:
        """Hop a metadata-only hint to the loop; revalidate its native owner there."""
        loop = self._loop
        if self._disposed or loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                self._schedule_progress_intake, owner_key, message_id, identity
            )
        except RuntimeError:
            return

    def seed_progress_hints(self) -> None:
        """Seed loaded IDs only through the same exact-owner intake checks."""
        bridge = getattr(self._controller, "_agent_bridge", None)
        read = getattr(bridge, "progress_pending_metadata", None)
        owners = getattr(self._controller.store, "progress_owner_ids", None)
        if not callable(read) or not callable(owners):
            return
        for session_id, owner_key in owners().items():
            for message_id, identity in read(session_id):
                self.on_progress_enqueued(owner_key, message_id, identity)

    def _schedule_progress_intake(self, owner_key, message_id, identity):
        loop = self._loop
        if self._disposed or loop is None or loop.is_closed():
            return
        self._start_intake(self._intake_progress(owner_key, message_id, identity))

    def _start_intake(self, coroutine):
        """Owner loop only: run one finite read that disposal waits for."""
        loop = self._loop
        try:
            task = loop.create_task(coroutine)
        except RuntimeError:
            coroutine.close()
            return
        with self._registry_lock:
            disposed = self._disposed
            if not disposed:
                self._intake_tasks.add(task)
        if disposed:
            task.cancel()
            return
        task.add_done_callback(self._forget_intake_task)

    async def _intake_progress(self, owner_key, message_id, identity):
        if self._disposed or not getattr(identity, "chain_id", None):
            return
        try:
            ledger = self._runs_db().automatic_work
            conversation_id = await self._agent_runs_call(
                "intake",
                ledger._db,
                ledger.progress_source_conversation,
                identity.run_id,
                parent_run_id=identity.parent_run_id,
                chain_id=identity.chain_id,
            )
        except Exception as exc:  # noqa: BLE001 -- an unreadable hint grants no authority
            logger.warning(
                "progress source metadata unavailable (exception_type={})",
                type(exc).__name__,
            )
            return
        if conversation_id is None:
            return
        bridge = getattr(self._controller, "_agent_bridge", None)
        store = self._controller.store
        # Save preserves the inbox owner, while new manual work uses its new
        # saved conversation. Each source retains its own immutable bucket.
        session_id = next(
            (
                sid
                for sid, owner in store.progress_owner_ids().items()
                if owner == owner_key
            ),
            None,
        )
        session = next(
            (item for item in store.sessions() if item.id == session_id), None
        )
        if (
            session is None
            or conversation_id not in (session.id, session.persisted_conversation_id)
            or (message_id, identity)
            not in bridge.progress_pending_metadata(session_id)
        ):
            return
        with self._registry_lock:
            if self._disposed or conversation_id in self._conversation_fences:
                return
            self._progress_owners[conversation_id] = (session_id, owner_key)
            bucket = self._pending_progress.setdefault(conversation_id, {})
            new = message_id not in bucket
            bucket[message_id] = identity
            self._pending.setdefault(conversation_id, {})
            self._result_chains[message_id] = identity.chain_id
            if new:
                self._coalesce_until.setdefault(
                    conversation_id, time.monotonic() + self.COALESCE_SECONDS
                )
        self.retry_soon()

    def _fresh_progress(self, conversation_id, session_id):
        """Recheck pending IDs and exact native ownership without collecting data."""
        with self._registry_lock:
            pending = dict(self._pending_progress.get(conversation_id) or {})
            binding = self._progress_owners.get(conversation_id)
        bridge = getattr(self._controller, "_agent_bridge", None)
        store = self._controller.store
        session = next(
            (item for item in store.sessions() if item.id == session_id), None
        )
        if (
            binding is None
            or binding[0] != session_id
            or session is None
            or conversation_id not in (session.id, session.persisted_conversation_id)
            or store.progress_owner_id(session_id) != binding[1]
        ):
            fresh = {}
        else:
            fresh = dict(bridge.progress_pending_metadata(session_id))
        retained = {
            mid: identity
            for mid, identity in pending.items()
            if fresh.get(mid) == identity
        }
        self._discard_pending_progress(conversation_id, set(pending) - set(retained))
        return retained

    def _discard_pending_progress(self, conversation_id, message_ids):
        with self._registry_lock:
            bucket = self._pending_progress.get(conversation_id, {})
            for message_id in message_ids:
                bucket.pop(message_id, None)
                self._result_chains.pop(message_id, None)
            if not bucket:
                self._pending_progress.pop(conversation_id, None)
                if not self._pending.get(
                    conversation_id
                ) and not self._pending_reviews.get(conversation_id):
                    self._pending.pop(conversation_id, None)

    def on_child_settled(self, event: FleetChildSettled) -> None:
        """Stage one eligible survivor from the native settlement callback.

        May run on the child thread. Intake records eligible results even when
        automatic waking is disabled, then schedules attempts on the bound loop.
        Within-turn, missing-ID, and ineligible-status children are excluded.

        Args:
            event: Durable child settlement with its owning conversation and
                original within-turn or survivor classification.
        """
        child = getattr(event, "child", None)
        self._intake(str(getattr(event, "conversation_id", "") or ""), (child,))

    def on_fleet_drained(self, event: FleetDrained) -> None:
        """Stage eligible survivors from a legacy fleet-drain callback.

        Supports older producers; the native bridge uses individual settlement.
        May run on a child thread. Duplicate result IDs do not extend the fixed
        coalescing window, and intake uses the same filters as child settlement.

        Args:
            event: Drained conversation and children settled since its previous
                drain, including their original survivor classifications.
        """
        self._intake(
            str(getattr(event, "conversation_id", "") or ""),
            getattr(event, "children", ()) or (),
        )

    def _intake(self, conversation_id, children):
        if not conversation_id:
            return
        survivors = [
            child
            for child in children
            if getattr(child, "settled_after_turn", False)
            and getattr(child, "run_id", None)
            and getattr(child, "workflow_task", None) is None
        ]
        excluded = [
            str(child.run_id)
            for child in survivors
            if str(child.status or "done") not in _WAKE_CHILD_STATUSES
        ]
        survivors = [
            child for child in survivors
            if str(child.status or "done") in _WAKE_CHILD_STATUSES
        ]
        if excluded:
            self._discard_pending_results(conversation_id, excluded, clear_attention=True)
        if not survivors:
            return
        with self._registry_lock:
            if self._disposed or conversation_id in self._conversation_fences:
                return
            bucket = self._pending.setdefault(conversation_id, {})
            new = any(str(child.run_id) not in bucket for child in survivors)
            for child in survivors:
                bucket[str(child.run_id)] = str(child.status or "done")
            if new:
                self._coalesce_until.setdefault(
                    conversation_id, time.monotonic() + self.COALESCE_SECONDS
                )
        self._publish_active_wakes(conversation_id, tuple(str(child.run_id) for child in survivors))
        self.retry_soon()

    def on_active_path_changed(self, session_id: str) -> None:
        """End a queued wake whose branch was left; try news that waited for one.

        Called by the store on the mutating thread, on every path rebuild.
        """
        store = self._controller.store
        for delivery in tuple(self._active.values()):
            source = getattr(
                getattr(delivery.authorization, "context", None), "queued_source", None
            )
            if (
                source is not None
                and delivery.session_id == session_id
                and not shows(store, session_id, source.sources)
            ):
                source.leave()
        if self._off_branch:
            self.retry_soon()

    def _waits_for_branch(self, conversation_id: str, session_id: str) -> bool:
        """Whether nothing pending could be delivered on the branch shown now."""
        held = self._off_branch.get(conversation_id)
        if not held:
            return False
        with self._registry_lock:
            ids = (
                *self._pending.get(conversation_id, ()),
                *self._pending_progress.get(conversation_id, ()),
            )
            reviews = tuple(self._pending_reviews.get(conversation_id, {}).values())
        paused = {chain for cid, chain in self._paused if cid == conversation_id}
        return all(receipt.chain_id in paused for receipt in reviews) and all(
            (run_id in self._result_chains and self._result_chains[run_id] in paused)
            or (
                run_id in held
                and not shows(self._controller.store, session_id, held[run_id])
            )
            for run_id in ids
        )

    def retry_soon(self) -> None:
        """Schedule pending delivery checks on the bound loop from any thread.

        Do nothing after disposal or when no usable loop is bound. Delivery
        checks retain responsibility for coalescing, readiness, and admission.
        """
        if self._disposed:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._attempt_all)
        except RuntimeError:
            pass

    def _attempt_all(self):
        with self._registry_lock:
            if self._disposed:
                return
            conversations = tuple(self._pending)
        self.private.seek()
        self._retry_after = {
            cid: deadline
            for cid, deadline in self._retry_after.items()
            if cid in conversations
        }
        for conversation_id in conversations:
            self._attempt(conversation_id)

    def _schedule_delayed_retry(self, delay):
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        if self._retry_timer is not None:
            if self._retry_timer.when() <= loop.time() + delay:
                return
            self._retry_timer.cancel()

        def retry():
            self._retry_timer = None
            self.retry_soon()

        self._retry_timer = loop.call_later(max(delay, 0), retry)

    def _priority_allows(self, session_id, *, accepting=False, user_sent=False):
        controller = self._controller
        if (not (user_sent or autowake_enabled()) or getattr(controller, "_disposed", False)
                or getattr(controller, "_maintenance_paused", False)):
            return False
        if not any(s.id == session_id for s in controller.store.sessions()):
            return False
        try:
            if not accepting and controller.send_refusal_copy(session_id) is not None:
                return False
            queue = getattr(controller, "prompt_queue_coordinator", None)
            if queue is not None and queue.controls_generation(session_id):
                return False
            probe = getattr(controller, "wake_user_priority_probe", None)
            if not user_sent and callable(probe) and probe(session_id):
                return False
            live = getattr(controller, "_live_busy_session_ids", None)
            busy = set(live()) if callable(live) else set()
            busy.update(self.delivering_session_ids())
            busy.update(self._automatic_primary_claims)
            busy.discard(session_id)
            cap = getattr(controller, "max_parallel_runs", 3)
            return len(busy) + 1 <= max(0, cap - (not user_sent))
        except Exception:  # noqa: BLE001 - bookkeeping and UI fail closed
            return False

    def _attempt(self, conversation_id):
        if self._controller is None or getattr(self._controller, "_maintenance_paused", False):
            return
        if not self._recovery_ready or conversation_id in self._active:
            return
        if self._disposed or getattr(self._controller, "_disposed", False) or conversation_id in self._conversation_fences:
            return
        if len(self._active) >= self.MAX_AUTOMATIC_PRIMARIES:
            return
        self._release_compaction_pause_if_not_ask(conversation_id)
        with self._registry_lock:
            bucket = self._pending.get(conversation_id)
            progress = self._pending_progress.get(conversation_id, {})
            reviews = self._pending_reviews.get(conversation_id, {})
            if not bucket and not progress and not reviews:
                return
            if all(
                (conversation_id, receipt.chain_id) in self._paused
                for receipt in reviews.values()
            ) and all(
                run_id in self._result_chains
                and (conversation_id, self._result_chains[run_id]) in self._paused
                for run_id in (*bucket, *progress)
            ):
                return
            deadline = max(
                self._retry_after.get(conversation_id, 0),
                self._coalesce_until.get(conversation_id, 0),
            )
        remaining = deadline - time.monotonic()
        if remaining > 0:
            self._schedule_delayed_retry(remaining)
            return
        session_id = self._resolve_session_id(conversation_id)
        if not autowake_enabled():
            review_owner = getattr(self._controller, "_code_review", None)
            if review_owner is not None:
                for receipt in tuple(reviews.values()):
                    review_owner.mark_continuation_blocked(
                        receipt, "automatic_wake_disabled"
                    )
        if session_id is None or not self._priority_allows(session_id):
            return
        if self._waits_for_branch(conversation_id, session_id):
            return
        self._start_delivery(conversation_id, session_id)

    def _start_delivery(
        self, conversation_id: str, session_id: str, sent: HeldSend | None = None
    ) -> bool:
        """Take the chat's slot and schedule one delivery; False if it cannot."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return False
        with self._registry_lock:
            if (
                self._disposed
                or conversation_id in self._conversation_fences
                or any(
                    active.session_id == session_id for active in self._active.values()
                )
            ):
                return False
            delivery = _WakeDelivery(session_id, sent=sent)
            if not self.try_claim_automatic_primary(
                session_id, delivery.slot_token, user_sent=sent is not None
            ):
                return False
            self._active[conversation_id] = delivery
            if sent is None:
                self._coalesce_until.pop(conversation_id, None)
        coroutine = self._deliver(
            conversation_id, session_id, delivery.slot_token, sent
        )
        try:
            # Child settlement callbacks may carry their worker execution context.
            # This independent delivery issues its own native wake authority.
            task = loop.create_task(coroutine, context=contextvars.Context())
        except Exception as exc:  # noqa: BLE001 - failed scheduling grants no authority
            logger.warning(
                "wake delivery task could not be scheduled; deferring (exception_type={})",
                type(exc).__name__,
            )
            coroutine.close()
            self._active.pop(conversation_id, None)
            self.release_automatic_primary(session_id, delivery.slot_token)
            return False
        cancel_task = False
        with self._registry_lock:
            if (
                self._disposed
                or conversation_id in self._conversation_fences
                or conversation_id not in self._active
                or self._active[conversation_id].session_id != session_id
            ):
                cancel_task = True
            else:
                self._delivery_tasks[task] = conversation_id
        if cancel_task:
            task.cancel()
            return False
        task.add_done_callback(self._forget_delivery_task)
        if sent is not None:
            before = self._controller.run_state_for(session_id)
            task.add_done_callback(
                lambda _task: sent.ended(refused_copy(self, session_id, before))
            )
        return True

    def _notify_ui(self, session_id):
        if callable(self.delivery_ui_hook):
            try:
                self.delivery_ui_hook(session_id)
            except Exception:  # noqa: BLE001 - a detached UI cannot prevent cleanup
                return

    async def accept(
        self, authorization: AgentWakeAuthorization, session_id: str
    ) -> bool:
        """Accept durable wake authority before helpers, models, or tools run.

        Args:
            authorization: Coordinator-issued token for the prepared attempt.
            session_id: Native session receiving the automatic turn.

        Returns:
            True after durable acceptance and owner revalidation; False when
            manual priority refuses the attempt before acceptance.

        Raises:
            PermissionError: The supplied authority is no longer live.
            AutomaticWorkRefused: The prepared attempt or execution owner cannot
                be accepted. Durable ledger errors also propagate to the caller.
        """
        from tldw_chatbook.Agents.automatic_work_budget import (
            AutomaticWorkLimits,
            AutomaticWorkRefused,
        )
        if not self.authorizes(authorization, session_id):
            if not authorization.acceptance_started:
                authorization.preflight_refused = True
            raise PermissionError("wake authority is no longer live")
        user_sent = authorization.context.user_sent
        if not self._priority_allows(session_id, accepting=True, user_sent=user_sent):
            authorization.preflight_refused = True
            if user_sent:
                self._active[authorization.conversation_id].sent.copy = NO_SLOT
            return False
        if authorization.message_ids and not set(authorization.message_ids).issubset(
            self._fresh_progress(authorization.conversation_id, session_id)
        ):
            authorization.preflight_refused = True
            return False
        source = authorization.context.queued_source
        if source is not None and source.left:
            authorization.preflight_refused = True
            return False
        authorization.acceptance_started = True
        ledger = authorization.context.ledger
        try:
            accepted = await self._agent_runs_call(
                "delivery",
                ledger._db,
                ledger.accept_wake,
                authorization.attempt_id,
                owner_id=self._owner_id,
                limits=AutomaticWorkLimits.from_settings(),
            )
        except Exception as exc:
            if user_sent:  # The chat's own words are about automatic work.
                self._active[authorization.conversation_id].sent.refused(str(exc))
            raise
        if not accepted:
            raise AutomaticWorkRefused("attempt_not_prepared")
        await self._agent_runs_call(
            "delivery", authorization.context.ledger._db, authorization.context.mark_accepted
        )
        authorization.accepted = True
        if not self.authorizes(authorization, session_id):
            raise AutomaticWorkRefused("wake_owner_released")
        if source is not None and source.left:
            raise AutomaticWorkRefused(source.REFUSED)
        if user_sent:
            self._active[authorization.conversation_id].sent.begun()
        # Join the back after acceptance, giving other ready conversations a turn.
        with self._registry_lock:
            bucket = self._pending.pop(authorization.conversation_id, None)
            if bucket is not None:
                self._pending[authorization.conversation_id] = bucket
        return True

    def _back_off(self, conversation_id):
        """Retry a delivery that failed before choosing a chain, after the delay.

        A ``_pause`` with no chain wrote nothing durable, blocked nothing and
        cleared this retry deadline, so the delivery's ``retry_soon`` ran it
        again at once: 5,239 deliveries in 22 s (review r16co-rev1).
        """
        self._retry_after[conversation_id] = time.monotonic() + self.RETRY_DELAY_SECONDS

    async def _pause(
        self, conversation_id, chain_id, reason, *, review=False, path="delivery",
        ledger=None,
    ):
        owner = self.private.store_of(conversation_id, chain_id)
        if (
            owner is None
            and ledger is not None
            and ledger._db is not self._runs_db()
        ):
            return  # Its Temporary Chat was closed: nothing is left to pause.
        # The loaded owner only: the lazy ``code_review`` property would build
        # (and import) the review stack on ordinary wake paths.
        review_owner = getattr(self._controller, "_code_review", None)
        with self._registry_lock:
            receipts = tuple(self._pending_reviews.get(conversation_id, {}).values())
        if review_owner is not None:
            for receipt in receipts:
                if chain_id is None or receipt.chain_id == chain_id:
                    review_owner.mark_continuation_blocked(receipt, reason)
        delivery = self._active.get(conversation_id)
        sent = delivery.sent if delivery is not None else None
        # A user's send runs on a chain of its own; its results wait on theirs.
        waiting = (
            sent.source_chains
            if sent is not None and chain_id == sent.chain_id
            else (chain_id,)
        )
        self._paused.update(((conversation_id, item), reason) for item in waiting)
        self._retry_after.pop(conversation_id, None)
        if chain_id is not None:
            try:
                ledger = (owner or self._runs_db()).automatic_work
                await self._agent_runs_call(
                    path,
                    ledger._db,
                    ledger.pause,
                    chain_id,
                    reason,
                    review_required=review,
                )
            except Exception as exc:  # noqa: BLE001 - refusal stays latched
                logger.warning(
                    "wake pause could not be saved (exception_type={})",
                    type(exc).__name__,
                )
                self._paused.update(
                    ((conversation_id, item), "history_unavailable") for item in waiting
                )
        if self._app is not None and owner is None:  # The mark is saved.
            set_fleet_unseen_completion(self._app, conversation_id)
        session_id = self._resolve_session_id(conversation_id)
        if session_id:
            self._notify_ui(session_id)

    async def pause_at_ask_trigger(self, authorization: AgentWakeAuthorization) -> bool:
        """Pause a wake refused before acceptance at the Ask compaction trigger.

        TASK-33621.80: the prepared attempt is aborted (no generation is
        spent) and its results stay pending. The chain gets no retry timer:
        ``release_compaction_pause`` (a compaction landed) or leaving Ask lets
        it try once more, and a chat still over its trigger pauses again.

        Args:
            authorization: The wake authority, not yet accepted.

        Returns:
            False, with nothing recorded, when the authority lapsed while the
            probe ran (its chat closing, or Console shutting down).
        """
        # Defence in depth: the submit wrapper (a live authority) and accept()
        # (a lapsed one) mark it too; either way the attempt is aborted.
        authorization.preflight_refused = True
        if not self.authorizes(authorization, authorization.session_id):
            return False
        if authorization.context.user_sent:
            return True  # Still held as before; compacting must not send it.
        await self._pause(
            authorization.conversation_id,
            authorization.work_chain_id,
            COMPACTION_ASK_PAUSE,
        )
        return True

    def release_compaction_pause(self, session_id: str) -> None:
        """Let a chat's wakes held at the Ask trigger try again once.

        Args:
            session_id: The Console session whose chat was just compacted.
        """
        conversations = {
            identity
            for session in self._controller.store.sessions()
            if session.id == session_id
            for identity in (session.persisted_conversation_id, session.id)
            if identity
        }
        if self._lift_compaction_pauses(conversations):
            self.retry_soon()

    def _lift_compaction_pauses(self, conversations: set[str]) -> bool:
        lifted = [
            key
            for key, reason in self._paused.items()
            if key[0] in conversations and reason == COMPACTION_ASK_PAUSE
        ]
        for key in lifted:
            self._paused.pop(key, None)
        return bool(lifted)

    def _release_compaction_pause_if_not_ask(self, conversation_id: str) -> None:
        """Lift an Ask-trigger pause once the chat's policy is Automatic or Off."""
        if not any(
            cid == conversation_id and reason == COMPACTION_ASK_PAUSE
            for (cid, _), reason in self._paused.items()
        ):
            return
        from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode

        session_id = self._resolve_session_id(conversation_id)
        session = next(
            (s for s in self._controller.store.sessions() if s.id == session_id), None
        )
        try:
            ask = (
                session is None
                or self._controller._compaction_mode_for(session)
                is ContextCompactionMode.ASK
            )
        except Exception:  # noqa: BLE001 - an unreadable policy keeps the pause
            return
        if not ask:
            self._lift_compaction_pauses({conversation_id})

    async def _watch_deadline(self, authorization, delivery_task):
        from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
        while True:
            await asyncio.sleep(0.25)
            if authorization.accepted:
                try:
                    await self._agent_runs_call(
                        "delivery",
                        authorization.context.ledger._db,
                        authorization.context.check,
                    )
                except AgentRunsClosed:
                    return  # Quit, not a refusal: no Stop.
                except AutomaticWorkRefused:
                    self._controller._signal_stop(session_id=authorization.session_id)
                    delivery_task.cancel()
                    return
                except Exception:  # noqa: BLE001 - bookkeeping and UI fail closed
                    await self._pause(
                        authorization.conversation_id,
                        authorization.work_chain_id,
                        "history_unavailable",
                        review=True,
                        ledger=authorization.context.ledger,
                    )
                    self._controller._signal_stop(session_id=authorization.session_id)
                    delivery_task.cancel()
                    return

    async def _deliver(self, conversation_id, session_id, slot_token=None, sent=None):
        from tldw_chatbook.Agents.automatic_work_budget import (
            AutomaticWorkLimits,
            AutomaticWorkRefused,
        )
        from tldw_chatbook.Agents.automatic_work_runtime import AutomaticWorkContext
        from tldw_chatbook.Chat.console_chat_models import ConsoleSubmissionOrigin
        from tldw_chatbook.Chat.console_configuration_preparation import (
            publish_cold_skill_trust,
        )

        authorization = None
        returned = False
        watcher = None
        save_hold = None
        ledger = getattr(self._runs_db(), "automatic_work", None)
        chain_id = None
        try:
            # The runtime submitter captures synchronously, before any submit
            # could build the skill trust a cold Console lacks (TASK-41507).
            await publish_cold_skill_trust(self._controller.app)
            if ledger is None:
                self._back_off(conversation_id)
                return
            with self._registry_lock:
                bucket = dict(self._pending.get(conversation_id) or {})
                if sent is not None:
                    bucket = {key: bucket.get(key, "done") for key in sent.run_ids}
                bucket, private = self.private.split(conversation_id, bucket)
            db = self._runs_db()
            stores = [(db, bucket)]
            if private:
                try:
                    save_hold = self._controller.store.temporary_save_fence.hold(
                        session_id
                    )
                except (KeyError, RuntimeError):  # Closed, or being saved.
                    self._back_off(conversation_id)
                    return
                if save_hold is not None:
                    store = self.private.store_of(conversation_id, next(iter(private)))
                    if store is not None:
                        stores.append((store, private))
            rows, unproven = [], {}
            for owner, pending in stores:
                chains: set[str] = set()
                rows += await self._agent_runs_call(
                    "delivery",
                    owner,
                    self._rows_for,
                    conversation_id,
                    pending,
                    database=owner,
                    unproven=chains,
                )
                unproven |= dict.fromkeys(chains, owner.automatic_work)
            for chain, owner in unproven.items():  # The restart audit's word, now.
                await self._pause(
                    conversation_id, chain, "interrupted_work", review=True,
                    ledger=owner,
                )
            rows.sort(key=lambda row: (row.get("updated_at") or "", str(row["id"])))
            eligible = []
            for row in rows:
                candidate = row.get("work_chain_id")
                self._result_chains[str(row["id"])] = candidate
                if candidate is None:
                    await self._pause(conversation_id, None, "legacy_lineage")
                    continue
                if sent is not None or (conversation_id, candidate) not in self._paused:
                    eligible.append(row)
            sources = {}
            for owner, pending in stores:
                sources |= await self._agent_runs_call(
                    "delivery",
                    owner,
                    owner.queued_wake_sources,
                    conversation_id,
                    tuple(str(row["id"]) for row in eligible if row["id"] in pending),
                )
            sources |= dict.fromkeys(self.unwritten_requests & sources.keys())
            store = self._controller.store
            lost = {
                row["work_chain_id"]: owner.automatic_work
                for owner, pending in stores
                for row in eligible
                if row["id"] in pending and sources[str(row["id"])] is None
            }
            held = {
                run_id: found
                for run_id, found in sources.items()
                if not shows(store, session_id, found)
            }
            eligible = [row for row in eligible if str(row["id"]) not in held]
            progress = (
                self._fresh_progress(conversation_id, session_id) if sent is None else {}
            )
            progress_sources = await self._agent_runs_call(
                "delivery",
                ledger._db,
                ledger.pending_progress_sources,
                conversation_id,
                tuple((mid, identity.run_id) for mid, identity in progress.items()),
            )
            progress_sources = tuple(
                (mid, source_id, candidate)
                for mid, source_id, candidate in progress_sources
                if progress[mid].chain_id == candidate
                and (conversation_id, candidate) not in self._paused
            )
            self._discard_pending_progress(
                conversation_id, set(progress) - {mid for mid, _, _ in progress_sources}
            )
            senders = await self._agent_runs_call(
                "delivery",
                db,
                db.queued_wake_sources,
                conversation_id,
                tuple({source_id for _, source_id, _ in progress_sources}),
            )
            for mid, source_id, candidate in progress_sources:
                sources[mid] = senders[source_id]
                if senders[source_id] is None:
                    lost[candidate] = ledger
                if not shows(store, session_id, senders[source_id]):
                    held[mid] = senders[source_id]
            progress_sources = tuple(
                item for item in progress_sources if item[0] not in held
            )
            for candidate, owner in lost.items():  # no branch could ever show it
                await self._pause(
                    conversation_id, candidate, REQUEST_MISSING, review=True,
                    ledger=owner,
                )
            if held:
                self._off_branch[conversation_id] = held
            else:
                self._off_branch.pop(conversation_id, None)
            review_owner = getattr(self._controller, "_code_review", None)
            with self._registry_lock:
                candidates = tuple(
                    self._pending_reviews.get(conversation_id, {}).values()
                    if sent is None
                    else ()
                )
            valid_reviews = []
            for receipt in candidates:
                if review_owner is not None and review_owner.validate_boundary(receipt):
                    valid_reviews.append(receipt)
                else:
                    if review_owner is not None:
                        review_owner.mark_continuation_blocked(
                            receipt, "authority_unavailable"
                        )
                    with self._registry_lock:
                        self._pending_reviews.get(conversation_id, {}).pop(
                            receipt.boundary_id, None
                        )
                        if (
                            not self._pending.get(conversation_id)
                            and not self._pending_progress.get(conversation_id)
                            and not self._pending_reviews.get(conversation_id)
                        ):
                            self._pending.pop(conversation_id, None)
            review_boundary = next(
                (
                    receipt
                    for receipt in valid_reviews
                    if (conversation_id, receipt.chain_id) not in self._paused
                ),
                None,
            )
            if not eligible and not progress_sources and review_boundary is None:
                return
            chain_id = (
                eligible[0]["work_chain_id"]
                if eligible
                else progress_sources[0][2]
                if progress_sources
                else review_boundary.chain_id
            )
            if review_boundary is not None and review_boundary.chain_id != chain_id:
                review_boundary = None
            private_db = self.private.store_of(conversation_id, chain_id)
            if private_db is not None:
                ledger = private_db.automatic_work
            elif save_hold is not None:
                save_hold.release()  # This wake is about saved work.
            selected = [
                row
                for row in eligible
                if sent is not None or row["work_chain_id"] == chain_id
            ][: self.MAX_RESULTS_PER_ATTEMPT]
            run_ids = tuple(str(row["id"]) for row in selected)
            selected_progress = tuple(
                (mid, source_id)
                for mid, source_id, candidate in progress_sources
                if candidate == chain_id
            )[: self.MAX_RESULTS_PER_ATTEMPT]
            message_ids = tuple(mid for mid, _ in selected_progress)
            attempt_id = uuid4().hex
            with self._registry_lock:
                progress_binding = self._progress_owners.get(conversation_id)
                if message_ids and progress_binding is None:
                    return
                progress_owner_key = progress_binding[1] if message_ids else None
            claim_task = asyncio.create_task(
                self._agent_runs_call(
                    "delivery",
                    ledger._db,
                    prepare_held_send,
                    ledger,
                    conversation_id,
                    attempt_id=attempt_id,
                    owner_id=self._owner_id,
                    session_id=session_id,
                    run_ids=run_ids,
                    limits=AutomaticWorkLimits.from_settings(),
                )
                if sent is not None
                else self._agent_runs_call(
                    "delivery",
                    ledger._db,
                    ledger.claim_wake,
                    chain_id,
                    attempt_id=attempt_id,
                    owner_id=self._owner_id,
                    session_id=session_id,
                    run_ids=run_ids,
                    progress_messages=selected_progress,
                    review_boundary=review_boundary,
                    persistent_progress=any(
                        session.id == session_id
                        and session.persisted_conversation_id is not None
                        for session in self._controller.store.sessions()
                    ),
                    limits=AutomaticWorkLimits.from_settings(),
                )
            )
            claim_cancelled = False
            # Closing cannot cancel a finite DB worker after its commit. Retain
            # custody until its result is known, then abort a prepared refusal.
            while not claim_task.done():
                try:
                    await asyncio.shield(claim_task)
                except asyncio.CancelledError:
                    claim_cancelled = True
            chain_id = claim_task.result().chain_id
            if sent is not None:
                sent.claimed(chain_id, {row["work_chain_id"] for row in selected})
            source = wake_source(
                {key: sources[key] for key in (*run_ids, *message_ids)},
                message_ids,
                partial(shows, store, session_id),
            )
            context = AutomaticWorkContext(
                ledger,
                chain_id,
                self._owner_id,
                attempt_id,
                queued_source=source,
                user_sent=sent is not None,
            )
            authorization = AgentWakeAuthorization(
                self,
                session_id,
                _key=_WAKE_AUTHORIZATION_KEY,
                conversation_id=conversation_id,
                work_chain_id=chain_id,
                attempt_id=attempt_id,
                owner_id=self._owner_id,
                context=context,
                progress_owner_key=progress_owner_key,
                message_ids=message_ids,
                review_boundary=review_boundary,
            )
            if claim_cancelled:
                authorization.preflight_refused = True
                return
            with self._registry_lock:
                if (
                    self._disposed
                    or conversation_id in self._conversation_fences
                    or conversation_id not in self._active
                ):
                    authorization.preflight_refused = True
                    return
                self._active[conversation_id].authorization = authorization
            if source is not None and not shows(store, session_id, source.sources):
                source.leave()  # changed before the path hook could see this wake
            self._notify_ui(session_id)
            watcher = asyncio.create_task(
                self._watch_deadline(authorization, asyncio.current_task())
            )
            notice = "\n\n".join(
                part
                for part in (
                    compose_wake_notice(selected),
                    compose_progress_wake_notice(message_ids),
                    (
                        "[Accepted review continuation]\nReview reference: "
                        + review_boundary.review_id
                        + "; next admitted slot: "
                        + review_boundary.slot_id
                        + ". Continue only the already admitted review slots. This notice grants no new authority."
                        if review_boundary is not None
                        else ""
                    ),
                )
                if part
            )
            with context.scope():
                if not self.authorizes(authorization, session_id):
                    authorization.preflight_refused = True
                    return
                if self._runtime_submitter is not None:
                    if self._runtime_hold is not None:
                        try:
                            await self._runtime_hold()
                        except AutomaticWorkRefused:
                            authorization.preflight_refused = True  # retried
                            return
                        except asyncio.CancelledError:
                            # Nothing has started: abort and retry, no review.
                            authorization.preflight_refused = True
                            raise
                    terminal = asyncio.get_running_loop().create_future()

                    def on_terminal(accepted):
                        if not terminal.done():
                            terminal.set_result(accepted)

                    try:
                        self._runtime_submitter(
                            notice,
                            session_id=session_id,
                            wake_authorization=authorization,
                            on_terminal=on_terminal,
                        )
                    except Exception:
                        if not authorization.acceptance_started:
                            authorization.preflight_refused = True
                            return
                        raise
                    await asyncio.shield(terminal)
                else:
                    await self._controller.submit_draft(
                        notice,
                        session_id=session_id,
                        origin=ConsoleSubmissionOrigin.AGENT_WAKE,
                        wake_authorization=authorization,
                    )
            returned = True
        except AutomaticWorkRefused as exc:
            if sent is not None:
                sent.refused(str(exc))
            if authorization is None and str(exc) == "conversation_wake_active":
                self._back_off(conversation_id)  # a wait, no fault of this chain
                with suppress(Exception):  # Unsettled still: the retry asks again.
                    await self._agent_runs_call(
                        "settlement",
                        ledger._db,
                        ledger.release_leftover_wakes,
                        conversation_id,
                        owner_id=self._owner_id,
                    )
            elif sent is None or (authorization and authorization.acceptance_started):
                await self._pause(conversation_id, chain_id, str(exc), ledger=ledger)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001 - preserve uncertain execution
            logger.warning(
                "wake delivery failed (exception_type={})", type(exc).__name__
            )
            if authorization is None and (chain_id is None or sent is not None):
                self._back_off(conversation_id)  # nothing claimed or chosen
            elif sent is not None and not authorization.acceptance_started:
                pass  # its attempt is aborted below: still held as before
            elif authorization is None or not (
                authorization.preflight_refused or left_branch(authorization)
            ):
                await self._pause(
                    conversation_id, chain_id, "interrupted_work", review=True,
                    ledger=ledger,
                )
        finally:
            if watcher is not None:
                # In this step: a refusal queued for the next one must not stop
                # the session after its turn completed.
                watcher.cancel()
            settlement = asyncio.ensure_future(
                self._settle_delivery(
                    watcher,
                    authorization,
                    returned,
                    conversation_id,
                    session_id,
                    slot_token,
                )
            )
            # The watcher's join waits for its AgentRuns check: a cancel landing
            # there must not skip the attempt's settlement or the slot release.
            while not settlement.done():
                try:
                    await asyncio.shield(settlement)
                except asyncio.CancelledError:
                    continue
            if save_hold is not None:
                save_hold.release()
            settlement.result()

    async def _settle_delivery(
        self, watcher, authorization, returned, conversation_id, session_id, slot_token
    ):
        if watcher is not None:
            watcher.cancel()  # Already cancelled by _deliver; a no-op then.
            await asyncio.gather(watcher, return_exceptions=True)
        try:
            if authorization is not None:
                await self._finish_attempt(authorization, returned)
        finally:
            # The turn has ended: leave delivery now, so a close can release
            # its fence; the claim alone holds the slot through the drain.
            delivery = self._active.get(conversation_id)
            if delivery is not None and (
                slot_token is None or delivery.slot_token is slot_token
            ):
                self._active.pop(conversation_id, None)
            else:
                delivery = None
            await self.drain_automatic_primary(conversation_id)
            if delivery is not None:
                self.release_automatic_primary(session_id, delivery.slot_token)
            self.retry_soon()
            await refresh_held(self, conversation_id)

    async def _finish_attempt(self, authorization, returned):
        cid, chain_id = authorization.conversation_id, authorization.work_chain_id
        ledger = authorization.context.ledger
        try:
            attempt = await self._agent_runs_call(
                "settlement", ledger._db,
                ledger.read_attempt, authorization.attempt_id, owner_id=self._owner_id,
            )
            if attempt.state == "prepared":
                # Nothing was accepted. Left open, it would refuse every other
                # result in this chat.
                await self._agent_runs_call(
                    "settlement", ledger._db,
                    ledger.abort_wake, attempt.id, owner_id=self._owner_id,
                )
                if authorization.preflight_refused or authorization.context.user_sent:
                    self._back_off(cid)
                    return
            snapshot = await self._agent_runs_call(
                "settlement", ledger._db, ledger.snapshot, chain_id
            )
            # A wake can be refused after its acceptance (a skill, a hook, a
            # failed save): Main saw nothing, so nothing was delivered.
            answered = returned and authorization.context.reply_called
            reason = snapshot.pause_reason or (
                REPLY_NOT_STARTED if returned and not answered else "interrupted_work"
            )
            source = authorization.context.queued_source
            if attempt.state == "accepted" and source is not None and source.left:
                await self._agent_runs_call(
                    "settlement", ledger._db, ledger.review_wake, attempt.id,
                    owner_id=self._owner_id, reason=source.REFUSED,
                )
                await self._pause(
                    cid, chain_id, source.REFUSED, review=True, path="settlement",
                    ledger=ledger,
                )
                return
            if attempt.state == "accepted" and answered and snapshot.status == "active":
                await self._agent_runs_call(
                    "settlement", ledger._db,
                    ledger.complete_wake, attempt.id, owner_id=self._owner_id,
                )
                with self._registry_lock:
                    bucket = self._pending.get(cid, {})
                    for run_id in attempt.run_ids:
                        bucket.pop(run_id, None)
                        self._result_chains.pop(run_id, None)
                    if authorization.review_boundary is not None:
                        self._pending_reviews.get(cid, {}).pop(
                            authorization.review_boundary.boundary_id, None
                        )
                    if (
                        not bucket
                        and not self._pending_progress.get(cid)
                        and not self._pending_reviews.get(cid)
                    ):
                        self._pending.pop(cid, None)
                self._discard_pending_progress(cid, attempt.message_ids)
                delivery = self._active.get(cid)
                if delivery is not None and delivery.sent is not None:
                    await end_held_notice(self, cid, delivery.sent.source_chains)
                with self._registry_lock:
                    nothing_pending = cid not in self._pending
                self._release_exact_wakes(cid, attempt.run_ids)
                if ledger._db is not self._runs_db():
                    return  # The mark is saved, and this chat is not.
                if nothing_pending and self._app is not None and not self._disposed and cid not in self._conversation_fences:
                    if self._conversation_in_view(cid, authorization.session_id):
                        clear_fleet_unseen_completion(self._app, cid)
                    else:
                        set_fleet_unseen_completion(self._app, cid)
                return
            if attempt.state == "accepted":
                # Still open, it would refuse every other result in this chat.
                await self._agent_runs_call(
                    "settlement", ledger._db, ledger.review_wake, attempt.id,
                    owner_id=self._owner_id, reason=reason,
                )
            await self._pause(
                cid,
                chain_id,
                reason,
                review=snapshot.status == "active"
                or snapshot.status == "review_required",
                path="settlement",
                ledger=ledger,
            )
        except Exception:  # noqa: BLE001 - bookkeeping and UI fail closed
            # AgentRunsClosed too: the pause stays in memory, and the next
            # start's recover() takes the unsettled attempt to review.
            await self._pause(
                cid, chain_id, "completion_unrecorded", review=True, path="settlement",
                ledger=ledger,
            )
            with suppress(Exception):  # In review, the user can send or dismiss it.
                await self._agent_runs_call(
                    "settlement", ledger._db, ledger.release_leftover_wakes, cid,
                    owner_id=self._owner_id,
                )

    async def _seed_owned_history(self) -> int:
        """Seed one captured ledger, retire its worker, and request live retry."""
        try:
            database_getter = getattr(self, "_runs_db", None)
            if not callable(database_getter):
                seeded = await asyncio.to_thread(self.seed_from_marks)
            else:
                database = database_getter()
                if database is None:
                    return 0
                seeded = await self._agent_runs_call(
                    "mount seed", database, self.seed_from_marks, database=database
                )
            if seeded:
                self.retry_soon()
            return seeded
        except Exception as exc:  # noqa: BLE001 - UI seed failure is reported and deferred
            logger.warning(
                "console fleet history seed failed (exception_type={})",
                type(exc).__name__,
            )
            return 0

    def seed_from_marks(self, *, database=None) -> int:
        """Discover pending results from durable history, independently of badges.

        Returns:
            Number of eligible conversations whose results were seeded, including
            conversations already represented in the local registry.
        """
        db = self._runs_db() if database is None else database
        if self._disposed or db is None:
            return 0
        with operation_owned_connection(db):
            seeded = 0
            for cid in db.pending_wake_conversation_ids():
                rows = db.pending_wake_results(cid)
                if not rows:
                    continue
                with self._registry_lock:
                    if self._disposed or cid in self._conversation_fences:
                        continue
                    bucket = self._pending.setdefault(cid, {})
                    for row in rows:
                        bucket.setdefault(str(row["id"]), str(row["status"]))
                seeded += 1
            return seeded

    def start_recovery(self) -> None:
        """Request the runtime's single recovery audit and block wake admission.

        Native runtime creation calls this once. Repeated requests are no-ops;
        without a running loop, a later loop capture schedules the audit.
        """
        if self._disposed or self._recovery_requested:
            return
        self._recovery_requested = True
        self._recovery_ready = False
        self.capture_loop_if_running()


    async def wait_for_recovery(self) -> bool:
        """Await an existing recovery task without starting another audit.

        Returns:
            Current recovery readiness after any existing task finishes. A failed
            audit remains unready; cancellation of this wait does not cancel it.
        """
        if self._recovery_task is not None:
            await asyncio.shield(self._recovery_task)
        return self._recovery_ready


    async def drain_recovery(self) -> bool:
        """Join the captured recovery task and report shutdown-waiter cancellation."""
        task = self._recovery_task
        cancelled = False
        if task is None:
            return cancelled
        if not task.done() and task.get_loop() is not asyncio.get_running_loop():
            raise RuntimeError("Recovery must retire on its live owner loop")
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled |= bool(asyncio.current_task().cancelling())
            except Exception:
                if not task.done():
                    raise
                break
        if not task.cancelled():
            task.exception()
        return cancelled


    async def recover(self) -> None:
        """Audit execution ownership and restore pending results after startup.

        Wait for the startup predicate before reading the ledger. Disposal stops
        the wait; audit failures retain the admission fence and a failure reason.
        A successful audit restores pause state and schedules eligible deliveries.
        """
        self._recovery_ready = False
        try:
            while not self._startup_ready():
                if self._disposed:
                    return
                await asyncio.sleep(0.05)
            if self._disposed:
                return
            database = self._runs_db()
            if database is None:
                # TASK-38971: no agent-runs DB (no durable ChaChaNotes, or no
                # receipt service) means no wake was ever recorded to audit.
                with self._registry_lock:
                    if self._disposed:
                        return
                    self._recovery_failure_reason = None
                    self._recovery_ready = True
                return
            ledger = database.automatic_work
            await run_owned_db_call(ledger._db, ledger.recover, current_owner_id=self._owner_id)
            if self._disposed:
                return
            if self._recovery_projection is not None:
                await self._recovery_projection(ledger.recovery_result)
            if self._disposed:
                return
            await run_owned_db_call(ledger._db, self.seed_from_marks, database=ledger._db)
            if self._disposed:
                return
            with self._registry_lock:
                pending = {cid: dict(bucket) for cid, bucket in self._pending.items()}
            await review_after_restart(self, ledger._db, tuple(pending))
            if self._disposed:
                return
            for cid, bucket in pending.items():
                rows = await run_owned_db_call(ledger._db, self._rows_for, cid, bucket, database=ledger._db)
                if self._disposed:
                    return
                self._result_chains.update(
                    (str(row["id"]), row.get("work_chain_id")) for row in rows
                )
                for chain_id in {row.get("work_chain_id") for row in rows}:
                    if chain_id is None:
                        self._paused[(cid, None)] = "legacy_lineage"
                    else:
                        snapshot = await run_owned_db_call(ledger._db, ledger.snapshot, chain_id)
                        if self._disposed:
                            return
                        if snapshot.status != "active":
                            self._paused[(cid, chain_id)] = (
                                snapshot.pause_reason or "review_required"
                            )
                # A send the user made since says more than its first chain.
                held = await run_owned_db_call(
                    ledger._db, held_results, ledger._db, cid
                )
                if self._disposed:
                    return
                self._held_chains[cid] = frozenset(item.chain_id for item in held)
                for item in held:
                    self._paused[(cid, item.chain_id)] = item.reason
            self.seed_progress_hints()
            with self._registry_lock:
                if self._disposed:
                    return
                self._recovery_failure_reason = None
                self._recovery_ready = True
            self.retry_soon()
        except Exception as exc:  # noqa: BLE001 - incomplete audit forbids dispatch
            if self._disposed:
                return
            logger.warning(
                "wake recovery failed (exception_type={})", type(exc).__name__
            )
            with self._registry_lock:
                if self._disposed:
                    return
                self._recovery_ready = False
                self._recovery_failure_reason = "history_unavailable"
                for session in self._controller.store.sessions():
                    if self._disposed:
                        return
                    self._notify_ui(session.id)


    def _conversation_in_view(self, conversation_id: str, session_id: str) -> bool:
        """Whether the delivered conversation is actually being viewed.

        Consults the screen-wired ``wake_conversation_in_view`` probe
        (task-15971). Unwired (controller doubles, the pre-screen rig)
        keeps the historical clear-on-delivery; a RAISING probe reports
        not-in-view -- fail toward the badge: a kept mark on a viewed
        conversation self-heals on the next displayed sync tick, while a
        cleared mark on an unviewed delivery is the live silent-delivery
        failure this exists to prevent.

        task-15860 Task 4: a controller owned by a ``ConsoleRuntime`` is
        never in the "unwired" case above -- attach binds the view's probe
        and detach restores ``viewless_conversation_in_view``, which
        reports NOT in view. The unwired branch survives only for
        controllers built outside the runtime (doubles, the pre-screen
        rig); if it is ever made to mean "unwatched" globally, the test
        that pins the historical clear
        (``test_an_unwired_view_probe_keeps_the_historical_clear``) is the
        one to rewrite alongside it.

        Args:
            conversation_id: The delivered conversation.
            session_id: The session the wake turn ran in.

        Returns:
            True when the user watched the delivery (or no probe is
            wired); False when it landed off-view or visibility is
            uncertain.
        """
        probe = getattr(self._controller, "wake_conversation_in_view", None)
        if not callable(probe):
            return True
        try:
            return bool(probe(conversation_id, session_id))
        except Exception as exc:  # noqa: BLE001 -- uncertainty keeps the badge
            logger.debug(
                "wake view probe raised; keeping the unseen mark (exception_type={})",
                type(exc).__name__,
            )
            return False

    def fence_conversation(self, conversation_id: str, *, generation: int) -> None:
        """Reject stale wake work for one closing conversation.

        Args:
            conversation_id: Durable conversation to fence and cancel.
            generation: Close generation retained until its exact fence releases.
        """

        with self._registry_lock:
            # The first unreleased fence owns this conversation. A later
            # saved-chat incarnation must not replace a timed-out fence with
            # a generation that its own graceful close could release.
            if conversation_id in self._conversation_fences:
                return
            self._conversation_fences[conversation_id] = generation
            self._pending_reviews.pop(conversation_id, None)
            self._off_branch.pop(conversation_id, None)
            self.private.retire(conversation_id)
            run_ids = tuple((self._pending.pop(conversation_id, None) or {}).keys())
            self._pending_progress.pop(conversation_id, None)
            self._progress_owners.pop(conversation_id, None)
            tasks = tuple(
                task
                for task, owner in self._delivery_tasks.items()
                if owner == conversation_id
            )
            for task in tasks:
                self._delivery_tasks.pop(task, None)
            self._fenced_delivery_tasks.update(tasks)
        self._release_exact_wakes(conversation_id, run_ids)
        for task in tasks:
            try:
                task.get_loop().call_soon_threadsafe(task.cancel)
            except RuntimeError:
                continue
        if self._app is not None:
            try:
                clear_fleet_unseen_completion(self._app, conversation_id)
            except Exception:  # noqa: BLE001, S110 - mark cleanup must not interrupt close
                pass

    def fenced_delivery_settling(self) -> bool:
        """Whether a delivery a session close cancelled is still settling.

        Its ``finally`` still settles the attempt in AgentRuns, so a
        maintenance drain waits for it (TASK-42152). Only unfinished members
        count: the weak set keeps finished ones while something holds them.
        """
        with self._registry_lock:
            return any(not task.done() for task in self._fenced_delivery_tasks)

    def release_conversation_fence(
        self, conversation_id: str, *, generation: int
    ) -> bool:
        """Release an exact provisional fence after all old work drained.

        A stale generation or retained delivery owner fails closed. Timeout
        and app-disposal paths never call this seam, so uncooperative old work
        remains fenced for the process lifetime.

        Args:
            conversation_id: Durable conversation whose fence to release.
            generation: Exact generation that originally established the fence.

        Returns:
            True only when the matching fence is removed with no delivery owners
            remaining and the coordinator has not been disposed.
        """

        with self._registry_lock:
            if self._disposed:
                return False
            if self._conversation_fences.get(conversation_id) != generation:
                return False
            if conversation_id in self._active or any(
                owner == conversation_id for owner in self._delivery_tasks.values()
            ):
                return False
            self._conversation_fences.pop(conversation_id, None)
            return True

    def dispose(self) -> None:
        """Terminally fence producers, then clear membership and leases.

        Cancelled deliveries stay in ``_delivery_tasks`` until they finish
        (``_forget_delivery_task``): their ``finally`` still settles the
        attempt in AgentRuns, and runtime disposal joins them before it
        retires that file (TASK-42028). Progress intakes are cancelled and
        joined the same way; each ends only after its AgentRuns read
        (TASK-45341).
        """
        with self._registry_lock:
            if self._disposed:
                return
            self._disposed = True
            self._pending_reviews.clear()
            self._off_branch.clear()
            self._pending.clear()
            self._pending_progress.clear()
            self._progress_owners.clear()
            tasks = (*self._delivery_tasks, *self._intake_tasks)
            sink = self.buddy_sink
        for task in tasks:
            try:
                task.get_loop().call_soon_threadsafe(task.cancel)
            except RuntimeError:
                continue
        if sink is not None:
            sink.clear_wakes()

    def close_agent_runs(self) -> None:
        """Start no AgentRuns call from now on (TASK-45340).

        Runtime disposal calls this just before it retires AgentRuns, after
        its bounded drain; a call then raises ``AgentRunsClosed`` instead.
        """
        with self._registry_lock:
            self._agent_runs_closed = True

    def agent_runs_calls(self) -> tuple[str, ...]:
        """Name the owner category of each AgentRuns call still running.

        Returns:
            One ``"fleet-wake <path>"`` per distinct category, first seen
            first, for a retirement refusal: never an id or content (ADR-225).
        """
        with self._registry_lock:
            return tuple(dict.fromkeys(f"fleet-wake {path}" for path in self._agent_runs_calls))

    # -- internals ------------------------------------------------------------

    async def _agent_runs_call(self, path, database, operation, /, *args, **kwargs):
        """``run_owned_db_call_to_end`` for one AgentRuns call this coordinator starts.

        The call's owner category is registered while it runs, so a
        retirement refusal can name it (TASK-45340).

        Args:
            path: The owner category: delivery, settlement, intake, review
                admission or mount seed.
            database: As for ``run_owned_db_call_to_end``.
            operation: As for ``run_owned_db_call_to_end``.
            *args: Positional arguments for ``operation``.
            **kwargs: Keyword arguments for ``operation``.

        Returns:
            The callback's result.

        Raises:
            AgentRunsClosed: ``close_agent_runs`` has run; nothing started.
        """
        with self._agent_runs_owner(path):
            return await run_owned_db_call_to_end(database, operation, *args, **kwargs)

    @contextmanager
    def _agent_runs_owner(self, path):
        """Register one AgentRuns call's owner category while it runs.

        ``_agent_runs_call`` wraps its await in this. A read that must stay on
        the calling thread uses it directly (TASK-45640).

        Args:
            path: The owner category, as for ``_agent_runs_call``.

        Raises:
            AgentRunsClosed: ``close_agent_runs`` has run; nothing started.
        """
        with self._registry_lock:
            if self._agent_runs_closed:
                raise AgentRunsClosed(path)
            self._agent_runs_calls.append(path)
        try:
            yield
        finally:
            with self._registry_lock:
                self._agent_runs_calls.remove(path)

    def _resolve_session_id(self, conversation_id: str) -> str | None:
        store = getattr(self._controller, "store", None)
        if store is None:
            return None
        try:
            for session in store.sessions():
                if conversation_id in (
                    session.persisted_conversation_id,
                    session.id,
                ):
                    return session.id
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "wake session resolution failed (exception_type={})",
                type(exc).__name__,
            )
        return None

    def _runs_db(self) -> Any | None:
        bridge = getattr(self._controller, "_agent_bridge", None)
        if bridge is None:
            return None
        return getattr(bridge, "runs_db", None)

    def _rows_for(
        self,
        conversation_id: str,
        bucket: Mapping[str, str],
        *,
        database=None,
        unproven: set[str] | None = None,
    ) -> list[dict]:
        """Read the pending runs' rows; synthesize an honest stand-in for
        a row that cannot be read (a wiped runs DB must not strand the
        pending entry forever). A run the durable ledger already shows
        wake-delivered (a redelivered drain, or a restart racing the
        in-memory commit) is DROPPED -- from the returned rows AND from
        the registry -- rather than re-announced.

        task-18601 part A (AC#2): every field this method (and
        ``compose_wake_notice``, its only consumer) reads --
        id/agent_definition/status/task/result/wake_delivered_at/
        updated_at -- is metadata, never a step. Reads prefer
        ``get_run_metadata``/``get_run_metadata_fresh`` (metadata-only,
        no step-log parse at all) over ``get_run``/``get_run_fresh``,
        via ``getattr`` so a test double that only implements the older
        methods (pre-dating this change) keeps working unchanged.

        ``unproven`` collects the chains of queued agents that ended without
        proof. Their rows are dropped, so the caller has to say so."""
        with self._registry_lock:
            if self._disposed or conversation_id in self._conversation_fences:
                return []
        runs_db = self._runs_db() if database is None else database
        rows: list[dict] = []
        stale: list[str] = []
        excluded: list[str] = []
        for run_id, status in bucket.items():
            row = None
            if runs_db is not None:
                read_row = getattr(runs_db, "get_run_metadata", None)
                if not callable(read_row):
                    read_row = getattr(runs_db, "get_run", None)
                if callable(read_row):
                    try:
                        row = read_row(run_id)
                    except Exception:  # noqa: BLE001
                        row = None
            if row is not None and (
                str(row.get("status")) not in TERMINAL_RUN_STATUSES
            ):
                # task-15863: a pending run is terminal BY CONSTRUCTION --
                # it entered the registry from the settle hook (which
                # fires strictly after the terminal DB write; `run_child`'s
                # finally ordering) or from the durable ledger (terminal
                # statuses only). A non-terminal read here is therefore a
                # stale snapshot pinned on this thread's reused held
                # connection (observed live: a minute-old 'done' child
                # announced as 'running'). Re-read through a fresh
                # connection, which cannot inherit the pin.
                fresh_read = getattr(runs_db, "get_run_metadata_fresh", None)
                if not callable(fresh_read):
                    fresh_read = getattr(runs_db, "get_run_fresh", None)
                if callable(fresh_read):
                    try:
                        fresh_row = fresh_read(run_id)
                    except Exception:  # noqa: BLE001 - bookkeeping and UI fail closed  # noqa: BLE001
                        fresh_row = None
                    if fresh_row is not None:
                        row = fresh_row
                if str(row.get("status")) not in TERMINAL_RUN_STATUSES:
                    # Last honest resort (a double without the fresh-read
                    # seam, or a genuinely unreadable file): the settle/
                    # ledger-recorded terminal word is the child's known
                    # state at delivery -- never announce 'running' for a
                    # settled child.
                    row = {**row, "status": status}
            if row is not None and str(row.get("status")) not in _WAKE_CHILD_STATUSES:
                stale.append(run_id)
                excluded.append(run_id)
                continue
            if row is None and status not in _WAKE_CHILD_STATUSES:
                stale.append(run_id)
                excluded.append(run_id)
                continue
            if row is not None and row.get("wake_delivered_at"):
                stale.append(run_id)
                continue
            if (
                row is not None
                and row.get("launch_origin") == "queued_user"
                and not row.get("queued_settled_at")
            ):  # A queued agent's end nobody confirmed (TASK-41283).
                stale.append(run_id)
                if unproven is not None:
                    unproven.add(row["work_chain_id"])
                continue
            rows.append(
                row
                if row is not None
                else {"id": run_id, "status": status, "result": None}
            )
        if stale:
            self._discard_pending_results(
                conversation_id, stale, clear_attention=len(excluded) == len(stale)
            )
        rows.sort(key=lambda r: str(r.get("updated_at") or ""))
        return rows

    def _discard_pending_results(
        self,
        conversation_id: str,
        run_ids: Sequence[str],
        *,
        clear_attention: bool = False,
    ) -> None:
        """Release excluded/stamped result owners without disturbing live siblings."""
        with self._registry_lock:
            if self._disposed:
                return
            bucket = self._pending.get(conversation_id)
            if bucket is not None:
                for run_id in run_ids:
                    bucket.pop(run_id, None)
                if (
                    not bucket
                    and not self._pending_progress.get(conversation_id)
                    and not self._pending_reviews.get(conversation_id)
                ):
                    self._pending.pop(conversation_id, None)
            delivery = self._active.get(conversation_id)
            idle = not self.has_pending(conversation_id) and (
                delivery is None or delivery.authorization is None
            )
        self._release_exact_wakes(conversation_id, run_ids)
        if clear_attention and idle and self._app is not None:
            # Tracked, but on this (child) thread, so the clear still runs
            # before the bridge's FleetDrained fan-out: a read past the grace
            # keeps AgentRuns unretired, and none starts after the fence
            # (TASK-45640). A direct native child has no storage stack, so
            # this owns the handles it opens, as the attention consumer does.
            runs_db = self._runs_db()
            try:
                with self._agent_runs_owner("intake"), operation_owned_connection(runs_db):
                    eligible = runs_db.undelivered_wake_runs(conversation_id)
            except Exception:  # noqa: BLE001 - retain attention on an unreadable ledger, or at the fence
                return
            if not eligible:
                try:  # the app's marks service (ADR-250 services)
                    marks = self._app.services.chat.conversation_local_marks_service
                except AttributeError:
                    marks = None
                marks_db = (
                    vars(marks)["db"]
                    if type(marks) is ConversationLocalMarksService
                    else None
                )
                with (
                    operation_owned_connection(marks_db)
                    if type(marks_db) is CharactersRAGDB and not marks_db.is_memory_db
                    else nullcontext()
                ):
                    clear_fleet_unseen_completion(self._app, conversation_id)

    def _publish_active_wakes(
        self, conversation_id: str, run_ids: Sequence[str]
    ) -> None:
        """Publish active leases externally, then post-fence exact membership."""

        sink = self.buddy_sink
        if sink is None:
            return
        for run_id in run_ids:
            with self._registry_lock:
                live = (
                    not self._disposed
                    and conversation_id not in self._conversation_fences
                    and run_id in self._pending.get(conversation_id, {})
                )
            if not live:
                continue
            sink.wake(conversation_id, run_id, active=True)
            with self._registry_lock:
                still_live = (
                    not self._disposed
                    and conversation_id not in self._conversation_fences
                    and run_id in self._pending.get(conversation_id, {})
                )
            if not still_live:
                sink.wake(conversation_id, run_id, active=False)

    def _release_exact_wakes(
        self, conversation_id: str, run_ids: Sequence[str]
    ) -> None:
        """Release only the wake owners named by a completed callback."""
        if self.buddy_sink is None:
            return
        for run_id in run_ids:
            self.buddy_sink.wake(conversation_id, run_id, active=False)

    def _forget_delivery_task(self, task: asyncio.Task) -> None:
        """Drop one local delivery task without racing a close fence."""

        with self._registry_lock:
            self._delivery_tasks.pop(task, None)

    def _forget_intake_task(self, task: asyncio.Task) -> None:
        """Drop one finished progress intake."""
        with self._registry_lock:
            self._intake_tasks.discard(task)
