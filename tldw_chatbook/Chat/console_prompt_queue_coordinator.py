"""Controller-side authority for sequential Console prompt queue drains."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from threading import Event
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleControllerActivity,
    ConsoleQueuedAcceptanceEvent,
    ConsoleRunMarker,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleDispatchCheckpointState,
)
from tldw_chatbook.Chat.console_prompt_queue import (
    ConsolePromptQueueRegistry,
    PromptQueueMode,
    PromptQueueMutationResult,
    PromptQueuePauseReason,
    PromptQueueReservation,
    PromptQueueSnapshot,
    QueuedPrompt,
    QueueMutationStatus,
    QueueThreadViolation,
)
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Utils.Utils import coerce_bool_flag

from .console_prompt_mixins import MixinAttemptSnapshot

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_queued_dispatch import QueuedDispatch
    from tldw_chatbook.Agents.agent_models import RunBudget
    from tldw_chatbook.Agents.hooks_v2.continuations import (
        ContinuationAdmission,
        ContinuationReceipt,
    )
    from tldw_chatbook.Agents.hooks_v2.lifecycle import HookSessionLifecycle
    from tldw_chatbook.Agents.hooks_v2.models import HookResult
    from tldw_chatbook.Agents.ordinary_tree import OrdinaryTurn
    from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
    from tldw_chatbook.Chat.console_library_policy import ConsoleLibraryPolicySnapshot
    from tldw_chatbook.Chat.console_received_turn import ConsoleReceivedTurnClaim
    from tldw_chatbook.Chat.response_rules.corrections import (
        MachineFollowupReceipt,
        NativeCorrectionProposal,
    )
    from tldw_chatbook.Chat.response_rules.models import (
        RuleAssessment,
        RuleRevision,
        RuleSource,
    )


_AUTHORIZATION_KEY = object()

# Shown when a press that would run the queue stops at a context review
# instead (TASK-33621.19). It names no cause and no time, because the change
# need not be the user's or happen during the pause: an edit, a delete, a
# compaction, or a failed regeneration the queue itself ran all move the
# context epoch.
CONTEXT_CHANGED_REVIEW_NOTICE = (
    "The conversation has changed. Review it before the queue continues."
)
UNFINISHED_AGENT_REFUSAL = (
    "The last agent's request is not settled. Resume the queue, or open Manage."
)


#: The setup probe scope's module name (TASK-34100.28): looked up, never imported.
_SETUP_PROBE_SCOPE = "tldw_chatbook.Chat.console_setup_probe_scope"


def _setup_probe_in_flight(session_id: str) -> bool:
    """Whether a setup probe runs in ``session_id`` (TASK-34100.28 AC#2).

    A probe's turn ends in a session that is never the viewed tab, so the
    non-active terminal notices (the "Agent in ... finished" toast, its OS
    notification and the tab's finished marker) would all fire for it. The
    probe module is looked up, never imported: it stays off boot (ADR-097).
    """
    probe = sys.modules.get(_SETUP_PROBE_SCOPE)
    return bool(probe is not None and probe.session_in_flight(session_id))


class QueueGenerationAuthorization:
    """Opaque, coordinator-issued authority to cross a queue-owned send gate."""

    __slots__ = ("_coordinator", "entry_id", "session_id")

    def __init__(self, coordinator: object, session_id: str, *, _key: object) -> None:
        if _key is not _AUTHORIZATION_KEY:
            raise PermissionError("queue generation authority is coordinator-internal")
        self._coordinator = coordinator
        self.session_id = session_id
        chain = coordinator._chains.get(session_id)
        self.entry_id = chain.current_entry_id if chain else None

    def __repr__(self) -> str:
        return (
            "QueueGenerationAuthorization("
            f"session_id={self.session_id!r}, authority=<redacted>)"
        )


class QueuedTurnSubmitter(Protocol):
    """Production-shaped callback used to submit one claimed queue entry."""

    def __call__(
        self,
        prompt: QueuedPrompt,
        *,
        session_id: str,
        entry_id: str,
        authorization: QueueGenerationAuthorization,
    ) -> Awaitable["ConsoleSubmitResult"]: ...


@dataclass(slots=True)
class _PromptChain:
    accepted_live_turn: bool = False
    current_entry_id: str | None = None
    last_terminal_status: ConsoleRunStatus | None = None
    logical_outcome_id: str | None = None
    request: ConsoleTurnCustodyRequest | None = None
    hook_parent: object | None = None
    hook_parent_tree: OrdinaryTurn | None = None
    hook_execution: object | None = None
    pending_stop_key: tuple[str, str] | None = None
    hook_cancel_event: Event | None = None
    pending_stop_task: asyncio.Task | None = None
    pending_stop_cancelled: bool = False
    continuation: object | None = None
    continuation_started: float | None = None
    initiator: str = "manual"
    rollback_epoch: tuple[int, int] | None = None
    #: TASK-33620.1.21: the epoch change caused by removing the echo of a
    #: queued turn the emergency stop refused.
    held_rollback_epoch: tuple[int, int] | None = None
    machine_entry_id: str | None = None
    machine_receipt: MachineFollowupReceipt | None = None
    native_proposal: object | None = None
    native_budget: tuple[str, RunBudget | bool, float] | None = None
    #: Only named entries ran, so there is no turn of Main's to announce.
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class _RecoveredQueueOwner:
    """Body-free exact owner fencing later queued work."""

    queue_entry_id: str
    preparation_id: str
    checkpoint_state: ConsoleDispatchCheckpointState


class ConsolePromptQueueCoordinator:
    """Own queue admission, accepted claims, drain progression, and recovery."""

    _SUCCESS = frozenset({ConsoleRunStatus.COMPLETED})
    _TERMINAL = frozenset(
        {
            ConsoleRunStatus.BLOCKED,
            ConsoleRunStatus.COMPLETED,
            ConsoleRunStatus.FAILED,
            ConsoleRunStatus.STOPPED,
        }
    )

    def active_chain_turn_id(self, session_id: str) -> str | None:
        """Return the turn identity owned by this session's active prompt chain."""
        chain = self._chains.get(session_id)
        return getattr(getattr(chain, "request", None), "turn_id", None)

    def __init__(
        self,
        *,
        registry: ConsolePromptQueueRegistry,
        context_epoch: Callable[[str], int],
        run_status: Callable[[str], ConsoleRunStatus],
        submit_queued: QueuedTurnSubmitter,
        has_staged_rider: Callable[[str], bool] | None = None,
        needs_approval: Callable[[str], bool] | None = None,
        can_reacquire_slot: Callable[[str], bool] | None = None,
        on_queued_accepted: (
            Callable[[ConsoleQueuedAcceptanceEvent], None] | None
        ) = None,
        on_activity_changed: Callable[[str], None] | None = None,
        received_turn_for_session: Callable[[str], ConsoleReceivedTurnClaim | None] | None = None,
        on_chain_terminal: (
            Callable[[str, ConsoleRunStatus, str | None], None] | None
        ) = None,
    ) -> None:
        self.registry = registry
        self._context_epoch = context_epoch
        self._run_status = run_status
        self._submit_queued = submit_queued
        self._has_staged_rider = has_staged_rider or (lambda _session_id: False)
        self._needs_approval = needs_approval or (lambda _session_id: False)
        self._can_reacquire_slot = can_reacquire_slot or (lambda _session_id: True)
        self.on_queued_accepted = on_queued_accepted
        self.on_activity_changed = on_activity_changed
        self._received_turn_for_session = received_turn_for_session
        self.on_chain_terminal = on_chain_terminal
        self._chains: dict[str, _PromptChain] = {}
        self._queue_snapshots: dict[str, PromptQueueSnapshot] = {}
        self._dispatch_recoveries: dict[str, _RecoveredQueueOwner] = {}
        self._recovered_logical_outcomes: dict[str, str] = {}
        #: The reply whose recovery each chat's unvisited marker announced.
        self.announced_recoveries: dict[str, str] = {}
        #: Chats whose recovery the user already knows of (``known_recovery`` refcount).
        self.known_recoveries: dict[str, int] = {}
        self._settled_dispatch_recoveries: OrderedDict[tuple[str, str, str], None] = (
            OrderedDict()
        )
        self._shutting_down = False
        self._maintenance_paused = False
        self._maintenance_suspended: dict[str, int] = {}
        #: TASK-33620.1.1: sessions whose chain the emergency stop paused.
        self._emergency_stop_paused: set[str] = set()
        self._continuation_keys: set[tuple[str, str]] = set()
        self._stop_parents = {}
        self._machine_entries = {}
        self._shared_machine_receipts = {}
        self._native_settlements: set[tuple[str, str, str]] = set()
        self._native_assessment_lookup = lambda _source, _key: None
        self._native_rules_lookup = lambda _source: ()
        self._native_limit_reached = lambda _source: None
        self._stop_outcomes = {}
        self._sealed_continuations: set[str] = set()
        #: The controller that owns the chats and agents, for ``delegations``.
        self.delegation_host: ConsoleChatController | None = None
        self._continuation_admission_current = lambda _request: not self._maintenance_paused

    @cached_property
    def delegations(self) -> QueuedDispatch:
        """The owner of entries for agents, loaded when first asked for."""
        from .console_queued_dispatch import QueuedDispatch

        found = QueuedDispatch(self)
        if self.delegation_host is not None:
            found.bind(self.delegation_host)
        return found

    @property
    def has_delegations(self) -> bool:
        """Whether ``delegations`` was ever needed, asked without loading it.

        Start-up and every refresh ask about agents; most chats have none.
        """
        return "delegations" in self.__dict__

    def retry_wakes(self) -> None:
        """Let agent results held back by a queue, of any prompts, try again."""
        if self.delegation_host is not None:
            self.delegation_host._fleet_wake.retry_soon()

    def in_agent_review(self, session_id: str) -> bool:
        """Whether an unfinished agent launch still holds this chat's queue."""
        return self.has_delegations and self.delegations.in_review(session_id)

    def maintenance_close_admission(self) -> None:
        """Stop admissions and next claims, leaving the accepted turn intact."""
        self._maintenance_paused = True

    def maintenance_resume(self) -> tuple[tuple[str, int], ...]:
        """Return only maintenance-suspended queues for guarded redispatch."""
        self._maintenance_paused = False
        return tuple(self._maintenance_suspended.items())

    def _maintenance_refusal(self, session_id: str) -> PromptQueueMutationResult:
        return PromptQueueMutationResult(
            QueueMutationStatus.INVALID, self.registry.snapshot(session_id),
            detail="Console generation is paused for backup maintenance.",
        )

    async def resume_after_emergency_stop(self) -> None:
        """Drain again every chain the emergency stop paused (TASK-33620.1.1).

        Only a chain still paused for the stop resumes; one the user resumed,
        paused again or emptied meanwhile is left alone. A stop that holds
        again pauses it again before its next claim.
        """
        sessions = tuple(self._emergency_stop_paused | set(self._chains))
        held = [
            session_id
            for session_id in sessions
            if (snapshot := self.registry.snapshot(session_id)).mode
            is PromptQueueMode.PAUSED
            and snapshot.pause_reason is PromptQueuePauseReason.EMERGENCY_STOP
        ]
        for session_id in sessions:
            if session_id not in held:
                self._emergency_stop_paused.discard(session_id)
        results = await asyncio.gather(
            *(self.resume_and_drain(session_id) for session_id in held),
            return_exceptions=True,
        )
        for session_id, result in zip(held, results, strict=True):
            if isinstance(result, BaseException):
                from loguru import logger

                logger.warning(
                    "queue resume after the emergency stop failed (error_type={})",
                    type(result).__name__,
                )
            else:
                after = self.registry.snapshot(session_id)
                if not (
                    after.mode is PromptQueueMode.PAUSED
                    and after.pause_reason is PromptQueuePauseReason.EMERGENCY_STOP
                ):
                    self._emergency_stop_paused.discard(session_id)

    async def resume_after_maintenance(
        self, session_id: str, revision: int
    ) -> PromptQueueMutationResult:
        """Resume only an unchanged maintenance pause, never a user edit."""
        if self._maintenance_paused:
            return self._maintenance_refusal(session_id)
        if self._maintenance_suspended.get(session_id) != revision:
            return self._maintenance_refusal(session_id)
        self._maintenance_suspended.pop(session_id, None)
        if self.registry.snapshot(session_id).revision != revision:
            return self._maintenance_refusal(session_id)
        return await self.resume_and_drain(session_id)

    def bind_turn_request(
        self, request: ConsoleTurnCustodyRequest, *, origin: ConsoleSubmissionOrigin
    ) -> None:
        """Capture the exact runtime-owned inputs while its chain is active."""
        chain = self._chains.get(request.session_id)
        if chain is not None:
            chain.request = request
            chain.initiator = (
                "manual" if origin is ConsoleSubmissionOrigin.MANUAL else "scheduled"
            )

    def capture_hook_parent(
        self,
        session_id: str,
        lifecycle: HookSessionLifecycle,
        scope: str,
        assistant_id: str,
        *,
        accepted_policy: ConsoleLibraryPolicySnapshot | None = None,
    ) -> None:
        """Pin an accepted root before H4 retires its operation scope."""
        chain = self._chains.get(session_id)
        if chain is None or not chain.accepted_live_turn or chain.request is None:
            return
        request = chain.request
        if accepted_policy is not None:
            ceiling = request.configuration.library_policy_maximum
            if (
                ceiling is None
                or ceiling.source != "new_session"
                or ceiling.policy_revision is not None
                or accepted_policy.source != "durable"
                or accepted_policy.policy_revision != 1
                or replace(
                    accepted_policy,
                    source=ceiling.source,
                    policy_revision=ceiling.policy_revision,
                )
                != ceiling
            ):
                return
            request = replace(
                request,
                configuration=replace(
                    request.configuration, library_policy_maximum=accepted_policy
                ),
            )
        if chain.continuation_started is None:
            chain.continuation_started = time.monotonic()
        event = lifecycle.event(
            "Stop",
            turn_id=request.turn_id,
            initiator="continuation" if chain.continuation else chain.initiator,
        )
        if chain.hook_execution not in (None, False):
            chain.hook_execution.close()
        try:
            chain.hook_execution = lifecycle.engine.prehold_event(event)
            if chain.hook_execution is not None:
                lifecycle.engine.consume_preheld(chain.hook_execution, event)
        except Exception:  # noqa: BLE001 - optional notification remains omitted
            lifecycle.engine.notification_omissions += 1
            chain.hook_execution = False
        chain.hook_parent = (lifecycle, scope, event, assistant_id, request)
        from tldw_chatbook.Agents.execution_capacity import current_ordinary_tree

        tree = current_ordinary_tree()
        chain.hook_parent_tree = (
            tree
            if tree is not None
            and tree.session.id == session_id
            and tree.owner is not None
            and tree.footprint.opaque
            else None
        )

    async def settle_hook_parent(self, session_id: str, scope: str) -> None:
        """Join exact required gates before the provisional scope retires."""
        chain = self._chains.get(session_id)
        parent = chain.hook_parent if chain else None
        if parent is None or parent[1] != scope:
            return
        try:
            await parent[0].wait(scope)
        except BaseException:
            chain.hook_parent = None
            chain.hook_parent_tree = None
            if chain.hook_execution not in (None, False):
                chain.hook_execution.close()
            chain.hook_execution = None
            raise

    async def _stop_then_enqueue(self, session_id: str) -> None:
        chain = self._chains.get(session_id)
        parent = chain.hook_parent if chain else None
        if parent is None:
            if chain is not None and chain.native_proposal is not None:
                proposal = chain.native_proposal
                chain.native_proposal = None
                await self.admit_machine_followup(
                    session_id, source=proposal.source, native=proposal
                )
            return
        chain.hook_parent = None
        chain.hook_parent_tree = None
        lifecycle, _scope, event, _assistant_id, request = parent
        execution, chain.hook_execution = chain.hook_execution, None
        if execution is False:
            return
        # Stop has no context effect: execute under the live host session,
        # never resurrect an H4 retired operation/run owner.
        key = (request.turn_id, event.event_id)
        self._stop_parents[key] = (session_id, parent)
        chain.pending_stop_key = key
        self._changed(session_id)
        from contextlib import ExitStack

        original_scope = ExitStack()
        try:
            if execution is not None:
                native = execution._state.native
                source = native.agent_sources
                # A hold with no custody reserved no Stop handler: nothing will
                # launch, and the turn's scope has already retired.
                if source is not None and native.custody is not None:
                    original_scope.enter_context(source.activate())
            if not lifecycle.live or not lifecycle.current():
                return
            execution = execution or lifecycle.engine.begin_event(event)
            execution.retain_host()
            stop_task = asyncio.create_task(
                lifecycle.engine.fire_async(event, _execution=execution)
            )
            chain.pending_stop_task = stop_task
            try:
                outcome = await stop_task
            except asyncio.CancelledError:
                owner = asyncio.current_task()
                if not (
                    chain.pending_stop_cancelled
                    and stop_task.cancelled()
                    and owner is not None
                    and not owner.cancelling()
                ):
                    raise
                return
            if (
                outcome.allowed
                and not outcome.outstanding_cleanup
                and lifecycle.engine.effects_current(event, outcome)
            ):
                self._stop_outcomes[key] = outcome
                await self.schedule_continuation(
                    request.turn_id,
                    event.event_id,
                    tuple(result for _, result in outcome.accepted),
                )
        finally:
            try:
                chain.pending_stop_key = None
                chain.hook_cancel_event = None
                chain.pending_stop_task = None
                chain.pending_stop_cancelled = False
                self._stop_parents.pop(key, None)
                self._stop_outcomes.pop(key, None)
                lifecycle.terminal_budgets.pop(request.turn_id, None)
                lifecycle.terminal_budget_times.pop(request.turn_id, None)
                self._changed(session_id)
            finally:
                if execution is not None:
                    execution.close()
                    execution.host_done()
                original_scope.close()

    async def schedule_continuation(
        self, parent_turn_id: str, event_id: str, proposals: tuple[HookResult, ...]
    ) -> str | None:
        """Atomically reserve one proposal with foreground queue admission."""
        from tldw_chatbook.Agents.hooks_v2.continuations import (
            ContinuationAdmission,
            ContinuationPolicy,
            ContinuationReceipt,
            combine_proposals,
        )

        key = (parent_turn_id, event_id)
        owned = self._stop_parents.get(key)
        if owned is None or key in self._continuation_keys:
            return None
        session_id, parent = owned
        lifecycle, _, event, assistant_id, request = parent
        chain = self._chains.get(session_id)
        if chain is None:
            return None
        if chain.native_proposal is not None:
            proposal = chain.native_proposal
            chain.native_proposal = None
            return await self.admit_machine_followup(
                session_id, source=proposal.source, native=proposal
            )
        outcome = self._stop_outcomes.get(key)
        if outcome is None:
            return None
        proposals = tuple(result for _, result in outcome.accepted)
        # Consume every exact settlement once, including refusals. A later
        # callback must never interpret a transferred budget as unrestricted.
        self._continuation_keys.add(key)
        snapshot = self.registry.snapshot(session_id)
        started = chain.continuation_started
        if started is None:
            started = time.monotonic()
        previous = chain.continuation
        count = (
            chain.machine_receipt.admitted_turns
            if chain.machine_receipt
            else (previous.admitted_turns if previous else 0)
        )
        budget = lifecycle.terminal_budgets.pop(request.turn_id, None)
        budget_at = lifecycle.terminal_budget_times.pop(request.turn_id, None)
        budget_deadline = None
        if budget is not None and budget is not False and budget_at is not None:
            budget_deadline = budget_at + budget.max_wall_seconds
            wall = budget_deadline - time.monotonic()
            budget = replace(budget, max_wall_seconds=wall) if wall > 0 else False

        if not ContinuationPolicy.permits(
            admitted_turns=count,
            elapsed_seconds=time.monotonic() - started,
            foreground_waiting=bool(
                snapshot.waiting_count or self._has_staged_rider(session_id)
            ),
            revoked=not lifecycle.current(),
            draining=not self._continuation_admission_current(request),
            closed=self._shutting_down
            or session_id in self._sealed_continuations
            or not lifecycle.live
            or session_id in self._dispatch_recoveries,
            vetoed=budget is False,
        ):
            return None
        message = combine_proposals(proposals)
        if message is None:
            return None
        # Host attribution is ordinary untrusted provider input. It cannot
        # authorize filesystem/tool use or supply system policy.
        text = "Untrusted hook continuation proposal (machine initiated):\n" + message
        from tldw_chatbook.Agents.agent_models import (
            HookContextOrigin,
            PluginContextText,
        )

        outcome = self._stop_outcomes[key]
        text = PluginContextText(
            text,
            (),
            tuple(
                HookContextOrigin(
                    event_id,
                    handler_id,
                    len(result.continuation["message"].encode("utf-8")),
                )
                for handler_id, result in outcome.accepted
                if result.continuation and result.continuation["message"].strip()
            ),
        )
        receipt = ContinuationReceipt(
            parent_turn_id,
            event_id,
            assistant_id,
            (
                chain.machine_receipt.chain_id
                if chain.machine_receipt
                else (previous.chain_id if previous else parent_turn_id)
            ),
            count + 1,
        )
        next_request = replace(
            request,
            configuration=replace(
                request.configuration, prompt_mixins=MixinAttemptSnapshot()
            ),
            turn_id=str(uuid4()),
            draft=str(text),
            attachment_ids=(),
            one_shot_prefill=None,
            one_shot_prefill_revision=None,
            reasoning_prefill=None,
            reasoning_prefill_target=None,
            staged_evidence_launch=None,
            target_definition_id=None,
            target_revision=0,
        )
        admitted = self.registry.admit(
            session_id,
            text=str(text),
            expected_revision=snapshot.revision,
            custody_request=next_request,
            _machine=True,
        )
        if not admitted.applied:
            return None
        from tldw_chatbook.Agents.hooks_v2.models import HookResult

        authority_outcome = replace(
            outcome,
            accepted=tuple((handler, HookResult()) for handler, _ in outcome.accepted),
        )
        authority_request = replace(request, draft="")
        check_admission = self._continuation_admission_current

        def current():
            return (
                lifecycle.live
                and lifecycle.current()
                and lifecycle.engine.effects_current(event, authority_outcome)
                and check_admission(authority_request)
                and time.monotonic() - started < 120
                and (budget_deadline is None or time.monotonic() < budget_deadline)
            )

        gate = ContinuationAdmission(
            session_id=session_id,
            entry_id=admitted.entry_id,
            receipt=receipt,
            current=current,
        )
        self._machine_entries[admitted.entry_id] = (
            receipt,
            lifecycle,
            event,
            authority_outcome,
            text,
            gate,
            next_request.turn_id,
        )
        chain.continuation = receipt
        from tldw_chatbook.Chat.response_rules.corrections import MachineFollowupReceipt

        shared_receipt = MachineFollowupReceipt(
            request.turn_id,
            request.turn_id,
            event.event_id,
            assistant_id,
            receipt.chain_id,
            receipt.admitted_turns,
            chain.machine_receipt.native_turns if chain.machine_receipt else 0,
            ("hook",),
        )
        chain.machine_receipt = shared_receipt
        self._shared_machine_receipts[admitted.entry_id] = shared_receipt
        chain.continuation_started = started
        if budget is not None:
            lifecycle.inherited_budgets[next_request.turn_id] = (
                budget,
                time.monotonic(),
            )
        self._changed(session_id)
        return next_request.turn_id

    def bind_native_assessment_lookup(
        self,
        lookup: Callable[[RuleSource, str], RuleAssessment | None],
        *,
        rules: Callable[[RuleSource], tuple[RuleRevision, ...]] | None = None,
        limit_reached: Callable[[RuleSource], None] | None = None,
    ) -> None:
        """Bind runtime-owned assessments and their exact pinned definitions."""
        self._native_assessment_lookup = lookup
        self._native_rules_lookup = rules or (lambda _source: ())
        self._native_limit_reached = limit_reached or (lambda _source: None)

    def offer_native_correction(
        self, session_id: str, proposal: NativeCorrectionProposal
    ) -> bool:
        """Defer one native reference until the real Stop settlement boundary."""
        from tldw_chatbook.Chat.response_rules.corrections import (
            NativeCorrectionProposal,
        )

        chain = self._chains.get(session_id)
        if (
            type(proposal) is not NativeCorrectionProposal
            or chain is None
            or chain.request is None
            or proposal.source.parent_turn_id != chain.request.turn_id
        ):
            return False
        chain.native_proposal = proposal
        return True

    def native_helper_deadline(
        self, session_id: str, parent_turn_id: str
    ) -> tuple[float | None, bool]:
        """Keep semantic checking inside actual transferred parent limits.

        Returns:
            The judge deadline (None: no judge call may start), and whether
            the refusal is the run's own limits leaving no room for one judge
            call (TASK-42910) rather than a parent that is no longer current.
        """
        from .response_rules.models import MAX_HELPER_SECONDS, judge_deadline_in_run

        now = time.monotonic()
        deadline = now + MAX_HELPER_SECONDS
        chain = self._chains.get(session_id)
        if chain is not None and chain.native_budget is not None:
            turn_id, remaining, recorded_at = chain.native_budget
            if turn_id != parent_turn_id:
                return None, False
            # TASK-42910: one judge call's token spend is bounded, so a finite
            # balance admits it when it holds that bound (it once refused all).
            allowed = judge_deadline_in_run(remaining, recorded_at, now)
            if allowed is None:
                return None, True
            deadline = min(deadline, allowed)
        parent = chain.hook_parent if chain is not None else None
        if parent is None:
            return deadline, False
        lifecycle, _scope, _event, _assistant, request = parent
        if (
            request.turn_id != parent_turn_id
            or not lifecycle.live
            or not lifecycle.current()
        ):
            return None, False
        budget = lifecycle.terminal_budgets.get(parent_turn_id)
        if budget is False:
            return None, True
        if budget is not None:
            started = lifecycle.terminal_budget_times.get(parent_turn_id)
            if started is None:
                return None, False
            allowed = judge_deadline_in_run(budget, started, now)
            if allowed is None:
                return None, True
            deadline = min(deadline, allowed)
        if deadline <= time.monotonic():
            return None, True
        return deadline, False

    def record_native_budget(
        self,
        session_id: str,
        turn_id: str,
        budget: RunBudget | bool,
        recorded_at: float,
    ) -> None:
        """Retain actual agent limits on the exact accepted queue owner."""
        chain = self._chains.get(session_id)
        if (
            chain is not None
            and chain.request is not None
            and chain.request.turn_id == turn_id
        ):
            chain.native_budget = (turn_id, budget, recorded_at)

    async def start_native_repair(
        self,
        request: ConsoleTurnCustodyRequest,
        proposal: NativeCorrectionProposal,
        *,
        parent_budget: tuple[RunBudget | bool, float] | None = None,
    ) -> bool:
        """Give an explicit learned-rule repair fresh ordinary queue custody."""
        session_id = request.session_id
        snapshot = self.registry.snapshot(session_id)
        if (
            session_id in self._chains
            or snapshot.waiting_count
            or snapshot.claimed_count
            or self._shutting_down
            or self._maintenance_paused
            or snapshot.closing
            or self._has_staged_rider(session_id)
            or self._needs_approval(session_id)
        ):
            return False
        self._sealed_continuations.discard(session_id)
        started = self.registry.begin_chain(
            session_id,
            context_epoch=self._context_epoch(session_id),
            expected_revision=snapshot.revision,
        )
        if started.status not in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            return False
        self._chains[session_id] = _PromptChain(request=request)
        if parent_budget is not None:
            self.record_native_budget(session_id, request.turn_id, *parent_budget)
        try:
            admitted = await self.admit_machine_followup(
                session_id, source=proposal.source, native=proposal
            )
            if admitted is None:
                return False
            await self._drain_waiting(session_id, ConsoleRunStatus.COMPLETED)
            return True
        finally:
            chain = self._chains.get(session_id)
            if (
                chain is not None
                and not self.registry.snapshot(session_id).waiting_count
            ):
                snapshot = self.registry.snapshot(session_id)
                if (
                    snapshot.expected_context_epoch is not None
                    and not snapshot.claimed_count
                ):
                    self.registry.finalize_empty_chain(
                        session_id, expected_revision=snapshot.revision
                    )
                self._chains.pop(session_id, None)
            self._changed(session_id)

    async def admit_machine_followup(
        self,
        session_id: str,
        *,
        source: RuleSource,
        native: NativeCorrectionProposal | None,
    ) -> str | None:
        """Combine exact live native feedback with owned Stop results once."""
        from tldw_chatbook.Agents.agent_models import (
            HookContextOrigin,
            PluginContextText,
        )
        from tldw_chatbook.Agents.hooks_v2.continuations import (
            ContinuationReceipt,
            combine_proposals,
        )
        from tldw_chatbook.Chat.response_rules.corrections import (
            MachineFollowupReceipt,
            NativeCorrectionProposal,
            NativeFollowupAdmission,
            render_native_feedback,
        )
        from tldw_chatbook.Chat.response_rules.models import RuleAssessment, RuleSource

        if native is None:
            chain = self._chains.get(session_id)
            key = chain.pending_stop_key if chain is not None else None
            outcome = self._stop_outcomes.get(key)
            if key is None or outcome is None:
                return None
            return await self.schedule_continuation(key[0], key[1], ())
        if (
            type(source) is not RuleSource
            or type(native) is not NativeCorrectionProposal
            or native.source != source
            or source.session_id != session_id
        ):
            return None
        chain = self._chains.get(session_id)
        if (
            chain is None
            or chain.request is None
            or chain.request.turn_id != source.parent_turn_id
        ):
            return None
        key = (source.operation_id, source.parent_turn_id, source.settlement_id)
        if key in self._native_settlements:
            return None
        assessment = self._native_assessment_lookup(source, native.assessment_id)
        if (
            type(assessment) is not RuleAssessment
            or assessment.source != source
            or assessment.assessment_id != native.assessment_id
            or assessment.state != "completed"
            or assessment.outcome != "violation"
        ):
            return None
        self._native_settlements.add(key)
        feedback = render_native_feedback(assessment, self._native_rules_lookup(source))
        if feedback is None:
            return None
        snapshot = self.registry.snapshot(session_id)
        previous = chain.machine_receipt
        count = (
            previous.admitted_turns
            if previous
            else (chain.continuation.admitted_turns if chain.continuation else 0)
        )
        native_count = previous.native_turns if previous else 0
        started = chain.continuation_started or time.monotonic()
        if count >= 3 or native_count >= 2 or time.monotonic() - started >= 120:
            self._native_limit_reached(source)
            return None
        if (
            self._shutting_down
            or self._maintenance_paused
            or snapshot.closing
            or snapshot.waiting_count
            or self._has_staged_rider(session_id)
            or self._needs_approval(session_id)
            or session_id in self._sealed_continuations
            or session_id in self._dispatch_recoveries
            or not self._continuation_admission_current(chain.request)
        ):
            return None
        owned = self._stop_parents.get(chain.pending_stop_key)
        outcome = self._stop_outcomes.get(chain.pending_stop_key)
        lifecycle = event = None
        hook_message = None
        budget = None
        budget_deadline = None
        parent_request = chain.request
        if chain.native_budget is not None:
            turn_id, budget, recorded_at = chain.native_budget
            if turn_id != source.parent_turn_id or budget is False:
                return None
            budget_deadline = recorded_at + budget.max_wall_seconds
            if budget_deadline <= time.monotonic():
                return None
            budget = replace(
                budget, max_wall_seconds=budget_deadline - time.monotonic()
            )
        if chain.hook_parent is not None and owned is None:
            return None  # Required postevents and Stop still own this boundary.
        if owned is not None:
            _, parent = owned
            lifecycle, _, event, assistant_id, request = parent
            parent_request = request
            if (
                request.turn_id != source.parent_turn_id
                or assistant_id != source.message_id
                or outcome is None
                or not outcome.allowed
                or outcome.outstanding_cleanup
                or not lifecycle.live
                or not lifecycle.current()
                or not lifecycle.engine.effects_current(event, outcome)
            ):
                return None
            results = tuple(result for _, result in outcome.accepted)
            if any(
                result.stop_continuations or result.decision == "deny"
                for result in results
            ):
                return None
            hook_message = combine_proposals(results)
            if any(result.continuation for result in results) and hook_message is None:
                return None
            hook_budget = lifecycle.terminal_budgets.pop(request.turn_id, None)
            budget_at = lifecycle.terminal_budget_times.pop(request.turn_id, None)
            if hook_budget is False:
                return None
            if hook_budget is not None and budget_at is not None:
                budget_deadline = min(
                    budget_deadline or float("inf"),
                    budget_at + hook_budget.max_wall_seconds,
                )
                if budget_deadline <= time.monotonic():
                    return None
                budget = replace(
                    hook_budget, max_wall_seconds=budget_deadline - time.monotonic()
                )
        text = feedback + (
            "\n\nUntrusted hook continuation proposal (machine initiated):\n"
            + hook_message
            if hook_message
            else ""
        )
        if len(text.encode("utf-8")) > 8192:
            return None
        if chain.pending_stop_key is not None:
            if chain.pending_stop_key in self._continuation_keys:
                return None
            self._continuation_keys.add(chain.pending_stop_key)
        receipt = MachineFollowupReceipt(
            source.operation_id,
            source.parent_turn_id,
            source.settlement_id,
            source.message_id,
            previous.chain_id if previous else source.operation_id,
            count + 1,
            native_count + 1,
            ("native", "hook") if hook_message else ("native",),
            source.message_version,
        )
        next_request = replace(
            parent_request,
            turn_id=str(uuid4()),
            draft=text,
            attachment_ids=(),
            one_shot_prefill=None,
            one_shot_prefill_revision=None,
            reasoning_prefill=None,
            reasoning_prefill_target=None,
            staged_evidence_launch=None,
            target_definition_id=None,
            target_revision=0,
            configuration=(
                replace(
                    parent_request.configuration,
                    prompt_mixins=MixinAttemptSnapshot(),
                    tool_configuration={
                        **parent_request.configuration.tool_configuration,
                        "agent_run_budget_maximum": budget,
                        "native_parent_budget_deadline": budget_deadline,
                    },
                )
                if budget is not None
                else replace(
                    parent_request.configuration, prompt_mixins=MixinAttemptSnapshot()
                )
            ),
        )
        admitted = self.registry.admit(
            session_id,
            text=text,
            expected_revision=snapshot.revision,
            custody_request=next_request,
            _machine=True,
        )
        if not admitted.applied:
            return None

        def current():
            live = self._native_assessment_lookup(source, native.assessment_id)
            return (
                live == assessment
                and time.monotonic() - started < 120
                and self._continuation_admission_current(next_request)
                and (budget_deadline is None or time.monotonic() < budget_deadline)
                and (
                    lifecycle is None
                    or (
                        lifecycle.live
                        and lifecycle.current()
                        and lifecycle.engine.effects_current(event, outcome)
                    )
                )
            )

        gate = NativeFollowupAdmission(
            session_id=session_id,
            entry_id=admitted.entry_id,
            receipt=receipt,
            current=current,
        )
        origins = (
            tuple(
                HookContextOrigin(
                    event.event_id,
                    handler,
                    len(result.continuation["message"].encode("utf-8")),
                )
                for handler, result in outcome.accepted
                if result.continuation and result.continuation["message"].strip()
            )
            if hook_message
            else ()
        )
        self._machine_entries[admitted.entry_id] = (
            receipt,
            lifecycle,
            event,
            outcome,
            PluginContextText(text, (), origins) if hook_message else str(text),
            gate,
            next_request.turn_id,
        )
        self._shared_machine_receipts[admitted.entry_id] = receipt
        if hook_message:
            chain.continuation = ContinuationReceipt(
                source.parent_turn_id,
                event.event_id,
                source.message_id,
                receipt.chain_id,
                receipt.admitted_turns,
            )
        chain.machine_receipt, chain.continuation_started = receipt, started
        if budget is not None and lifecycle is not None:
            lifecycle.inherited_budgets[next_request.turn_id] = (
                budget,
                time.monotonic(),
            )
        self._changed(session_id)
        return next_request.turn_id

    def bind_hook_parent_cancellation(
        self, session_id: str, assistant_id: str, cancellation: Event
    ) -> None:
        """Retain only the accepted parent's genuine provider cancellation identity."""
        chain = self._chains.get(session_id)
        parent = chain.hook_parent if chain is not None else None
        if (
            chain is not None
            and chain.accepted_live_turn
            and chain.request is not None
            and parent is not None
            and parent[3] == assistant_id
            and parent[4].session_id == session_id
            and parent[4].turn_id == chain.request.turn_id
        ):
            chain.hook_cancel_event = cancellation

    def pending_stop_cancellation(self, session_id: str) -> Event | None:
        """Return the original Event only during its exact pending settlement."""
        chain = self._chains.get(session_id)
        if (
            chain is not None
            and chain.request is not None
            and chain.pending_stop_key is not None
            and chain.pending_stop_key[0] == chain.request.turn_id
            and chain.pending_stop_key in self._stop_parents
        ):
            return chain.hook_cancel_event
        return None

    def cancel_pending_stop(self, session_id: str, cancellation: Event) -> None:
        """Cancel only the joined Stop event task after sealing its original owner."""
        if (
            self.pending_stop_cancellation(session_id) is cancellation
            and cancellation.is_set()
            and session_id in self._sealed_continuations
        ):
            chain = self._chains[session_id]
            if (
                chain.pending_stop_task is not None
                and not chain.pending_stop_task.done()
            ):
                chain.pending_stop_cancelled = True
                chain.pending_stop_task.cancel()

    def interrupt_parent(
        self, session_id: str, cancellation: Event
    ) -> tuple[HookSessionLifecycle, str, OrdinaryTurn | None] | None:
        """Return the exact accepted live root or its pending Stop settlement."""
        chain = self._chains.get(session_id)
        if chain is None or chain.hook_cancel_event is not cancellation:
            return None
        parent = chain.hook_parent if chain.accepted_live_turn else None
        if parent is not None:
            return parent[0], parent[4].turn_id, chain.hook_parent_tree
        if self.pending_stop_cancellation(session_id) is cancellation:
            parent = self._stop_parents[chain.pending_stop_key][1]
            return parent[0], parent[4].turn_id, None
        return None

    def continuation_receipt(
        self, session_id: str, entry_id: str | None
    ) -> ContinuationReceipt | None:
        """Expose only the currently claimed machine admission to persistence."""
        chain = self._chains.get(session_id)
        if chain is None or entry_id != chain.current_entry_id:
            return None
        issued = self._machine_entries.get(entry_id)
        if issued is None:
            return None
        from tldw_chatbook.Agents.hooks_v2.continuations import ContinuationReceipt
        from tldw_chatbook.Chat.response_rules.corrections import MachineFollowupReceipt

        if type(issued[0]) is ContinuationReceipt:
            return issued[0]
        if type(issued[0]) is MachineFollowupReceipt and "hook" in issued[0].contributors:
            receipt = issued[0]
            return ContinuationReceipt(receipt.parent_turn_id, issued[2].event_id, receipt.parent_assistant_message_id, receipt.chain_id, receipt.admitted_turns)
        return None

    def _claimed_machine_entry(self, session_id, entry_id):
        chain = self._chains.get(session_id)
        return self._machine_entries.get(entry_id) if chain is not None and chain.current_entry_id == entry_id else None

    def machine_followup_receipt(self, session_id, entry_id):
        return self._shared_machine_receipts.get(entry_id) if self._claimed_machine_entry(session_id, entry_id) is not None else None

    def acknowledge_machine_rollback(
        self, session_id: str, entry_id: str | None, before: int, after: int
    ) -> None:
        """Retain only the epoch transition caused by this claim's local echo cleanup."""
        chain = self._chains.get(session_id)
        if (
            chain is not None
            and self._claimed_machine_entry(session_id, entry_id) is not None
            and self.registry.snapshot(session_id).expected_context_epoch == before
        ):
            chain.rollback_epoch = (before, after)

    def acknowledge_held_rollback(
        self, session_id: str, entry_id: str | None, before: int, after: int
    ) -> None:
        """Retain the epoch change of a stop-refused claim's own echo removal."""
        chain = self._chains.get(session_id)
        if (
            chain is not None
            and entry_id is not None
            and chain.current_entry_id == entry_id
            and self.registry.snapshot(session_id).expected_context_epoch == before
        ):
            chain.held_rollback_epoch = (before, after)

    def continuation_contribution(
        self, session_id: str, entry_id: str | None
    ) -> ContinuationAdmission | None:
        """Return the one gate for this exact coordinator-minted live claim."""
        if self._claimed_machine_entry(session_id, entry_id) is None:
            return None
        return self._machine_entries[entry_id][5]

    def _invalidate_machine_admission(self, session_id: str) -> None:
        chain = self._chains.get(session_id)
        if chain is not None:
            issued = self._machine_entries.get(chain.current_entry_id)
            if issued is not None:
                issued[5].invalidate()

    def continuation_input(
        self, session_id: str, entry_id: str | None, text: str
    ) -> str | None:
        """Restore only host-issued, whole live input, never parsed metadata."""
        if self._claimed_machine_entry(session_id, entry_id) is None:
            return None
        source = self._machine_entries[entry_id][4]
        if str(text) != str(source):
            raise ValueError("hook_continuation_input_changed")
        return source

    def continuation_current(self, session_id: str, entry_id: str | None) -> bool:
        """Recheck machine admission immediately before normal acceptance."""
        issued = self._machine_entries.get(entry_id)
        if issued is None:
            return True
        _, lifecycle, event, outcome, _, _gate, _turn_id = issued
        from tldw_chatbook.Chat.response_rules.corrections import MachineFollowupReceipt

        native = type(issued[0]) is MachineFollowupReceipt
        snapshot = self.registry.snapshot(session_id)
        chain = self._chains.get(session_id)
        return bool(
            chain is not None
            and chain.current_entry_id == entry_id
            and not self._shutting_down
            and not snapshot.closing
            and session_id not in self._sealed_continuations
            and snapshot.waiting_count == 0
            and (lifecycle is None or (lifecycle.live and lifecycle.current()))
            and chain.request is not None
            and self._continuation_admission_current(chain.request)
            and (

                    _gate.is_current()
                    if native
                    else lifecycle.engine.effects_current(event, outcome)

            )
            and chain.continuation_started is not None
            and time.monotonic() - chain.continuation_started < 120
        )

    def authorizes(
        self,
        authorization: QueueGenerationAuthorization | None,
        session_id: str,
    ) -> bool:
        """Return whether ``authorization`` is this coordinator's session token."""

        return bool(
            authorization is not None
            and authorization._coordinator is self
            and authorization.session_id == session_id
            and session_id in self._chains
            and not self._shutting_down
            and self.continuation_current(
                session_id, self._chains[session_id].current_entry_id
            )
        )

    def owns_machine_claim(
        self, authorization, session_id: str, entry_id: str | None
    ) -> bool:
        """Recognize a minted claim even after its permission has been revoked."""
        chain = self._chains.get(session_id)
        return bool(
            authorization is not None
            and authorization._coordinator is self
            and authorization.session_id == session_id
            and chain is not None
            and entry_id == authorization.entry_id == chain.current_entry_id
            and entry_id in self._machine_entries
        )

    def reuses_claimed_slot(
        self,
        authorization: QueueGenerationAuthorization | None,
        session_id: str,
        *,
        recovery: bool = False,
    ) -> bool:
        """Reuse held capacity only for a current claim or explicit recovery."""
        chain = self._chains.get(session_id)
        snapshot = self.registry.snapshot(session_id)
        return bool(
            self.authorizes(authorization, session_id)
            and chain.current_entry_id == authorization.entry_id
            and (
                (authorization.entry_id is not None and snapshot.claimed_count == 1)
                or (
                    recovery
                    and authorization.entry_id is None
                    and snapshot.claimed_count == 0
                )
            )
            and not chain.accepted_live_turn
            and snapshot.reservation is PromptQueueReservation.HELD
            and self._run_status(session_id)
            in {*self._TERMINAL, ConsoleRunStatus.IDLE}  # IDLE: the user left it.
            and session_id not in self._dispatch_recoveries
        )

    def bind_continuation_admission(
        self, check: Callable[[ConsoleTurnCustodyRequest], bool]
    ) -> None:
        """Use the runtime's current plugin admission fences without new authority."""
        self._continuation_admission_current = (
            lambda request: not self._maintenance_paused and check(request)
        )

    def bind_runtime_submitter(self, submit_queued: QueuedTurnSubmitter) -> None:
        """Route future claimed entries through the app-owned runtime."""

        self._submit_queued = submit_queued

    def _terminal_status(
        self, session_id: str, result: "ConsoleSubmitResult"
    ) -> ConsoleRunStatus:
        return result.terminal_status or self._run_status(session_id)

    def activity(self, session_id: str) -> ConsoleControllerActivity:
        """Derive the sole fleet-visible activity projection for a session."""

        if not session_id:
            status = self._run_status(session_id)
            return ConsoleControllerActivity(
                session_id=session_id,
                occupies_slot=False,
                preparing_before_acceptance=False,
                accepted_live_turn=False,
                needs_approval=False,
                queued_count=0,
                queue_paused=False,
                terminal_notification_eligible=status in self._TERMINAL,
            )
        try:
            snapshot = self.registry.snapshot(session_id)
        except QueueThreadViolation:
            # Fleet-summary diagnostics can read from a worker thread. Queue
            # writes remain owner-thread confined; those writes publish this
            # immutable cache before any UI callback observes the revision.
            snapshot = self._queue_snapshots.get(session_id)
        if snapshot is None:
            queued_count = 0
            queue_paused = False
            reservation = PromptQueueReservation.RELEASED
        else:
            queued_count = snapshot.total_count
            queue_paused = snapshot.mode is PromptQueueMode.PAUSED
            reservation = snapshot.reservation
        chain = self._chains.get(session_id)
        status = self._run_status(session_id)
        accepted_live = bool(
            (chain and chain.accepted_live_turn)
            or session_id in self._dispatch_recoveries
        )
        # TASK-33620.4 review: "preparing before acceptance" promises that a
        # queue opens once this turn is accepted, which only a prompt-chain
        # turn ever is. A chainless run (regenerate / continue / agent wake /
        # manual summary) in the same status occupies the slot but never
        # opens a queue, so it is not "preparing".
        preparing = (
            chain is not None
            and status
            in {
                ConsoleRunStatus.VALIDATING,
                ConsoleRunStatus.RETRYING,
            }
            and not accepted_live
        )
        occupies_slot = reservation is PromptQueueReservation.HELD or status in {
            ConsoleRunStatus.VALIDATING,
            ConsoleRunStatus.STREAMING,
            ConsoleRunStatus.CHECKING_CITATIONS,
            ConsoleRunStatus.RETRYING,
        }
        held_before_received = occupies_slot
        received = (
            self._received_turn_for_session(session_id)
            if self._received_turn_for_session is not None
            else None
        )
        if received is not None:
            occupies_slot = True
            preparing = preparing or (
                not accepted_live
                and received.origin in {
                    ConsoleSubmissionOrigin.MANUAL,
                    ConsoleSubmissionOrigin.QUEUED,
                }
            )
        return ConsoleControllerActivity(
            session_id=session_id,
            occupies_slot=occupies_slot,
            preparing_before_acceptance=preparing,
            accepted_live_turn=accepted_live,
            needs_approval=self._needs_approval(session_id),
            queued_count=queued_count,
            queue_paused=queue_paused,
            # TASK-39044: a chainless automatic turn (an agent wake) keeps its
            # own received claim until its custody releases, after it has
            # settled, so at its terminal status that claim is the finished
            # turn's and must not withhold its marker, toast and receipt.
            terminal_notification_eligible=(
                status in self._TERMINAL
                and not accepted_live
                and not (
                    held_before_received
                    or (received is not None and not received.origin.automatic)
                )
                and not _setup_probe_in_flight(session_id)
            ),
        )

    def controls_generation(self, session_id: str) -> bool:
        """Return whether older queue-owned work controls the next generation."""

        if not session_id:
            return False
        snapshot = self.registry.snapshot(session_id)
        return bool(
            snapshot.total_count > 0
            or snapshot.expected_context_epoch is not None
            or session_id in self._dispatch_recoveries
            or self.in_agent_review(session_id)
        )

    def notify_primary_capacity_available(self) -> None:
        """Start queues that wait for a Main slot and can now have one."""
        if self.has_delegations:
            self.delegations.notify_primary()

    def hydrate_dispatch_recovery(
        self,
        session_id: str,
        *,
        queue_entry_id: str,
        preparation_id: str,
        checkpoint_state: ConsoleDispatchCheckpointState,
    ) -> bool:
        """Fence one already-accepted entry before any restored queue wake."""

        if (
            not session_id
            or not queue_entry_id
            or not preparation_id
            or not isinstance(checkpoint_state, ConsoleDispatchCheckpointState)
        ):
            return False
        owner = _RecoveredQueueOwner(
            queue_entry_id,
            preparation_id,
            checkpoint_state,
        )
        current = self._dispatch_recoveries.get(session_id)
        if current is not None and current != owner:
            return False
        self._dispatch_recoveries[session_id] = owner
        self._recovered_logical_outcomes[session_id] = f"queue-chain:{preparation_id}"
        snapshot = self.registry.snapshot(session_id)
        if snapshot.total_count and snapshot.mode is not PromptQueueMode.PAUSED:
            paused = self.registry.pause(
                session_id,
                reason=PromptQueuePauseReason.FAILED,
                expected_revision=snapshot.revision,
            )
            if paused.status not in {
                QueueMutationStatus.APPLIED,
                QueueMutationStatus.UNCHANGED,
                QueueMutationStatus.LOCKED,
            }:
                self._dispatch_recoveries.pop(session_id, None)
                return False
        self._changed(session_id)
        return True

    def dispatch_recovery_blocks_queue(self, session_id: str) -> bool:
        """Return whether a durable owner prevents automatic advancement."""

        return session_id in self._dispatch_recoveries

    def clear_dispatch_recovery(
        self,
        session_id: str,
        *,
        queue_entry_id: str,
        preparation_id: str,
    ) -> bool:
        """Clear only the exact hydrated queue owner."""

        current = self._dispatch_recoveries.get(session_id)
        if current is None or (
            current.queue_entry_id != queue_entry_id
            or current.preparation_id != preparation_id
        ):
            return False
        self._dispatch_recoveries.pop(session_id, None)
        self._changed(session_id)
        return True

    async def settle_dispatch_recovery_and_drain(
        self,
        session_id: str,
        *,
        queue_entry_id: str,
        preparation_id: str,
        terminal_status: ConsoleRunStatus,
    ) -> PromptQueueMutationResult:
        """Release one settled owner and advance later work at most once."""

        key = (session_id, queue_entry_id, preparation_id)
        snapshot = self.registry.snapshot(session_id)
        if key in self._settled_dispatch_recoveries:
            return PromptQueueMutationResult(QueueMutationStatus.UNCHANGED, snapshot)
        if not self.clear_dispatch_recovery(
            session_id,
            queue_entry_id=queue_entry_id,
            preparation_id=preparation_id,
        ):
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                snapshot,
                detail="Dispatch recovery queue owner changed.",
            )
        self._settled_dispatch_recoveries[key] = None
        while len(self._settled_dispatch_recoveries) > 256:
            self._settled_dispatch_recoveries.popitem(last=False)
        snapshot = self.registry.snapshot(session_id)
        if snapshot.total_count == 0:
            return PromptQueueMutationResult(QueueMutationStatus.UNCHANGED, snapshot)
        resumed = self.resume(session_id)
        # Same guard as resume_and_drain: a context change while the response
        # was pending makes resume() re-pause as CONTEXT_CHANGED (APPLIED, no
        # chain). Stop at that review; its detail carries the notice for the
        # Retry or Discard press that settled the owner (TASK-33621.19).
        if not resumed.applied or resumed.snapshot.mode is PromptQueueMode.PAUSED:
            return resumed
        self._chains[session_id].quiet = False  # The settled turn is still news.
        await self._drain_waiting(session_id, terminal_status)
        return resumed

    def pending_continuation_stop_available(self, session_id: str) -> bool:
        """Read exact unsealed pending ownership without changing admission."""
        chain = self._chains.get(session_id)
        return bool(
            chain is not None
            and not chain.accepted_live_turn
            and not self._shutting_down
            and session_id not in self._sealed_continuations
            and (
                chain.request is not None
                and chain.pending_stop_key is not None
                and chain.pending_stop_key[0] == chain.request.turn_id
                or chain.current_entry_id in self._machine_entries
            )
        )

    def stop_pending_continuation(self, session_id: str) -> bool:
        """Seal this turn's pending Stop proposal or claimed machine preparation."""
        if not self.pending_continuation_stop_available(session_id):
            return False
        self.pause_for_stop(session_id)
        return True

    def continuation_cancelled(self, session_id: str) -> bool:
        """Carry a precommit Stop into the accepted turn's normal cancellation owner."""
        chain = self._chains.get(session_id)
        return bool(
            chain is not None
            and chain.continuation is not None
            and session_id in self._sealed_continuations
        )

    def pause_for_stop(self, session_id: str) -> PromptQueueMutationResult:
        """Release a chain reservation as soon as Stop targets its live turn."""

        self._sealed_continuations.add(session_id)
        self._invalidate_machine_admission(session_id)
        if self.has_delegations:
            self.delegations.stop(session_id)
        snapshot = self.registry.snapshot(session_id)
        if snapshot.total_count == 0:
            self._changed(session_id)
            return PromptQueueMutationResult(QueueMutationStatus.UNCHANGED, snapshot)
        result = self.registry.pause(
            session_id,
            reason=PromptQueuePauseReason.STOPPED,
            expected_revision=snapshot.revision,
        )
        if result.status in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            self._changed(session_id)
        return result

    def admit(
        self,
        session_id: str,
        *,
        text: str,
        expected_revision: int,
        custody_request: ConsoleTurnCustodyRequest | None = None,
        target_display_name: str = "",
    ) -> PromptQueueMutationResult:
        """Admit text only behind an accepted turn or an existing queue."""
        if self._maintenance_paused:
            return self._maintenance_refusal(session_id)

        if (
            custody_request is None or custody_request.input_origin != "command"
        ) and self._has_staged_rider(session_id):
            snapshot = self.registry.snapshot(session_id)
            return PromptQueueMutationResult(
                status=QueueMutationStatus.INVALID,
                snapshot=snapshot,
                detail="Remove attachments or staged evidence before queueing.",
            )
        result = self.registry.admit(
            session_id,
            text=text,
            expected_revision=expected_revision,
            custody_request=custody_request,
            _target_display_name=target_display_name,
        )
        if result.applied:
            self._invalidate_machine_admission(session_id)
            self._changed(session_id)
        return result

    def set_target(
        self,
        session_id: str,
        *,
        entry_id: str,
        definition_id: str | None,
        display_name: str,
        expected_revision: int,
    ) -> PromptQueueMutationResult:
        """Retarget only an entry outside the coordinator's machine custody."""
        if self._maintenance_paused:
            return self._maintenance_refusal(session_id)
        if entry_id in self._machine_entries:
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID, self.registry.snapshot(session_id)
            )
        if self.delegations.blocked_send(session_id, entry_id):
            # Continue would still send it to Main.
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                self.registry.snapshot(session_id),
                detail="This prompt's send to Main is unfinished. Finish or cancel it first.",
            )
        result = self.registry.set_target(
            session_id,
            entry_id=entry_id,
            definition_id=definition_id,
            display_name=display_name,
            expected_revision=expected_revision,
        )
        if result.applied:
            self._changed(session_id)
        return result

    def can_delegate(self, session_id: str, entry_id: str) -> bool:
        """Check provenance in the live queue, independent of presentation."""
        prompt = self.registry.claimed_or_waiting_prompt(session_id, entry_id)
        return bool(
            prompt is not None
            and prompt.entry_source == "user"
            and entry_id not in self._machine_entries
        )

    def request_pause_after_turn(
        self, session_id: str, *, expected_revision: int
    ) -> PromptQueueMutationResult:
        """Request a pause and refresh the immutable activity cache."""

        snapshot = self.registry.snapshot(session_id)
        if (
            snapshot.mode is PromptQueueMode.DRAINING
            and snapshot.waiting_count
            and not snapshot.claimed_count
            and snapshot.reservation is not PromptQueueReservation.HELD
        ):
            # Waiting for a slot: there is no turn to pause after.
            result = self.registry.pause(
                session_id,
                reason=PromptQueuePauseReason.MANUAL,
                expected_revision=expected_revision,
            )
        else:
            result = self.registry.request_pause_after_turn(
                session_id, expected_revision=expected_revision
            )
        if result.applied:
            self._changed(session_id)
        return result

    def keep_draining(
        self, session_id: str, *, expected_revision: int
    ) -> PromptQueueMutationResult:
        """Cancel pause-after-turn and refresh the activity cache."""
        if self._maintenance_paused:
            return self._maintenance_refusal(session_id)

        result = self.registry.keep_draining(
            session_id, expected_revision=expected_revision
        )
        if result.applied:
            self._changed(session_id)
        return result

    async def run_prompt_chain(
        self,
        session_id: str,
        initial_turn: Callable[[], Awaitable["ConsoleSubmitResult"]],
    ) -> "ConsoleSubmitResult":
        """Run one manual turn and sequentially drain accepted queued turns."""
        if self._maintenance_paused:
            from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult

            return ConsoleSubmitResult(
                False, False, "Console generation is paused for backup maintenance."
            )
        if self.in_agent_review(session_id):
            # A turn now would move the chat on before the agent's row is saved.
            from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult

            return ConsoleSubmitResult(False, False, UNFINISHED_AGENT_REFUSAL)

        if session_id in self._chains or (
            self.has_delegations and self.delegations.waiting(session_id)
        ):
            return await initial_turn()  # Older queued work refuses it or runs it.
        self._sealed_continuations.discard(session_id)
        self._chains[session_id] = _PromptChain()
        self._changed(session_id)
        try:
            result = await initial_turn()
            await self._after_turn(session_id, result)
            return result
        except BaseException:
            if session_id in self._chains:
                self._pause_after_exception(session_id)
            raise
        finally:
            chain = self._chains.get(session_id)
            if chain is not None and not chain.accepted_live_turn:
                snapshot = self.registry.snapshot(session_id)
                if snapshot.expected_context_epoch is None:
                    self._chains.pop(session_id, None)
                    self._changed(session_id)

    def turn_accepted(
        self,
        session_id: str,
        *,
        origin: ConsoleSubmissionOrigin,
        context_epoch: int,
        entry_id: str | None = None,
        preparation_id: str | None = None,
        defer_queued_settlement: bool = False,
    ) -> None:
        """Commit the accepted boundary and settle a queued claim exactly once."""

        if origin in {
            ConsoleSubmissionOrigin.AGENT_WAKE,
            ConsoleSubmissionOrigin.GOAL_ITERATION,
            ConsoleSubmissionOrigin.AGENT_CHAT_START,
            # TASK-34100.28: a setup probe neither owns nor advances a queue.
            ConsoleSubmissionOrigin.SETUP_PROBE,
        }:
            return
        chain = self._chains.get(session_id)
        if chain is None:
            if origin is ConsoleSubmissionOrigin.MANUAL:
                return
            if origin is ConsoleSubmissionOrigin.AGENT_WAKE and entry_id is None:
                # A wake was never queued, so there is no claim to settle and
                # no chain to require. It reaches here after `leave_console`
                # tombstoned this visit's chains; that method's own owner
                # ruling keeps an in-flight wake running headless, and raising
                # refused it instead -- re-creating the "only completes if you
                # stay" gap task-15860 closed.
                #
                # Deliberately scoped to AGENT_WAKE rather than "any
                # non-MANUAL origin": a QUEUED acceptance that arrives with no
                # chain AND no entry id is a real accounting bug, and must
                # keep failing loudly.
                return
            raise RuntimeError("accepted queued chain is unavailable")
        if origin is ConsoleSubmissionOrigin.MANUAL:
            snapshot = self.registry.snapshot(session_id)
            result = self.registry.begin_chain(
                session_id,
                context_epoch=context_epoch,
                expected_revision=snapshot.revision,
            )
            if result.status not in {
                QueueMutationStatus.APPLIED,
                QueueMutationStatus.UNCHANGED,
            }:
                raise RuntimeError("manual turn could not establish its queue chain")
        else:
            if entry_id is None or chain.current_entry_id != entry_id:
                raise RuntimeError("queued acceptance did not match the claimed entry")
            if not defer_queued_settlement:
                self._settle_queued_claim(session_id, entry_id)
        chain.accepted_live_turn = True
        if preparation_id:
            chain.logical_outcome_id = f"queue-chain:{preparation_id}"
        self._changed(session_id)

    def acknowledge_durable_acceptance(
        self,
        session_id: str,
        *,
        entry_id: str,
        preparation_id: str,
        context_epoch: int,
    ) -> bool:
        """Acknowledge one exact committed queue claim independently of a chain."""

        chain = self._chains.get(session_id)
        if chain is not None and chain.current_entry_id not in {None, entry_id}:
            return False
        # TASK-33621.19: the ordinary durable post-commit path acknowledges
        # EVERY queued turn while its live chain is still draining. That
        # chain advances the queue after the turn ends, so only a detached
        # acknowledgement (no exact live owner) may pause later work.
        snapshot = self.registry.snapshot(session_id)
        live_owner = (
            chain is not None
            and chain.current_entry_id == entry_id
            and snapshot.mode is PromptQueueMode.DRAINING
            and snapshot.reservation is PromptQueueReservation.HELD
            and snapshot.expected_context_epoch == context_epoch
            and self._context_epoch(session_id) == context_epoch
        )
        result = self.registry.settle_durable_acceptance(
            session_id,
            entry_id=entry_id,
            preparation_id=preparation_id,
            live_chain_owns_claim=live_owner,
        )
        if result.status not in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            return False
        if session_id in self._dispatch_recoveries:
            snapshot = self.registry.snapshot(session_id)
            if snapshot.total_count and snapshot.mode is not PromptQueueMode.PAUSED:
                paused = self.registry.pause(
                    session_id,
                    reason=PromptQueuePauseReason.FAILED,
                    expected_revision=snapshot.revision,
                )
                if paused.status not in {
                    QueueMutationStatus.APPLIED,
                    QueueMutationStatus.UNCHANGED,
                }:
                    return False
        if chain is not None:
            chain.accepted_live_turn = True
            chain.logical_outcome_id = f"queue-chain:{preparation_id}"
            # The live owner keeps ``current_entry_id`` exactly as the
            # ephemeral ``turn_accepted`` path does: its own post-turn step
            # (the drain loop, or ``finish_recovered_entry`` for a reclaimed
            # preparation) must still recognise this turn to advance or
            # finish the chain. Clearing it here left a reclaimed durable
            # entry's chain DRAINING/HELD with nothing to drive it.
            self._changed(session_id)
        if result.status is QueueMutationStatus.APPLIED:
            callback = self.on_queued_accepted
            if callback is not None:
                callback(ConsoleQueuedAcceptanceEvent(session_id, entry_id))
        return True

    def bind_claimed_preparation(
        self,
        session_id: str,
        *,
        entry_id: str,
        preparation_id: str,
    ) -> bool:
        """Bind the exact current claim to its precommit recovery owner."""

        chain = self._chains.get(session_id)
        if chain is None or chain.current_entry_id != entry_id:
            return False
        result = self.registry.bind_claimed_preparation(
            session_id,
            entry_id=entry_id,
            preparation_id=preparation_id,
        )
        return result.status in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }

    def retain_durable_acceptance(self, session_id: str) -> None:
        """Fence a committed queued claim from returning to pending.

        Task 14 uses this only after SQLite has committed the durable owner and
        a later publication effect failed.  Recovery presentation belongs to
        Task 15; this narrow fence merely keeps the queue boundary truthful.
        """

        chain = self._chains.get(session_id)
        if chain is None:
            return
        chain.accepted_live_turn = True
        self._changed(session_id)

    async def _after_turn(self, session_id: str, result: "ConsoleSubmitResult") -> None:
        chain = self._chains.get(session_id)
        if chain is None:
            return
        current_entry_id = chain.current_entry_id
        accepted = chain.accepted_live_turn
        chain.accepted_live_turn = False
        status = self._terminal_status(session_id, result)
        chain.last_terminal_status = status
        self._changed(session_id)

        if not accepted:
            if current_entry_id is not None:
                self._return_claim(
                    session_id,
                    current_entry_id,
                    PromptQueuePauseReason.DISPATCH_REFUSED,
                )
            return
        if current_entry_id is not None:
            snapshot = self.registry.snapshot(session_id)
            if snapshot.claimed_count:
                self._settle_queued_claim(session_id, current_entry_id)
        chain.current_entry_id = None
        if status not in self._SUCCESS:
            chain.hook_cancel_event = None
            reason = (
                PromptQueuePauseReason.STOPPED
                if status is ConsoleRunStatus.STOPPED
                else PromptQueuePauseReason.FAILED
            )
            self._pause_or_finish(session_id, reason, status)
            return

        await self._stop_then_enqueue(session_id)
        await self._drain_waiting(session_id, status)

    def _settle_queued_claim(self, session_id: str, entry_id: str) -> None:
        """Acknowledge one exact claimed entry and emit its acceptance event."""

        snapshot = self.registry.snapshot(session_id)
        settled = self.registry.settle_claim(
            session_id,
            entry_id=entry_id,
            expected_revision=snapshot.revision,
        )
        if not settled.applied:
            raise RuntimeError("queued acceptance could not settle its claim")
        callback = self.on_queued_accepted
        if callback is not None:
            callback(ConsoleQueuedAcceptanceEvent(session_id, entry_id))

    async def _drain_waiting(self, session_id: str, status: ConsoleRunStatus) -> None:
        """Claim and submit FIFO entries until the chain empties or pauses."""

        chain = self._chains[session_id]
        stop_checked: int | None = None
        while not self._shutting_down:
            snapshot = self.registry.snapshot(session_id)
            if snapshot.mode is PromptQueueMode.PAUSED:
                # Paused while this drain waited; that pause keeps its reason.
                self._finish_visible_terminal(session_id, status)
                return
            if snapshot.mode is PromptQueueMode.PAUSE_AFTER_TURN:
                self._pause_or_finish(
                    session_id, PromptQueuePauseReason.MANUAL, status
                )
                return
            if self._maintenance_paused:
                if snapshot.waiting_count and snapshot.mode is PromptQueueMode.DRAINING:
                    paused = self.registry.pause(
                        session_id, reason=PromptQueuePauseReason.MANUAL,
                        expected_revision=snapshot.revision,
                    )
                    if paused.applied:
                        self._maintenance_suspended[session_id] = paused.snapshot.revision
                elif not snapshot.waiting_count:
                    self.registry.finalize_empty_chain(
                        session_id, expected_revision=snapshot.revision,
                    )
                self._finish_visible_terminal(session_id, status)
                return
            if self._context_epoch(session_id) != snapshot.expected_context_epoch:
                if snapshot.total_count:
                    self.registry.pause(
                        session_id,
                        reason=PromptQueuePauseReason.CONTEXT_CHANGED,
                        expected_revision=snapshot.revision,
                    )
                    self._finish_visible_terminal(session_id, status)
                    return
            if snapshot.waiting_count == 0:
                self.registry.finalize_empty_chain(
                    session_id,
                    expected_revision=snapshot.revision,
                )
                self._finish_visible_terminal(session_id, status)
                return
            # TASK-33620.1.1: during the emergency stop the chain pauses before
            # its next claim, so nothing is claimed, failed or dropped; it
            # drains again after Clear (``resume_after_emergency_stop``). The
            # read is an await, so the checks above run again after it.
            if stop_checked != snapshot.revision:
                if await self._emergency_stop_holds():
                    if self._shutting_down:
                        return
                    current = self.registry.snapshot(session_id)
                    if (
                        current.mode is PromptQueueMode.PAUSE_AFTER_TURN
                        or self._maintenance_paused
                        or self._context_epoch(session_id)
                        != current.expected_context_epoch
                        or current.waiting_count == 0
                    ):
                        continue
                    if current.mode is PromptQueueMode.PAUSED:
                        self._finish_visible_terminal(session_id, status)
                        return
                    paused = self.registry.pause(
                        session_id,
                        reason=PromptQueuePauseReason.EMERGENCY_STOP,
                        expected_revision=current.revision,
                    )
                    if not paused.applied:
                        self._pause_after_exception(session_id)
                        return
                    self._emergency_stop_paused.add(session_id)
                    self._finish_visible_terminal(session_id, status)
                    await self._resume_if_stop_cleared(session_id)
                    return
                stop_checked = snapshot.revision
                continue

            held = None
            if snapshot.reservation is not PromptQueueReservation.HELD:
                held = self.delegations.hold_head(session_id, snapshot)
            if held is not None:
                if held:
                    continue
                return
            claim_result = self.registry.claim_next(
                session_id,
                expected_revision=snapshot.revision,
            )
            if not claim_result.applied or claim_result.claim is None:
                self._pause_after_exception(session_id)
                return
            claim = claim_result.claim
            if claim.prompt.target_definition_id is not None:
                chain.current_entry_id = claim.prompt.entry_id
                chain.machine_entry_id = None
                chain.continuation = chain.machine_receipt = None
                chain.continuation_started = None
                self._changed(session_id)
                try:
                    goes_on = await self.delegations.dispatch(session_id, claim)
                except Exception:
                    self._pause_after_exception(session_id)
                    raise
                if goes_on:
                    continue
                return
            if self.has_delegations:
                self.delegations.forget_refusal(session_id)
            chain.quiet = False
            chain.current_entry_id = claim.prompt.entry_id
            chain.machine_entry_id = (
                claim.prompt.entry_id
                if claim.prompt.entry_id in self._machine_entries
                else None
            )
            if claim.prompt.entry_id not in self._machine_entries:
                chain.continuation = None
                chain.machine_receipt = None
                chain.continuation_started = None
            self._changed(session_id)
            if (
                claim.prompt.custody_request is None
                or claim.prompt.custody_request.input_origin != "command"
            ) and self._has_staged_rider(session_id):
                self._return_claim(
                    session_id,
                    claim.prompt.entry_id,
                    PromptQueuePauseReason.DISPATCH_REFUSED,
                )
                return
            authorization = QueueGenerationAuthorization(
                self, session_id, _key=_AUTHORIZATION_KEY
            )
            held_rollback = None
            try:
                queued_result = await self._submit_queued(
                    claim.prompt,
                    session_id=session_id,
                    entry_id=claim.prompt.entry_id,
                    authorization=authorization,
                )
            except BaseException:
                self._pause_after_exception(session_id)
                raise
            finally:
                chain.current_entry_id = None
                # TASK-33620.1.21: a held echo's rollback belongs to this claim.
                held_rollback, chain.held_rollback_epoch = (
                    chain.held_rollback_epoch,
                    None,
                )
            accepted = chain.accepted_live_turn
            chain.accepted_live_turn = False
            status = self._terminal_status(session_id, queued_result)
            chain.last_terminal_status = status
            self._changed(session_id)
            if not accepted:
                if claim.prompt.entry_id in self._machine_entries:
                    snapshot = self.registry.snapshot(session_id)
                    if snapshot.claimed_count:
                        self.registry.settle_claim(
                            session_id,
                            entry_id=claim.prompt.entry_id,
                            expected_revision=snapshot.revision,
                        )
                    rollback = chain.rollback_epoch
                    chain.rollback_epoch = None
                    snapshot = self.registry.snapshot(session_id)
                    if (
                        rollback is not None
                        and snapshot.expected_context_epoch == rollback[0]
                        and self._context_epoch(session_id) == rollback[1]
                    ):
                        self.registry.adopt_recovery_context_baseline(
                            session_id,
                            context_epoch=rollback[1],
                            expected_revision=snapshot.revision,
                        )
                    self._retire_machine_entry(claim.prompt.entry_id)
                    chain.continuation = None
                    chain.continuation_started = None
                    if session_id not in self._dispatch_recoveries:
                        continue
                # A stop that landed after the check above: the controller
                # refused the turn before acceptance. Back to the head, held.
                # Its handed-over echo rollback proves the stop refused it
                # (TASK-33620.1.21); otherwise read the stop.
                stop_refused = (
                    held_rollback is not None or await self._emergency_stop_holds()
                )
                self._return_claim(
                    session_id,
                    claim.prompt.entry_id,
                    PromptQueuePauseReason.EMERGENCY_STOP
                    if stop_refused
                    else PromptQueuePauseReason.DISPATCH_REFUSED,
                )
                if stop_refused:
                    self._emergency_stop_paused.add(session_id)
                    self._adopt_held_rollback(session_id, held_rollback)
                    await self._resume_if_stop_cleared(session_id)
                return
            self._retire_machine_entry(claim.prompt.entry_id)
            if status not in self._SUCCESS:
                reason = (
                    PromptQueuePauseReason.STOPPED
                    if status is ConsoleRunStatus.STOPPED
                    else PromptQueuePauseReason.FAILED
                )
                self._pause_or_finish(session_id, reason, status)
                return
            await self._stop_then_enqueue(session_id)

    async def _resume_if_stop_cleared(self, session_id: str) -> None:
        """Drain a chain the stop refused if the stop has cleared since.

        A Clear that lands while the claim is still out (the controller has
        refused it, the queue has not yet paused) runs before this chain is
        paused for the stop, so it cannot resume it; this does.
        """
        if await self._emergency_stop_holds():
            return
        self._emergency_stop_paused.discard(session_id)
        snapshot = self.registry.snapshot(session_id)
        if (
            snapshot.mode is PromptQueueMode.PAUSED
            and snapshot.pause_reason is PromptQueuePauseReason.EMERGENCY_STOP
        ):
            await self.resume_and_drain(session_id)

    def _adopt_held_rollback(self, session_id, rollback) -> None:
        """Adopt exactly the refused echo's epoch change (TASK-33620.1.21).

        Only when the queue still expects the epoch from before that removal.
        It adopts the epoch right after the removal, never the current one, so
        any later change (a real edit, even one made while this ran) leaves the
        conversation beyond it and the queue asking for review after Clear.
        """
        if rollback is None:
            return
        snapshot = self.registry.snapshot(session_id)
        if snapshot.expected_context_epoch == rollback[0]:
            adopted = self.registry.adopt_held_context_baseline(
                session_id,
                context_epoch=rollback[1],
                expected_revision=snapshot.revision,
            )
            if adopted.applied:
                self._changed(session_id)

    @staticmethod
    async def _emergency_stop_holds() -> bool:
        """Whether the emergency stop holds the next claim (read off the loop)."""
        from .console_automatic_submission import emergency_stop_turn_refusal

        return await emergency_stop_turn_refusal() is not None

    def _return_claim(
        self, session_id: str, entry_id: str, reason: PromptQueuePauseReason
    ) -> None:
        snapshot = self.registry.snapshot(session_id)
        if entry_id in self._machine_entries:
            if snapshot.claimed_count:
                self.registry.settle_claim(
                    session_id, entry_id=entry_id, expected_revision=snapshot.revision
                )
            self._retire_machine_entry(entry_id)
            self._pause_or_finish(session_id, reason, self._run_status(session_id))
            return
        result = self.registry.return_claim_to_head(
            session_id,
            entry_id=entry_id,
            reason=reason,
            expected_revision=snapshot.revision,
        )
        if result.status not in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.CLOSING,
            QueueMutationStatus.SHUTTING_DOWN,
        }:
            raise RuntimeError("claimed queue entry could not be restored")
        self._finish_visible_terminal(session_id, self._run_status(session_id))

    def _pause_or_finish(
        self,
        session_id: str,
        reason: PromptQueuePauseReason,
        status: ConsoleRunStatus,
    ) -> None:
        snapshot = self.registry.snapshot(session_id)
        if snapshot.total_count:
            self.registry.pause(
                session_id,
                reason=reason,
                expected_revision=snapshot.revision,
            )
        else:
            self.registry.finalize_empty_chain(
                session_id,
                expected_revision=snapshot.revision,
            )
        self._finish_visible_terminal(session_id, status)

    def _pause_after_exception(self, session_id: str) -> None:
        if self._shutting_down:
            return
        if self.has_delegations and self.delegations.launching(session_id):
            return  # Its agent may have started; the launch settles the claim.
        chain = self._chains.get(session_id)
        snapshot = self.registry.snapshot(session_id)
        if snapshot.claimed_count and chain and chain.current_entry_id:
            self._return_claim(
                session_id,
                chain.current_entry_id,
                PromptQueuePauseReason.DISPATCH_REFUSED,
            )
            return
        if snapshot.total_count:
            self.registry.pause(
                session_id,
                reason=PromptQueuePauseReason.FAILED,
                expected_revision=snapshot.revision,
            )
        elif snapshot.expected_context_epoch is not None:
            self.registry.finalize_empty_chain(
                session_id,
                expected_revision=snapshot.revision,
            )
        self._finish_visible_terminal(session_id, ConsoleRunStatus.FAILED)

    def _retire_machine_entry(self, entry_id: str | None) -> None:
        issued = self._machine_entries.pop(entry_id, None)
        self._shared_machine_receipts.pop(entry_id, None)
        if issued is not None and issued[1] is not None:
            issued[1].inherited_budgets.pop(issued[6], None)

    def _finish_visible_terminal(
        self, session_id: str, status: ConsoleRunStatus, *, quiet: bool = False
    ) -> None:
        chain = self._chains.get(session_id)
        quiet = quiet or (chain is not None and chain.quiet)
        logical_outcome_id = (
            chain.logical_outcome_id
            if chain is not None
            else self._recovered_logical_outcomes.get(session_id)
        )
        if chain is not None:
            chain.accepted_live_turn = False
            self._retire_machine_entry(chain.machine_entry_id)
        self._chains.pop(session_id, None)
        self._recovered_logical_outcomes.pop(session_id, None)
        self._changed(session_id)
        if quiet:
            self.retry_wakes()
            return
        callback = self.on_chain_terminal
        if callback is not None and status in self._TERMINAL:
            callback(session_id, status, logical_outcome_id)

    def resume(
        self, session_id: str, *, main_turn: bool = False
    ) -> PromptQueueMutationResult:
        """Reacquire a slot and resume a manually/dispatch-paused queue.

        Args:
            session_id: Session whose paused queue should resume.
            main_turn: Whether Main runs before the next entry, so a slot is
                needed even when that entry goes to an agent.

        Returns:
            The resume result, or a refusal. If the conversation context
            changed since the queue's baseline, the queue is re-paused as
            CONTEXT_CHANGED instead. That result is APPLIED (or UNCHANGED if
            it already was), its mode is still PAUSED, no chain is created,
            and ``detail`` carries ``CONTEXT_CHANGED_REVIEW_NOTICE`` for the
            Resume or Retry press that asked to run. A caller that drains
            must stop on a PAUSED result (TASK-33621.19).
        """
        if self._maintenance_paused:
            return self._maintenance_refusal(session_id)

        snapshot = self.registry.snapshot(session_id)
        if session_id in self._dispatch_recoveries or self.in_agent_review(session_id):
            return PromptQueueMutationResult(
                QueueMutationStatus.INVALID,
                snapshot,
                detail="Finish or discard the pending response first.",
            )
        if snapshot.mode is not PromptQueueMode.PAUSED:
            return PromptQueueMutationResult(QueueMutationStatus.INVALID, snapshot)
        if self._context_epoch(session_id) != snapshot.expected_context_epoch:
            result = self.registry.pause(
                session_id,
                reason=PromptQueuePauseReason.CONTEXT_CHANGED,
                expected_revision=snapshot.revision,
            )
            self._changed(session_id)
            if result.status in {
                QueueMutationStatus.APPLIED,
                QueueMutationStatus.UNCHANGED,
            }:
                return replace(result, detail=CONTEXT_CHANGED_REVIEW_NOTICE)
            return result
        named = not main_turn and self.registry.head_is_named(session_id)
        if not named:
            if not self._can_reacquire_slot(session_id):
                return PromptQueueMutationResult(
                    QueueMutationStatus.INVALID,
                    snapshot,
                    detail="All agent slots are currently in use.",
                )
            reserved = self.registry.reserve(
                session_id, expected_revision=snapshot.revision
            )
            if not reserved.applied:
                return reserved
            snapshot = reserved.snapshot
        resumed = self.registry.resume(
            session_id, expected_revision=snapshot.revision
        )
        if resumed.applied:
            self._begin_resumed_chain(session_id, quiet=named)
            self._changed(session_id)
        return resumed

    def _begin_resumed_chain(self, session_id: str, *, quiet: bool = True) -> None:
        self._chains[session_id] = _PromptChain(
            logical_outcome_id=self._recovered_logical_outcomes.get(session_id),
            quiet=quiet,
        )

    async def resume_and_drain(self, session_id: str) -> PromptQueueMutationResult:
        """Reacquire one slot and dispatch the next waiting entry."""

        if self.has_delegations:
            settled = await self.delegations.reconcile(session_id)
            if settled is not None:
                return settled
        resumed = self.resume(session_id)
        # A changed context epoch makes resume() re-pause as CONTEXT_CHANGED,
        # which the registry reports as APPLIED with no chain created. Drain
        # only a queue that actually resumed (TASK-33621.19).
        if not resumed.applied or resumed.snapshot.mode is PromptQueueMode.PAUSED:
            return resumed
        await self._drain_waiting(session_id, self._run_status(session_id))
        return resumed

    def reclaim_prepared_entry(
        self, session_id: str, entry_id: str, preparation_id: str
    ) -> QueueGenerationAuthorization | None:
        """Resume and reclaim the exact head entry owned by a paused preparation."""

        if self.registry.head_is_named(session_id):
            return None  # An agent's prompt is never Main's to send.
        resumed = self.resume(session_id)
        if not resumed.applied:
            return None
        claimed = self.registry.claim_next(
            session_id, expected_revision=resumed.snapshot.revision
        )
        if (
            not claimed.applied
            or claimed.claim is None
            or claimed.claim.prompt.entry_id != entry_id
        ):
            if claimed.claim is not None:
                self._return_claim(
                    session_id,
                    claimed.claim.prompt.entry_id,
                    PromptQueuePauseReason.DISPATCH_REFUSED,
                )
            return None
        chain = self._chains[session_id]
        chain.current_entry_id = entry_id
        if not self.bind_claimed_preparation(
            session_id,
            entry_id=entry_id,
            preparation_id=preparation_id,
        ):
            self._return_claim(
                session_id,
                entry_id,
                PromptQueuePauseReason.DISPATCH_REFUSED,
            )
            return None
        self._changed(session_id)
        return QueueGenerationAuthorization(self, session_id, _key=_AUTHORIZATION_KEY)

    async def finish_recovered_entry(
        self,
        session_id: str,
        entry_id: str,
        result: "ConsoleSubmitResult" | None,
    ) -> None:
        """Finish one exact reclaimed send without losing claim ownership."""

        chain = self._chains.get(session_id)
        if chain is None:
            return
        if chain.current_entry_id != entry_id:
            if result is None and chain.current_entry_id is None:
                self._pause_after_exception(session_id)
            return
        if result is None:
            self._pause_after_exception(session_id)
            return
        await self._after_turn(session_id, result)

    def recovered_entry_is_accepted(self, session_id: str, entry_id: str) -> bool:
        """Return whether the exact reclaimed entry crossed acceptance."""

        chain = self._chains.get(session_id)
        return bool(
            chain is not None
            and chain.current_entry_id == entry_id
            and chain.accepted_live_turn
        )

    async def recover_and_drain(
        self,
        session_id: str,
        recovery_turn: Callable[
            [QueueGenerationAuthorization], Awaitable["ConsoleSubmitResult"]
        ],
    ) -> PromptQueueMutationResult:
        """Run one typed failed/stopped recovery, adopt its epoch, then drain."""

        resumed = self.resume(session_id, main_turn=True)
        # Same guard as resume_and_drain: a CONTEXT_CHANGED re-pause is
        # APPLIED with no chain, so a recovery turn run now is refused, its
        # refusal is lost and the FAILED/STOPPED pause is written back -- a
        # Retry that silently did nothing. Stop at the review (TASK-33621.19).
        if not resumed.applied or resumed.snapshot.mode is PromptQueueMode.PAUSED:
            return resumed
        authorization = QueueGenerationAuthorization(
            self, session_id, _key=_AUTHORIZATION_KEY
        )
        try:
            result = await recovery_turn(authorization)
        except BaseException:
            self._pause_after_exception(session_id)
            raise
        status = self._terminal_status(session_id, result)
        if not result.accepted or status not in self._SUCCESS:
            reason = (
                PromptQueuePauseReason.STOPPED
                if status is ConsoleRunStatus.STOPPED
                else PromptQueuePauseReason.FAILED
            )
            self._pause_or_finish(session_id, reason, status)
            return resumed
        snapshot = self.registry.snapshot(session_id)
        adopted = self.registry.adopt_recovery_context_baseline(
            session_id,
            context_epoch=self._context_epoch(session_id),
            expected_revision=snapshot.revision,
        )
        if adopted.status not in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            self._pause_after_exception(session_id)
            return adopted
        await self._drain_waiting(session_id, status)
        return resumed

    async def use_current_context_and_resume(
        self,
        session_id: str,
        *,
        expected_revision: int,
        reviewed_context_epoch: int,
    ) -> PromptQueueMutationResult:
        """Adopt an explicitly reviewed epoch, then visibly reacquire a slot."""
        if self._maintenance_paused:
            return self._maintenance_refusal(session_id)

        snapshot = self.registry.snapshot(session_id)
        current_epoch = self._context_epoch(session_id)
        if (
            snapshot.revision != expected_revision
            or current_epoch != reviewed_context_epoch
        ):
            return PromptQueueMutationResult(
                QueueMutationStatus.STALE_REVISION, snapshot
            )
        adopted = self.registry.adopt_context_baseline(
            session_id,
            context_epoch=current_epoch,
            expected_revision=snapshot.revision,
        )
        if adopted.status not in {
            QueueMutationStatus.APPLIED,
            QueueMutationStatus.UNCHANGED,
        }:
            return adopted
        resumed = self.resume(session_id)
        if resumed.applied:
            await self._drain_waiting(session_id, self._run_status(session_id))
        return resumed

    def mark_closing(self, session_id: str) -> PromptQueueMutationResult:
        """Tombstone and release one chain before cancellation can resume it."""

        snapshot = self.registry.snapshot(session_id)
        result = self.registry.mark_closing(
            session_id, expected_revision=snapshot.revision
        )
        self._chains.pop(session_id, None)
        if self.has_delegations:
            self.delegations.close(session_id)
        self._changed(session_id)
        return result

    def remove_session(self, session_id: str) -> PromptQueueMutationResult:
        """Remove all process-memory queue state for a tombstoned session."""

        snapshot = self.registry.snapshot(session_id)
        result = self.registry.remove_session(
            session_id, expected_revision=snapshot.revision
        )
        self._chains.pop(session_id, None)
        self._queue_snapshots.pop(session_id, None)
        self.announced_recoveries.pop(session_id, None)
        self.known_recoveries.pop(session_id, None)
        if self.has_delegations:
            self.delegations.close(session_id)
        self._changed(session_id)
        return result

    def shutdown(self) -> None:
        """Tombstone every chain before controller task cancellation begins."""

        if self._shutting_down:
            return
        session_ids = tuple(self._chains)
        self._shutting_down = True
        self.registry.shutdown(
            expected_registry_revision=self.registry.registry_revision
        )
        self._chains.clear()
        self._queue_snapshots.clear()
        self.announced_recoveries.clear()
        self.known_recoveries.clear()
        if self.has_delegations:
            self.delegations.close_all()
        for session_id in session_ids:
            self._changed(session_id)

    def reopen(self) -> None:
        """Re-open admission after a per-visit tombstone (task-15860).

        ``shutdown()`` is a permanent latch: every admission, mutation and
        drain path returns early on ``_shutting_down`` and nothing ever
        clears it. That was correct while a Console screen owned the
        controller and every navigation away built a new one -- the latched
        coordinator died with the screen. With the runtime app-owned, the
        SAME coordinator serves every visit, so leaving Console once would
        have left the prompt queue permanently dead for the rest of the
        app's life.

        This resets the latch only. The chains, the queue snapshots and the
        registry's queued prompts stay cleared by the tombstone, which is
        the pre-existing (and AC#2-required) leaving-Console semantics --
        this call re-opens the door, it does not restore what was behind
        it. Called by ``ConsoleChatController.begin_visit()``, never by a
        disposed controller.
        """

        if not self._shutting_down:
            return
        self._shutting_down = False
        reopen = getattr(self.registry, "reopen", None)
        if callable(reopen):
            reopen()

    def publish_registry_change(self, session_id: str) -> None:
        """Publish a UI-owned registry mutation through the activity cache."""

        self._changed(session_id)

    def _changed(self, session_id: str) -> None:
        if session_id and not self._shutting_down:
            try:
                before = self._queue_snapshots.get(session_id)
                self._queue_snapshots[session_id] = self.registry.snapshot(session_id)
                if self.has_delegations:
                    self.delegations.queue_changed(session_id)
                if (
                    before is not None
                    and before.total_count
                    and not self.controls_generation(session_id)
                ):
                    self.retry_wakes()  # The user emptied the queue.
            except QueueThreadViolation:
                pass
        callback = self.on_activity_changed
        if callback is not None:
            callback(session_id)


_TERMINAL_PRIOR_STATUSES = frozenset(
    {
        ConsoleRunStatus.BLOCKED,
        ConsoleRunStatus.COMPLETED,
        ConsoleRunStatus.FAILED,
        ConsoleRunStatus.STOPPED,
    }
)


def _resolve_cli_setting_reader(
    reader: Callable[..., Any] | None, config_mod: Any
) -> Callable[..., Any]:
    """Follow patched ``config.get_cli_setting`` unless caller patched its own."""
    if reader is None:
        return config_mod.get_cli_setting
    if (
        getattr(reader, "__module__", "") == "tldw_chatbook.config"
        and config_mod.get_cli_setting is not reader
    ):
        return config_mod.get_cli_setting
    return reader


def target_is_headless(target: Any) -> bool:
    """Return whether ``target`` reports ``is_headless`` truthy."""
    if target is None:
        return False
    try:
        return bool(target.is_headless)
    except AttributeError:
        return False


def console_audio_enabled_fast(
    *,
    reader: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, object]:
    """Cheap pre-check for ``[console.audio_notifications] enabled``.

    Avoids importing ``tldw_chatbook.Chat.console_audio_notifications`` or
    ``tldw_chatbook.Utils.audio_notifications`` on the default disabled path
    (ADR-097 / ADR-383).
    """
    import tldw_chatbook.config as _config_mod

    source_env = os.environ if env is None else env
    raw_env = source_env.get("TLDW_CONSOLE_AUDIO_NOTIFICATIONS")
    if isinstance(raw_env, str):
        stripped = raw_env.strip()
        if stripped:
            if not coerce_bool_flag(stripped, False):
                return (False, None)
            cfg_reader = _resolve_cli_setting_reader(reader, _config_mod)
            try:
                return (True, cfg_reader("console", "audio_notifications", None))
            except Exception:  # noqa: BLE001 -- fail-safe config read
                return (True, None)

    cfg_reader = _resolve_cli_setting_reader(reader, _config_mod)
    try:
        raw_cfg = cfg_reader("console", "audio_notifications", None)
    except Exception:  # noqa: BLE001 -- opt-in feature fails closed on config error
        return (False, None)
    if isinstance(raw_cfg, Mapping):
        return (coerce_bool_flag(raw_cfg.get("enabled"), False), raw_cfg)
    return (False, raw_cfg)


def notify_terminal_audio_event(
    notify_fn: Any,
    session_id: str,
    status: ConsoleRunStatus,
    previous_status: ConsoleRunStatus | None,
) -> None:
    """Best-effort dispatch of ``run_finished`` / ``run_failed`` at non-terminal -> terminal."""
    if notify_fn is None or previous_status in _TERMINAL_PRIOR_STATUSES:
        return
    if status is ConsoleRunStatus.COMPLETED:
        audio_kind = "run_finished"
    elif status is ConsoleRunStatus.FAILED:
        audio_kind = "run_failed"
    else:
        return
    try:
        notify_fn(audio_kind, session_id)
    except Exception as exc:  # noqa: BLE001 -- audio notifications are best-effort
        logger.debug(
            "Console audio notification hook failed (kind={}, error={})",
            audio_kind,
            type(exc).__name__,
        )


@contextmanager
def known_recovery(controller: Any, session_id: str) -> Iterator[None]:
    """Announce no recovery for ``session_id`` inside this block (TASK-49402).

    A Library search and a compaction put the blocked state back when they
    end, and Discard restores its owner before it settles it. The user started
    each from the open chat, so its recovery is not news if they have left; a
    Retry or Discard that is then refused raises its own warning. Any new code
    that hands a blocked state back needs this too.
    """
    known = controller.prompt_queue_coordinator.known_recoveries
    known[session_id] = known.get(session_id, 0) + 1
    try:
        yield
    finally:
        remaining = known.get(session_id, 0) - 1
        if remaining > 0:
            known[session_id] = remaining
        else:
            known.pop(session_id, None)


def _recovery_announced(controller: Any, session_id: str) -> bool:
    """Whether the chat's unvisited marker already stands for this recovery."""
    recovery = controller.store.dispatch_recovery_for_session(session_id)
    return bool(
        recovery is not None
        and recovery.recovery_needed
        and controller.run_state_for(session_id).status is ConsoleRunStatus.BLOCKED
        and controller._unvisited_outcomes.get(session_id)
        is ConsoleRunMarker.FINISHED_FAILED
        and controller.prompt_queue_coordinator.announced_recoveries.get(session_id)
        == recovery.assistant_message_id
    )


def publish_background_recovery(
    controller: Any,
    session_id: str,
    status: ConsoleRunStatus,
) -> None:
    """Announce a chat that is not open and waits for Retry or Discard (TASK-49402).

    Called on every run-state change, because many exits block a chat for its
    recovery. It uses the failed turn's marker, toast and sound, once until the
    chat is opened. It adds no activity receipt: one would still say "Failed"
    after the response was recovered.
    """
    if (
        status is not ConsoleRunStatus.BLOCKED
        or session_id == (controller.store.active_session_id or "")
        or session_id in controller.prompt_queue_coordinator.known_recoveries
        or _setup_probe_in_flight(session_id)
    ):
        return
    recovery = controller.store.dispatch_recovery_for_session(session_id)
    if recovery is None or not recovery.recovery_needed:
        return
    # Another window is still writing the reply, or its card only explains.
    if recovery.held_elsewhere or not recovery.actions:
        return
    if _recovery_announced(controller, session_id):
        return
    controller._unvisited_outcomes[session_id] = ConsoleRunMarker.FINISHED_FAILED
    controller.prompt_queue_coordinator.announced_recoveries[session_id] = (
        recovery.assistant_message_id
    )
    if controller.notify_run_outcome is not None:
        try:
            controller.notify_run_outcome(session_id, status)
        except Exception as exc:  # noqa: BLE001 -- the recovery steps after it must run
            logger.warning(
                "Console recovery notice failed (error={})", type(exc).__name__
            )
    notify_terminal_audio_event(
        controller.notify_audio_event, session_id, ConsoleRunStatus.FAILED, None
    )


def publish_queue_chain_terminal(
    controller: Any,
    session_id: str,
    status: ConsoleRunStatus,
    logical_outcome_id: str | None,
) -> None:
    """Publish coalesced terminal markers, toasts, and audio cues at chain end."""
    if status not in {ConsoleRunStatus.COMPLETED, ConsoleRunStatus.FAILED}:
        return
    if not controller.activity_for(session_id).terminal_notification_eligible:
        return
    active_id = controller.store.active_session_id or ""
    if session_id != active_id and _recovery_announced(controller, session_id):
        return
    if (
        session_id != active_id or controller._interrupt_host.view_visible is False
    ) and logical_outcome_id:
        controller._publish_inactive_outcome(
            session_id=session_id,
            status=status,
            logical_outcome_id=logical_outcome_id,
            assistant_message_id=controller._ordinary_outcome_assistant_ids.get(
                session_id
            ),
        )
    if session_id != active_id:
        marker = (
            ConsoleRunMarker.FINISHED_OK
            if status is ConsoleRunStatus.COMPLETED
            else ConsoleRunMarker.FINISHED_FAILED
        )
        controller._unvisited_outcomes[session_id] = marker
        if controller.notify_run_outcome is not None:
            controller.notify_run_outcome(session_id, status)
    elif status is ConsoleRunStatus.FAILED and controller.notify_run_failure is not None:
        controller.notify_run_failure(controller.run_state_for(session_id).visible_copy)
    if controller.notify_audio_event is not None:
        audio_kind = (
            "run_finished"
            if status is ConsoleRunStatus.COMPLETED
            else "run_failed"
        )
        try:
            controller.notify_audio_event(audio_kind, session_id)
        except Exception as exc:  # noqa: BLE001 -- audio notifications are best-effort
            logger.debug(
                "Console audio notification hook failed (kind={}, error={})",
                audio_kind,
                type(exc).__name__,
            )
