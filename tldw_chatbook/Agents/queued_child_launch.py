"""Start the named child of one user-delegated queue entry.

There is no parent turn: the child joins the conversation's fleet with its own
task and named instructions only. The shared native tail
(``agent_native_execution._launch_prepared_child_result``) accepts through
:class:`QueuedAcceptance` where an ordinary spawn creates its run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

from .agent_models import (
    RUN_CANCELLED,
    RUN_ERROR,
    TERMINAL_RUN_STATUSES,
    AgentConfig,
    AgentDefinition,
    QueuedChildReceipt,
)
from .agent_routing import RoutingError
from .execution_capacity import CapacityRefused

if TYPE_CHECKING:
    from .agent_service import AgentService


@dataclass(frozen=True, slots=True)
class QueuedChildStart:
    """What one native attempt did. ``unconfirmed`` needs a receipt readback."""

    status: Literal[
        "accepted", "already_accepted", "capacity_wait", "refused", "unconfirmed"
    ]
    receipt: QueuedChildReceipt | None = None
    wait_reason: Literal["fleet", "runtime_child"] | None = None
    reason: str = ""


class QueuedAcceptance:
    """One attempt's passage through the native tail.

    ``attempt`` is the Console's process-local launch attempt. Only its
    ``identity``, ``store``, ``cancel`` event and writer evidence are used.
    """

    def __init__(
        self,
        service: AgentService,
        attempt: Any,
        on_drained: Callable[[], None] | None,
        still_current: Callable[[], bool],
    ) -> None:
        self.service = service
        self.attempt = attempt
        self.on_drained = on_drained
        self.still_current = still_current
        self.handle_id = ""
        self.receipt: QueuedChildReceipt | None = None
        self.stopped: QueuedChildStart | None = None

    def accept(self, child_kwargs: dict, handle_id: str) -> bool:
        """Commit the receipt and run. True only for the new receipt's winner."""
        from .agent_service import _safe_agent_task_summary

        attempt = self.attempt
        self.handle_id = handle_id
        current = self.still_current()
        if attempt.cancel.is_set() or not current:
            self.stopped = QueuedChildStart(
                "refused",
                reason="queued_launch_stopped"
                if attempt.cancel.is_set()
                else "queued_claim_changed",
            )
            return False
        fields = {
            key: child_kwargs.get(key)
            for key in (
                "agent_definition",
                "resolved_provider",
                "resolved_model",
                "resolved_base_url",
                "resolved_params_json",
                "fallback_targets_json",
            )
        }
        fields["task"] = _safe_agent_task_summary(child_kwargs["task"])
        fields["budget"] = asdict(child_kwargs["config"].budget)
        rolled_back: list[bool] = []
        try:
            receipt, created = attempt.store.accept_queued_child(
                **asdict(attempt.identity),
                run_fields=fields,
                on_rolled_back=lambda: rolled_back.append(True),
            )
        except Exception as exc:  # noqa: BLE001 - readback classifies the outcome
            logger.warning(
                "queued child acceptance raised error_type={}", type(exc).__name__
            )
            self.stopped = QueuedChildStart("unconfirmed")
            if not rolled_back:
                self._recover_commit()
            return False
        finally:
            attempt.writer_returned(rolled_back=bool(rolled_back))
        if not created:
            self.stopped = QueuedChildStart("already_accepted", receipt)
            return False
        self._own(receipt)
        return True

    def _own(self, receipt: QueuedChildReceipt) -> None:
        self.receipt = receipt
        self.service._queued_receipt = receipt
        self.service._work_chain_id = receipt.work_chain_id

    def _recover_commit(self) -> None:
        """Own a run this attempt committed, so its no-start can be settled."""
        try:
            receipt = self.attempt.store.read_queued_child_attempt(
                **asdict(self.attempt.identity)
            )
        except Exception:  # noqa: BLE001 - an unreadable outcome stays unproven
            return
        if receipt is not None:
            self._own(receipt)

    def settle_not_started(self) -> None:
        """Close a launch that has no worker, once, with the accepted receipt."""
        service = self.service
        status = RUN_CANCELLED if self.attempt.cancel.is_set() else RUN_ERROR
        if self.handle_id and service._fleet is not None:
            service._fleet.finish(
                self.handle_id, status, error="queued launch not started"
            )
            service._fleet_cancels.pop(self.handle_id, None)
            if self.receipt is None and (
                self.attempt.writer_rollback_observation()
                or self.stopped is not None
                and self.stopped.status != "unconfirmed"
            ):
                # The prompt is back in the queue: no failed agent to show.
                service._fleet.forget(self.handle_id)
        if self.receipt is not None:
            run_id = self.receipt.run_id
            service._set_terminal_status(run_id, status)
            if service._on_child_settled is not None:
                try:
                    service._on_child_settled(run_id, status)
                except Exception as exc:  # noqa: BLE001 - settlement is durable
                    logger.warning(
                        "queued settlement consumer raised error_type={}",
                        type(exc).__name__,
                    )
        self.drained()

    def drained(self) -> None:
        """Report that no native resource of this launch remains."""
        if self.on_drained is not None:
            self.on_drained()


def background_agents_enabled() -> bool:
    """Whether settings allow an agent that no main-model turn is waiting for."""
    from . import agent_service as agents

    max_live = agents.coerce_max_live_subagents(
        agents._setting(agents.MAX_LIVE_SUBAGENTS_KEY, agents.DEFAULT_MAX_LIVE_SUBAGENTS)
    )
    return max_live > 1 and agents._coerce_subagents_outlive_turn(
        agents._setting(
            agents.SUBAGENTS_OUTLIVE_TURN_KEY, agents.DEFAULT_SUBAGENTS_OUTLIVE_TURN
        )
    )


def launch_queued_child(
    service: AgentService,
    attempt: Any,
    *,
    task: str,
    definition: AgentDefinition,
    config: AgentConfig,
    api_endpoint: str,
    parent_raw_provider: str = "",
    continuation_durability: Literal["persistent", "ephemeral"] = "persistent",
    startup_instruction_snapshot: Any = None,
    on_drained: Callable[[], None] | None = None,
    still_current: Callable[[], bool] = lambda: True,
) -> QueuedChildStart:
    """Accept one queued entry and start its child on a dedicated service.

    Args:
        service: A service prepared for this launch only, holding the
            conversation's fleet coordinator.
        attempt: The registered launch attempt. Its cancel event becomes the
            child's own, so a Stop before the worker exists still reaches it.
        task: The user's queued text; nothing else from the chat is sent.
        definition: The named agent the user chose.
        config: The owning session's execution configuration.
        api_endpoint: The owning session's provider endpoint.
        parent_raw_provider: The session's raw provider identity, when it is a
            registry endpoint.
        continuation_durability: ``"ephemeral"`` for a Temporary Chat.
        startup_instruction_snapshot: Workspace instructions, when captured.
        on_drained: Called once when no native resource remains.
        still_current: Asked once, with capacity held and nothing written,
            whether the claim still authorizes this launch.

    Returns:
        The outcome. A refusal or capacity wait has written nothing.
    """
    from .agent_run_tools import resolve_native_target, run_child_start_hooks
    from .execution_capacity import WorkOrigin
    from .run_log import RunLogWriter

    acceptance = QueuedAcceptance(service, attempt, on_drained, still_current)

    def unwritten(status, **details) -> QueuedChildStart:
        attempt.writer_returned(rolled_back=True)
        acceptance.drained()
        return QueuedChildStart(status, **details)

    try:
        target, fallbacks, execution_provider = resolve_native_target(
            service,
            preset=definition,
            parent_provider=parent_raw_provider or api_endpoint,
            parent_config=config,
        )
    except RoutingError as exc:
        return unwritten("refused", reason=exc.code)
    try:
        owner = service.runtime_capacity.begin_execution(
            origin=WorkOrigin.MANUAL,
            conversation_id=attempt.identity.conversation_id,
            child=True,
        )
    except CapacityRefused as exc:
        if str(exc) == "child_capacity":
            return unwritten("capacity_wait", wait_reason="runtime_child")
        return unwritten("refused", reason=str(exc))

    failure = None
    try:
        fleet = service._fleet = service._injected_fleet_coordinator
        writer = service.run_log_writer = (
            service._injected_run_log_writer or RunLogWriter()
        )
        child_kwargs, _budget = service._compose_native_child(
            task,
            config=config,
            api_endpoint=api_endpoint,
            parent_raw_provider=parent_raw_provider,
            fleet=fleet,
            inline=False,
            started=service.clock(),
            resolved=definition,
            target=target,
            fallback_targets=fallbacks,
            child_execution_provider=execution_provider,
            allowed_tools=None,
            isolation=None,
            run_id=None,
            conversation_id=attempt.identity.conversation_id,
            continuation_durability=continuation_durability,
            chain_id=f"queued:{attempt.identity.entry_id}",
            writer=writer,
            spawn_step_index=None,
            child_sequence=1,
            startup_instruction_snapshot=startup_instruction_snapshot,
        )
        # The session's turn scope belongs to whatever Main is doing now.
        service._hooks_v2_parent_scope = None
        lifecycle = service._hooks_v2_lifecycle
        hooks_allow = lifecycle is None or run_child_start_hooks(
            service,
            child_kwargs,
            task,
            parent_scope=lifecycle.scope_id,
            run_id=attempt.identity.run_id,
            should_cancel=attempt.cancel.is_set,
            fleet_child=True,
        )
        if attempt.cancel.is_set() or not hooks_allow:
            service._finish_execution(owner)
            return unwritten(
                "refused",
                reason="queued_launch_stopped"
                if attempt.cancel.is_set()
                else "child_start_hook_refused",
            )
        child_kwargs["requested_run_id"] = attempt.identity.run_id
        child_kwargs["spawn_parent_event_id"] = None
        child_kwargs["queued_acceptance"] = acceptance
    except BaseException:
        service._finish_execution(owner)
        unwritten("refused")
        raise
    try:
        _handle, failure = service._launch_prepared_child(
            task,
            definition.name,
            child_kwargs,
            fleet=fleet,
            run_id=None,
            message_chain_id=None,
            hook_run=None,
            should_cancel=attempt.cancel.is_set,
            my_handle_ids=[],
            durable_handle_ids={},
            fleet_cancels=service._fleet_cancels,
            fleet_threads=service._fleet_threads,
            child_owner=owner,
            child_reservation=None,
            definition_wall_seconds=definition.max_wall_seconds,
            child_outlives_turn=True,
        )
    except Exception as exc:  # noqa: BLE001 - accepted work must still settle
        logger.warning("queued child launch raised error_type={}", type(exc).__name__)
        failure = exc
    if not acceptance.handle_id:
        if failure is None or isinstance(failure, Exception):
            return unwritten("refused", reason="queued_launch_failed")
        return unwritten("capacity_wait", wait_reason="fleet")
    if attempt.writer_rollback_observation() is None:
        attempt.writer_returned(rolled_back=True)
    if acceptance.handle_id not in service._fleet_threads:
        acceptance.settle_not_started()
        return acceptance.stopped or QueuedChildStart(
            "accepted", acceptance.receipt, reason="queued_launch_not_started"
        )
    reason = ""
    if failure is not None:
        handle = fleet.get(acceptance.handle_id) if fleet is not None else None
        settled = handle is not None and handle.status in TERMINAL_RUN_STATUSES
        reason = "queued_launch_not_started" if settled else "queued_start_unproven"
    return QueuedChildStart("accepted", acceptance.receipt, reason=reason)
