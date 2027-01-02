"""Live automatic submission authority shared by wake, chat-start and goal owners."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from tldw_chatbook.Chat.console_chat_models import ConsoleSubmissionOrigin


def resolve_automatic_authorization(controller, origin, session_id, wake, goal):
    if origin is ConsoleSubmissionOrigin.WORKFLOW_PHASE:
        # Task 8 owns positive native dispatch; never fall through to wake/manual.
        raise PermissionError(
            "Workflow dispatch requires its runtime phase coordinator."
        )
    if origin is not ConsoleSubmissionOrigin.GOAL_ITERATION:
        return controller._fleet_wake, wake
    coordinator = getattr(controller, "_goal_coordinator", None)
    if coordinator is None or not coordinator.authorizes(goal, session_id):
        raise PermissionError("Goal turns require live coordinator authority.")
    return coordinator, goal


def automatic_source_conversation(
    controller,
    session_id,
    work_chain_id,
    *,
    wake_authorization,
    chat_start_authorization,
):
    """Resolve a live automatic owner; stored provenance grants no authority."""
    if getattr(
        controller, "_goal_coordinator", None
    ) is not None and controller._goal_coordinator.authorizes(
        wake_authorization, session_id
    ):
        goal = wake_authorization
        coordinator = getattr(controller, "_goal_coordinator", None)
        if (
            chat_start_authorization is not None
            or coordinator is None
            or not coordinator.authorizes(goal, session_id)
            or not goal.accepted
            or goal.work_chain_id != work_chain_id
        ):
            raise PermissionError("Automatic source requires live goal authority.")
        return goal.conversation_id
    if chat_start_authorization is not None:
        start = chat_start_authorization
        if (
            wake_authorization is not None
            or not controller._chat_start.authorizes(start, session_id)
            or not start.accepted
            or not start.receipted
            or start.bridge is not controller._agent_bridge
            or start.database is not getattr(controller._agent_bridge, "runs_db", None)
            or start.capacity_owner is not controller._fleet_wake
            or start.runtime_owner_id != controller._fleet_wake.runtime_owner_id
            or start.context.chain_id != work_chain_id
        ):
            raise PermissionError(
                "Automatic source requires live chat start authority."
            )
        return start.request.conversation_id
    if (
        not controller._fleet_wake.authorizes(wake_authorization, session_id)
        or not wake_authorization.accepted
        or wake_authorization.work_chain_id != work_chain_id
    ):
        raise PermissionError("Automatic source requires live wake authority.")
    return wake_authorization.conversation_id


def capture_execution_roots(
    controller,
    session_id,
    project_selection,
    project_authority_guard,
    remote_session_key,
):
    """Capture workspace authority, then apply the goal's frozen narrowing."""
    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

    from .console_chat_controller import capture_run_admitted_workspace_roots

    automatic = current_automatic_work()
    if automatic is not None and automatic.goal is not None:
        return automatic.goal.execution_roots(
            project_selection, project_authority_guard
        )

    run_admitted_roots = capture_run_admitted_workspace_roots(
        session=next(
            (item for item in controller.store.sessions() if item.id == session_id),
            None,
        ),
        registry=getattr(controller.app, "workspace_registry_service", None),
        project_selection=project_selection,
        project_authority_guard=project_authority_guard,
        remote_session_key=remote_session_key,
    )
    return run_admitted_roots, project_selection, project_authority_guard


def submission_scope(controller, origin, session_id):
    """Manual sends pause their goal and reset inherited automatic context."""
    from contextlib import contextmanager, nullcontext

    if origin is ConsoleSubmissionOrigin.WORKFLOW_PHASE:
        raise PermissionError(
            "Workflow dispatch requires its runtime phase coordinator."
        )

    from tldw_chatbook.Agents.automatic_work_runtime import manual_work_scope

    if not origin.automatic:
        goals = getattr(controller, "_goal_coordinator", None)
        target = next(
            (
                item
                for item in controller.store.sessions()
                if item.id == (session_id or controller.store.active_session_id)
            ),
            None,
        )
        if goals is not None and target is not None:
            goals.manual_send(target.persisted_conversation_id)

    @contextmanager
    def manual_submission():
        from tldw_chatbook.Agents.run_hooks import prompt_handoff

        with manual_work_scope(), prompt_handoff(controller):
            yield

    return (
        nullcontext()
        if origin
        in {
            ConsoleSubmissionOrigin.AGENT_WAKE,
            ConsoleSubmissionOrigin.GOAL_ITERATION,
            ConsoleSubmissionOrigin.AGENT_CHAT_START,
        }
        else manual_submission()
    )


def agent_conversation_id(controller, session_id):
    """Bind the session to its durable run-store conversation identity."""
    for session in controller.store.sessions():
        if session.id == session_id:
            conversation_id = session.persisted_conversation_id or session_id
            with controller._lifecycle_revision_lock:
                controller._lifecycle_session_by_conversation[str(conversation_id)] = (
                    session_id
                )
            return conversation_id
    return session_id


def hook_busy_sessions(
    controller,
    origin,
    session_id,
    queue_authorization,
    chat_start_authorization,
    recovery,
):
    """Exclude only this submission's proven held slot from hook preflight."""
    busy = controller._live_busy_session_ids()
    if (
        origin is ConsoleSubmissionOrigin.QUEUED
        and controller.prompt_queue_coordinator.reuses_claimed_slot(
            queue_authorization, session_id, recovery=recovery
        )
    ):
        # Claimed turns and authorized recovery reuse the queue's
        # held capacity instead of competing with themselves.
        busy = [identity for identity in busy if identity != session_id]
    if (
        origin is ConsoleSubmissionOrigin.AGENT_CHAT_START
        and controller._chat_start.authorizes(chat_start_authorization, session_id)
    ):
        busy = [identity for identity in busy if identity != session_id]
    if origin is ConsoleSubmissionOrigin.GOAL_ITERATION:
        from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work

        automatic = current_automatic_work()
        if (
            automatic is not None
            and automatic.goal is not None
            and automatic.goal._coordinator.authorizes(automatic.goal, session_id)
        ):
            busy = [identity for identity in busy if identity != session_id]
    return busy


def _begin_hook_submission(controller, session_id: str) -> None:
    """Publish the calling task's already-checked slot without yielding."""
    import asyncio

    from .console_chat_models import ConsoleRunState, ConsoleRunStatus

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.VALIDATING, "Initializing hooks."),
        session_id=session_id,
    )
    submissions = getattr(controller, "_hooks_v2_submissions", None)
    if submissions is None:
        submissions = controller._hooks_v2_submissions = {}
    submissions[asyncio.current_task()] = (None, None, session_id)


async def prepare_submission_hooks(
    controller,
    session,
    configuration,
    origin,
    queue_authorization=None,
    *,
    recovery=False,
    chat_start_authorization=None,
    hook_read=None,
):
    """Reuse the submission's existing hook scope and capacity reservation."""
    import asyncio

    from .console_chat_controller import ConsoleSubmitResult
    from .console_chat_models import (
        ConsoleRunState,
        ConsoleRunStatus,
    )

    session_id = session.id
    if origin is ConsoleSubmissionOrigin.SETUP_PROBE:
        # TASK-34100.28: a setup probe sends only its own profile, and runs no
        # hook preparation (SessionStart hooks could add model context).
        from .console_setup_probe_profile import is_probe_configuration

        if is_probe_configuration(configuration):
            return None
        return ConsoleSubmitResult(False, False, "A setup test needs its probe profile.")
    hook_runtime = getattr(controller, "_hooks_v2_runtime", None)
    if hook_runtime is not None:
        # Recheck the actual receipt before any capacity reuse, including Goal.
        from .console_received_turn import received_turn_claim_for

        bound_claim = received_turn_claim_for(controller.store, session_id)
        received = controller.store.received_turn_for_session(session_id)
        owns_received = controller._owns_received_turn(session_id)
        if (bound_claim is not None or received is not None) and not owns_received:
            return ConsoleSubmitResult(False, False, "A turn is already preparing.")
        # Recheck after awaited reference expansion; reserve without an await.
        busy = hook_busy_sessions(
            controller,
            origin,
            session_id,
            queue_authorization,
            chat_start_authorization,
            recovery,
        )
        if owns_received:
            busy = [identity for identity in busy if identity != session_id]
        if session_id in busy or len(busy) >= controller.max_parallel_runs:
            return ConsoleSubmitResult(False, False, "A run is already preparing.")
        _begin_hook_submission(controller, session_id)
        submissions = controller._hooks_v2_submissions
        shared = {"_hook_read": hook_read} if hook_read is not None else {}
        try:
            from .console_hook_preparation import submission_origin

            with submission_origin(controller, session, configuration, origin):
                lifecycle = await hook_runtime.prepare_hooks_v2(
                    session_id,
                    configuration=configuration,
                    reason="resume" if session.persisted_conversation_id else "startup",
                    initiator=(
                        "manual"
                        if origin is ConsoleSubmissionOrigin.MANUAL
                        else "scheduled"
                    ),
                    **shared,
                )
            if lifecycle is not None:
                scope = lifecycle.turn_scope or lifecycle.open_scope()
                lifecycle.turn_scope = scope
                submissions[asyncio.current_task()] = (lifecycle, scope, session_id)
                await lifecycle.wait(scope)
        except asyncio.CancelledError:
            controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STOPPED, "Initialization cancelled."),
                session_id=session_id,
            )
            raise
        except Exception as error:  # noqa: BLE001 -- hook boundary
            from .console_hook_preparation import HookCheckOwnerChanged

            copy = (
                _HOOK_ADMISSION_OWNER_CHANGED
                if isinstance(error, HookCheckOwnerChanged)
                else "Required hook initialization failed."
            )
            controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.BLOCKED, copy),
                session_id=session_id,
            )
            return ConsoleSubmitResult(False, False, copy)
    return None


async def emergency_stop_turn_refusal() -> str | None:
    """The stop's copy when it holds this manual turn, read off the UI loop.

    TASK-33620.1.12 / .18: the Console checks the stop before a Send, then
    the Send awaits its preparation before UserPromptSubmit hooks fire. A
    stop landing in that window must refuse the turn there, before any prompt
    hook or provider call runs (a prompt hook that fails open must never be
    what lets it through). Doubt holds, as for every other stop reader: a
    read whose worker thread fails holds the send too.
    """
    # ADR-097 boot ratchet: deferred off the boot path (loads on first use).
    from tldw_chatbook import emergency_stop

    try:
        state = await asyncio.to_thread(emergency_stop.current_emergency_stop)
    except Exception as exc:  # noqa: BLE001 -- doubt holds
        from loguru import logger

        logger.warning(
            "emergency-stop read for a send failed (error_type={}); holding the send",
            type(exc).__name__,
        )
        state = emergency_stop.stop_state_unavailable()
    return emergency_stop.held_copy(state) if state.active else None


class EmergencyStopHeld(PermissionError):
    """Automatic work the emergency stop refused to start (TASK-33620.1.1).

    ``copy`` is the stop's held copy (it may carry the reason the user typed),
    kept off ``args`` so error summaries never log it.
    """

    def __init__(self, copy: str) -> None:
        super().__init__("emergency_stop_held")
        self.copy = copy


async def refuse_during_emergency_stop() -> None:
    """Raise ``EmergencyStopHeld`` while the emergency stop holds new work.

    Raises:
        EmergencyStopHeld: The stop is active, or its state cannot be read.
    """
    held = await emergency_stop_turn_refusal()
    if held is not None:
        raise EmergencyStopHeld(held)


async def resume_after_emergency_stop(controller) -> None:
    """Continue the automatic turns the emergency stop held, once it is clear.

    TASK-33620.1.1, run by the Console when its view of the stop turns from
    held to clear. Queued prompts the stop paused drain again; a waiting wake
    is retried at once (it fires if it is still due). Goals and workflows the
    stop paused resume the way any paused one does.

    Args:
        controller: The Console chat controller.
    """
    coordinator = getattr(controller, "prompt_queue_coordinator", None)
    if coordinator is not None:
        await coordinator.resume_after_emergency_stop()
    wake = getattr(controller, "fleet_wake", None)
    if wake is not None:
        wake.retry_soon()


async def submission_hook_input(
    controller, draft, origin, provider_messages=()
) -> list[dict[str, Any]]:
    """Fire input under the exact task's existing scope and deliver its context."""
    hook_owner = getattr(controller, "_hooks_v2_submissions", {}).get(
        asyncio.current_task()
    )
    if hook_owner is None or hook_owner[0] is None:
        return []
    lifecycle, scope, session_key = hook_owner
    if origin is ConsoleSubmissionOrigin.MANUAL:
        from .console_hook_preparation import submission_origin

        session = controller.store._sessions[session_key]
        with submission_origin(controller, session, None, origin):
            await lifecycle.fire(
                lifecycle.event("UserPromptSubmit", data={"prompt": draft}), scope
            )
    await lifecycle.wait(scope)
    rows = lifecycle.context.blocks(scope, "model")
    from tldw_chatbook.Agents.agent_models import check_host_context

    messages = [*provider_messages, *rows]
    check_host_context(messages, strip=False)
    native = getattr(lifecycle.engine, "native_plugins", None)
    if native is not None:
        lifecycle.checkpoints.assert_continuation_dependencies(
            scope, required_handler_ids=native.requirements_for(None, None, messages)
        )
    return rows


async def legacy_submission_hook_input(controller, draft, session_id, hook_read=None):
    """Use the existing legacy engine and bounded prompt projection.

    ``hook_read`` is the submitting attempt's one full consent read
    (``ConsoleHookAttemptRead``). While it stands, the stock engine takes
    only "no UserPromptSubmit hook matches" from it (ADR-230 decision 3).
    When a hook matches, the engine selects it from a fresh read exactly
    as before: a stale target would be refused at its fresh
    ``launch_guard`` and block the Send, where a fresh selection omits a
    hook another process disabled since the shared read.
    """
    from tldw_chatbook.Agents.run_hooks import RunHooksEngine, truncate_hook_text

    hooks_engine = controller._run_hooks_engine()
    if hooks_engine is None:
        return None
    shared = {}
    if (
        hook_read is not None
        and type(hooks_engine) is RunHooksEngine
        # An instance-replaced fire keeps its original call shape.
        and "fire" not in vars(hooks_engine)
        and "fire_async" not in vars(hooks_engine)
    ):
        owner = controller._shared_hook_owner(session_id)
        authority = (
            hook_read.authority_for(owner, session_id)
            if owner is not None
            else None
        )
        if authority is not None:
            shared["authority_read"] = authority
    outcome = await hooks_engine.fire_async(
        "UserPromptSubmit",
        session_id=session_id,
        data={"prompt": truncate_hook_text(draft)},
        **shared,
    )
    if outcome is None or not (outcome.blocked or outcome.context):
        from tldw_chatbook.Agents.run_hooks import prompt_handed_off

        prompt_handed_off()
    return outcome


#: TASK-38751: the chat, runtime or permission owner moved during a hook
#: check (``HookCheckOwnerChanged``). Nothing is wrong with the hooks, so
#: this copy gives no hooks advice.
_HOOK_ADMISSION_OWNER_CHANGED = "Chat changed during the hook check; send again."
_HOOKS_UNAVAILABLE = "Hooks unavailable; review or disable hooks before sending."


def hook_admission_reason(controller) -> str | None:
    from tldw_chatbook.Agents.run_hooks import inspect_hooks_config
    from tldw_chatbook.config import read_hooks_config_snapshot

    try:
        from .console_hook_preparation import hook_preparation_source_for

        source = hook_preparation_source_for(controller)
        accessor = (
            source.accessor
            if isinstance(source, _HookAdmissionReadSource)
            else controller._hook_permissions_accessor
        )
        if accessor is not None:
            if isinstance(source, _HookAdmissionReadSource) and source.managed:
                # Preserve cold constructor/import affinity on this worker.
                with source.runtime._run_hooks_lock:
                    permissions = (
                        source.permissions
                        if source.permissions is not None
                        else accessor()
                    )
                    source.permissions = permissions
            else:
                permissions = accessor()
                if isinstance(source, _HookAdmissionReadSource):
                    source.permissions = permissions
            from tldw_chatbook.Agents.hook_permissions import HookPermissions

            if isinstance(source, _HookAdmissionReadSource) and isinstance(
                permissions, HookPermissions
            ):
                # ADR-230 decision 3: the same snapshot() read and reason,
                # also keeping the targets it published so a submission
                # can share this one read with its later preparation.
                read = permissions.authority_read()
                source.read = read
                if source.managed and read.snapshot.ready:
                    from .console_runtime import _prepare_legacy_hook_import

                    _prepare_legacy_hook_import(source.runtime)
                return read.snapshot.blocked_reason
            return permissions.snapshot().blocked_reason
        saved = read_hooks_config_snapshot()
        inventory = inspect_hooks_config(
            {"hooks": saved.section} if saved.section_present else {}
        )
        if not inventory.requires_authority:
            return None
        return "Hook review required; permission owner unavailable."
    except Exception:  # noqa: BLE001 -- unavailable authority must refuse admission
        return _HOOKS_UNAVAILABLE


def run_hooks_engine(controller):
    """Resolve the app-owned run-hooks engine for this send, or ``None``.

    Spec 2026-09-11 (Task 7): the submit path reaches the engine through
    the optional ``ensure_run_hooks`` accessor (the Task 5 bridge seam --
    a bound ``ConsoleRuntime.ensure_run_hooks``, or a test double).
    ``None`` -- no accessor wired, or no ``[hooks]`` configured -- means
    the fire site skips entirely; the accessor is consulted per send, so
    an engine built after the first-ever ``[hooks]`` entry appears is
    picked up without rebuilding this controller.
    """
    accessor = controller._ensure_run_hooks
    return accessor() if accessor is not None else None


def run_owned_chat_operation(controller, call, /, *args, **kwargs):
    """Retain the current chat boundary and include Goal-owned binding/run reads."""
    from contextlib import nullcontext

    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work
    from tldw_chatbook.DB.base_db import operation_owned_connection

    automatic = current_automatic_work()
    scope = (
        automatic.scope()
        if automatic is not None and automatic.goal is not None
        else nullcontext()
    )
    database = getattr(controller.store.persistence, "db", None)
    with scope, operation_owned_connection(database):
        return call(*args, **kwargs)


@dataclass(slots=True)
class _HookAdmissionReadSource:
    accessor: Any = field(repr=False)
    permissions: Any = field(repr=False)
    runtime: Any = field(default=None, repr=False)
    managed: bool = False
    read: Any = field(default=None, repr=False)


async def read_hook_admission(self) -> str | None:
    return (await read_hook_admission_result(self))[0]


async def read_hook_admission_result(self) -> tuple[str | None, Any]:
    """``hook_admission_reason()`` plus the full read it performed.

    Returns:
        The admission reason exactly as ``hook_admission_reason()`` returns
        it, and the stock callback's ``HookAuthorityRead`` (``None`` for a
        custom callback, a non-stock owner, the owner-less config path or
        any failure). The read grants nothing on its own; see
        ``_submission_hook_admission``.
    """
    from types import MethodType
    from .console_hook_preparation import (
        HookCheckOwnerChanged,
        hook_preparation_session_for,
        run_hook_preparation_read,
    )

    def same(left, right):
        return left is right or (
            isinstance(left, MethodType)
            and isinstance(right, MethodType)
            and left.__func__ is right.__func__
            and left.__self__ is right.__self__
        )

    try:
        session_id = hook_preparation_session_for(self)
        store, app = self.store, self.app
        session = (
            next((row for row in store.sessions() if row.id == session_id), None)
            if session_id is not None
            else None
        )
        identity = (
            getattr(session, "incarnation_id", None),
            getattr(session, "conversation_binding_revision", None),
            getattr(session, "ephemeral", None),
            getattr(session, "workspace_id", None),
        )
        accessor = self._hook_permissions_accessor
        callback = self._hook_admission_reason
        runtime = getattr(self, "_hooks_v2_runtime", None)
        runtime_store = getattr(runtime, "_chat_store", None)
        runtime_controller = getattr(runtime, "_chat_controller", None)
        permissions = None
        managed = False
        if runtime is not None:
            from .console_runtime import _HOOK_PERMISSION_ACCESSOR_ORIGINAL

            function, code = _HOOK_PERMISSION_ACCESSOR_ORIGINAL
            if (
                isinstance(accessor, MethodType)
                and accessor.__self__ is runtime
                and accessor.__func__ is function
                and function.__code__ is code
            ):
                managed = True
                permissions = runtime._hook_permissions
        source = _HookAdmissionReadSource(accessor, permissions, runtime, managed)

        def require_current():
            current = (
                next(
                    (row for row in store.sessions() if row.id == session_id), None
                )
                if session_id is not None
                else None
            )
            if (
                self._disposed
                or self.store is not store
                or self.app is not app
                or not same(self._hook_permissions_accessor, accessor)
                or not same(self._hook_admission_reason, callback)
                or current is not session
                or (
                    getattr(current, "incarnation_id", None),
                    getattr(current, "conversation_binding_revision", None),
                    getattr(current, "ephemeral", None),
                    getattr(current, "workspace_id", None),
                )
                != identity
                or (
                    runtime is not None
                    and (
                        getattr(self, "_hooks_v2_runtime", None) is not runtime
                        or not runtime.owns_session(
                            runtime_controller, runtime_store, session_id
                        )
                        or (
                            source.managed
                            and source.permissions is not None
                            and runtime._hook_permissions is not source.permissions
                        )
                    )
                )
            ):
                raise HookCheckOwnerChanged("Console hook admission owner changed.")

        observers = () if runtime is None else (runtime._preparation_reads,)
        reason = await run_hook_preparation_read(
            callback,
            creator=self,
            session_id=session_id,
            reads=self._preparation_reads,
            observers=observers,
            require_current=require_current,
            source=source,
        )
        return reason, source.read
    except HookCheckOwnerChanged:
        return _HOOK_ADMISSION_OWNER_CHANGED, None
    except Exception:
        # Keep the existing public reason-return contract; cancellation is
        # BaseException and escapes only after its real native read retires.
        return _HOOKS_UNAVAILABLE, None


def shared_hook_owner(self, session_id: str | None) -> Any:
    """The consent owner one attempt's shared read may stand in for.

    In memory only. Sharing (ADR-230 decision 3) is limited to the stock
    route: the runtime-managed owner behind the stock accessor, the stock
    admission method and worker callback, and a live, unfenced runtime
    bound to this controller and store. Anything else -- a custom callback
    or reader (ADR-230 decision 8), an unbuilt owner, a changed or fenced
    owner -- returns ``None`` and every consumer keeps its fresh read,
    which also reproduces that route's existing refusals.

    Args:
        session_id: The submitting session.

    Returns:
        The ``HookPermissions`` owner, or ``None``.
    """
    from .console_chat_controller import ConsoleChatController

    from types import MethodType

    runtime = getattr(self, "_hooks_v2_runtime", None)
    if session_id is None or runtime is None:
        return None
    from .console_runtime import _HOOK_PERMISSION_ACCESSOR_ORIGINAL

    function, code = _HOOK_PERMISSION_ACCESSOR_ORIGINAL
    accessor = self._hook_permissions_accessor
    admission = self.hook_admission_reason
    reader = self._hook_admission_reason
    if (
        self._disposed
        or not runtime.owns_session(self, self.store, session_id)
        or not (
            isinstance(accessor, MethodType)
            and accessor.__self__ is runtime
            and accessor.__func__ is function
            and function.__code__ is code
        )
        or not (
            isinstance(admission, MethodType)
            and admission.__self__ is self
            and admission.__func__ is ConsoleChatController.hook_admission_reason
        )
        or not (
            isinstance(reader, MethodType)
            and reader.__self__ is self
            and reader.__func__ is ConsoleChatController._hook_admission_reason
        )
    ):
        return None
    return runtime._hook_permissions


async def submission_hook_admission(
    self, session_id: str | None, shared: Any = None
) -> tuple[str | None, Any]:
    """Admit one submission attempt from at most one full hook read.

    ADR-230 decision 3: a Send attempt reads hook consent in full once
    before durable commit and passes that immutable read, as an argument,
    to its later pre-commit preparation (v2 hook preparation, legacy
    UserPromptSubmit selection). ``shared`` is that read when an earlier
    step of the same attempt (received-intent preparation) already made
    it; while it stands for this session and owner, it answers this
    admission without another read. Otherwise this admission performs the
    attempt's first full read and returns it for the later consumers.

    Neither path weakens a later gate: the final pre-dispatch admission is
    a fresh read, and every hook launch re-checks consent fresh in its own
    ``launch_guard``. The later consumers take only a "nothing to do"
    answer from the read (no UserPromptSubmit hook, no v2 hook to
    prepare); any hook to select or prepare is read fresh there.

    Args:
        session_id: The submitting session.
        shared: The attempt's earlier ``ConsoleHookAttemptRead``, if any.

    Returns:
        The admission refusal reason (``None`` admits) and the attempt's
        ``ConsoleHookAttemptRead`` for its later consumers, or ``None``
        when nothing may be shared.
    """
    from .console_chat_controller import ConsoleChatController

    from types import MethodType
    from .console_hook_preparation import ConsoleHookAttemptRead

    admission = self.hook_admission_reason
    if not (
        isinstance(admission, MethodType)
        and admission.__self__ is self
        and admission.__func__ is ConsoleChatController.hook_admission_reason
    ):
        # A supported custom callback keeps its zero-argument call.
        return await admission(), None
    owner = self._shared_hook_owner(session_id)
    authority = (
        shared.authority_for(owner, session_id)
        if owner is not None and isinstance(shared, ConsoleHookAttemptRead)
        else None
    )
    if authority is not None and owner.attempt_read_current(authority):
        # The attempt's earlier read was ready and nothing has moved it.
        return None, shared
    # The stock admission itself: same read, same reasons and refusals.
    reason, authority = await self._hook_admission_read()
    # A cold first read builds the owner; re-check the route after it.
    owner = self._shared_hook_owner(session_id)
    if (
        reason is not None
        or owner is None
        or authority is None
        or authority.owner is not owner
    ):
        return reason, None
    return reason, ConsoleHookAttemptRead(session_id, authority)


def settle_unsent_question(controller, shown_question, queue_entry_id, outcome) -> None:
    """Settle a question whose send ended without accepting or refusing it.

    Every exit of a send passes here. A question that is accepted, refused or
    removed by now is left alone, and so is one that waits on a card or whose
    commit still runs. Any other would be stuck: shown as sent, with no running
    send and nothing the user can press.

    Args:
        controller: The Console chat controller.
        shown_question: The session id, message id and attempt id of the question
            this send showed, and whether a card's button resumed the send. Empty
            when it showed none.
        queue_entry_id: The claimed queue entry, for a queued send.
        outcome: The result the send returned, or the exception that ended it.
    """
    from loguru import logger

    if not shown_question:
        return
    try:
        _settle_unsent_question(
            controller, *shown_question[0], queue_entry_id, outcome
        )
    except Exception as exc:  # never hide how the send itself ended
        logger.warning(f"Unsent question not settled: {type(exc).__name__}")


def _settle_unsent_question(
    controller, session_id, message_id, attempt_id, resumed, queue_entry_id, outcome
) -> None:
    from .console_chat_models import (
        FEEDBACK_ACTIVE_RUN_STATUSES,
        ConsoleRunState,
        ConsoleRunStatus,
    )
    from .console_message_actions import is_pending_echo
    from .console_turn_preparation import ConsoleTurnPreparationState

    store = controller.store
    try:
        question = store.get_message(message_id)
    except KeyError:  # taken back, deleted, or its chat was closed
        question = None
    preparation = store.preparation_for_session(session_id)
    owned = (
        preparation is not None and preparation.transient_user_message_id == message_id
    )
    # A stored question was answered by Continue while its own send was held: it
    # stays, but that send must still end. An accepted send cannot be cancelled.
    # A deleted question leaves its send behind.
    if question is None:
        unsettled = owned
    else:
        unsettled = is_pending_echo(question) or (
            owned and question.persisted_message_id is not None
        )
    if not unsettled:
        return
    if owned:
        if (
            preparation.state is ConsoleTurnPreparationState.PAUSED
            or preparation.attempt_id != attempt_id  # a newer attempt owns it
        ):
            return
        before = store.conversation_context_epoch(session_id)
        if resumed:  # TASK-59129: back to its card, or dropped
            controller._settle_refused_continuation(
                preparation.preparation_id, attempt_id
            )
        else:  # takes the question back, and returns its text to the composer
            controller._abandon_preparation(preparation.preparation_id)
        left = controller._preparation_by_id(preparation.preparation_id)
        if left is None:
            # Prompts queued behind a machine follow-up still run after it.
            controller.prompt_queue_coordinator.acknowledge_machine_rollback(
                session_id,
                queue_entry_id,
                before,
                store.conversation_context_epoch(session_id),
            )
        elif left.state is not ConsoleTurnPreparationState.PAUSED:
            return  # declined: a durable commit owns it and its question
    if not owned or left is None:
        controller._mark_transient_echo_blocked(message_id)
    if controller.run_state_for(session_id).status not in FEEDBACK_ACTIVE_RUN_STATUSES:
        return
    if isinstance(outcome, asyncio.CancelledError):
        state = ConsoleRunState(
            ConsoleRunStatus.STOPPED, "Send cancelled before acceptance."
        )
    elif isinstance(outcome, BaseException):
        state = ConsoleRunState.blocked(
            "The message was not sent. Retry or cancel it."
            if owned and left is not None  # back on its card
            else "The message was not sent. Try sending again."
        )
    else:
        state = ConsoleRunState.blocked(outcome.visible_copy)
    controller._set_run_state(state, session_id=session_id)


def refuse_stale_continuation(controller, session_id, shown_question, queue_entry_id):
    """Refuse a hook continuation that is no longer current.

    The question is settled first: removing it later would also remove the
    notice, which is added under it.

    Args:
        controller: The Console chat controller.
        session_id: The session whose continuation went stale.
        shown_question: As for ``settle_unsent_question``.
        queue_entry_id: The claimed queue entry.

    Returns:
        The blocked result.
    """
    from .console_chat_controller import ConsoleSubmitResult

    copy = "Hook continuation is no longer current."
    settle_unsent_question(
        controller, shown_question, queue_entry_id, ConsoleSubmitResult(False, False, copy)
    )
    return controller._block(session_id, copy)
