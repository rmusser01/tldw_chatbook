"""Agent replies on the existing Console owner; host bindings stay live across awaits."""

from __future__ import annotations

import functools
from contextlib import ExitStack
from importlib import import_module

from . import console_chat_controller as host
from .console_ordinary_tree import run_ordinary_preparation as prepare
from .console_provider_composition import (
    compose_turn_tools,
    frozen_workspace_kwargs,
    prepare_project_instructions,
    session_run_kwargs,
)
from .console_queued_wake import wake_failure_copy


def _keep_unsent_recovery_card(*args) -> None:
    """Lazy: the first-send warm-up must not import the Retry capture modules."""
    from .console_retry_capture import keep_unsent_recovery_card

    keep_unsent_recovery_card(*args)


def _with_reply_end(reply):
    """Give the reply ``_reply_end``: its callbacks run however the reply ends."""

    @functools.wraps(reply)
    async def wrapped(self, **kwargs):
        with ExitStack() as reply_end:
            return await reply(self, _reply_end=reply_end, **kwargs)

    return wrapped


@_with_reply_end
async def _run_agent_reply(
    self,
    *,
    request_project_instruction_binding: host.Callable[
        [str, tuple[host.Any, ...], host.ProjectInstructionBindingRecovery],
        host.Awaitable[tuple[bool, host.Any]],
    ],
    resolution: host.Any,
    provider_messages: list[dict[str, host.Any]],
    assistant_message_id: str,
    prepare_retry: bool,
    variant_mode: bool,
    skill_bindings: tuple[str, ...] = (),
    skill_bundle_block: str = "",
    citation_repair_session: host.ConsoleCitationRepairSession | None = None,
    stream_signals: host.ConsoleProviderStreamSignals | None = None,
    turn_context: host.ConsoleTurnExecutionContext | None = None,
    restore_provider_continuation: host.ProviderContinuationCheckpoint | None = None,
    restore_provider_target: host.ContinuationRestoreTarget | None = None,
    expand_provider_continuation: (
        host.Callable[[host.ProviderContinuationCheckpoint], list[dict]] | None
    ) = None,
    resume_provider_continuation: bool = False,
    restore_provider_message_version: int | None = None,
    continuation_sidecar: tuple[host.ProviderContinuationSidecar, ...] = (),
    continuation_history_target: host.ContinuationRestoreTarget | None = None,
    thinking_sidecar: tuple[host.ProviderThinkingSidecar, ...] = (),
    thinking_policy: host.ThinkingHistoryPolicy = "auto",
    preparation_id: str | None = None,
    generation_token: int | None = None,
    before_provider_dispatch: host.Callable[[], host.Awaitable[None]] | None = None,
    native_provider_dispatched: host.Callable[[], None] | None = None,
    response_prefill: str | None = None,
    capture_mode_override: host.ConsoleTraceCaptureMode | None = None,
    trace_request: host.PreparedConsoleRequest | None = None,
    propagate_trace_call_persistence_errors: bool = False,
    _generation_handoff: host._GenerationTokenHandoff | None = None,
    _remote_session_key: str | None = None,
    trusted_profile_user_message_id: str | None = None,
    work_origin: host.WorkOrigin,
    work_chain_id: str | None = None,
    wake_authorization: host.AgentWakeAuthorization | None = None,
    chat_start_authorization: host.AgentChatStartAuthorization | None = None,
    _reply_end: ExitStack,
) -> host.ConsoleSubmitResult:
    """Run the agent loop as the reply engine, streaming into the target row."""
    host.logger.info(
        "console agent reply start",
        assistant_message_id=assistant_message_id,
        variant_mode=variant_mode,
        prepare_retry=prepare_retry,
    )
    if _generation_handoff is None:
        raise RuntimeError("Agent generation handoff is required.")
    # Resolve the run's OWNING session FIRST (Task 3b): every write
    # below -- the per-session stream/cancel maps AND run state -- must
    # target it explicitly rather than whatever the user currently has
    # open (parallel-agents spec §2). Moved ahead of those writes
    # (previously ran after them, back when they were single shared
    # slots with no session to key by).
    try:
        session_id = self.store.session_id_for_message(assistant_message_id)
    except KeyError:
        return self._session_closed_result()
    # Capture before preparatory awaits or executor scheduling. A restored
    # native session can reuse its ID without setting this run's cancel event.
    progress_owner_id = self.store.progress_owner_id(session_id)
    if progress_owner_id is None:
        return self._session_closed_result(session_id=session_id)
    turn_context = self._require_complete_turn_execution_context(turn_context)
    if turn_context.session_id != session_id:
        raise ValueError("Console turn context does not own the assistant row.")
    workspace = frozen_workspace_kwargs(turn_context)

    def refuse_setup(message_id: str, owner_id: str, copy: str) -> host.ConsoleSubmitResult:
        # A recovery Retry refused here sent nothing: its card stays (TASK-33621.235).
        _keep_unsent_recovery_card(
            self, before_provider_dispatch, owner_id, message_id, copy
        )
        return self._refuse_turn_for_project_setup(message_id, owner_id, copy)

    scratch_snapshot = turn_context.scratch_space
    if scratch_snapshot is None:
        return self._block(session_id, "Private scratch space is unavailable.")
    if thinking_block := self._thinking_persistence_preflight(
        session_id=session_id, resolution=resolution,
        reasoning_prefill=turn_context.reasoning_prefill,
    ):
        return thinking_block
    scratch_lease = host.functools.partial(
        self._scratch_spaces.lease,
        scratch_snapshot,
    )
    session = next((s for s in self.store.sessions() if s.id == session_id), None)
    project_snapshot = turn_context.project_authority
    project_state = (
        host.ProjectInstructionControlState(
            project_instructions_enabled=project_snapshot.enabled,
            working_folder_binding_id=(project_snapshot.working_folder_binding_id),
            working_folder_locator_fingerprint=(
                project_snapshot.working_folder_locator_fingerprint
            ),
            project_instruction_notice_key=(
                project_snapshot.project_instruction_notice_key
            ),
        )
        if project_snapshot is not None
        else session.project_instruction_state
        if session is not None
        else host.ProjectInstructionControlState.legacy_disabled()
    )
    startup_candidate: host.StartupInstructionCandidate | None = None
    project_selection: host.ProjectInstructionBindingSelection | None = None
    confirm_project_dispatch = None
    project_authority_guard = None
    project_activation_callback = None
    if session is not None and project_state.project_instructions_enabled:
        try:
            registry = getattr(self.app, "workspace_registry_service", None)
        except Exception:
            registry = None
        try:
            if project_snapshot is not None:
                if project_snapshot.selected is None:
                    raise host.ProjectInstructionBindingRecovery("choose_binding")
                project_selection = host._project_selection_from_snapshot(
                    project_snapshot.selected
                )
            else:
                project_selection = host.resolve_project_instruction_binding(
                    session,
                    registry,
                    status_cache=host._app_remote_binding_status_cache(),
                )
        except host.ProjectInstructionBindingRecovery as exc:
            expected_setup_state = project_state
            if project_snapshot is not None:
                options = tuple(
                    host._project_selection_from_snapshot(item)
                    for item in project_snapshot.options
                )
            else:
                try:
                    options = host.list_project_instruction_bindings(
                        session,
                        registry,
                        status_cache=host._app_remote_binding_status_cache(),
                    )
                except host.ProjectInstructionBindingRecovery:
                    options = ()
            # An unselected session with no usable folder is a valid
            # scratch-only Chat/Workspace, not a project-instruction
            # setup failure. Keep the optional feature armed so a folder
            # added later can be selected, but do not block this send or
            # ask for one now. A previously selected folder still fails
            # closed and reaches recovery when it disappears or changes.
            if expected_setup_state.working_folder_binding_id is None and not options:
                project_selection = None
            else:
                if self._chat_start.is_accepted(session_id):
                    return refuse_setup(
                        assistant_message_id, session_id, "project_binding_required"
                    )
                available, decision = await request_project_instruction_binding(
                    session_id, options, exc
                )
                if not available:
                    return refuse_setup(
                        assistant_message_id, session_id, str(exc)
                    )
                action, binding_id = decision
                action, project_selection = (
                    host.commit_project_instruction_setup_decision(
                        store=self.store,
                        session_id=session_id,
                        registry=registry,
                        expected_state=expected_setup_state,
                        expected_options=options,
                        action=action,
                        binding_id=binding_id,
                    )
                )
                if action == "disable":
                    self._clear_project_instruction_delivery(session_id)
                    return refuse_setup(
                        assistant_message_id,
                        session_id,
                        "project_instructions_disabled",
                    )
                if action != "select" or project_selection is None:
                    self._clear_project_instruction_delivery(session_id)
                    return refuse_setup(
                        assistant_message_id, session_id, str(exc)
                    )
        if project_selection is not None:
            state = project_state
            if state.working_folder_binding_id is None:
                state = host.ProjectInstructionControlState(
                    project_instructions_enabled=True,
                    working_folder_binding_id=(project_selection.binding.binding_id),
                    working_folder_locator_fingerprint=(
                        project_selection.locator_fingerprint
                    ),
                    project_instruction_notice_key=None,
                )
                # task-33081: both steps write SQLite / scan the binding
                # root -- they must not run on the UI event loop that
                # owns this coroutine (the resolve-time preview twin
                # already runs them via asyncio.to_thread).
                await host.asyncio.to_thread(
                    self.store.set_session_project_instruction_state,
                    session_id,
                    state,
                )
            (
                startup_candidate,
                project_activation_callback,
                project_authority_guard,
                confirm_project_dispatch,
            ) = await prepare_project_instructions(
                self,
                session_id=session_id,
                registry=registry,
                project_selection=project_selection,
                state=state,
                resolution=resolution,
                turn_context=turn_context,
                remote_session_key=_remote_session_key,
            )

    self._active_assistant_message_ids[session_id] = assistant_message_id
    self._active_stream_tasks[session_id] = host.asyncio.current_task()
    self._stop_requested = False
    self._mcp_provider = None
    # A fresh per-run Event, captured by `should_cancel` below by
    # closure (not read off `self` each time) -- see
    # `_active_cancel_events`'s docstring for why this, rather than
    # `_stop_requested` alone, is what makes a still-running bridge
    # thread observe a Stop correctly (task-227).
    cancel_event = host.threading.Event()
    self._active_cancel_events[session_id] = cancel_event
    self.prompt_queue_coordinator.bind_hook_parent_cancellation(
        session_id, assistant_message_id, cancel_event
    )
    self._set_run_state(
        host.ConsoleRunState(host.ConsoleRunStatus.STREAMING, "Agent running."),
        session_id=session_id,
    )

    # Split the leading session system message off the payload; the
    # agent config carries it (composed with the operating prompt).
    session_system_prompt = ""
    agent_messages = list(provider_messages)
    if (
        agent_messages
        and agent_messages[0].get("role") == host.ConsoleMessageRole.SYSTEM.value
    ):
        session_system_prompt = str(agent_messages[0].get("content", ""))
        agent_messages = agent_messages[1:]

    conversation_id = self._agent_conversation_id(session_id)
    work_conversation_id = conversation_id
    if work_origin is host.WorkOrigin.AUTOMATIC:
        work_conversation_id = self._automatic_source_conversation(
            session_id,
            work_chain_id,
            wake_authorization=wake_authorization,
            chat_start_authorization=chat_start_authorization,
        )
    # noqa: E731 — tiny closure. Fix round 1 (Critical 1): reads ONLY
    # `cancel_event` -- captured by value, not via `self.
    # _active_cancel_events[session_id]` -- never the shared
    # `_stop_requested` flag. `_stop_requested` is GLOBAL (set by ANY
    # session's Stop/Close via `_signal_stop`), so OR'ing it in here
    # let stopping an unrelated session silently cancel THIS run too.
    # `cancel_event` alone is still correct once this run's own
    # `finally` below has already reset `_stop_requested` while the
    # bridge's background thread is still running (task-227: an
    # `asyncio.to_thread` call survives Task cancellation, so the
    # coroutine can finish handling a Stop and reset its own shared
    # bookkeeping well before the OS thread it detached from actually
    # returns) -- `stop_active_run`/`close_session`/`shutdown` all set
    # THIS session's `cancel_event` via `_signal_stop(session_id=...)`
    # the moment Stop is requested, and nothing ever clears it again
    # for this run, so a late poll from the surviving thread still
    # sees the cancellation regardless of `_stop_requested`'s state.
    should_cancel = lambda: cancel_event.is_set()  # noqa: E731
    capture_mode = capture_mode_override or host.ConsoleTraceCaptureMode.CAPTURE_OFF
    if capture_mode_override is None and preparation_id is not None:
        preparation = self._preparation_by_id(preparation_id)
        if preparation is not None:
            capture_mode = preparation.capture_mode

    # task-32344: from here to the provider dispatch is the window the
    # first send of a process pays in full -- the MCP catalog composition
    # below (async discovery I/O) and the lazy Personal Context bootstrap
    # above all, plus the profile and canvas providers built from it. The
    # row says so for the WHOLE window: entering only after composition
    # left a slow discovery rendering a blank row (Qodo #6 on PR #2586).
    from .console_pre_provider_stop import PreProviderSetupStop

    setup_stop = PreProviderSetupStop(
        self,
        assistant_message_id,
        cancel_event,
        prepares_row=prepare_retry or variant_mode,
    )
    # Outermost, so a raising phase exit cannot strand its registration.
    async with setup_stop, self._pre_provider_setup_phase(work_conversation_id):
        # P5-T6: compose this run's MCP tool provider (if eligible) HERE,
        # on the running main loop, BEFORE the bridge is dispatched onto
        # asyncio.to_thread below -- see `_compose_mcp_provider`'s own
        # docstring for why `compose_catalog()`'s async I/O can never run
        # from the worker thread. `(None, None)` (no service, kill switch
        # on, or nothing composed) leaves the bridge's MCP-free path
        # byte-identical to before this task.
        #
        # task-545/T6: `_compose_mcp_provider`'s own `mcp_review_hook`
        # (built from `build_mcp_review_hook`) is deliberately discarded
        # here rather than wired -- it is `None` whenever MCP is not
        # eligible for this run, and built-in tools (calculator/datetime
        # today) must be gated regardless of MCP eligibility. Changing
        # `_compose_mcp_provider`'s own return contract to drop that
        # second element was considered and rejected: several existing
        # test suites (`Tests/Chat/test_console_agent_swap.py`,
        # `Tests/UI/test_console_internals_decomposition.py`) assert its
        # exact `(provider, hook)` / `(None, None)` shape directly and sit
        # outside this task's file scope, so keeping that function
        # byte-identical and building the run-level hook separately here
        # is the lower-blast-radius choice.
        tools = await compose_turn_tools(
            self,
            session=session,
            session_id=session_id,
            turn_context=turn_context,
            workspace=workspace,
            scratch_lease=scratch_lease,
            project_selection=project_selection,
            project_authority_guard=project_authority_guard,
            remote_session_key=_remote_session_key,
            recovery_provider_reader=lambda: recovery_provider,
        )
        project_selection = tools.project_selection
        project_authority_guard = tools.project_authority_guard
        run_admitted_roots = tools.admitted_roots
        from .console_effective_access import RunAccess, bind_request_tools

        reply_loop = host.asyncio.get_running_loop()
        on_request_tools = None

        if self._active_assistant_message_ids.get(session_id) == assistant_message_id:
            self._run_access[session_id] = RunAccess(
                profile=turn_context.tool_policy_profile_id,
                roots=tuple(run_admitted_roots),
                virtual=tools.bridge["virtual_cli_provider"] is not None,
                shell_available=tools.bridge["raw_shell_provider"] is not None,
                local=tools.bridge["local_provider"] is not None,
                selected=project_selection is not None,
            )
            on_request_tools = bind_request_tools(
                reply_loop, self._run_access, session_id
            )
        self._mcp_provider = tools.bridge["mcp_provider"]

        # Swap site: the agent loop runs synchronously on a worker thread via
        # asyncio.to_thread, so Stop is cooperative-only -- `should_cancel` is
        # polled between chunks/steps inside the bridge, never preempts the
        # thread itself. A provider that hangs mid-request without emitting a
        # single chunk cannot be interrupted here; RunBudget.max_wall_seconds
        # (agent_models.py) is what bounds a run overall, but only once
        # control returns to a checkpoint the loop actually polls -- it is
        # not a hard timeout on an in-flight, zero-chunk provider call.
        if self._teardown_refuses_turn(session_id):
            return self._accepted_shutdown_before_dispatch(
                assistant_message_id, session_id
            )
        await self._wait_for_trace_maintenance_dispatch()
        self._trace_last_provider_activity = host.time.monotonic()
        if self.prompt_queue_coordinator.continuation_cancelled(session_id):
            self._signal_stop(session_id=session_id)
            raise host.asyncio.CancelledError
        if stream_signals is not None:  # a held turn's outlive its presses
            stream_signals.before_provider_dispatch = None
        if getattr(before_provider_dispatch, "at_provider_entry", False):
            # A Retry's start: the bridge runs it at provider entry (TASK-33621.209).
            stream_signals.before_provider_dispatch = before_provider_dispatch
        elif before_provider_dispatch is not None:
            try:
                await before_provider_dispatch()
            except host.asyncio.CancelledError:
                if not cancel_event.is_set():
                    raise
                # No agent worker exists yet; the durable handoff has drained
                # and its published checkpoint can now settle normally.
                stopped = self._mark_stream_stopped(
                    assistant_message_id, visible_copy="Response stopped."
                )
                return host.ConsoleSubmitResult(True, True, stopped.content)
        elif preparation_id is not None and not self._transition_preparation(
            preparation_id,
            host.ConsoleTurnPreparationState.ACCEPTED,
            host.ConsoleTurnPreparationState.DISPATCH_STARTED,
        ):
            raise RuntimeError("Prepared turn changed before provider dispatch.")
        if stream_signals is not None and stream_signals.skill_use_observer is not None:
            stream_signals.skill_use_observer()
        if generation_token is None:
            generation_token = self.store.begin_generation_attempt(
                assistant_message_id,
                expected_continuation=(
                    restore_provider_continuation
                    if resume_provider_continuation
                    else None
                ),
                expected_continuation_message_version=(
                    restore_provider_message_version
                    if resume_provider_continuation
                    else None
                ),
            )
        _generation_handoff.issue(generation_token)
        if variant_mode:
            self.store.begin_variant_stream(
                assistant_message_id,
                generation_token=generation_token,
            )
        elif prepare_retry:
            self.store.prepare_message_retry(
                assistant_message_id,
                generation_token=generation_token,
            )
        setup_stop.row_prepared = True  # a Stop now settles the new attempt
        personal_context_service = await self._personal_context_service()
        profile_context_service = await self._personal_context_builder(
            personal_context_service
        )
        trusted_profile_user_message = None
        if trusted_profile_user_message_id is not None:
            try:
                candidate = self.store.get_message(trusted_profile_user_message_id)
                if (
                    candidate.role is host.ConsoleMessageRole.USER
                    and not getattr(candidate.metadata, "origin", None)
                    and self.store.session_id_for_message(candidate.id) == session_id
                ):
                    trusted_profile_user_message = candidate
            except KeyError:
                pass
        from tldw_chatbook.Agents.code_review_models import review_turn_possible

        code_review_provider = None
        # TASK-33620.15.53: an ordinary turn loads no review module, makes no hop.
        if review_turn_possible(
            getattr(trusted_profile_user_message, "content", None),
            review_owner=getattr(self, "_code_review", None),
            wake_authorization=wake_authorization,
        ):
            delivery = await host.asyncio.to_thread(import_module, ".console_review_delivery", __package__)
            code_review_provider = await delivery.compose_turn_review_provider(
                self,
                session_id=session_id,
                message=trusted_profile_user_message,
                roots=run_admitted_roots,
                resolution=resolution,
                conversation_id=conversation_id,
                wake_authorization=wake_authorization,
                tool_configuration=turn_context.tool_configuration,
                skill_bindings=skill_bindings,
                project_selection=project_selection,
                project_authority_guard=project_authority_guard,
                confirm_project_dispatch=confirm_project_dispatch,
                startup_candidate=startup_candidate,
            )
        profile_provider = None
        if personal_context_service is not None and session is not None:
            profile_preparation = host.functools.partial(
                host._compose_profile_tool_provider,
                personal_context_service,
                workspace_id=session.workspace_id,
                ephemeral=session.ephemeral,
                run_id=assistant_message_id,
                session_id=session_id,
                current_user_message=trusted_profile_user_message,
                kill_switch=(
                    self._console_tool_kill_switch_reader() or (lambda: False)
                ),
            )
            profile_provider = await prepare(self, profile_preparation)
        from .console_agent_canvas import register_canvas_turn

        canvas_provider, canvas_authority = register_canvas_turn(
            self,
            session_id=session_id,
            conversation_id=conversation_id,
            assistant_message_id=assistant_message_id,
            session=session,
            reply_end=_reply_end,
        )
    if setup_stop.stopped:  # TASK-33621.22: Stop while "Connecting tools…"
        return await setup_stop.settle(session_id)
    recovery_runtime = getattr(self, "_archive_recovery_runtime", None)
    recovery_provider = (
        recovery_runtime.admit(turn_context, session)
        if recovery_runtime is not None
        and session is not None
        and work_origin is host.WorkOrigin.MANUAL
        and not resume_provider_continuation
        else None
    )
    # TASK-35311: bound by the provider-worker await inside the try; a
    # cancellation landing before that await returns leaves them None,
    # and the CancelledError handler recovers a finished outcome from
    # the shielded worker instead.
    run_id: str | None = None
    outcome = None
    try:
        if recovery_provider is not None:
            from .archive_recovery.runtime import prepare_archive_followup

            agent_messages, trace_request = await prepare_archive_followup(
                self,
                recovery_runtime,
                recovery_provider,
                turn_context,
                resolution,
                agent_messages,
                trace_request,
                trusted_profile_user_message_id,
            )
        settled_budgets = []
        accepted_turn_id = self.prompt_queue_coordinator.active_chain_turn_id(session_id)
        provider_worker = self._run_maintenance_agent_call(
            self._agent_bridge.run_reply,
            **({
                'reasoning_prefill': turn_context.reasoning_prefill,
                'response_prefill': response_prefill,
                'native_provider_dispatched': native_provider_dispatched,
            } if turn_context.reasoning_prefill is not None else {}),
            work_origin=work_origin,
            work_chain_id=work_chain_id,
            conversation_id=work_conversation_id,
            session_id=session_id,
            expected_progress_owner_id=progress_owner_id,
            resolution=resolution,
            assistant_message_id=assistant_message_id,
            accepted_turn_id=accepted_turn_id,
            parent_budget_deadline=turn_context.tool_configuration.get(
                "native_parent_budget_deadline"
            ),
            on_primary_budget_settled=lambda budget: settled_budgets.append(
                (budget, host.time.monotonic())
            ),
            model=(
                getattr(resolution, "model", None) or turn_context.effective_model or ""
            ),
            session_system_prompt=session_system_prompt,
            agent_messages=agent_messages,
            should_cancel=should_cancel,
            **tools.bridge,
            **session_run_kwargs(self, session_id, turn_context, scratch_lease),
            provider_stream_signals=stream_signals,
            supersede_previous=bool(prepare_retry or variant_mode),
            on_steer_ready=(
                lambda steer, _sid=session_id: self._active_steer_hooks.__setitem__(
                    _sid, steer
                )
            ),
            on_redirect_ready=(
                lambda redirect, _sid=session_id: (
                    self._active_redirect_hooks.__setitem__(_sid, redirect)
                )
            ),
            recovery_provider=recovery_provider,
            code_review_provider=code_review_provider,
            profile_provider=profile_provider,
            canvas_provider=canvas_provider,
            canvas_authority=canvas_authority,
            on_request_tools=on_request_tools,
            on_tool_surface_selected=(
                lambda count: reply_loop.call_soon_threadsafe(
                    self._publish_selected_tool_count, session_id, count
                )
            ),
            turn_skill_bindings=skill_bindings,
            turn_bundle_block=skill_bundle_block,
            startup_instruction_candidate=startup_candidate,
            confirm_project_instruction_dispatch=confirm_project_dispatch,
            on_project_instruction_activation=project_activation_callback,
            plugin_cancel_root=cancel_event.set,
            on_tool_result_terminal=host.functools.partial(
                self.observe_response_rule_tool_result,
                session_id,
                assistant_message_id,
            ),
            restore_provider_continuation=restore_provider_continuation,
            restore_provider_target=restore_provider_target,
            expand_provider_continuation=expand_provider_continuation,
            resume_provider_continuation=resume_provider_continuation,
            continuation_sidecar=continuation_sidecar,
            continuation_target=continuation_history_target,
            continuation_owner_key=(
                host.NATIVE_MESSAGE_ID_KEY if continuation_sidecar else None
            ),
            thinking_sidecar=thinking_sidecar,
            thinking_policy=thinking_policy,
            thinking_owner_key=(
                host.NATIVE_MESSAGE_ID_KEY if thinking_sidecar else None
            ),
            generation_token=generation_token,
            propagate_trace_call_persistence_errors=(
                propagate_trace_call_persistence_errors
            ),
            capture_mode=capture_mode,
            trace_request=trace_request,
            _generation_handoff=_generation_handoff,
            profile_context_service=profile_context_service,
        )
        # The submit may stop before this wrapper's native call returns.
        # Its existing maintenance owner observes late wrapper failures too.
        provider_task = self._retain_maintenance_task(provider_worker)
        self._active_provider_workers[session_id] = provider_task

        async def _shielded_provider_operation() -> host.Any:
            return await host.asyncio.shield(provider_task)

        try:
            run_id, outcome = await self._chat_start.run_provider_worker(
                session_id, _shielded_provider_operation()
            )
        except BaseException:
            # The registry entry deliberately survives a cancellation:
            # the CancelledError handler below recovers this task's
            # finished result from it before clearing.
            raise
        else:
            if self._active_provider_workers.get(session_id) is provider_task:
                self._active_provider_workers.pop(session_id, None)
        if self.response_rules is not None and len(settled_budgets) == 1:
            self.response_rules.record_generation_budget(
                assistant_message_id, accepted_turn_id, *settled_budgets[0]
            )
        from tldw_chatbook.Agents.automatic_work_runtime import (
            current_automatic_work,
        )

        automatic = current_automatic_work()
        if automatic is not None and automatic.goal is not None:
            automatic.goal.record_outcome(run_id, outcome)
    except host.asyncio.CancelledError:
        if work_origin is host.WorkOrigin.AUTOMATIC:
            cancel_event.set()
        if cancel_event.is_set():
            # TASK-35311: a shutdown or session-close cancel landing
            # AFTER the provider worker already produced RUN_DONE must
            # not stamp ``stopped`` on a reply that provably finished.
            # Recover the outcome -- bound above when the await
            # returned before the cancellation, or retained by the
            # shielded provider worker when it did not -- and run the
            # success finalization, which the stop-reason-aware
            # ``stopped_now`` guard lets through. A user Stop keeps
            # the stopped contract below, as does any stream whose
            # outcome is not DONE.
            from tldw_chatbook.Agents.agent_models import RUN_DONE

            done_outcome = None
            worker = self._active_provider_workers.get(session_id)
            if getattr(outcome, "status", None) == RUN_DONE:
                done_outcome = outcome
            else:
                if (
                    worker is not None
                    and worker.done()
                    and not worker.cancelled()
                    and worker.exception() is None
                ):
                    run_id, maybe_done = worker.result()
                    if getattr(maybe_done, "status", None) == RUN_DONE:
                        done_outcome = maybe_done
            if worker is not None:
                if self._active_provider_workers.get(session_id) is worker:
                    self._active_provider_workers.pop(session_id, None)
            if (
                done_outcome is not None
                and self._active_stop_reason(session_id) != "user"
            ):
                # The cancellation has been consumed. Citation selection
                # must stay on this active stream task; its existing cancel
                # path retains the original body without dispatching repair.
                if citation_repair_session is not None:
                    citation_repair_session.cancel_reason = self._active_stop_reason(
                        session_id
                    )
                return await self._finalize_agent_reply(
                    assistant_message_id,
                    session_id,
                    done_outcome,
                    variant_mode=variant_mode,
                    cancel_event=cancel_event,
                    run_id=run_id,
                    citation_repair_session=citation_repair_session,
                    stream_signals=stream_signals,
                    resolution=resolution,
                )
            # Whatever the provider already billed for this turn's
            # completed steps is real money -- record it (partial)
            # before the terminal mark, exactly as the direct path's
            # own CancelledError branch does.
            self._attach_stream_usage(
                assistant_message_id, stream_signals, resolution, partial=True
            )
            # PR3a-1 Task 6b (audit F3): a Stop ends the TURN, not its
            # surviving children -- so this branch needs the same
            # post-turn watch the normal finalizer sets. PR3a-2 Task 3:
            # message + partial flag ride along so the drain fold can
            # re-attach to this row with the same (partial) semantics.
            self._watch_post_turn_usage(
                session_id,
                stream_signals,
                resolution,
                assistant_message_id=assistant_message_id,
                partial=True,
            )
            try:
                stopped = self._mark_stream_stopped(
                    assistant_message_id, visible_copy="Response stopped."
                )
            except KeyError:
                return self._session_closed_result(session_id=session_id)
            # task-543: this is the dominant user-Stop path --
            # ``task.cancel()`` raised before ``(run_id, outcome)`` ever
            # bound, so recover the active run's id via the bridge's
            # latest-unanchored-primary lookup and record the stopped
            # reply's persisted id, same as every finalizer terminal
            # path. A never-persisted stop (or an anchored/missing row)
            # no-ops and leaves the row NULL -> ordinal fallback.
            self._record_run_assistant_message(
                self._latest_unanchored_primary_run_id(work_conversation_id),
                stopped,
            )
            return host.ConsoleSubmitResult(True, True, stopped.content)
        raise
    except host.ConsoleDispatchSettlementError:
        raise
    except Exception as exc:
        if propagate_trace_call_persistence_errors and isinstance(
            exc, host.TraceCallPersistenceError
        ):
            raise
        # Bridge failures can originate OUTSIDE AgentService's own
        # narrow loop guard (agent_service.py wraps only
        # `run_agent_loop`; `db.create_run`, `_persist`
        # (append_steps/set_status), and `supersede_run_tree` are not
        # covered). Left uncaught here, run_state would stay STREAMING
        # forever and every future send on every session would be
        # rejected ("A run is already running in this tab.") until app
        # restart (Plan-B Task 6 Critical 1). Mirror the legacy stream
        # path's catch-all above, including the Task-1 variant-restore
        # semantics: `begin_variant_stream`/`prepare_message_retry`
        # already ran before the bridge call, so `mark_message_failed`
        # resolves the correct terminal content on its own (restores
        # the pre-regenerate base + status for a failed regenerate;
        # preserves whatever partial content already streamed
        # otherwise).
        visible_copy = wake_failure_copy(host.console_failure_copy(exc, "Agent run failed"))
        visible_copy += host.image_refusal_hint(  # TASK-33621.11 AC#3: typed
            exc, lambda: self._session_history_carries_images(session_id)
        )
        _keep_unsent_recovery_card(
            self, before_provider_dispatch, session_id, assistant_message_id, visible_copy
        )
        try:
            self.store.mark_message_failed(assistant_message_id)
        except KeyError:
            return self._session_closed_result(session_id=session_id)
        self._append_failure_system_row(session_id, visible_copy)
        self._set_run_state(
            host.ConsoleRunState(host.ConsoleRunStatus.FAILED, visible_copy),
            session_id=session_id,
        )
        return host.ConsoleSubmitResult(True, True, visible_copy)
    finally:
        self._active_provider_workers.pop(session_id, None)
        if recovery_provider is not None:
            await recovery_runtime.release(recovery_provider.authority)
        # Task 3b: this finally intentionally pops NONE of the three
        # per-session entries (stream task, assistant message id,
        # cancel event) -- `_finalize_agent_reply` below (and, through
        # it, `_finalize_agent_success`'s citation-repair post-
        # generation check) still runs AFTER this try/finally, on this
        # SAME task, and both `owns_request()` (stream task/assistant
        # message id) and `cancellation_requested()` (cancel_event,
        # NOT clear()'d for the same reason noted where it was created
        # above -- task-227) need to see this run as still live and
        # still cancellable. The wrapper (`_stream_assistant_response_
        # inner`), which awaits this entire call including
        # `_finalize_agent_reply`, is what clears every per-session
        # entry once everything has actually finished.
        run_state = self.run_state_for(session_id)
        host.logger.info(
            "console agent reply end",
            assistant_message_id=assistant_message_id,
            run_status=run_state.status.value,
            run_copy=run_state.visible_copy,
        )

    # Captured here, before `_finalize_agent_reply` runs: this run's own
    # cancel_event is the authority on whether IT was stopped,
    # independent of what status `mark_message_stopped` may have left
    # the message at (task-227 AC3 follow-up -- see the guard below).
    # Kept as a direct await on purpose (TASK-35311): finalize must run
    # in THIS task -- the citation-repair post-generation step keys on
    # the running task's context -- and the shutdown-window recovery is
    # handled on this same task in the CancelledError handler above.
    from tldw_chatbook.Agents.agent_models import RUN_CANCELLED, RUN_DONE

    if outcome.status not in (RUN_DONE, RUN_CANCELLED):
        _keep_unsent_recovery_card(
            self,
            before_provider_dispatch,
            session_id,
            assistant_message_id,
            self._agent_failure_visible_copy(outcome),
        )
    return await self._finalize_agent_reply(
        assistant_message_id,
        session_id,
        outcome,
        variant_mode=variant_mode,
        cancel_event=cancel_event,
        run_id=run_id,
        citation_repair_session=citation_repair_session,
        stream_signals=stream_signals,
        resolution=resolution,
    )
