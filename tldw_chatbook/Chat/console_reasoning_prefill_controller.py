"""Console native reasoning prefill admission, retry and stream ownership."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from tldw_chatbook.Agents.agent_models import WorkOrigin
from tldw_chatbook.Utils.persistent_diagnostics import persist_failure

from .console_action_capture import _fail_unsent, saved_rows
from .console_chat_models import ConsoleRunState, ConsoleRunStatus
from .console_chat_store import (
    ConsoleThinkingCompatibilityError,
    require_continuation_persistence_support,
    require_thinking_persistence_support,
)
from .console_plugin_context import transform_user_text
from .console_prepared_request import join_plugin_rules
from .console_trace_provenance import ConsoleRequestRoute
from .console_turn_context import ConsoleTurnExecutionContext
from .console_turn_preparation import ConsoleTurnPreparationState

if TYPE_CHECKING:
    from .console_chat_controller import (
        ConsoleChatController,
        ConsoleCitationRepairSession,
        ConsoleSubmitResult,
    )
    from .console_chat_start import AgentChatStartAuthorization
    from .console_fleet_wake import AgentWakeAuthorization
    from .console_prepared_request import PreparedConsoleRequest
    from .console_provider_gateway import ConsoleProviderStreamSignals
    from .console_trace_provenance import ConsoleTraceCaptureMode
    from .console_turn_context import (
        ConsoleTurnConfigurationSnapshot,
        ConsoleTurnCustodyRequest,
    )
    from .console_turn_preparation import ConsoleTurnPreparation
    from .reasoning_prefill import PrefillCapability, PrefillTarget

#: A Retry that ended on an error of our own, most often a refused save.
RETRY_NOT_SAVED_COPY = (
    "The retried reply could not be finished and saved. Retry it again."
)


def reasoning_prefill_target(
    self: ConsoleChatController,
    configuration: ConsoleTurnConfigurationSnapshot,
    *,
    resolution: Any | None = None,
) -> PrefillTarget:
    project = getattr(self.provider_gateway, "reasoning_prefill_target", None)
    if callable(project):
        return project(configuration, resolution=resolution)
    from .console_gateway_reasoning import prefill_target_from_endpoint

    selection = configuration.provider_selection
    return prefill_target_from_endpoint(
        configuration,
        provider=getattr(resolution, "provider", selection.provider),
        endpoint=getattr(resolution, "base_url", selection.base_url),
        model=getattr(resolution, "model", configuration.effective_model),
        api_mode=getattr(resolution, "api_mode", None) or "chat_completions",
    )


async def prepare_reasoning_prefill_admission(
    self: ConsoleChatController,
    session_id: str,
    configuration: ConsoleTurnConfigurationSnapshot,
    *,
    use_next: bool = True,
) -> None:
    """Refresh local readiness before synchronous native custody begins."""
    from .reasoning_prefill import PrefillUnsupportedError
    from .reasoning_prefill_persistence import PrefillUnavailableError

    origin = self.store.active_session_id
    origin_epoch = self.store.active_session_epoch()
    try:
        await self.store.refresh_reasoning_prefill_for_admission(
            session_id, creator=self, reads=self._preparation_reads
        )
    except PrefillUnavailableError as exc:
        raise PrefillUnsupportedError(str(exc)) from None
    state = self.store.reasoning_prefill_state(session_id)
    inspection = state.inspect()
    if not (
        (use_next and inspection["next_enabled"] and not inspection["next_leased"])
        or inspection["pinned_enabled"]
    ):
        return
    target = self._reasoning_prefill_target(configuration)
    if target.provider != "llama_cpp":
        return
    from tldw_chatbook import config

    session = next(item for item in self.store.sessions() if item.id == session_id)
    settings_revision = session.generation_settings_revision
    selection = self._provider_selection_for_session(session_id)
    config_generation = config.get_runtime_config_generation()
    values = (state.next_value, state.pinned_value)
    status = replace(self.store.reasoning_prefill_pin_status(session_id))
    resolution = await self._resolve_for_send_bounded(configuration.provider_selection)
    if not resolution.ready:
        raise PrefillUnsupportedError("Native reasoning prefill provider is not ready.")
    refresh_identity = getattr(
        self.provider_gateway, "refresh_native_continuation_identity", None
    )
    if callable(refresh_identity):
        await refresh_identity(resolution)
        try:
            await self.store.refresh_reasoning_prefill_for_admission(
                session_id, creator=self, reads=self._preparation_reads
            )
        except PrefillUnavailableError as exc:
            raise PrefillUnsupportedError(str(exc)) from None
    # Consumption may clear a value without advancing its editor revision.
    if (
        self.store.active_session_id != origin
        or self.store.reasoning_prefill_state(session_id) is not state
        or state.inspect() != inspection
        or (state.next_value, state.pinned_value) != values
        or self.store.reasoning_prefill_pin_status(session_id) != status
        or self.store.active_session_epoch() != origin_epoch
        or not any(item is session for item in self.store.sessions())
        or session.generation_settings_revision != settings_revision
        or self._provider_selection_for_session(session_id) != selection
        or config.get_runtime_config_generation() != config_generation
    ):
        raise PrefillUnsupportedError(
            "Reasoning prefill changed while checking readiness. Send again."
        )
    current = self._reasoning_prefill_target(configuration, resolution=resolution)
    # Metadata refresh may add identity; endpoint/model/config may not move.
    if replace(
        current, server_version=None, template_sha256=None, served_model_sha256=None
    ) != replace(
        target, server_version=None, template_sha256=None, served_model_sha256=None
    ):
        raise PrefillUnsupportedError("Native reasoning prefill destination changed.")


def _validate_reasoning_prefill_status(status: Any, *, active: bool) -> None:
    """Enforce fail-closed persistence/metadata invariants for prefill admission."""
    from .reasoning_prefill import PrefillUnsupportedError

    # A pending or rejected clear/disable can hide a still-enabled durable pin.
    if status.save_status == "pending":
        raise PrefillUnsupportedError("Wait for the reasoning prefill save to finish.")
    if status.save_status == "failed":
        raise PrefillUnsupportedError(
            "Open /reasoning-prefill and choose Refresh / review before sending."
        )
    if status.metadata_status in {"invalid", "unknown", "unavailable"} or (
        active and status.metadata_status == "unsupported"
    ):
        raise PrefillUnsupportedError(
            "Reasoning prefill settings require recovery before sending."
        )


async def capture_manual_reasoning_prefill(
    self: ConsoleChatController,
    session_id: str,
    draft: str,
    *,
    prior_request: ConsoleTurnCustodyRequest | None,
    configuration: ConsoleTurnConfigurationSnapshot | None,
    preserve_composer: bool,
    one_shot_snapshot: tuple[str | None, int | None],
) -> ConsoleTurnCustodyRequest | ConsoleSubmitResult | None:
    """Reserve a manual send's seed against its original configuration and prefix."""
    from .console_chat_controller import ConsoleSubmitResult
    from .console_turn_context import ConsoleTurnCustodyRequest
    from .reasoning_prefill import PrefillUnsupportedError, PrefillValidationError
    from .reasoning_prefill_persistence import PrefillUnavailableError

    use_next = not preserve_composer
    try:
        if configuration is None:
            # Refresh and check active/status state before resolving the full
            # turn configuration snapshot so turns without an active reasoning
            # prefill do not capture prompt-transform inputs twice (TASK-34435).
            try:
                await self.store.refresh_reasoning_prefill_for_admission(
                    session_id, creator=self, reads=self._preparation_reads
                )
            except PrefillUnavailableError as exc:
                raise PrefillUnsupportedError(str(exc)) from None
            state = self.store.reasoning_prefill_state(session_id)
            status = self.store.reasoning_prefill_pin_status(session_id)
            inspection = state.inspect()
            active = bool(
                (
                    use_next
                    and inspection["next_enabled"]
                    and not inspection["next_leased"]
                )
                or inspection["pinned_enabled"]
            )
            _validate_reasoning_prefill_status(status, active=active)
            if not active:
                return prior_request
            configuration = self.resolve_turn_configuration_snapshot(session_id)
            one_shot_snapshot = (
                (None, None)
                if preserve_composer
                else self.store.session_one_shot_prefill_snapshot(session_id)
            )
        await self.prepare_reasoning_prefill_admission(
            session_id, configuration, use_next=use_next
        )
        return self.capture_reasoning_prefill_request(
            ConsoleTurnCustodyRequest(
                turn_id=prior_request.turn_id
                if prior_request is not None
                else str(uuid4()),
                session_id=session_id,
                draft=draft,
                configuration=configuration,
                one_shot_prefill=one_shot_snapshot[0],
                one_shot_prefill_revision=one_shot_snapshot[1],
            ),
            use_next=use_next,
        )
    except (PrefillUnsupportedError, PrefillValidationError) as exc:
        return ConsoleSubmitResult(False, False, str(exc), session_id=session_id)


@asynccontextmanager
async def replacement_prefill(
    self: ConsoleChatController,
    context: ConsoleTurnExecutionContext,
    resolution: Any,
) -> AsyncIterator[ConsoleTurnExecutionContext | ConsoleSubmitResult]:
    """Admit a replacement with the current pin, leaving composer input alone."""
    from .console_chat_controller import ConsoleSubmitResult
    from .reasoning_prefill import PrefillUnsupportedError, PrefillValidationError

    session_id = context.session_id
    request = await capture_manual_reasoning_prefill(
        self,
        session_id,
        "",
        prior_request=None,
        configuration=context.configuration,
        preserve_composer=True,
        one_shot_snapshot=(None, None),
    )
    if isinstance(request, ConsoleSubmitResult):
        self._set_run_state(
            ConsoleRunState.blocked(request.visible_copy), session_id=session_id
        )
        yield request
        return
    if request is None or request.reasoning_prefill is None:
        yield context
        return
    state = self.store.reasoning_prefill_state(session_id)
    try:
        try:
            self._revalidate_reasoning_prefill(
                context.configuration, request.reasoning_prefill_target, resolution
            )
        except (PrefillUnsupportedError, PrefillValidationError) as exc:
            yield self._block(session_id, str(exc))
            return
        yield replace(
            context,
            reasoning_prefill=request.reasoning_prefill,
            reasoning_prefill_target=request.reasoning_prefill_target,
        )
    finally:
        # Only an unstarted reservation can settle without an attempt ID.
        # Failed and ambiguous streams still own their exact retry snapshot.
        state.settle(
            request.turn_id, attempt_id=None, outcome="released", dispatched=False
        )


def check_prefill_admission(
    self: ConsoleChatController,
    configuration: ConsoleTurnConfigurationSnapshot,
    target: PrefillTarget,
    *,
    resolution: Any | None = None,
) -> tuple[PrefillCapability, str | None]:
    """Return provider evidence and any content-free refusal without taking a lease."""
    from tldw_chatbook.LLM_Calls.reasoning_prefill import resolve_native_prefill

    from .console_continuation_binding import (
        MANAGED_NATIVE_PREFILL_REFUSAL,
        continuation_can_be_durable,
    )
    from .reasoning_prefill import PrefillUnsupportedError, require_native_prefill

    capability = getattr(
        self.provider_gateway, "resolve_reasoning_prefill", resolve_native_prefill
    )(target)
    try:
        require_native_prefill(target, capability)
    except PrefillUnsupportedError as exc:
        return capability, str(exc)

    # The agent still runs with native tool calls off. A qualified plain
    # request does not qualify the agent's text-based tool protocol.
    agent_route = (
        self._agent_bridge is not None
        and configuration.character_authority is None
        and configuration.tool_configuration.get(
            "agent_runtime_enabled", self._agent_runtime_enabled
        )
    )
    if agent_route and not target.tools_enabled:
        return capability, (
            "Agent reasoning prefill requires native tool calls. "
            "Enable native tool calls or disable reasoning prefill."
        )
    persistent = (
        self.store.persistence is not None
        and not self.store.session_is_ephemeral(configuration.session_id)
    )
    if agent_route and target.provider == "llama_cpp":
        tools_supported = getattr(
            self.provider_gateway, "native_prefill_tools_supported", None
        )
        if callable(tools_supported) and not tools_supported(configuration, resolution):
            return capability, (
                "This server has not confirmed native tool support. "
                "Change model or disable reasoning prefill."
            )
        skills = configuration.skill_context_maximum
        if (
            skills.get("backend") == "local"
            and any(
                row.get("plugin_owned") for row in skills.get("available_skills", ())
            )
            and continuation_can_be_durable(
                self.store,
                configuration.session_id,
                assistant_message_id=None,
                resolution=configuration.provider_selection
                if resolution is None
                else resolution,
            )
        ):
            return capability, MANAGED_NATIVE_PREFILL_REFUSAL
        try:
            require_continuation_persistence_support(
                self.store.persistence, persistent=persistent, required_version=4
            )
        except RuntimeError:
            return capability, (
                "This backend cannot save tool continuation version 4. "
                "Upgrade it or use a temporary chat."
            )
    try:
        require_thinking_persistence_support(
            self.store.persistence,
            persistent=persistent,
            may_emit_thinking=True,
            required_version=2,
        )
    except ConsoleThinkingCompatibilityError:
        return capability, (
            "This persistent backend cannot preserve native thinking version 2. "
            "Upgrade it or use a temporary chat."
        )
    return capability, None


def capture_reasoning_prefill_request(
    self: ConsoleChatController,
    request: ConsoleTurnCustodyRequest,
    *,
    use_next: bool = True,
) -> ConsoleTurnCustodyRequest:
    """Synchronously freeze qualified native input before accepting custody."""
    from .reasoning_prefill import PrefillUnsupportedError
    from .reasoning_prefill_state import PrefillReservationLimitError

    if request.reasoning_prefill is not None:
        return request
    state = self.store.reasoning_prefill_state(request.session_id)
    status = self.store.reasoning_prefill_pin_status(request.session_id)
    inspection = state.inspect()
    active = bool(
        (use_next and inspection["next_enabled"] and not inspection["next_leased"])
        or inspection["pinned_enabled"]
    )
    _validate_reasoning_prefill_status(status, active=active)
    if not active:
        return request
    target = self._reasoning_prefill_target(request.configuration)
    if request.one_shot_prefill:
        target = replace(target, response_prefill=True)
    _, refusal = check_prefill_admission(self, request.configuration, target)
    if refusal is not None:
        raise PrefillUnsupportedError(refusal)
    try:
        snapshot = state.reserve(request.turn_id, use_next=use_next)
    except PrefillReservationLimitError as exc:
        raise PrefillUnsupportedError(str(exc)) from None
    try:
        if snapshot is None:
            state.settle(
                request.turn_id,
                attempt_id=None,
                outcome="released",
                dispatched=False,
            )
            return request
        return replace(
            request, reasoning_prefill=snapshot, reasoning_prefill_target=target
        )
    except BaseException:
        state.settle(
            request.turn_id, attempt_id=None, outcome="released", dispatched=False
        )
        raise


async def refresh_native_continuation_identity(
    self: ConsoleChatController,
    session_id: str,
    resolution: Any,
    *,
    has_prefill: bool = False,
) -> None:
    """Refresh only sends with a native seed or saved native continuation."""
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        normalize_provider_key_for_contract,
    )

    refresh = getattr(
        self.provider_gateway, "refresh_native_continuation_identity", None
    )
    provider = getattr(resolution, "execution_key", None) or getattr(
        resolution, "provider", ""
    )
    if (
        not getattr(resolution, "ready", False)
        or not callable(refresh)
        or normalize_provider_key_for_contract(provider) != "llama_cpp"
    ):
        return
    if has_prefill or any(
        item.checkpoint.native_target is not None
        for item in self._provider_continuation_sidecar_for_session(session_id)
    ):
        await refresh(resolution)


def revalidate_reasoning_prefill(
    self: ConsoleChatController,
    configuration: ConsoleTurnConfigurationSnapshot,
    target: PrefillTarget,
    resolution: Any,
) -> None:
    from .reasoning_prefill import PrefillUnsupportedError

    current = self._reasoning_prefill_target(configuration, resolution=resolution)
    # One-shot response prefill is custody, outside configuration settings.
    current = replace(current, response_prefill=target.response_prefill)
    if current != target:
        raise PrefillUnsupportedError(
            "Reasoning prefill destination changed. Start a new generation or discard this turn."
        )
    _, refusal = check_prefill_admission(
        self, configuration, target, resolution=resolution
    )
    if refusal is not None:
        raise PrefillUnsupportedError(refusal)


def settle_reasoning_prefill_attempt(
    self: ConsoleChatController,
    context: ConsoleTurnExecutionContext,
    *,
    terminal_status: Literal["complete", "stopped", "failed", "unknown", "released"],
    provider_started: bool,
) -> bool:
    """Settle only the captured submission and attempt after its entire run."""
    native = context.reasoning_prefill
    if native is None or not any(
        session.id == context.session_id for session in self.store.sessions()
    ):
        return False
    return self.store.reasoning_prefill_state(context.session_id).settle(
        native.submission_id,
        attempt_id=context.library_authority.attempt_id,
        outcome=terminal_status,
        dispatched=provider_started,
    )


def release_abandoned_prefill(
    self: ConsoleChatController, preparation: ConsoleTurnPreparation
) -> None:
    """Preserve the reservation when a paused claim goes back to the queue."""
    native = preparation.execution_context.reasoning_prefill
    if native is None or preparation.state is ConsoleTurnPreparationState.SETTLED:
        return
    session_id = preparation.session_id
    if preparation.queue_entry_id == native.submission_id and any(
        entry.entry_id == native.submission_id
        for entry in self.prompt_queue_registry.snapshot(session_id).entries
    ):
        return
    self.release_reasoning_prefill(session_id, native.submission_id)


def release_reasoning_prefill(
    self: ConsoleChatController, session_id: str, submission_id: str
) -> bool:
    """Abandon only an undispatched or explicitly failed native owner."""
    state = self.store.reasoning_prefill_state(session_id)
    retained = next(
        (
            context
            for context in self._reasoning_prefill_retry_contexts.values()
            if context.session_id == session_id
            and context.reasoning_prefill is not None
            and context.reasoning_prefill.submission_id == submission_id
        ),
        None,
    )
    return state.settle(
        submission_id,
        attempt_id=retained.library_authority.attempt_id if retained else None,
        outcome="released",
        dispatched=False,
    )


def finish_continuation_prefill(
    self: ConsoleChatController,
    message_id: str,
    retained: ConsoleTurnExecutionContext | None,
) -> None:
    """Release the exact warm recovery owner after successful resume or discard."""
    if (
        retained is None
        or retained.reasoning_prefill is None
        or self._reasoning_prefill_retry_contexts.get(message_id) is not retained
    ):
        return
    state = self.store.reasoning_prefill_state(retained.session_id)
    if state.finish_continuation(
        retained.reasoning_prefill.submission_id,
        attempt_id=retained.library_authority.attempt_id,
    ):
        self._reasoning_prefill_retry_contexts.pop(message_id, None)


def retire_deleted_prefill_owners(
    self: ConsoleChatController, session_id: str, message_ids: tuple[str, ...]
) -> None:
    self._unsaved_stopped_replies.difference_update(message_ids)  # no Undo left
    for message_id in message_ids:
        context = self._reasoning_prefill_retry_contexts.pop(message_id, None)
        if context is None or context.reasoning_prefill is None:
            continue
        self._settle_reasoning_prefill_attempt(
            context, terminal_status="released", provider_started=False
        )


async def retry_message_body(
    self: ConsoleChatController,
    message_id,
    resolution,
    turn_context,
    hook_rows,
    *,
    resend_cleanup: Callable[[], str | None] | None = None,
):
    from .console_chat_controller import ConsoleSubmitResult
    from .reasoning_prefill import PrefillUnsupportedError, PrefillValidationError

    session_id = turn_context.session_id
    self._set_run_state(
        ConsoleRunState.retrying("Retrying failed response."), session_id=session_id
    )
    retained = self._reasoning_prefill_retry_contexts.get(message_id)
    if retained is not None and retained.reasoning_prefill is not None:
        turn_context = replace(
            retained,
            library_authority=replace(
                retained.library_authority, attempt_id=str(uuid4())
            ),
        )
        if getattr(resolution, "ready", False):
            try:
                await self._refresh_native_continuation_identity(
                    session_id, resolution, has_prefill=True
                )
                self._revalidate_reasoning_prefill(
                    turn_context.configuration,
                    turn_context.reasoning_prefill_target,
                    resolution,
                )
            except (PrefillUnsupportedError, PrefillValidationError) as exc:
                self._set_run_state(
                    ConsoleRunState.blocked(str(exc)), session_id=session_id
                )
                return ConsoleSubmitResult(
                    False, False, str(exc), session_id=session_id
                )
    if not getattr(resolution, "ready", False):
        visible_copy = self._blocked_visible_copy(
            getattr(resolution, "visible_copy", "")
        )
        return self._block(session_id, visible_copy)
    assert turn_context is not None
    thinking_block = self._thinking_persistence_preflight(
        session_id=session_id,
        resolution=resolution,
        reasoning_prefill=turn_context.reasoning_prefill,
    )
    if thinking_block is not None:
        return thinking_block
    provider_messages = self._provider_messages_for_session(
        session_id,
        before_message_id=message_id,
        annotate_ids=True,
        turn_context=turn_context,
    )
    mixin_anchor_id = self._ensure_user_continuation_instruction(
        provider_messages, attempt_id=turn_context.library_authority.attempt_id
    )
    if not self._has_user_turn(provider_messages):
        # A failed goal iteration's or wake's reply can be the chat's first, or
        # follow only requests to a named agent (ADR-137). Said before the trace
        # check, whose advice (Capture off) would not help.
        return self._block(
            session_id, "Nothing to retry: this reply answers no message of yours."
        )
    from .console_ephemeral import wait_for_temporary_save
    from .console_retry_capture import freeze_retry_capture, stream_retry

    prefill = (
        retained.reasoning_prefill_response_prefix
        if retained is not None and retained.reasoning_prefill is not None
        else self._pinned_prefill_for_session(session_id)
    )
    await wait_for_temporary_save(self.store, session_id)
    capture, refusal = freeze_retry_capture(
        self, session_id, message_id, prefill=prefill, hook_rows=hook_rows
    )
    if refusal:
        return self._block(session_id, refusal)  # TASK-42555

    trace_source = saved_rows(provider_messages)
    (
        provider_messages,
        refuse,
        skill_notes,
        skill_bindings,
        skill_bundle_block,
    ) = await self._apply_skill_substitution(provider_messages, turn_context)
    if refuse is not None:
        return self._block(session_id, refuse)
    provider_messages = join_plugin_rules(
        await transform_user_text(self, provider_messages, session_id, turn_context)
    )
    provider_messages = [*provider_messages, *hook_rows]
    from tldw_chatbook.Chat.console_compaction_gate import refuse_turn_action

    if refusal := await refuse_turn_action(
        self,
        session_id,
        resolution,
        provider_messages,
        "resent" if resend_cleanup is not None else "retried",
        turn_context=turn_context,
        mixin_anchor_id=mixin_anchor_id,
        capture_mode=capture[0],
        prefill=prefill,
        turn_skill_bindings=skill_bindings,
        skill_bundle_block=skill_bundle_block,
        existing_reply_id=message_id,
    ):
        return refusal  # TASK-33621.4: no new attempt to fail
    if resend_cleanup is not None and (refusal := resend_cleanup()):
        return self._block(session_id, refusal)
    try:
        return await stream_retry(
            self,
            capture=capture,
            trace_source_messages=trace_source,
            notes=skill_notes,  # shown once it is sent, never an abort
            route=ConsoleRequestRoute.RETRY,
            mixin_anchor_id=mixin_anchor_id,
            resolution=resolution,
            provider_messages=provider_messages,
            assistant_message_id=message_id,
            prepare_retry=True,
            prefill=prefill,
            prefill_from_one_shot=(
                retained.reasoning_prefill_response_from_one_shot
                if retained is not None and retained.reasoning_prefill is not None
                else False
            ),
            one_shot_prefill_revision=(
                retained.reasoning_prefill_response_revision
                if retained is not None and retained.reasoning_prefill is not None
                else None
            ),
            skill_bindings=skill_bindings,
            skill_bundle_block=skill_bundle_block,
            turn_context=turn_context,
        )
    except Exception as exc:  # noqa: BLE001 -- no card owns a plain Retry's reply
        # Nothing else would end this run, and the worker behind the button
        # closes the app on an error (TASK-57043).
        persist_failure("console", "retry_not_finished", exc)
        try:
            reply = self.store.get_message(message_id)
        except KeyError:
            return self._session_closed_result(session_id=session_id)
        ended = {
            "complete": ConsoleRunState(
                ConsoleRunStatus.COMPLETED, "Response complete."
            ),
            "stopped": ConsoleRunState(ConsoleRunStatus.STOPPED, "Response stopped."),
        }.get(reply.assistant_generation_state)
        if ended is not None:  # saved; only a later step failed
            self._set_run_state(ended, session_id=session_id)
            return ConsoleSubmitResult(True, True, reply.content)
        return _fail_unsent(self, session_id, message_id, RETRY_NOT_SAVED_COPY)


async def stream_assistant_response(
    self: ConsoleChatController,
    *,
    resolution: Any,
    provider_messages: list[dict[str, str]],
    assistant_message_id: str,
    route: ConsoleRequestRoute = ConsoleRequestRoute.FRESH,
    prepare_retry: bool = False,
    variant_mode: bool = False,
    prefill: str | None = None,
    prefill_from_one_shot: bool = False,
    one_shot_prefill_revision: int | None = None,
    skill_bindings: tuple[str, ...] = (),
    skill_bundle_block: str = "",
    citation_repair_session: ConsoleCitationRepairSession | None = None,
    turn_context: ConsoleTurnExecutionContext | None = None,
    preparation_id: str | None = None,
    stream_signals: ConsoleProviderStreamSignals | None = None,
    generation_token: int | None = None,
    before_provider_dispatch: Callable[[], Awaitable[None]] | None = None,
    capture_mode_override: ConsoleTraceCaptureMode | None = None,
    trace_request: PreparedConsoleRequest | None = None,
    propagate_trace_call_persistence_errors: bool = False,
    trusted_profile_user_message_id: str | None = None,
    mixin_anchor_id: str | None = None,
    mixin_attempt_id: str | None = None,
    mixin_retry_of_attempt_id: str | None = None,
    mixin_replaces_attempt_id: str | None = None,
    mixin_observation_revision: int | None = None,
    work_origin: WorkOrigin = WorkOrigin.MANUAL,
    work_chain_id: str | None = None,
    compaction_ask_bypassed: bool = False,
    wake_authorization: AgentWakeAuthorization | None = None,
    chat_start_authorization: AgentChatStartAuthorization | None = None,
) -> ConsoleSubmitResult:
    from .console_chat_controller import ConsoleSubmitResult
    from tldw_chatbook.Agents.automatic_work_runtime import manual_work_scope

    from .console_pre_provider_stop import AcceptedStopAuthority

    destination_authority = (
        AcceptedStopAuthority(self, turn_context.session_id)
        if isinstance(turn_context, ConsoleTurnExecutionContext)
        else None
    )
    scope = (
        nullcontext() if work_origin is WorkOrigin.AUTOMATIC else manual_work_scope()
    )
    if work_origin is WorkOrigin.AUTOMATIC and turn_context is not None:
        turn_context = replace(
            turn_context, reasoning_prefill=None, reasoning_prefill_target=None
        )
    native = turn_context.reasoning_prefill if turn_context is not None else None
    native_state = (
        self.store.reasoning_prefill_state(turn_context.session_id)
        if native is not None
        else None
    )
    native_attempt = (
        turn_context.library_authority.attempt_id if native is not None else None
    )
    native_dispatch = threading.Event()
    native_outcome = "failed"
    native_before = before_provider_dispatch
    if native is not None:
        # Acceptance can outlive the metadata TTL. Refresh before comparing
        # against the captured identity, never replacing that identity.
        try:
            await self._refresh_native_continuation_identity(
                turn_context.session_id, resolution, has_prefill=True
            )
            self._revalidate_reasoning_prefill(
                turn_context.configuration,
                turn_context.reasoning_prefill_target,
                resolution,
            )
        except BaseException:
            # An accepted queue entry has left the queue. Release only its
            # unstarted reservation, preserving any failed retry owner.
            native_state.settle(
                native.submission_id,
                attempt_id=None,
                outcome="released",
                dispatched=False,
            )
            raise
        if not native_state.begin_attempt(
            native.submission_id,
            native_attempt,
            assistant_message_id=assistant_message_id,
        ):
            return ConsoleSubmitResult(
                False, False, "Reasoning prefill requires explicit recovery."
            )

        async def enter_native_dispatch():
            if native_before is not None:
                await native_before()
            elif preparation_id is not None and not self._transition_preparation(
                preparation_id,
                ConsoleTurnPreparationState.ACCEPTED,
                ConsoleTurnPreparationState.DISPATCH_STARTED,
            ):
                raise RuntimeError("Prepared turn changed before provider dispatch.")

        if native_before is None:
            before_provider_dispatch = enter_native_dispatch
    if native is not None:
        turn_context = replace(
            turn_context,
            reasoning_prefill_response_prefix=prefill,
            reasoning_prefill_response_from_one_shot=prefill_from_one_shot,
            reasoning_prefill_response_revision=one_shot_prefill_revision,
        )
    if native is not None:
        self._reasoning_prefill_retry_contexts[assistant_message_id] = turn_context
    from .console_chat_store import ConsoleDispatchSettlementError
    from .console_trace_errors import TraceCallPersistenceError
    from .console_trace_provenance import TraceProvenancePersistenceError

    pending_ref: list[Any] = []  # TASK-33621.195: a reply row the inner saved
    keep_pending_in_flight = False
    try:
        with scope:
            result = await self._stream_assistant_response_inner(
                resolution=resolution,
                work_origin=work_origin,
                work_chain_id=work_chain_id,
                wake_authorization=wake_authorization,
                chat_start_authorization=chat_start_authorization,
                provider_messages=provider_messages,
                assistant_message_id=assistant_message_id,
                route=route,
                prepare_retry=prepare_retry,
                variant_mode=variant_mode,
                prefill=prefill,
                prefill_from_one_shot=prefill_from_one_shot,
                one_shot_prefill_revision=one_shot_prefill_revision,
                skill_bindings=skill_bindings,
                skill_bundle_block=skill_bundle_block,
                citation_repair_session=citation_repair_session,
                turn_context=turn_context,
                preparation_id=preparation_id,
                stream_signals=stream_signals,
                generation_token=generation_token,
                before_provider_dispatch=before_provider_dispatch,
                native_provider_dispatched=native_dispatch.set
                if native is not None
                else None,
                capture_mode_override=capture_mode_override,
                trace_request=trace_request,
                propagate_trace_call_persistence_errors=(
                    propagate_trace_call_persistence_errors
                ),
                trusted_profile_user_message_id=trusted_profile_user_message_id,
                mixin_anchor_id=mixin_anchor_id,
                mixin_attempt_id=mixin_attempt_id,
                mixin_retry_of_attempt_id=mixin_retry_of_attempt_id,
                mixin_replaces_attempt_id=mixin_replaces_attempt_id,
                mixin_observation_revision=mixin_observation_revision,
                compaction_ask_bypassed=compaction_ask_bypassed,
                _pending_ref=pending_ref,
            )
            try:
                message_status = self.store.get_message(assistant_message_id).status
            except KeyError:
                message_status = "stopped"
            native_outcome = {
                "complete": "complete",
                "stopped": "stopped",
                "failed": "failed",
            }.get(message_status, "failed")
            return result
    except asyncio.CancelledError:
        native_outcome = "stopped"
        raise
    except ConsoleDispatchSettlementError:
        if pending_ref and pending_ref[0].checkpoint is not None:
            return pending_ref[0].settlement_failed()
        raise
    except (TraceProvenancePersistenceError, TraceCallPersistenceError):
        keep_pending_in_flight = propagate_trace_call_persistence_errors
        raise
    finally:
        if pending_ref and not keep_pending_in_flight:
            pending_ref[0].cancelled()
        if native is not None:
            recovery = self.store.dispatch_recovery_for_session(turn_context.session_id)
            if (
                recovery is not None
                and recovery.assistant_message_id == assistant_message_id
                and native_dispatch.is_set()
            ):
                native_outcome = "unknown"
            self._settle_reasoning_prefill_attempt(
                turn_context,
                terminal_status=native_outcome,
                provider_started=native_dispatch.is_set(),
            )
        if (
            native_outcome not in {"failed", "unknown"}
            and self._reasoning_prefill_retry_contexts.get(assistant_message_id)
            is turn_context
        ):
            self._reasoning_prefill_retry_contexts.pop(assistant_message_id, None)

        if destination_authority is not None and destination_authority.is_current(self):
            try:
                destination_authority.store.settle_session_library_destination(
                    turn_context.session_id,
                    expected_attempt_id=turn_context.library_authority.attempt_id,
                    expected_message_id=assistant_message_id,
                )
            except KeyError:
                pass
        if citation_repair_session is not None:
            citation_repair_session.clear_governed_state()
        from .console_dispatch_repository import release_unowned_dispatch_locks

        release_unowned_dispatch_locks(self.store)  # TASK-33621.195
