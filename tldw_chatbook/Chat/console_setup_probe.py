"""Setup's test message as a real Console turn (TASK-34100.28; spec D5).

The setup probe is not a second request path. It is one ordinary Console
turn, submitted through the app's Console runtime with
``ConsoleSubmissionOrigin.SETUP_PROBE`` and a turn-scoped probe profile, so
it passes Console's own admission, readiness, persistence and dispatch. The
seams it needs live in this package:

* ``console_setup_probe_profile`` -- the probe profile and reply cap (AC#3);
* ``console_setup_probe_observer`` -- streaming with no view (AC#4);
* ``console_setup_probe_conversation`` -- the reused saved conversation (AC#6);
* ``console_setup_probe_failures`` -- D5's failure categories (AC#7);
* ``console_setup_probe_scope`` -- what the gateway and the runtime see of a
  probe in flight (the estimate check, the readiness skip and the
  hidden-turn rule, AC#2/#5/#7).

None of these is imported at boot or before ``_ui_ready`` (ADR-097): the
gateway and the runtime look the scope module up in ``sys.modules``, the
controller and the store reach the profile and observer only from a probe.

API for TASK-34100.29 (Say hello). Every call takes the app; the runtime is
``app.console_runtime``, which works with no Console view mounted::

    estimate = await estimate_setup_probe(app, provider, model)
    # estimate.input_tokens, estimate.reply_cap: for the cost line; nothing sent
    result = await run_setup_probe(app, provider, model, on_chunk=show)
    # result.category, result.reply, result.first_token_seconds,
    # result.elapsed_seconds, result.conversation_id
    stop_setup_probe(app)  # Skip test / Esc: Console's own stop

Shared readiness changes only by Console's own rules (TASK-34100.2 AC#2): a
probe's 401, 404 or reply is recorded as any send's would be, and a 400
naming a parameter only the probe set records nothing. A first token that
never came records "no reply" exactly where Console's stall watchdog does
(``console_streaming_request``): the window starts when the request goes
out, any item the provider streams (reasoning included) starts the answer,
a blank delta inside the window restarts it, and once the window runs out
TASK-34100.3.2's grace still lets a refusal already on its way end the probe
as itself (a late 429 is "rate limited"). A probe that never dispatched never
records it. As in Console, a non-streaming reply's whole generation counts
against the window. ``first_token_seconds`` is measured the same way, from
dispatch to that first item: it is the number TASK-34100.29 shows.

What the probe saves (the rule TASK-34100.29 displays): a turn that reached
Console's acceptance is saved like any send, failures included -- a 401 or
404 leaves a "Setup test" conversation with the failed reply row. A probe
refused before acceptance (not ready, a local server not answering) and one
stopped before its turn was accepted leave none (Skip test while the probe
is still opening its session sends nothing). A caller that cancels
``run_setup_probe`` stops the turn and the probe lets it settle, bounded,
before the cancellation goes on. The probe is accepted on
Console's no-preparation path: it persists its rows as any '@'-reference send
does, writes no dispatch checkpoint and is not trace-captured (owner ruling
needed to change this; see the task notes, review round r1, F4).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from .console_setup_probe_failures import SetupProbeCategory
from .console_setup_probe_profile import ProbeReplyPlan

#: The prompt the test sends unless the user edits it (spec D5).
DEFAULT_PROBE_PROMPT = "Say hi in five words."


@dataclass(frozen=True)
class SetupProbeEstimate:
    """A prepare-only estimate of one probe request (AC#5).

    Attributes:
        ready: False when the provider is not ready to send.
        provider: The provider key.
        model: The model id.
        input_tokens: ``accounting.total_input_tokens`` of the prepared probe
            request; the dispatched request never exceeds it.
        reply_cap: The reply cap the prepared request carries.
        plan: The probe's cap and reasoning fields.
        visible_copy: Why the provider is not ready, when it is not.
    """

    ready: bool
    provider: str
    model: str
    input_tokens: int | None
    reply_cap: int | None
    plan: ProbeReplyPlan
    visible_copy: str = ""


@dataclass(frozen=True)
class SetupProbeResult:
    """How one probe ended.

    Attributes:
        category: The outcome (``REPLIED`` or one of D5's failures).
        provider: The provider key.
        model: The model id.
        reply: The reply text the transcript kept ("" when none, and when
            Console synthesized it: its copy is then in ``visible_copy``).
        conversation_id: The saved "Setup test" conversation, if any.
        first_token_seconds: Seconds from dispatch to the provider's first
            item, reasoning included -- the measure the first-token window
            judges, and the one TASK-34100.29 shows ("first token in N s").
            ``None`` when no answer came.
        elapsed_seconds: Seconds from submit to the end of the turn.
        visible_copy: The turn's own text, by how it ended (re-review,
            Minor 4): for a reply, the reply text Console kept; for a
            stopped turn, the partial reply, or Console's stop copy when
            none came; for a refusal or failure, Console's sanitized
            failure copy (key-shaped text hidden), which is what
            TASK-34100.29 renders, escaped as any reply. Empty when the
            probe sent nothing (a Skip before its turn was submitted).
        readiness_skipped: True when a probe-only 400 left readiness alone.
        dispatched_input_tokens: Input tokens of the request actually sent.
        dispatched_reply_cap: The reply cap that request carried.
        dispatched_fields: The resolution's cap and reasoning fields at dispatch.
        failure: The RAW exception the probe saw (the provider's, or the
            one Console's turn raised), for classification and tests
            only. Its text is unsanitized and may carry the provider's
            body: never render ``str(failure)`` -- render
            ``visible_copy`` (code review, Minor 7).
    """

    category: SetupProbeCategory
    provider: str
    model: str
    reply: str = ""
    conversation_id: str | None = None
    first_token_seconds: float | None = None
    elapsed_seconds: float = 0.0
    visible_copy: str = ""
    readiness_skipped: bool = False
    dispatched_input_tokens: int | None = None
    dispatched_reply_cap: int | None = None
    dispatched_fields: Mapping[str, Any] = field(default_factory=dict)
    failure: BaseException | None = field(default=None, repr=False, compare=False)


@dataclass(eq=False)
class _Running:
    session_id: str | None = None
    task: asyncio.Task[Any] | None = None
    stopped: bool = False


#: The probe in flight, keyed by the app it runs in (one at a time per app).
#: ``session_id`` and ``task`` are ``None`` while it is still opening its
#: session; a stop then is kept and honoured before anything is sent.
_RUNNING: dict[int, _Running] = {}
#: How long a probe whose caller went away waits for its stopped turn.
_CALLER_GONE_DRAIN_SECONDS = 5.0


def setup_probe_controller(app: Any) -> Any | None:
    """Return the app's Console controller, building it with no view if needed.

    Args:
        app: The application.

    Returns:
        The ``ConsoleChatController``, or ``None`` when Console cannot start.
    """
    runtime = app.console_runtime
    controller = runtime.chat_controller if runtime is not None else None
    if controller is not None:
        return controller
    from .console_launch_wake import _ensure_launch_runtime

    return _ensure_launch_runtime(app)


def _probe_settings_selection(controller: Any, provider: str, model: str) -> Any:
    """The selection a new probe session's settings resolve to."""
    from .console_chat_controller import build_console_provider_selection_from_settings
    from .console_chat_models import ConsoleWorkspaceContext
    from .console_setup_probe_conversation import probe_session_settings

    return build_console_provider_selection_from_settings(
        probe_session_settings(controller, provider, model),
        app_config=controller.provider_config(),
        workspace_context=ConsoleWorkspaceContext(),
    )


async def estimate_setup_probe(
    app: Any, provider: str, model: str, prompt: str = DEFAULT_PROBE_PROMPT
) -> SetupProbeEstimate:
    """Prepare the probe request without sending it (AC#5).

    Uses the gateway's own ``prepare_chat_request`` on the exact rows a probe
    sends (``PLAIN_CHAT_SYSTEM_PROMPT`` and the prompt), with the probe's cap
    and reasoning fields. No session, conversation or provider call is made.

    Args:
        app: The application.
        provider: The provider key.
        model: The model id.
        prompt: The test prompt.

    Returns:
        The estimate; ``ready`` is False when the provider cannot send.
    """
    from .console_setup_probe_profile import (
        probe_reply_plan,
        probe_selection,
        probe_wire_rows,
    )

    prompt = prompt.strip()
    plan = probe_reply_plan(provider, model)
    controller = setup_probe_controller(app)
    if controller is None:
        return SetupProbeEstimate(
            False, provider, model, None, None, plan, "Console could not start."
        )
    gateway = controller.provider_gateway
    selection = probe_selection(
        _probe_settings_selection(controller, provider, model), plan, model=model
    )
    resolution = await gateway.resolve_for_send(selection)
    if not resolution.ready or not resolution.model:
        return SetupProbeEstimate(
            False,
            provider,
            model,
            None,
            None,
            plan,
            str(getattr(resolution, "visible_copy", "") or ""),
        )
    prepared = gateway.prepare_chat_request(resolution, probe_wire_rows(prompt))
    return SetupProbeEstimate(
        True,
        provider,
        model,
        prepared.accounting.total_input_tokens,
        prepared.capacity.effective_response_tokens,
        plan,
    )


def stop_setup_probe(app: Any) -> bool:
    """Stop the probe in flight through Console's own stop (Skip test, Esc).

    Args:
        app: The application.

    Returns:
        True when a probe was running. A probe still opening its session
        sends nothing once stopped (review round r2, R2-4).
    """
    running = _RUNNING.get(id(app))
    if running is None or (running.task is not None and running.task.done()):
        return False
    running.stopped = True
    if running.task is None:
        return True
    runtime = app.console_runtime
    controller = runtime.chat_controller if runtime is not None else None
    if controller is not None:
        controller.signal_stop(session_id=running.session_id)
    running.task.cancel()
    return True


def _first_token_window(provider: str, override: float | None) -> float | None:
    if override is not None:
        return override if override > 0 else None
    from .stream_stall_watchdog import (
        _configured_stall_window,
        first_token_timeout_seconds,
    )

    return first_token_timeout_seconds(provider, stall_timeout=_configured_stall_window())


def _record_no_reply(provider: str, model: str) -> None:
    """A first token that never came, as Console's stall watchdog records it."""
    from .console_session_settings import CONSOLE_SEND_OUTCOMES

    try:
        CONSOLE_SEND_OUTCOMES.record_no_reply(provider, model)
    except Exception:  # noqa: BLE001 - bookkeeping never masks the outcome
        logger.debug("setup probe no-reply record failed")


async def _settle_first_answer(
    task: asyncio.Future[Any],
    dispatched: asyncio.Event,
    answered: asyncio.Event,
    blanked: asyncio.Event,
    window: float | None,
    scope: Any,
) -> bool:
    """Wait as Console's first-token watchdog does; True when the stall is final.

    The window starts at dispatch (``dispatched``). Inside it, the first
    non-blank item (``answered``) or the turn's end settles it, and a blank
    delta (``blanked``) restarts it, as ``watch_content_stalls`` does for a
    cold server still reading the prompt (review round r2, R2-2). Once it
    runs out, TASK-34100.3.2's grace keeps waiting, and a blank delta no
    longer extends it: a reply that starts there is shown, a refusal the
    provider sent (``is_definite_provider_refusal``) ends the probe as
    itself, and anything else -- the grace running out, a transport failure,
    the stream ending with no answer -- is the stall.
    """
    from .provider_failures import is_definite_provider_refusal
    from .stream_stall_watchdog import FIRST_TOKEN_OUTCOME_GRACE_SECONDS

    async def until(events: tuple[asyncio.Event, ...], seconds: float | None) -> bool:
        waiters = {asyncio.ensure_future(event.wait()) for event in events}
        try:
            done, _pending = await asyncio.wait(
                {task, *waiters}, timeout=seconds, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for waiter in waiters:
                waiter.cancel()
        return bool(done)

    await until((dispatched,), None)
    if task.done() or window is None:
        return False
    while True:
        blanked.clear()
        if not await until((answered, blanked), window):
            break
        if answered.is_set() or task.done():
            return False
        # A blank delta inside the window: the wait starts again.
    if not await until((answered,), FIRST_TOKEN_OUTCOME_GRACE_SECONDS):
        return True
    if answered.is_set():
        return False
    failure = scope.failure
    return not (failure is not None and is_definite_provider_refusal(failure))


def _saved(store: Any, session: Any, assistant_id: str | None) -> tuple[bool, str]:
    """Whether the reply is saved, and the text the transcript kept."""
    if assistant_id is None:
        return False, ""
    try:
        message = store.get_message(assistant_id)
    except KeyError:
        return False, ""
    saved = bool(
        session.persisted_conversation_id
        and message.persisted_message_id
        and message.status == "complete"
    )
    return saved, message.content or ""


def _reached_cap(store: Any, assistant_id: str | None, cap: int | None) -> bool:
    """Whether the reply's reported output reached the dispatched cap.

    Re-review (Minor 2): the evidence a reply with no visible text stopped at
    the length limit. The stream's finish reason never reaches this layer,
    so the usage Console attached to the reply is the only evidence; without
    it (llama.cpp reports no usage, a failed stream keeps none) the answer is
    no.
    """
    if assistant_id is None or type(cap) is not int or cap <= 0:
        return False
    try:
        usage = store.get_message(assistant_id).usage
    except KeyError:
        return False
    output = getattr(usage, "output", None)
    return type(output) is int and output >= cap


async def _local_server_down(controller: Any, provider: str, model: str) -> bool:
    """Whether a self-hosted provider's server refused the probe by not answering.

    Console's readiness refuses a send to an unreachable llama.cpp server
    before dispatch, with copy and no structured cause. The probe asks the
    gateway's own reachability check of the endpoint that send resolved.
    """
    from .provider_readiness import is_self_hosted_provider

    if not is_self_hosted_provider(provider):
        return False
    gateway = controller.provider_gateway
    resolution = await gateway.resolve_for_send(
        _probe_settings_selection(controller, provider, model)
    )
    base_url = resolution.base_url
    if resolution.ready or not base_url:
        return False
    return not await gateway.is_reachable(base_url, api_key=resolution.api_key)


def _outcome(
    result: Any,
    scope: Any,
    *,
    provider: str,
    timed_out: bool,
    stopped: bool,
    saved: bool,
    escaped: BaseException | None = None,
    replied: bool = False,
    at_cap: bool = False,
    synthesized: bool = False,
) -> SetupProbeCategory:
    from .console_chat_models import ConsoleRunStatus
    from .console_setup_probe_failures import (
        categorize_failure,
        is_thinking_capture_failure,
    )

    # The provider answered (its first item came), nothing visible did, and
    # the reply's reported output reached the cap: the model used the whole
    # cap thinking (code review, IMPORTANT 1). Without that evidence a stream
    # that thought and then failed (an SSE error event Console's parser
    # drops) would read as a working setup (re-review, Minor 2).
    thought_only = (
        not replied and not stopped and at_cap and scope.answered_at is not None
    )
    if timed_out:
        return SetupProbeCategory.FIRST_TOKEN_TOO_SLOW
    if scope.failure is not None:
        if thought_only and is_thinking_capture_failure(scope.failure):
            # An inline <think> block still open when the reply ended.
            return SetupProbeCategory.REPLIED_THINKING_ONLY
        return categorize_failure(
            scope.failure, provider=provider, probe_parameters=scope.probe_parameters
        )
    if stopped:
        return SetupProbeCategory.STOPPED
    if escaped is not None:
        # Console's turn raised after the provider answered: saving or
        # settling the reply failed (D5: "a chatbook problem, not your setup").
        return SetupProbeCategory.REPLY_NOT_SAVED if replied else SetupProbeCategory.OTHER
    if result is None or not result.accepted:
        return SetupProbeCategory.OTHER
    status = result.terminal_status
    if status is ConsoleRunStatus.STOPPED:
        return SetupProbeCategory.STOPPED
    if synthesized:
        # The turn's only text is Console's own (an empty hosted reply shown as
        # "Provider returned no assistant content."): no reply (coordinator
        # ruling 2026-12-14), unless the usage shows the cap spent thinking.
        if thought_only:
            return SetupProbeCategory.REPLIED_THINKING_ONLY
        return SetupProbeCategory.OTHER
    if status is not ConsoleRunStatus.COMPLETED:
        # The reply streamed and no provider failure was seen, yet the turn
        # failed: Console caught a failure to save it (a transient "database
        # is locked" on the reply's 'complete' write; review round r2, R2-1).
        if replied:
            return SetupProbeCategory.REPLY_NOT_SAVED
        # Only thinking streamed: "Provider stream ended without content."
        if thought_only:
            return SetupProbeCategory.REPLIED_THINKING_ONLY
        return SetupProbeCategory.OTHER
    return SetupProbeCategory.REPLIED if saved else SetupProbeCategory.REPLY_NOT_SAVED


def _settled_late(runtime: Any, marks: Any, session: Any, scope: Any) -> None:
    """A turn whose caller left has settled: clear its marks, refresh attention."""
    from .console_setup_probe_scope import acknowledge_probe_marks

    acknowledge_probe_marks(
        marks, session.persisted_conversation_id, own=frozenset(scope.own_receipts)
    )
    if runtime is not None:
        runtime.request_console_attention_refresh()


def _own_receipts(store: Any, scope: Any, assistant_id: str | None) -> frozenset[Any]:
    """The probe turn's own terminal receipts.

    The receipts the local-marks service recorded in the probe's context, and
    the one the turn's assistant row carries in its metadata (the two match:
    chat_persistence_service refuses a receipt its metadata does not carry).
    """
    from .message_metadata import terminal_receipt_id_for_message

    own = set(scope.own_receipts)
    if assistant_id is not None and scope.conversation_id:
        try:
            receipt = terminal_receipt_id_for_message(store.get_message(assistant_id))
        except KeyError:
            receipt = ""
        if receipt:
            own.add((str(scope.conversation_id), receipt))
    return frozenset(own)


def _first_token_seconds(
    scope: Any, first_chunk_at: float | None, submitted_at: float, timed_out: bool
) -> float | None:
    """Seconds from dispatch to the provider's first item (review round r2, V2-4).

    The measure the first-token window judges: from the request going out
    (not from submit, which also counts admission, readiness and request
    preparation) to the first item that starts the answer, reasoning
    included. Falls back to the first visible chunk, and to submit, when
    the gateway did not note them.
    """
    if timed_out:
        return None
    answer = scope.answered_at if scope.answered_at is not None else first_chunk_at
    if answer is None:
        return None
    origin = scope.dispatched_at if scope.dispatched_at is not None else submitted_at
    return max(0.0, answer - origin)


async def run_setup_probe(
    app: Any,
    provider: str,
    model: str,
    prompt: str = DEFAULT_PROBE_PROMPT,
    *,
    on_chunk: Callable[[str], None] | None = None,
    first_token_timeout: float | None = None,
) -> SetupProbeResult:
    """Send setup's test message as one real Console turn and report it.

    The turn is saved to the "Setup test · <provider> · <model>"
    conversation (reused for this provider and model), never becomes the
    active Console tab, never clears a composer or enters prompt history,
    and raises no hidden-turn toast or nav "!".

    Args:
        app: The application.
        provider: The provider key.
        model: The model id.
        prompt: The test prompt.
        on_chunk: Called with each streamed chunk of visible reply text, on
            the thread that appends it.
        first_token_timeout: Seconds from dispatch to wait for the first
            item before TASK-34100.3.2's grace; ``None`` uses Console's own
            first-token window, ``0`` waits forever.

    Returns:
        The outcome.
    """
    from tldw_chatbook.Agents.agent_models import ConsoleSubmissionOrigin

    from .console_configuration_preparation import publish_cold_skill_trust
    from .console_setup_probe_conversation import (
        probe_session_settings,
        close_probe_session,
        open_probe_session,
        remember_probe_conversation,
    )
    from .console_setup_probe_observer import subscribe_stream_chunks
    from .console_setup_probe_profile import probe_configuration, probe_reply_plan
    from .console_setup_probe_scope import (
        SetupProbeScope,
        acknowledge_probe_marks,
        hold_in_flight_until,
        probe_scope,
        reply_was_synthesized,
    )

    prompt = prompt.strip()
    controller = setup_probe_controller(app)
    if controller is None:
        return SetupProbeResult(
            SetupProbeCategory.OTHER, provider, model, visible_copy="Console could not start."
        )
    if id(app) in _RUNNING:
        return SetupProbeResult(
            SetupProbeCategory.OTHER,
            provider,
            model,
            visible_copy="A setup test is already running.",
        )
    running = _RUNNING[id(app)] = _Running()
    runtime = app.console_runtime
    session = None
    opened = False
    result = None
    timed_out = False
    caller_gone = False
    first_at: float | None = None
    escaped: Exception | None = None
    streamed: list[str] = []
    visible_copy = ""
    started = time.monotonic()
    try:
        session, opened = await open_probe_session(app, controller, provider, model)
        running.session_id = session.id
        plan = probe_reply_plan(provider, model)
        # A cold Home has not built the skill trust a capture reads; the
        # Buddy and fleet-wake senders build it the same way (TASK-41507).
        await publish_cold_skill_trust(app)
        base = controller.resolve_turn_configuration_snapshot(session.id)
        own = probe_session_settings(controller, provider, model)
        configuration = probe_configuration(
            base,
            plan,
            model=model,
            selection=_probe_settings_selection(controller, provider, model),
            settings=own,
        )
        if running.stopped:
            # Skip test while the probe opened its session (review round r2,
            # R2-4): nothing was sent and nothing is.
            return SetupProbeResult(
                SetupProbeCategory.STOPPED,
                provider,
                model,
                elapsed_seconds=time.monotonic() - started,
            )
        marks = runtime.console_local_marks_service() if runtime is not None else None
        loop = asyncio.get_running_loop()
        dispatched = asyncio.Event()
        answered = asyncio.Event()
        blanked = asyncio.Event()
        scope = SetupProbeScope(
            session_id=session.id,
            probe_parameters=plan.changed_parameters(own),
            conversation_id=session.persisted_conversation_id,
            on_dispatch=lambda: loop.call_soon_threadsafe(dispatched.set),
            on_answer=lambda: loop.call_soon_threadsafe(answered.set),
            on_blank=lambda: loop.call_soon_threadsafe(blanked.set),
        )

        def observe(_message_id: str, chunk: str) -> None:
            # Runs on the thread that appends the chunk.
            nonlocal first_at
            if first_at is None:
                first_at = time.monotonic()
            streamed.append(chunk)
            if on_chunk is not None:
                on_chunk(chunk)

        unsubscribe = subscribe_stream_chunks(controller.store, session.id, observe)
        try:
            with probe_scope(scope):
                started = time.monotonic()
                task = running.task = asyncio.ensure_future(
                    controller.submit_draft(
                        prompt,
                        session_id=session.id,
                        origin=ConsoleSubmissionOrigin.SETUP_PROBE,
                        preserve_composer=True,
                        configuration=configuration,
                    )
                )
                window = _first_token_window(provider, first_token_timeout)
                try:
                    stalled = await _settle_first_answer(
                        task, dispatched, answered, blanked, window, scope
                    )
                except asyncio.CancelledError:
                    # The caller went away (review round r2, R2-9): stop the
                    # turn it started and let it settle, bounded, so the
                    # probe cleans up as on any other end; then go on
                    # cancelling.
                    caller_gone = running.stopped = True
                    stalled = False
                    controller.signal_stop(session_id=session.id)
                    task.cancel()
                    await asyncio.wait({task}, timeout=_CALLER_GONE_DRAIN_SECONDS)
                    if not task.done():
                        # Still settling: it stays a probe turn until it ends
                        # (code review, Minor 8).
                        hold_in_flight_until(
                            scope,
                            task,
                            lambda: _settled_late(runtime, marks, session, scope),
                        )
                if stalled and not running.stopped:
                    timed_out = True
                    if not task.done():
                        controller.signal_stop(session_id=session.id)
                        task.cancel()
                try:
                    if task.done() or not caller_gone:
                        result = await task
                except asyncio.CancelledError:
                    if not (timed_out or running.stopped):
                        raise
                except Exception as exc:  # noqa: BLE001 -- reported, never raised at setup
                    escaped = exc
                    logger.warning(
                        "setup probe turn raised ({})", type(exc).__name__
                    )
                scope.conversation_id = session.persisted_conversation_id
                # A turn Console failed after the stream (an empty reply) has
                # no copy on its result; its run state does, until the probe's
                # session closes (code review, IMPORTANT 1).
                visible_copy = str(getattr(result, "visible_copy", "") or "")
                if not visible_copy:
                    visible_copy = str(
                        controller.run_state_for(session.id).visible_copy or ""
                    )
                acknowledge_probe_marks(
                    marks,
                    scope.conversation_id,
                    own=_own_receipts(
                        controller.store,
                        scope,
                        getattr(result, "assistant_message_id", None),
                    ),
                )
        finally:
            unsubscribe()
            if runtime is not None:
                runtime.request_console_attention_refresh()
        elapsed = time.monotonic() - started
        if timed_out and scope.dispatched_at is not None:
            fields = scope.dispatched_fields
            _record_no_reply(
                fields.get("provider") or provider, fields.get("model") or model
            )
        assistant_id = getattr(result, "assistant_message_id", None)
        saved, reply = _saved(controller.store, session, assistant_id)
        at_cap = _reached_cap(controller.store, assistant_id, scope.dispatched_reply_cap)
        synthesized = reply_was_synthesized(scope)
        if synthesized:
            # Console's copy is in visible_copy; the model wrote nothing.
            reply = ""
            streamed.clear()
        reply = reply or "".join(streamed)
        category = _outcome(
            result,
            scope,
            provider=provider,
            timed_out=timed_out,
            stopped=running.stopped,
            saved=saved,
            escaped=escaped,
            replied=first_at is not None and not synthesized,
            at_cap=at_cap,
            synthesized=synthesized,
        )
        if (
            category is SetupProbeCategory.OTHER
            and not caller_gone
            and result is not None
            and not result.accepted
            and scope.dispatched_input_tokens is None
            and await _local_server_down(controller, provider, model)
        ):
            category = SetupProbeCategory.LOCAL_SERVER_NOT_ANSWERING
        if scope.conversation_id:
            try:
                remember_probe_conversation(app, scope.conversation_id, provider, model)
            except Exception as exc:  # noqa: BLE001 -- the next test opens a new one
                logger.warning(
                    "setup probe mark write failed ({})", type(exc).__name__
                )
    finally:
        _RUNNING.pop(id(app), None)
        if opened and session is not None:
            await close_probe_session(app, controller, session.id)
    if caller_gone:
        raise asyncio.CancelledError
    return SetupProbeResult(
        category,
        provider,
        model,
        reply=reply,
        conversation_id=scope.conversation_id,
        first_token_seconds=_first_token_seconds(scope, first_at, started, timed_out),
        elapsed_seconds=elapsed,
        visible_copy=visible_copy,
        readiness_skipped=scope.readiness_skipped,
        dispatched_input_tokens=scope.dispatched_input_tokens,
        dispatched_reply_cap=scope.dispatched_reply_cap,
        dispatched_fields=dict(scope.dispatched_fields),
        failure=scope.failure if scope.failure is not None else escaped,
    )
