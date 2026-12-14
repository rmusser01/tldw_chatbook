"""The setup probe in flight, as the layers below the controller see it (TASK-34100.28).

A setup probe (``ConsoleSubmissionOrigin.SETUP_PROBE``) is an ordinary
Console turn. Four places outside the controller still need to know that one
is running, and none may import the probe to find out (ADR-097: the probe
stays off boot and off ``_ui_ready``). Each looks this module up in
``sys.modules`` and does nothing when it was never loaded:

* ``ConsoleProviderGateway.stream_chat`` wraps its pre-send callback with
  :func:`observe_dispatch`, so the probe learns of the request when it goes
  out -- once Console's last pre-send gate has passed, right before the
  adapter sends (code review, Minor 1: not at preparation, which a stop
  during the pre-send wait never gets past) -- to compare its estimate with
  what was sent (AC#5) and start Console's first-token clock (review round
  r1). It hands each item until the first non-blank one to
  :func:`observe_answer` (the answer starting, reasoning included), and a
  failure to :func:`observe_probe_failure`, which records it for the probe's
  category (AC#7) and answers whether the readiness ledger must skip it: a
  400 that names a parameter only the probe set says nothing about the
  setup.
* ``ConsolePromptQueueCoordinator.activity`` makes a probe's session
  ineligible for the non-active terminal notices (:func:`session_in_flight`):
  the "Agent in ... finished" toast, its OS notification and the tab marker.
* ``ConversationLocalMarksService.set_console_terminal_with_cursor`` reports
  each terminal receipt it writes to :func:`observe_terminal_receipt`, which
  records it only for the probe whose turn wrote it (its own receipt).
* ``ConsoleRuntime._project_console_attention_marks`` passes its durable
  terminal marks through :func:`visible_attention_marks`, which drops a
  probe's own receipts while it is in flight, so a probe raises no
  "completed while hidden" toast and no nav "!" (AC#2); every other mark
  stays. Before it leaves flight the probe removes its own marks
  (:func:`acknowledge_probe_marks`); a refresh that read them before that
  still drops them, because acknowledged pairs stay hidden for the rest of
  the process.

The scope is a ``ContextVar``: it reaches the gateway's stream generator
through the submit task (and any task or thread started from it), and never
a send another task makes at the same time.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

#: The full name the gateway and the runtime look this module up by.
MODULE_NAME = "tldw_chatbook.Chat.console_setup_probe_scope"


@dataclass(eq=False)
class SetupProbeScope:
    """What one running probe learns from the layers below the controller.

    Attributes:
        session_id: The Console session the probe runs in.
        probe_parameters: Wire parameter names only the probe set (its cap,
            reasoning effort or thinking). A 400 naming one of them leaves
            shared readiness unchanged.
        conversation_id: The saved conversation, once it is known.
        failure: The provider failure the gateway saw, if any.
        dispatched_input_tokens: ``accounting.total_input_tokens`` of the
            request that went out; ``None`` until it does.
        dispatched_reply_cap: The reply cap that request carried.
        dispatched_fields: The resolution's cap and reasoning fields of the
            request that went out, for diagnostics.
        readiness_skipped: True once a probe-only 400 skipped the ledger.
        dispatched_at: ``time.monotonic()`` when the request went out: Console's
            last pre-send gate passed and the adapter was about to send.
        answered_at: ``time.monotonic()`` of the provider's first non-blank
            item (text, reasoning or anything else it streams).
        on_dispatch: Called (on the dispatching thread) when the request
            goes out; must be thread-safe.
        on_answer: Called (on the streaming thread) on the first non-blank
            item; must be thread-safe.
        on_blank: Called (on the streaming thread) for each blank text delta
            before the answer starts; must be thread-safe. Console's
            watchdog restarts its first-token wait on one (review round r2,
            R2-2).
    """

    session_id: str
    probe_parameters: frozenset[str] = frozenset()
    conversation_id: str | None = None
    failure: BaseException | None = None
    dispatched_input_tokens: int | None = None
    dispatched_reply_cap: int | None = None
    dispatched_fields: dict[str, Any] = field(default_factory=dict)
    readiness_skipped: bool = False
    dispatched_at: float | None = None
    answered_at: float | None = None
    on_dispatch: Callable[[], None] | None = field(default=None, repr=False)
    on_answer: Callable[[], None] | None = field(default=None, repr=False)
    on_blank: Callable[[], None] | None = field(default=None, repr=False)
    #: True while a turn whose caller went away is still settling: the scope
    #: stays in flight past ``probe_scope`` (:func:`hold_in_flight_until`).
    held: bool = field(default=False, repr=False)
    #: The probe turn's OWN terminal receipts, ``(conversation_id,
    #: receipt_id)``, recorded where the local-marks service writes them in
    #: the probe's context (the receipt its assistant row's metadata carries).
    #: Only these are hidden from attention and acknowledged; every other
    #: mark -- the user's earlier replies, another turn's -- stays (final
    #: check, Minor 1).
    own_receipts: set[tuple[str, str]] = field(default_factory=set, repr=False)
    #: True once the provider streamed text of its own (not Console's
    #: synthesized copy; final check, Minor 2).
    provider_text: bool = field(default=False, repr=False)
    #: The turn's stream signals, as the gateway received them: Console marks
    #: on them when it synthesized the reply's text itself
    #: (``synthetic_fallback_emitted``; coordinator ruling 2026-12-14).
    stream_signals: Any = field(default=None, repr=False)


_ACTIVE: contextvars.ContextVar[SetupProbeScope | None] = contextvars.ContextVar(
    "console_setup_probe_scope", default=None
)
_IN_FLIGHT: list[SetupProbeScope] = []
_IN_FLIGHT_LOCK = threading.Lock()
#: ``(conversation_id, receipt_id)`` pairs a probe acknowledged; bounded.
_ACKNOWLEDGED: deque[tuple[str, str]] = deque(maxlen=256)


def active_scope() -> SetupProbeScope | None:
    """Return the probe scope of the current task, if any."""
    return _ACTIVE.get()


@contextmanager
def probe_scope(scope: SetupProbeScope) -> Iterator[SetupProbeScope]:
    """Activate ``scope`` for this task and keep its receipts off attention.

    Args:
        scope: The probe's record.

    Yields:
        The same scope.
    """
    token = _ACTIVE.set(scope)
    with _IN_FLIGHT_LOCK:
        _IN_FLIGHT.append(scope)
    try:
        yield scope
    finally:
        _ACTIVE.reset(token)
        with _IN_FLIGHT_LOCK:
            if scope in _IN_FLIGHT and not scope.held:
                _IN_FLIGHT.remove(scope)


def hold_in_flight_until(
    scope: SetupProbeScope, task: Any, settled: Callable[[], None] | None = None
) -> None:
    """Keep ``scope`` in flight until ``task`` (the probe's turn) finishes.

    A caller that cancels a probe gets control back after a bounded drain;
    a stopped turn that has not settled by then is still a probe turn (code
    review, Minor 8). Its toast, tab marker and "!" stay suppressed until it
    finishes; then ``settled`` runs (the probe acknowledges the marks the
    turn left) and the scope leaves flight.

    Args:
        scope: The probe's record.
        task: The probe's ``submit_draft`` task.
        settled: Called once the task is done, before the scope leaves.
    """
    scope.held = True

    def release(_task: Any) -> None:
        try:
            if settled is not None:
                settled()
        except Exception:  # noqa: BLE001 -- releasing the scope must not fail
            pass
        finally:
            with _IN_FLIGHT_LOCK:
                scope.held = False
                if scope in _IN_FLIGHT:
                    _IN_FLIGHT.remove(scope)

    task.add_done_callback(release)


def observe_dispatch(
    resolution: Any,
    prepared: Any,
    before_provider_dispatch: Callable[[], Awaitable[None]] | None,
    stream_signals: Any = None,
) -> Callable[[], Awaitable[None]] | None:
    """Return the gateway's pre-send callback, noting an active probe's send.

    Args:
        resolution: The resolution the request is sent with.
        prepared: The prepared request about to be sent.
        before_provider_dispatch: The gateway's own pre-send callback (Console's
            last gate before the adapter sends), if any.
        stream_signals: The turn's stream signals; the probe reads from them
            whether Console synthesized the reply's text
            (:func:`reply_was_synthesized`).

    Returns:
        ``before_provider_dispatch`` itself outside a probe. For a probe, a
        callback that awaits it and, once it has passed, records the request
        as dispatched; a stop or failure inside it records nothing.
    """
    scope = _ACTIVE.get()
    if scope is None:
        return before_provider_dispatch
    if stream_signals is not None:
        scope.stream_signals = stream_signals

    async def dispatching() -> None:
        if before_provider_dispatch is not None:
            await before_provider_dispatch()
        _record_dispatch(scope, resolution, prepared)

    return dispatching


def reply_was_synthesized(scope: SetupProbeScope) -> bool:
    """Whether Console showed its own copy because the reply had no text.

    Console marks its stream signals when it synthesizes a reply's visible
    text ("Provider returned no assistant content.", or its unsupported-reply
    copy). That copy is Console's, not the model's: it is no reply
    (coordinator ruling 2026-12-14) -- unless the provider streamed text of
    its own too (final check, Minor 2).

    Args:
        scope: The probe's record.

    Returns:
        True when the turn's stream signals say so.
    """
    return (
        not scope.provider_text
        and getattr(scope.stream_signals, "synthetic_fallback_emitted", False) is True
    )


def _record_dispatch(scope: SetupProbeScope, resolution: Any, prepared: Any) -> None:
    if scope.dispatched_at is not None:
        return
    accounting = getattr(prepared, "accounting", None)
    capacity = getattr(prepared, "capacity", None)
    tokens = getattr(accounting, "total_input_tokens", None)
    cap = getattr(capacity, "effective_response_tokens", None)
    scope.dispatched_input_tokens = tokens if type(tokens) is int else None
    scope.dispatched_reply_cap = cap if type(cap) is int else None
    scope.dispatched_fields = {
        name: getattr(resolution, name, None)
        for name in (
            "provider",
            "model",
            "max_tokens",
            "reasoning_effort",
            "thinking_effort",
            "thinking_budget_tokens",
        )
    }
    scope.dispatched_at = time.monotonic()
    _notify(scope.on_dispatch)


def observe_answer(item: Any, synthetic: bool = False) -> bool:
    """Note the provider's items for an active probe.

    Console's first-token watchdog counts any item but a blank text delta as
    the answer starting (``stream_stall_watchdog._starts_the_answer``), a
    reasoning delta included, and restarts its wait on a blank delta inside
    the window; the probe's window follows the same rule (``on_blank``). The
    probe keeps watching until the provider's own text arrives, so it can
    tell it from Console's synthesized copy (``synthetic``).

    Args:
        item: One item the gateway is about to yield.
        synthetic: True for copy Console synthesized, not provider output.

    Returns:
        True when the stream needs no more calls: no probe is active, or the
        provider's own text has arrived. False while a probe still waits.
    """
    scope = _ACTIVE.get()
    if scope is None or scope.provider_text:
        return True
    if isinstance(item, str) and not item.strip():
        if scope.answered_at is None:
            _notify(scope.on_blank)
        return False
    if scope.answered_at is None:
        scope.answered_at = time.monotonic()
        _notify(scope.on_answer)
    if isinstance(item, str) and not synthetic:
        scope.provider_text = True
        return True
    return False


def _notify(callback: Callable[[], None] | None) -> None:
    if callback is None:
        return
    try:
        callback()
    except Exception:  # noqa: BLE001 -- an observer never breaks the send
        pass


def observe_probe_failure(resolution: Any, exc: BaseException) -> bool:
    """Record a probe's provider failure; say whether readiness must skip it.

    Args:
        resolution: The resolution the failed call used.
        exc: The provider failure.

    Returns:
        True when an active probe's 400 names a parameter only the probe
        set: the caller then leaves the readiness ledger untouched. False
        outside a probe, and for every other failure.
    """
    del resolution
    scope = _ACTIVE.get()
    if scope is None:
        return False
    scope.failure = exc
    from .console_setup_probe_failures import is_probe_parameter_rejection

    skip = is_probe_parameter_rejection(exc, scope.probe_parameters)
    scope.readiness_skipped = scope.readiness_skipped or skip
    return skip


def session_in_flight(session_id: str | None) -> bool:
    """Whether a probe is running in ``session_id`` (any task)."""
    if not session_id:
        return False
    with _IN_FLIGHT_LOCK:
        return any(scope.session_id == session_id for scope in _IN_FLIGHT)


def observe_terminal_receipt(conversation_id: str, receipt_id: str) -> None:
    """Record a terminal receipt written in an active probe's context.

    The local-marks service calls this for every terminal receipt it writes;
    only one written by the probe's own turn (whose task carries the scope)
    is recorded. It is the receipt the turn's assistant row carries in its
    metadata, written in the same transaction.

    Args:
        conversation_id: The receipt's conversation.
        receipt_id: The receipt id.
    """
    scope = _ACTIVE.get()
    if scope is None:
        return
    with _IN_FLIGHT_LOCK:
        scope.own_receipts.add((conversation_id, receipt_id))


def visible_attention_marks(
    runtime: Any, marks: tuple[tuple[str, str], ...]
) -> tuple[tuple[str, str], ...]:
    """Drop the terminal marks of a probe's own turn, in flight or acknowledged.

    Only a probe's own receipts are dropped: the user's earlier unseen
    replies and another turn's, even in the probe's conversation, stay, so
    the runtime announces each once (final check, Minor 1).

    Args:
        runtime: The Console runtime projecting attention (unused).
        marks: Durable ``(conversation_id, receipt_id)`` pairs.

    Returns:
        The marks attention may act on.
    """
    del runtime
    with _IN_FLIGHT_LOCK:
        hidden = set(_ACKNOWLEDGED)
        for scope in _IN_FLIGHT:
            hidden.update(scope.own_receipts)
    if not hidden:
        return marks
    return tuple(pair for pair in marks if pair not in hidden)


def acknowledge_probe_marks(
    service: Any,
    conversation_id: str | None,
    *,
    own: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
) -> int:
    """Remove the probe's own terminal marks from its conversation.

    Args:
        service: The ``ConversationLocalMarksService``.
        conversation_id: The probe's saved conversation.
        own: The probe turn's own receipts (``SetupProbeScope.own_receipts``,
            plus the receipt its assistant row carries). Any other mark --
            the user's earlier replies, another turn's -- stays.

    Returns:
        How many marks were removed.
    """
    if service is None or not conversation_id or not own:
        return 0
    removed = 0
    for pair in tuple(service.list_console_unseen_marks()):
        if pair[0] != conversation_id or pair not in own:
            continue
        with _IN_FLIGHT_LOCK:
            _ACKNOWLEDGED.append(pair)
        if service.acknowledge_console_unseen(*pair) is True:
            removed += 1
    return removed
