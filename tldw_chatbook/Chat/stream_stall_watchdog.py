"""TASK-26003: content-stall watchdog for streamed provider responses.

A provider -- or a proxy/gateway in front of one -- can emit keep-alive or
heartbeat frames without ever producing new content, holding a run open until
the wall budget expires: the transport read timeout never fires because bytes
keep arriving. Keep-alive frames are filtered upstream (a decoded stream item is
dropped before it reaches the consumer), so a CONTENT-idle watchdog at the
consumption boundary is sufficient and does not need to see raw bytes:

- Only real items (content, thinking, tool-call deltas) reach the consumer, so
  only they reset the clock -- keep-alives inherently cannot (AC#2).
- It terminates a contentless stream regardless of transport bytes (AC#1),
  freeing the run. NOTE: it closes the item source, which unwinds the
  consumer -- but a sync provider whose worker thread is blocked inside a
  single wedged read is not aborted by that close (the read ends only when
  the connection drops). Bounding the RUN is the guarantee here; truly
  aborting a blocked provider read is TASK-30015.
- A slow-but-productive stream keeps yielding items, so it never trips (AC#5).
- TASK-34100.3.2: when the FIRST item's window runs out, the read stays open
  for a short grace window before the source is closed. A provider whose
  refusal is already on its way (a handler that retried a 429 itself, so the
  final 429 lands after the window) then ends the turn with that refusal,
  exactly as an in-window one would, and a reply that starts in it is shown
  (code review item 1); with nothing in the grace window, the first-token
  stall is raised as before. Only a failure the caller counts as a definite
  outcome leaves the grace (a transport read timeout there is no answer),
  and a caller's ``end_grace_when`` (a redirect) skips it: the stall then
  says so (``redirected``, review r2).

The stall is reported as a distinct exception so callers can tell it apart from
a network error and from a user cancel (AC#3).
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from typing import AsyncIterator, Callable, Optional, TypeVar

_T = TypeVar("_T")

#: Default content-idle ceiling. Long enough that legitimate slow generation
#: (large responses, quiet thinking that still emits deltas) does not trip;
#: short enough that a wedged stream does not ride the wall budget.
DEFAULT_STALL_TIMEOUT_SECONDS = 90.0

#: Default number of stalls against one provider in a session before a warning
#: is surfaced instead of silently continuing (AC#4).
DEFAULT_STALL_WARN_THRESHOLD = 2

#: TASK-34100.5 AC#5: a self-hosted model's FIRST token can take minutes (a
#: cold load plus CPU prompt processing). Gaps between tokens keep the stall
#: window; only the wait for the first one is longer.
DEFAULT_LOCAL_FIRST_TOKEN_TIMEOUT_SECONDS = 300.0


class StreamStallError(RuntimeError):
    """A stream produced no new content within the stall timeout (AC#3).

    Distinct from transport/network errors and from ``CancelledError`` so the
    caller can report a stall honestly rather than as a generic failure.

    Args:
        timeout_seconds: The content-idle window that elapsed with no new item.
        provider: Optional provider label for the message.
        first_token: No content arrived inside the first-token window (or
            the grace window after it).
        redirected: TASK-34100.3.2 review r2: the caller's ``end_grace_when``
            ended the grace (the Console passes its redirect probe), so the
            correction could not run on this turn.
    """

    def __init__(
        self,
        timeout_seconds: float,
        provider: Optional[str] = None,
        *,
        first_token: bool = False,
        redirected: bool = False,
    ) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.provider = provider
        #: True when NO content arrived inside the first-token window.
        self.first_token = bool(first_token)
        #: True when a redirect ended the grace after the first-token window.
        self.redirected = self.first_token and bool(redirected)
        detail = f" (provider={provider})" if provider else ""
        what = "no first token" if self.first_token else "no content"
        message = f"stream produced {what} for {self.timeout_seconds:g}s{detail}"
        if self.redirected:
            message += "; a redirect ended the wait"
        super().__init__(message)


def first_token_timeout_seconds(
    provider: Optional[str], *, stall_timeout: float
) -> Optional[float]:
    """The window for a stream's FIRST item (TASK-34100.5 AC#5).

    Precedence follows the project rule env -> config.toml -> default:
    ``TLDW_FIRST_TOKEN_TIMEOUT_SECONDS``, then ``[chat_defaults]
    first_token_timeout_seconds``, then
    :data:`DEFAULT_LOCAL_FIRST_TOKEN_TIMEOUT_SECONDS` for self-hosted
    (keyless) providers and the stall window for everything else. Never
    shorter than the stall window; ``None`` when the watchdog is disabled.

    Args:
        provider: Provider key of the call.
        stall_timeout: The between-items stall window in force.

    Returns:
        Seconds to wait for the first item, or ``None`` (watchdog off).
    """
    import math
    import os

    if stall_timeout is None or stall_timeout <= 0:
        return None
    raw: object = os.environ.get("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS")
    if raw is None or not str(raw).strip():
        from tldw_chatbook.config import get_cli_setting

        raw = get_cli_setting("chat_defaults", "first_token_timeout_seconds", None)
    value: Optional[float] = None
    if raw is not None and str(raw).strip():
        try:
            value = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            value = None
        if value is not None and not math.isfinite(value):
            value = None
    if value is None:
        from tldw_chatbook.Chat.provider_readiness import is_self_hosted_provider

        local = is_self_hosted_provider(provider)
        value = DEFAULT_LOCAL_FIRST_TOKEN_TIMEOUT_SECONDS if local else stall_timeout
    return max(float(value), float(stall_timeout))


def _configured_stall_window() -> float:
    """The gap window in force: env, then config, then the default.

    The same precedence as ``console_agent_bridge._stall_timeout_seconds``,
    read here so the transport layer need not import the bridge.
    """
    import math
    import os

    raw: object = os.environ.get("TLDW_STREAM_STALL_TIMEOUT_SECONDS")
    if raw is None or not str(raw).strip():
        from tldw_chatbook.config import get_cli_setting

        raw = get_cli_setting(
            "chat_defaults", "stream_stall_timeout_seconds", DEFAULT_STALL_TIMEOUT_SECONDS
        )
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_STALL_TIMEOUT_SECONDS
    return value if math.isfinite(value) else DEFAULT_STALL_TIMEOUT_SECONDS


#: How much longer than the first-token window a self-hosted server's HTTP
#: read timeout runs, so the watchdog -- not the transport -- decides.
FIRST_TOKEN_READ_TIMEOUT_MARGIN_SECONDS = 30.0


def self_hosted_read_timeout(configured: float) -> float:
    """A self-hosted chat request's HTTP read timeout (review round 1, B-F1).

    Live: a Custom OpenAI-compatible endpoint's 120 s read timeout fired
    before the 300 s first-token window, so a cold model's slow first token
    surfaced as a retryable network error instead of the first-token copy.
    The read timeout is never shorter than the first-token window plus
    :data:`FIRST_TOKEN_READ_TIMEOUT_MARGIN_SECONDS`.

    Args:
        configured: The handler's configured read timeout in seconds.

    Returns:
        ``configured`` raised to the floor (unchanged when the floor cannot
        be read).
    """
    try:
        window = first_token_timeout_seconds(
            "llama_cpp", stall_timeout=_configured_stall_window()
        )
    except Exception:  # noqa: BLE001 -- the floor is best effort
        return configured
    if window is None:
        return configured
    return max(configured, window + FIRST_TOKEN_READ_TIMEOUT_MARGIN_SECONDS)


#: TASK-34100.3.2: how long a first-token read stays open after its window
#: runs out, for an outcome already on its way. Live, Moonshot's handler
#: retried an overloaded 429 itself and raised the final one seconds after the
#: 90 s window, when the read had already been cancelled: the turn said "no
#: first token" and the trace call was left dispatch-unknown. Short and fixed
#: (``first_token_timeout_seconds`` is the setting for a longer wait); a reply
#: that starts in it is shown (code review item 1), and a Stop ends it at once.
FIRST_TOKEN_OUTCOME_GRACE_SECONDS = 10.0


#: How often a stream that is waiting for its next item re-reads its consumer's
#: stop predicate (TASK-33666). Half a second is what a Stop already waits out
#: during a model-retry backoff (``agent_runtime``).
STOP_POLL_SECONDS = 0.5


class _Stopped(Exception):
    """The consumer's stop predicate turned true while a read was waiting."""


class _GraceEnded(Exception):
    """The caller's ``end_grace_when`` ended the grace window (a redirect)."""


class _NoOutcomeInGrace(Exception):
    """Inside the grace window the read ended with no answer and no outcome.

    The stream's end, or a failure the caller does not count as an outcome:
    the first-token stall stands. (An item is returned: a non-blank one is
    the reply starting, code review item 1; a blank delta passes through
    and the read goes on until the same grace deadline, re-review item 2.)
    """


def _starts_the_answer(item: object) -> bool:
    """Whether ``item`` is the answer starting: anything but a blank text delta.

    Review round 1 (A-F5): a cold server still reading the prompt streams a
    stray blank delta; that is not the answer starting.
    """
    return not (isinstance(item, str) and not item.strip())


async def _next_item(
    it: AsyncIterator[_T],
    window: Optional[float],
    should_stop: Optional[Callable[[], bool]],
    grace: float = 0.0,
    *,
    grace_outcome: Optional[Callable[[BaseException], bool]] = None,
    end_grace_when: Optional[Callable[[], bool]] = None,
    grace_deadline: Optional[float] = None,
) -> tuple[_T, Optional[float]]:
    """Await ``it``'s next item, re-reading ``should_stop`` while none arrives.

    The read stays inline in the caller's task, exactly as under
    ``asyncio.wait_for``: a stop ends it through the same ``asyncio.timeout``
    cancellation the stall window uses, so the source sees one teardown path.

    Args:
        it: The source iterator.
        window: Seconds to wait for the item; ``None`` waits for ever.
        should_stop: The consumer's stop predicate, or ``None``.
        grace: TASK-34100.3.2: how much longer the read stays open once
            ``window`` has run out.
        grace_outcome: Which failures raised inside ``grace`` are the
            stream's outcome and propagate unchanged; any other is
            :class:`_NoOutcomeInGrace`. ``None``: every failure is one.
        end_grace_when: Read when ``window`` runs out and every
            :data:`STOP_POLL_SECONDS` after: once true, the grace ends at once
            (review round r1: a redirect never waits it out) with
            :class:`_GraceEnded`.
        grace_deadline: Re-review item 2: the loop time a grace already under
            way ends (a blank delta arrived in it). The read is in that grace
            from the start and its limit is this deadline, carried across
            reads and never reset; ``window`` and ``grace`` are then unused.

    Returns:
        The item, and the grace deadline when it arrived inside a grace (the
        caller carries it past a blank delta), else ``None``.

    Raises:
        _Stopped: ``should_stop()`` turned true before an item arrived.
        _GraceEnded: ``end_grace_when()`` ended the grace (review r2).
        _NoOutcomeInGrace: After ``window``, inside ``grace``, the stream
            ended or a failure ``grace_outcome`` refused.
        TimeoutError: ``window`` (plus ``grace``), or ``grace_deadline``,
            passed with no item.
    """
    loop = asyncio.get_running_loop()
    started = loop.time()
    carried = grace_deadline is not None
    if carried:
        window_end: Optional[float] = started
        deadline: Optional[float] = grace_deadline
        limit: Optional[float] = max(0.0, grace_deadline - started)
    else:
        grace = max(0.0, grace) if window is not None else 0.0
        window_end = None if window is None else started + window
        deadline = None if window is None or grace <= 0 else started + window + grace
        limit = None if window is None else window + grace

    def in_grace() -> bool:
        return carried or (deadline is not None and loop.time() > window_end)

    stopped = grace_ended = False
    try:
        async with asyncio.timeout(limit) as wait:
            poll_handle: asyncio.TimerHandle | None = None
            grace_handle: asyncio.TimerHandle | None = None

            # `poll` is handed itself as `again` rather than naming itself: a
            # function that names itself sits in its own closure cell, a cycle
            # left for the collector on every item. The loop that remains,
            # poll -> its handle -> poll, is broken by the cancel below.
            def poll(again: Callable[..., None]) -> None:
                nonlocal stopped, poll_handle
                if should_stop is not None and should_stop():
                    stopped = True
                    # Already expiring when the window ran out on this same
                    # tick: the read is ending anyway, and reschedule raises.
                    if not wait.expired():
                        wait.reschedule(loop.time())
                else:
                    poll_handle = loop.call_later(STOP_POLL_SECONDS, again, again)

            def end_grace(again: Callable[..., None]) -> None:
                nonlocal grace_handle, grace_ended
                if end_grace_when():
                    grace_ended = True
                    if not wait.expired():
                        wait.reschedule(loop.time())
                else:
                    grace_handle = loop.call_later(STOP_POLL_SECONDS, again, again)

            if should_stop is not None:
                poll_handle = loop.call_later(STOP_POLL_SECONDS, poll, poll)
            if deadline is not None and end_grace_when is not None:
                grace_handle = loop.call_at(window_end, end_grace, end_grace)
            try:
                item = await it.__anext__()
            except StopAsyncIteration:
                if in_grace():
                    raise _NoOutcomeInGrace from None
                raise
            except Exception as exc:
                if in_grace() and grace_outcome is not None and not grace_outcome(exc):
                    raise _NoOutcomeInGrace from None
                raise
            finally:
                for handle in (poll_handle, grace_handle):
                    if handle is not None:
                        handle.cancel()
    except asyncio.TimeoutError:
        if stopped:
            raise _Stopped from None
        if grace_ended:
            raise _GraceEnded from None
        raise
    # Code review item 1: a reply that starts in the grace is the answer,
    # returned like any other. Re-review item 2: a blank delta there passes
    # through too, and the caller carries this grace's deadline to the next
    # read, so blank deltas can never extend it.
    return item, deadline if in_grace() else None


async def watch_content_stalls(
    source: AsyncIterator[_T],
    timeout_seconds: Optional[float],
    *,
    provider: Optional[str] = None,
    first_item_timeout_seconds: Optional[float] = None,
    first_item_grace_seconds: float = 0.0,
    first_item_grace_outcome: Optional[Callable[[BaseException], bool]] = None,
    end_grace_when: Optional[Callable[[], bool]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> AsyncIterator[_T]:
    """Yield items from ``source``, tripping on a content stall.

    Args:
        source: The async iterator of decoded stream items to guard.
        timeout_seconds: Maximum time to wait for the next item. ``None`` or a
            non-positive value disables the watchdog (pass-through).
        provider: Optional provider label carried on a raised
            :class:`StreamStallError`.
        first_item_timeout_seconds: A longer window for the FIRST item only
            (a cold local model); ``None`` uses ``timeout_seconds`` for it.
            A whitespace-only text item does not end it.
        first_item_grace_seconds: TASK-34100.3.2: once the first item's
            window runs out, the read stays open this much longer (``0``:
            not at all). A failure the source raises in that time that
            ``first_item_grace_outcome`` accepts is the stream's outcome and
            propagates unchanged, as it would have inside the window, and a
            non-blank item there is the reply starting and is yielded (code
            review item 1: the answer the app already has is never thrown
            away). A blank delta there is yielded too, and the read goes on
            until the same grace deadline, which blank deltas never extend
            (re-review item 2; inside the window a blank delta restarts the
            wait, A-F5). Anything else (the stream's end, another failure,
            or nothing by the deadline) still ends the stream with the
            first-token :class:`StreamStallError`. A Stop ends it at once.
            Gaps between items never get one.
        first_item_grace_outcome: TASK-34100.3.2 review round r1: which
            failures raised inside the grace window are a definite outcome
            (the Console's: a refusal the provider sent). ``None``: every
            failure is. A failure inside the window always propagates.
        end_grace_when: TASK-34100.3.2 review round r1: read when the first
            item's window runs out and every :data:`STOP_POLL_SECONDS` during
            the grace; once true the grace ends at once with the first-token
            stall (the Console's: a redirect of the primary's turn, which
            must never wait the grace out), marked ``redirected`` (review
            r2). It never shortens the window.
        should_stop: The consumer's cancel predicate (TASK-33666). It is read
            every :data:`STOP_POLL_SECONDS` while NO item arrives, with the
            watchdog on or off; once true the stream ends as if the source
            had, and the source is closed. A consumer that only reads its
            cancel flag between items never sees a Stop while the provider is
            silent. Never read while items keep arriving within the poll.

    Yields:
        Each item from ``source`` unchanged; every item resets the clock.

    Raises:
        StreamStallError: When no item arrives within ``timeout_seconds`` while
            the stream is still open. The source is closed first so the
            underlying stream/worker is cancelled.
    """
    it = source.__aiter__()
    watching = timeout_seconds is not None and timeout_seconds > 0
    if not watching and should_stop is None:
        async for item in it:
            yield item
        return
    first = True
    grace_deadline: Optional[float] = None
    try:
        while True:
            window = (
                None
                if not watching
                else first_item_timeout_seconds
                if first and first_item_timeout_seconds
                else timeout_seconds
            )
            try:
                item, item_grace_deadline = await _next_item(
                    it,
                    window,
                    should_stop,
                    grace=first_item_grace_seconds if watching and first else 0.0,
                    grace_outcome=first_item_grace_outcome,
                    end_grace_when=end_grace_when,
                    grace_deadline=grace_deadline,
                )
            except (StopAsyncIteration, _Stopped):
                return
            except _GraceEnded:
                # Review r2 (G06V6-VR2-N1): the caller ended the grace (the
                # Console: a redirect raised while the provider was silent).
                # The stall says so: the correction could not run.
                raise StreamStallError(
                    window, provider, first_token=True, redirected=True
                ) from None
            except _NoOutcomeInGrace:
                # TASK-34100.3.2: the grace window carries back a definite
                # outcome already on its way, or the reply starting; nothing
                # else in it (a blank delta, an empty end) is an answer.
                raise StreamStallError(window, provider, first_token=True) from None
            except asyncio.TimeoutError:
                if window is None:
                    # No stall window is running: this is the source's own.
                    raise
                # No content for the whole window while the stream is still
                # open -> stall. Report it distinctly; the `finally` closes the
                # source, which unwinds an async-generator consumer. (A sync
                # provider blocked inside a wedged read is not aborted by that
                # close -- see TASK-30015; the run is freed regardless.)
                raise StreamStallError(window, provider, first_token=first)
            if _starts_the_answer(item):
                # Review round 1 (A-F5): a blank delta from a cold server
                # still reading the prompt is not the answer starting.
                first = False
                grace_deadline = None
            else:
                # Inside the window a blank delta restarts the wait (A-F5);
                # inside the grace it keeps that grace's deadline (re-review).
                grace_deadline = item_grace_deadline
            yield item
    finally:
        # A consumer that breaks/cancels out of the loop must not leak the
        # underlying stream; aclose() is idempotent and safe if already closed.
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


class StallTracker:
    """Per-provider stall counter for one session (AC#4).

    Repeated stalls against the same provider surface a warning rather than
    silently continuing; a productive turn resets that provider's count.

    Args:
        warn_threshold: Stalls against one provider before a warning is due
            (coerced to at least 1).
    """

    def __init__(self, warn_threshold: int = DEFAULT_STALL_WARN_THRESHOLD) -> None:
        self._counts: dict[str, int] = {}
        self._warn_threshold = max(1, int(warn_threshold))

    def record_stall(self, provider: Optional[str]) -> bool:
        """Count one stall for ``provider``; return True at/over the threshold.

        Args:
            provider: The provider that stalled.

        Returns:
            True when this provider's stall count has reached the warn
            threshold, so the caller should surface a warning.
        """
        key = str(provider or "")
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return count >= self._warn_threshold

    def reset(self, provider: Optional[str]) -> None:
        """Clear the stall count for ``provider`` after a productive turn.

        Args:
            provider: The provider whose count to clear.
        """
        self._counts.pop(str(provider or ""), None)

    def count(self, provider: Optional[str]) -> int:
        """Return the current stall count for ``provider``.

        Args:
            provider: The provider to look up.

        Returns:
            The number of stalls recorded for ``provider`` (0 if none).
        """
        return self._counts.get(str(provider or ""), 0)


# --- Session-scoped stall tracking (AC#4) -------------------------------------
# The streaming adapter that catches a stall is per-turn, but "repeated stalls
# within a session" is cross-turn state. Keyed by session id here rather than
# threaded through the per-turn object; a productive turn prunes its entry, so
# only actively-stalling sessions hold one (small) tracker.

_SESSION_TRACKERS: dict[str, StallTracker] = {}
#: Bound on tracked sessions. A stalled run never reaches the reset path, so
#: without a cap a very long-lived process could accumulate one small tracker
#: per distinct stall-then-die session. Evict the oldest on overflow.
_MAX_TRACKED_SESSIONS = 512
#: Guards the process-global registry: the bridge runs the primary turn and each
#: fleet child on separate threads, all calling the record/reset helpers.
_REGISTRY_LOCK = threading.Lock()


def record_session_stall(
    session_id: Optional[str],
    provider: Optional[str],
    *,
    warn_threshold: int = DEFAULT_STALL_WARN_THRESHOLD,
) -> bool:
    """Record a stall for ``provider`` in ``session_id``; warn at threshold.

    Args:
        session_id: The owning session; ``None`` collapses to a shared bucket.
        provider: The provider that stalled.
        warn_threshold: Stalls before a warning is due (used on first sight of
            the session).

    Returns:
        True when this provider has stalled enough times in the session that a
        warning should be surfaced (AC#4).
    """
    key = str(session_id or "")
    with _REGISTRY_LOCK:
        tracker = _SESSION_TRACKERS.get(key)
        if tracker is None:
            if len(_SESSION_TRACKERS) >= _MAX_TRACKED_SESSIONS:
                # dict preserves insertion order; drop the oldest tracked session.
                oldest = next(iter(_SESSION_TRACKERS), None)
                if oldest is not None:
                    _SESSION_TRACKERS.pop(oldest, None)
            tracker = StallTracker(warn_threshold)
            _SESSION_TRACKERS[key] = tracker
        return tracker.record_stall(provider)


def reset_session_stalls(
    session_id: Optional[str], provider: Optional[str] = None
) -> None:
    """Clear stall state after a productive turn.

    Args:
        session_id: The owning session.
        provider: Clear just this provider; ``None`` drops the whole session
            entry (a fully productive turn).
    """
    key = str(session_id or "")
    with _REGISTRY_LOCK:
        tracker = _SESSION_TRACKERS.get(key)
        if tracker is None:
            return
        if provider is None:
            _SESSION_TRACKERS.pop(key, None)
        else:
            tracker.reset(provider)
            if not tracker._counts:  # fully clear
                _SESSION_TRACKERS.pop(key, None)
