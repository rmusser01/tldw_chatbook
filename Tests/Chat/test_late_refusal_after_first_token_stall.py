"""TASK-34100.3.2: a provider refusal that lands after the first-token window.

Live (G3BV5-V5): Moonshot answered a Console send to ``kimi-k3.1-pro`` with
HTTP 429 ``engine_overloaded_error``, but its handler retried the 429 itself
first, so the final refusal landed after the 90 s first-token window. The turn
said "no first token after 90 s ... wait longer", the app log showed the 429
seconds later, and the trace call was left ``dispatch_unknown``. The watchdog
had already cancelled the read, so the refusal reached nothing.

The first-token read now stays open for a short grace window
(``FIRST_TOKEN_OUTCOME_GRACE_SECONDS``): a refusal already on its way ends the
turn exactly as an in-window one does -- same copy, same retries, an ``error``
trace call. Only the provider's HTTP call is replaced here; the controller,
agent bridge, gateway, ``chat_api_call``, Moonshot's handler and its own 429
retry, and the captured trace are the real ones.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager, closing
from types import SimpleNamespace

import pytest
import requests

from tldw_chatbook.Chat import stream_stall_watchdog as watchdog
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Chat.console_scratch_space import ConsoleScratchSpaceManager
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    ConsoleSessionSettings,
)
from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory
from tldw_chatbook.Chat.stream_stall_watchdog import (
    StreamStallError,
    watch_content_stalls,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """The run loop's model retries still run; only their backoff sleep is
    skipped (the delay curve is Tests/Agents/test_model_retry.py's)."""
    from tldw_chatbook.Agents import model_retry

    monkeypatch.setattr(
        model_retry, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0
    )

KEY = "sk-" + "m" * 40  # never leaves the process: the HTTP call is replaced
MODEL = "kimi-k3.1-pro"
#: The first-token window (and the stall window it is floored at) in force.
#: It covers the gateway's own dispatch work too (trace reservation, request
#: preparation), which took over 0.4 s at load 55: an in-window 429 then read
#: as a stall. Every late request below takes longer than this by itself.
WINDOW = 2.0
#: The watchdog-only tests' window: no dispatch work runs inside it.
UNIT_WINDOW = 0.2
#: Moonshot's real overloaded refusal (HTTP 429).
OVERLOADED = {
    "error": {
        "message": "The engine is currently overloaded, please try again later",
        "type": "engine_overloaded_error",
    }
}
STALL_COPY = f"no first token after {WINDOW:g} s"


class _Moonshot:
    """Stands in for Moonshot's HTTP endpoint: every request gets ``status``.

    Each request answers after ``delay`` seconds (the wait is bounded and
    released at teardown, so no worker thread outlives the test). Anything but
    a chat-completions request is refused, so no real network is reached.
    """

    def __init__(self, delay: float, status: int = 429, body: dict = OVERLOADED):
        self.delay, self.status, self.body = delay, status, body
        self.posts: list[float] = []
        self.release = threading.Event()

    def post(self, _session, url, *_args, **_kwargs):
        if not str(url).endswith("/chat/completions"):
            raise requests.exceptions.ConnectionError("no network in this test")
        self.posts.append(time.monotonic())
        if self.delay:
            self.release.wait(self.delay)
        response = requests.Response()
        response.status_code = self.status
        response.reason = "Too Many Requests" if self.status == 429 else "Error"
        response._content = json.dumps(self.body).encode("utf-8")
        response._content_consumed = True
        response.headers["Content-Type"] = "application/json"
        response.headers["Retry-After"] = "0"
        response.url = str(url)
        response.encoding = "utf-8"
        return response


@asynccontextmanager
async def _console(tmp_path, monkeypatch, provider: _Moonshot, *, retries: int = 1):
    """The real Console send path with a captured trace; only HTTP replaced."""
    from tldw_chatbook.Chat.Chat_Functions import chat_api_call

    tmp_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    monkeypatch.setenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", str(WINDOW))
    monkeypatch.setenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", str(WINDOW))
    monkeypatch.setattr(
        "requests.Session.post",
        lambda session, url, *a, **k: provider.post(session, url, *a, **k),
    )
    with (
        closing(CharactersRAGDB(tmp_path / "chat.sqlite", "late-refusal")) as db,
        closing(AgentRunsDB(tmp_path / "runs.sqlite", client_id="late-refusal")) as runs,
    ):
        factory = ConsoleTraceBoundaryFactory(db)
        gateway = ConsoleProviderGateway(
            config_provider=lambda: {
                "api_settings": {
                    "moonshot": {
                        "api_key": KEY,
                        "model": MODEL,
                        "streaming": True,
                        # Moonshot's handler retries a 429 itself before it
                        # raises: that is how the final 429 lands late.
                        "retries": retries,
                        "retry_delay": 0,
                    }
                }
            },
            chat_api_call_fn=chat_api_call,
            trace_call_boundary_factory=factory,
            environ={},
        )
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        session = store.create_session(
            settings=ConsoleSessionSettings(provider="moonshot", model=MODEL)
        )
        bridge = ConsoleAgentBridge(agent_runs_db=runs, store=store, provider_gateway=gateway)
        scratch_spaces = ConsoleScratchSpaceManager(temp_parent=tmp_path)
        controller = ConsoleChatController(
            store=store,
            provider_gateway=gateway,
            agent_runtime_enabled=True,
            agent_bridge=bridge,
            scratch_spaces=scratch_spaces,
        )
        controller.set_next_trace_privacy(
            session.id,
            capture_enabled=True,
            pii_redaction_enabled=False,
            expected_policy_revision=controller.capture_policy_snapshot(
                session.id
            ).policy_revision,
        )
        try:
            yield SimpleNamespace(
                db=db, store=store, controller=controller, session=session
            )
        finally:
            provider.release.set()
            scratch_spaces.dispose()
            await gateway.aclose()


def _calls(db) -> list[tuple[str, str]]:
    """Every traced call's route and state, oldest first."""
    with db.transaction() as cursor:
        rows = cursor.execute(
            "SELECT route_identity, state FROM console_trace_calls "
            "ORDER BY created_at, call_sequence"
        ).fetchall()
    return [(row[0], row[1]) for row in rows]


async def _send(tmp_path, monkeypatch, provider: _Moonshot, **kwargs):
    """Send one message; return the turn's copy, the trace calls and the run."""
    async with _console(tmp_path, monkeypatch, provider, **kwargs) as app:
        result = await app.controller.submit_draft("Reply with just: hi")
        assert result.accepted
        system = [
            message.content
            for message in app.store.messages_for_session(app.session.id)
            if message.role is ConsoleMessageRole.SYSTEM
        ]
        return SimpleNamespace(
            copy=system[-1] if system else "",
            calls=_calls(app.db),
            status=app.controller.run_state.status.value,
            posts=len(provider.posts),
        )


async def test_a_429_after_the_first_token_window_ends_the_turn_like_an_in_window_429(
    tmp_path, monkeypatch
):
    """AC#1-#3: copy, retries and trace equal an in-window 429's.

    Each request takes 1.2 s, and Moonshot's handler sends it twice (its own
    429 retry), so every final 429 lands 2.4 s after dispatch: after the 2 s
    first-token window. On dev the turn read the first-token copy, ran
    once (a stall is never retried) and left the call ``dispatch_unknown``.
    Decision pinned here: the run loop retries a late 429 exactly as it
    retries an in-window one (``agent_max_model_retries``); each retry gets a
    new first-token window.
    """
    in_window = await _send(tmp_path / "in-window", monkeypatch, _Moonshot(0))
    late = await _send(tmp_path / "late", monkeypatch, _Moonshot(1.2))

    assert "rate limit exceeded" in in_window.copy, in_window.copy
    assert in_window.calls and {state for _route, state in in_window.calls} == {
        "error"
    }, in_window.calls
    # Both defects at once: the copy, and the trace call's settlement.
    assert (late.copy, late.calls) == (in_window.copy, in_window.calls)
    assert STALL_COPY not in late.copy
    assert late.status == in_window.status == "failed"
    assert late.posts == in_window.posts > 2  # the same retries, both layers
    # TASK-34100.5 AC#5: a definite refusal is never 'no reply' for readiness.
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) is None


@pytest.mark.parametrize(
    ("status", "outcome"), [(401, "unauthorized"), (404, "not_found")]
)
async def test_a_late_401_or_404_reaches_readiness_as_an_in_window_one_does(
    tmp_path, monkeypatch, status, outcome
):
    """AC#2: a late 401 or 404 is recorded for readiness (``_record_send_failure``)
    and settles the call ``error``, as an in-window one does."""
    late = await _send(
        tmp_path,
        monkeypatch,
        _Moonshot(2.4, status=status, body={"error": {"message": "fixture"}}),
        retries=0,
    )

    assert STALL_COPY not in late.copy, late.copy
    assert late.calls == [("agent_first", "error")]
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) == outcome


async def test_no_outcome_inside_the_grace_window_keeps_the_stall_copy(
    tmp_path, monkeypatch
):
    """When nothing arrives inside the grace window, the turn keeps the
    first-token copy and the call stays ``dispatch_unknown``: the provider was
    sent the request and never answered."""
    monkeypatch.setattr(
        watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.5, raising=False
    )
    provider = _Moonshot(30.0)  # released when the test ends
    started = time.monotonic()
    late = await _send(tmp_path, monkeypatch, provider, retries=0)

    assert STALL_COPY in late.copy, late.copy
    assert late.calls == [("agent_first", "dispatch_unknown")]
    assert late.posts == 1  # a stall is not retried
    # TASK-34100.5 AC#5: and readiness keeps it ('Not ready · no reply').
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) == "no_reply"
    assert time.monotonic() - started < 20


# --- the watchdog's grace window ----------------------------------------------


async def _blocked_forever():
    await asyncio.Event().wait()
    yield "never"  # pragma: no cover


async def test_a_stop_during_the_grace_window_returns_at_once() -> None:
    """A Stop never waits out the grace window: it ends the stream as a Stop
    does inside the window (TASK-33666), within one poll."""
    stop_at = time.monotonic() + UNIT_WINDOW + 0.2  # inside the grace window

    started = time.monotonic()
    items = [
        item
        async for item in watch_content_stalls(
            _blocked_forever(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=30.0,
            should_stop=lambda: time.monotonic() >= stop_at,
        )
    ]

    assert items == []
    assert time.monotonic() - started < UNIT_WINDOW + 0.2 + 2 * watchdog.STOP_POLL_SECONDS + 1


async def test_a_mid_stream_stall_gets_no_grace_window() -> None:
    """Only the first token's window has a grace: a stall between tokens is
    raised when its window ends, as before."""

    async def answer_then_silence():
        yield "Hi"
        await asyncio.Event().wait()
        yield "never"  # pragma: no cover

    started = time.monotonic()
    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            answer_then_silence(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=30.0,
            should_stop=lambda: False,
        ):
            pass

    assert caught.value.first_token is False
    assert time.monotonic() - started < 5


async def test_a_refusal_inside_the_grace_window_propagates_unchanged() -> None:
    """The source's own failure inside the grace window is the turn's outcome."""

    class Overloaded(Exception):
        pass

    async def late_refusal():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        raise Overloaded("429")
        yield "never"  # pragma: no cover

    with pytest.raises(Overloaded):
        async for _item in watch_content_stalls(
            late_refusal(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=5.0,
            should_stop=lambda: False,
        ):
            pass


async def test_the_grace_window_never_extends_the_wait_for_an_answer() -> None:
    """A first item that arrives inside the grace window is past the window:
    the turn still ends on the first-token stall. The grace exists to carry
    back an outcome already on its way, not to wait longer for a reply
    (``first_token_timeout_seconds`` is that setting)."""

    async def late_answer():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        yield "Hi"

    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            late_answer(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=5.0,
            should_stop=lambda: False,
        ):
            pass

    assert caught.value.first_token is True
    assert caught.value.timeout_seconds == UNIT_WINDOW


async def test_the_grace_window_is_bounded() -> None:
    """With nothing arriving, the first-token stall is raised when the grace
    window ends, naming the first-token window (not window + grace)."""
    started = time.monotonic()
    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            _blocked_forever(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=0.5,
            should_stop=lambda: False,
        ):
            pass

    elapsed = time.monotonic() - started
    assert caught.value.first_token is True
    assert caught.value.timeout_seconds == UNIT_WINDOW
    assert UNIT_WINDOW + 0.5 <= elapsed < UNIT_WINDOW + 0.5 + 3


def test_console_calls_get_a_short_bounded_grace_window() -> None:
    """The Console's grace is a few seconds: long enough for a refusal already
    in flight, short against the first-token window it follows."""
    grace = watchdog.FIRST_TOKEN_OUTCOME_GRACE_SECONDS
    assert 0 < grace <= 15

