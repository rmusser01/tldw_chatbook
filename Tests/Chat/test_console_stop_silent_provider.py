"""TASK-33666: a Stop releases the run thread while the provider is silent.

The hang this reproduces: with a reply waiting on a provider that accepted the
request and never streamed, Quit settled the reply as stopped but the process
stayed alive until the exit watchdog ended it (120 s, status 1). The thread
the exit was joining was the default-executor worker running
``ConsoleAgentBridge.run_reply``, blocked in the model adapter's wait for the
provider turn: the cancel flag was only read when a chunk arrived, so the wait
ran for the first-token window (300 s for a self-hosted provider).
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

import tldw_chatbook.Chat.console_agent_bridge as bridge_module
import tldw_chatbook.Chat.stream_stall_watchdog as watchdog
from Tests.agent_runs_owner import owned_agent_runs_db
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
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from Tests.Chat.test_console_agent_bridge import (
    _bridge_with_gateway,
    _run,
    _test_resolution,
)

#: Far above the stop poll and the model-loop join, far below the stall and
#: first-token windows: a pass means the cancel ended the wait, not a timeout.
_RELEASE_BOUND_SECONDS = 15.0


class _SilentGateway:
    """Accepts the request and never streams, until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.released = threading.Event()
        self.closed = threading.Event()

    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        self.entered.set()
        try:
            while not self.released.is_set():
                await asyncio.sleep(0.02)
        finally:
            self.closed.set()
        yield "too late"


class _AnsweringGateway:
    """Streams one chunk and ends."""

    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        yield "hello"


def _stall_streak(session_id: str) -> int:
    """Stalls on record for the test provider in ``session_id``."""
    tracker = watchdog._SESSION_TRACKERS.get(session_id)
    return 0 if tracker is None else tracker.count(_test_resolution().provider)


# The run builds its tool catalog from real config; keep the collection-time
# profile, as the other config-reading bridge tests do.
@pytest.mark.bootstrap_profile
def test_stop_during_a_silent_provider_releases_the_run_thread(
    tmp_path, monkeypatch
) -> None:
    # Neither window may be what ends the wait: the stall window, and the
    # first-token window at the 300 s a self-hosted provider gets by default.
    monkeypatch.setattr(bridge_module, "_stall_timeout_seconds", lambda: 120.0)
    monkeypatch.setenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", "300")
    gateway = _SilentGateway()
    bridge, db, store, session, assistant_id = _bridge_with_gateway(
        tmp_path / "silent", gateway
    )
    # A stall from an earlier turn of this session.
    monkeypatch.setattr(watchdog, "_SESSION_TRACKERS", {})
    watchdog.record_session_stall(session.id, _test_resolution().provider)
    cancel = threading.Event()
    result: dict[str, object] = {}

    def run() -> None:
        try:
            result["outcome"] = _run(
                bridge, store, session, assistant_id, should_cancel=cancel.is_set
            )
        except BaseException as exc:  # noqa: BLE001 -- reported by the asserts
            result["error"] = exc

    thread = threading.Thread(target=run, name="silent-provider-run", daemon=True)
    thread.start()
    try:
        assert gateway.entered.wait(30.0), result.get("error")
        # The state ConsoleChatController.stop_active_run and the quit-time
        # shutdown() both leave: the reply settled, the cancel flag raised.
        store.mark_message_stopped(assistant_id)
        cancel.set()
        thread.join(timeout=_RELEASE_BOUND_SECONDS)
        still_blocked = thread.is_alive()
    finally:
        gateway.released.set()
        thread.join(timeout=30.0)

    assert not still_blocked, (
        "run_reply stayed blocked on a silent provider after the cancel flag was set"
    )
    assert "error" not in result, result.get("error")
    # The provider request was torn down, not left to run out its window.
    assert gateway.closed.is_set()
    outcome = result["outcome"]
    assert outcome.status == "cancelled"
    assert db.list_runs("conv-1")[0]["status"] == "cancelled"
    stored = store.get_message(assistant_id)
    assert stored.status == "stopped"
    assert stored.content == ""
    # Nothing arrived, so this was not a productive turn: the earlier stall is
    # still counted. (Before the stop poll the same Stop ran out the window
    # and was itself recorded as a stall.)
    assert _stall_streak(session.id) == 1


@pytest.mark.bootstrap_profile
def test_a_reply_that_streamed_clears_the_stall_streak(tmp_path, monkeypatch) -> None:
    """The other arm: a turn that received content is a productive one."""
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(
        tmp_path / "answering", _AnsweringGateway()
    )
    monkeypatch.setattr(watchdog, "_SESSION_TRACKERS", {})
    watchdog.record_session_stall(session.id, _test_resolution().provider)

    outcome = _run(bridge, store, session, assistant_id)

    assert outcome.status == "done", outcome
    assert _stall_streak(session.id) == 0


# --- TASK-34100.3.2: a refusal that lands after the first-token window ---------
#
# Live (G3BV5-V5): Moonshot answered a Console send to ``kimi-k3.1-pro`` with
# HTTP 429 ``engine_overloaded_error``, but its handler retried the 429 itself
# first, so the final refusal landed after the 90 s first-token window. The turn
# said "no first token after 90 s ... wait longer", the app log showed the 429
# seconds later, and the trace call was left ``dispatch_unknown``: the watchdog
# had already cancelled the read. The first-token read now stays open for a
# short grace window (``FIRST_TOKEN_OUTCOME_GRACE_SECONDS``). Only the provider's
# HTTP call is replaced below; the controller, agent bridge, gateway,
# ``chat_api_call``, Moonshot's handler and its own 429 retry, and the captured
# trace are the real ones.


@pytest.fixture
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

    def __init__(
        self,
        delay: float,
        status: int = 429,
        body: dict = OVERLOADED,
        release_when=None,
    ):
        self.delay, self.status, self.body = delay, status, body
        self.release_when = release_when
        self.posts: list[float] = []
        self.release = threading.Event()

    def post(self, _session, url, *_args, **_kwargs):
        if not str(url).endswith("/chat/completions"):
            raise requests.exceptions.ConnectionError("no network in this test")
        self.posts.append(time.monotonic())
        deadline = time.monotonic() + self.delay
        while time.monotonic() < deadline and not self.release.is_set():
            if self.release_when is not None and self.release_when():
                break  # the wedged read ends: its answer reaches nothing
            self.release.wait(min(0.05, max(0.0, deadline - time.monotonic())))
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
async def _console(
    tmp_path,
    monkeypatch,
    provider: _Moonshot,
    *,
    retries: int = 1,
    provider_key: str = "moonshot",
    model: str = MODEL,
):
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
        closing(owned_agent_runs_db(tmp_path / "runs.sqlite", client_id="late-refusal")) as runs,
    ):
        factory = ConsoleTraceBoundaryFactory(db)
        gateway = ConsoleProviderGateway(
            config_provider=lambda: {
                "api_settings": {
                    provider_key: {
                        "api_key": KEY,
                        "model": model,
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
            settings=ConsoleSessionSettings(provider=provider_key, model=model)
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


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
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
@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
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


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
async def test_no_outcome_inside_the_grace_window_keeps_the_stall_copy(
    tmp_path, monkeypatch
):
    """When nothing arrives inside the grace window, the turn keeps the
    first-token copy and the call stays ``dispatch_unknown``: the provider was
    sent the request and never answered."""
    monkeypatch.setattr(
        watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.5, raising=False
    )
    # Answers only once the turn has ended on the stall (or the test ends).
    provider = _Moonshot(
        30.0,
        release_when=lambda: CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY)
        == "no_reply",
    )
    started = time.monotonic()
    late = await _send(tmp_path, monkeypatch, provider, retries=0)

    assert STALL_COPY in late.copy, late.copy
    assert late.calls == [("agent_first", "dispatch_unknown")]
    assert late.posts == 1  # a stall is not retried
    # TASK-34100.5 AC#5: and readiness keeps it ('Not ready · no reply').
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) == "no_reply"
    assert time.monotonic() - started < 20


class _SilentAfterHeaders(_Moonshot):
    """200 + SSE headers at once; the body read then times out after ``delay``.

    What a provider that accepted the stream and went silent does once the
    handler's HTTP read timeout fires: requests raises ``ConnectionError("Read
    timed out.")`` mid-body, and the stream is cut off. The shipped Moonshot,
    Anthropic and Cohere timeouts (90 s) equal the cloud first-token window, so
    that read timeout lands just after the window: inside the grace window.
    """

    def post(self, _session, url, *_args, **_kwargs):
        if not str(url).endswith("/chat/completions"):
            raise requests.exceptions.ConnectionError("no network in this test")
        self.posts.append(time.monotonic())
        delay, release = self.delay, self.release

        class _Response(requests.Response):
            def iter_content(self, chunk_size=1, decode_unicode=False):
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline and not release.is_set():
                    release.wait(0.05)
                raise requests.exceptions.ConnectionError("Read timed out.")
                yield b""  # pragma: no cover

        response = _Response()
        response.status_code = 200
        response.reason = "OK"
        response.headers["Content-Type"] = "text/event-stream"
        response.url = str(url)
        response.encoding = "utf-8"
        return response


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
async def test_a_read_timeout_inside_the_grace_window_still_reads_as_no_first_token(
    tmp_path, monkeypatch
):
    """Review round r1 (G06-CR1-02): only a definite answer leaves the grace.

    The read times out 2.4 s after the request, inside the grace that follows
    the 2 s window. That is no answer: the turn keeps the first-token copy,
    readiness records 'no reply', and the run loop does not retry it (a
    transport failure inside the window is a retried 502; dev ended this turn
    at the window). The call row is ``error``: the gateway settled the
    transport failure before the stall was raised, so it is not
    ``dispatch_unknown``.
    """
    started = time.monotonic()
    late = await _send(tmp_path, monkeypatch, _SilentAfterHeaders(2.4), retries=0)

    assert STALL_COPY in late.copy, late.copy
    assert late.posts == 1
    assert late.calls == [("agent_first", "error")]
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) == "no_reply"
    assert time.monotonic() - started < 10


class _LateFirstToken(_Moonshot):
    """200 + SSE headers at once; the reply's chunks start after ``delay``."""

    CHUNKS = ("Hello", " there", ", late reply.")

    def post(self, _session, url, *_args, **_kwargs):
        if not str(url).endswith("/chat/completions"):
            raise requests.exceptions.ConnectionError("no network in this test")
        self.posts.append(time.monotonic())
        delay, release, chunks = self.delay, self.release, self.CHUNKS

        class _Response(requests.Response):
            def iter_content(self, chunk_size=1, decode_unicode=False):
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline and not release.is_set():
                    release.wait(0.05)
                # The shape the strict SSE decoder accepts
                # (Tests/LLM_Calls/test_hosted_unreadable_reply.py).
                head = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": MODEL,
                }
                events = [
                    {
                        **head,
                        "choices": [
                            {
                                "index": 0,
                                "delta": (
                                    {"role": "assistant", "content": text}
                                    if index == 0
                                    else {"content": text}
                                ),
                                "finish_reason": None,
                            }
                        ],
                    }
                    for index, text in enumerate(chunks)
                ]
                events.append(
                    {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                )
                events.append(
                    {
                        **head,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 3,
                            "total_tokens": 6,
                        },
                    }
                )
                for event in events:
                    yield f"data: {json.dumps(event)}\n\n".encode()
                yield b"data: [DONE]\n\n"

        response = _Response()
        response.status_code = 200
        response.reason = "OK"
        response.headers["Content-Type"] = "text/event-stream"
        response.url = str(url)
        response.encoding = "utf-8"
        return response


class _LateFirstTokenAfterABlankDelta(_LateFirstToken):
    """The same late reply, its first streamed chunk a blank line (re-review)."""

    CHUNKS = ("\n", "Hello there, late reply.")


@pytest.mark.parametrize(
    "provider_class",
    [_LateFirstToken, _LateFirstTokenAfterABlankDelta],
    ids=["text-first", "blank-first"],
)
@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
async def test_a_reply_that_starts_inside_the_grace_window_is_shown_in_full(
    tmp_path, monkeypatch, provider_class
):
    """Code review item 1 (2026-12-10, on 312b3ce9c3): the reply's first token
    arrives 2.4 s after the request, inside the grace that follows the 2 s
    window. Rounds r1 and r2 ended the turn there and threw the answer away
    (round r2 at least said it "started answering too late"): the trace held
    it as ``stopped`` and readiness read "Not ready · no reply" for a model
    that had replied. The reply is now shown in full, the trace call settles
    ``complete``, and nothing is recorded for readiness."""
    async with _console(tmp_path, monkeypatch, provider_class(2.4), retries=0) as app:
        result = await app.controller.submit_draft("Reply with just: hi")
        messages = app.store.messages_for_session(app.session.id)
        system = [m.content for m in messages if m.role is ConsoleMessageRole.SYSTEM]
        assistant = [
            m.content for m in messages if m.role is ConsoleMessageRole.ASSISTANT
        ]
        status = app.controller.run_state.status.value
        calls = _calls(app.db)

    assert result.accepted
    assert not any("first token" in copy for copy in system), system
    assert assistant and assistant[-1].strip() == "Hello there, late reply.", assistant
    assert status != "failed", (status, system)
    assert calls == [("agent_first", "complete")], calls
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) is None


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
async def test_a_redirect_while_the_provider_is_silent_says_the_correction_did_not_run(
    tmp_path, monkeypatch
):
    """Review round r2 (G06V6-VR2-N1): a /redirect sent while the provider has
    not answered ends the wait when the first-token window runs out (round r1
    skips the grace for it). The turn read "Redirect sent — correcting the
    running turn." and then a bare "Agent run failed: no first token after
    N s — the provider hasn't started answering…", as if the correction had
    run and failed. The failure now says the redirect could not correct this
    turn and to send the correction again.

    The turn still fails there: the cut call bore no response, so it is
    ``dispatch_unknown``, and with trace capture on the trace refuses a
    follow-up call on it (a quiet end that let the run loop re-ask was tried
    and ended the turn blocked, saying nothing). Not retried; readiness reads
    'no reply' (nothing arrived inside the window)."""
    monkeypatch.setattr(
        watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 20.0, raising=False
    )
    provider = _Moonshot(60.0)  # silent for far longer than window + grace
    async with _console(tmp_path, monkeypatch, provider, retries=0) as app:
        task = asyncio.create_task(app.controller.submit_draft("Reply with just: hi"))
        deadline = time.monotonic() + 30
        # posts fills on the gateway's worker thread, not this loop.
        while not provider.posts and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.05)
        assert provider.posts, "the request never reached the provider"
        started = time.monotonic()
        refusal = app.controller.redirect_active_run("Actually, reply with: bye")
        assert refusal is None, refusal
        result = await asyncio.wait_for(task, 30)
        ended = time.monotonic() - started
        system = [
            message.content
            for message in app.store.messages_for_session(app.session.id)
            if message.role is ConsoleMessageRole.SYSTEM
        ]

    assert result.accepted
    copy = system[-1] if system else ""
    assert (
        f"no first token after {WINDOW:g} s, so the redirect could not correct "
        "this turn" in copy
    ), system
    assert "Send the correction again" in copy, copy
    assert len(provider.posts) == 1
    # The redirect ends the wait at the window, never at window + grace.
    assert ended < WINDOW + 10, ended
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) == "no_reply"


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
async def test_a_stop_inside_the_grace_window_ends_the_turn_at_once(
    tmp_path, monkeypatch
):
    """Review round r1 (g06-TE-5), through the real controller: a Stop raised
    after the first-token window, while the grace is still open, ends the run
    within a poll, records nothing for readiness, and is not retried.

    ``submit_draft`` returns as soon as the Stop settles the reply, so the
    pin reads the agent run's own record: it finishes only once the run
    thread has left the provider wait (TASK-33666)."""
    import sqlite3

    def unfinished_runs() -> list[str]:
        with closing(sqlite3.connect(tmp_path / "runs.sqlite")) as runs_db:
            statuses = [row[0] for row in runs_db.execute("SELECT status FROM agent_runs")]
        return [status for status in statuses if status == "running"] or (
            [] if statuses else ["none yet"]
        )

    monkeypatch.setattr(
        watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 20.0, raising=False
    )
    provider = _Moonshot(60.0)  # silent for far longer than window + grace
    async with _console(tmp_path, monkeypatch, provider, retries=0) as app:
        task = asyncio.create_task(app.controller.submit_draft("Reply with just: hi"))
        deadline = time.monotonic() + 30
        # posts fills on the gateway's worker thread, not this loop.
        while not provider.posts and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.05)
        assert provider.posts, "the request never reached the provider"
        # Inside the grace window: past the 2 s window, far from window + 20 s.
        await asyncio.sleep(WINDOW + 1.0)
        stopped_at = time.monotonic()
        assert app.controller.stop_active_run()
        result = await asyncio.wait_for(task, 15)
        # The run record is written on the bridge's thread, not this loop.
        while unfinished_runs() and time.monotonic() - stopped_at < 15:  # noqa: ASYNC110
            await asyncio.sleep(0.1)
        ended = time.monotonic() - stopped_at
        system = [
            message.content
            for message in app.store.messages_for_session(app.session.id)
            if message.role is ConsoleMessageRole.SYSTEM
        ]

    assert result.accepted
    assert not unfinished_runs()
    assert ended < 2 * watchdog.STOP_POLL_SECONDS + 5, ended
    assert not any(STALL_COPY in copy for copy in system), system
    assert len(provider.posts) == 1
    assert CONSOLE_SEND_OUTCOMES.outcome_for("moonshot", MODEL, KEY) is None


class _OpenAIStandIn(_Moonshot):
    """OpenAI's endpoint; each response carries urllib3's retry record.

    ``_note_provider_failure`` records a rejection only from response-owned
    evidence: a ``requests.Response`` on the error's cause chain whose
    ``raw.retries`` is urllib3's record of the attempts. OpenAI's handler
    keeps the ``HTTPError`` (and its response) on that chain; Moonshot's
    hosted handler raises a cause-less ``ChatRateLimitError``, so on its path
    no rejection is recorded in-window or late.
    """

    def post(self, session, url, *args, **kwargs):
        from urllib3.util.retry import Retry

        response = super().post(session, url, *args, **kwargs)
        response.raw = SimpleNamespace(retries=Retry(total=0))
        return response


@pytest.mark.bootstrap_profile
@pytest.mark.usefixtures("_no_backoff_sleep")
async def test_a_late_429_records_the_providers_rejection_as_an_in_window_one_does(
    tmp_path, monkeypatch
):
    """Review round r1 (G06-CR1-03), AC#2: the late refusal's trace settles as
    an in-window one does, including the rejection ``_note_provider_failure``
    records (``_note_provider_outcome``), by the time the turn has ended."""
    recorded: list[object] = []
    real = ConsoleProviderGateway._note_provider_outcome

    def note_provider_outcome(self, signals, rejection):
        recorded.append(rejection)
        return real(self, signals, rejection)

    monkeypatch.setattr(
        ConsoleProviderGateway, "_note_provider_outcome", note_provider_outcome
    )

    async def rejections(path, delay):
        recorded.clear()
        provider = _OpenAIStandIn(delay)
        async with _console(
            path, monkeypatch, provider, retries=0, provider_key="openai",
            model="gpt-4o-mini",
        ) as app:
            assert (await app.controller.submit_draft("Reply with just: hi")).accepted
            at_turn_end = [
                (r.provider, r.status_code, r.meaning) for r in recorded if r
            ]
            return at_turn_end, _calls(app.db)

    in_window = await rejections(tmp_path / "in-window", 0)
    late = await rejections(tmp_path / "late", WINDOW + 0.4)

    assert in_window[0] == [("OpenAI", 429, "rate limit exceeded")] * 3, in_window
    assert late == in_window
