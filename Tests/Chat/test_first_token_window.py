"""TASK-34100.5 AC#5 (gap-07): a cold local model gets a first-token window.

A large local model can spend minutes loading and processing the prompt
before its first token. The fixed 90 s content-stall window ended those runs
with no allowance. The first token now gets its own longer, configurable
window (300 s for self-hosted providers); gaps between tokens keep 90 s. The
wait shows elapsed time and a cold-load hint, and a first-token timeout names
the setting that waits longer and suggests a smaller model.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat import console_session_settings as _session_settings
from tldw_chatbook.Chat import stream_stall_watchdog as _watchdog
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    MODEL_LEVEL_BLOCKERS,
    SEND_OUTCOME_BLOCKERS,
    ConsoleSessionSettings,
    build_console_settings_readiness,
    model_level_not_ready_words,
    model_readiness_words,
    readiness_words,
)
from tldw_chatbook.Chat.provider_failures import describe_stream_failure
from tldw_chatbook.Chat.stream_stall_watchdog import (
    DEFAULT_LOCAL_FIRST_TOKEN_TIMEOUT_SECONDS,
    StreamStallError,
    first_token_timeout_seconds,
    watch_content_stalls,
)

#: The first-token wait line's opening words.
_WAITING = "Waiting for a reply"


async def _collect(source, timeout, **kwargs):
    return [item async for item in watch_content_stalls(source, timeout, **kwargs)]


def test_a_slow_first_token_inside_its_own_window_does_not_trip() -> None:
    async def source():
        await asyncio.sleep(0.25)  # longer than the gap window
        yield "first"
        await asyncio.sleep(0.02)
        yield "second"

    assert asyncio.run(
        _collect(source(), 0.1, provider="llama_cpp", first_item_timeout_seconds=1.0)
    ) == ["first", "second"]


def test_gaps_between_tokens_keep_the_shorter_window() -> None:
    async def source():
        yield "first"
        await asyncio.sleep(0.5)
        yield "late"

    with pytest.raises(StreamStallError) as caught:
        asyncio.run(_collect(source(), 0.1, first_item_timeout_seconds=1.0))
    assert caught.value.first_token is False
    assert caught.value.timeout_seconds == 0.1


def test_no_first_token_inside_the_window_is_a_first_token_stall() -> None:
    async def source():
        await asyncio.sleep(5)
        yield "never"

    with pytest.raises(StreamStallError) as caught:
        asyncio.run(_collect(source(), 0.05, first_item_timeout_seconds=0.15))
    assert caught.value.first_token is True
    assert caught.value.timeout_seconds == 0.15


@pytest.mark.parametrize("provider", ["llama_cpp", "custom", "ollama", "vllm"])
def test_self_hosted_providers_get_about_five_minutes_by_default(
    monkeypatch, provider
) -> None:
    monkeypatch.delenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    assert DEFAULT_LOCAL_FIRST_TOKEN_TIMEOUT_SECONDS == 300.0
    assert first_token_timeout_seconds(provider, stall_timeout=90.0) == 300.0


def test_cloud_providers_keep_the_stall_window_for_the_first_token(monkeypatch) -> None:
    monkeypatch.delenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    assert first_token_timeout_seconds("openai", stall_timeout=90.0) == 90.0


def test_the_first_token_window_is_configurable(monkeypatch) -> None:
    monkeypatch.delenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    seen: list[tuple[str, str]] = []

    def setting(section, key, default=None):
        seen.append((section, key))
        return 600 if key == "first_token_timeout_seconds" else default

    monkeypatch.setattr("tldw_chatbook.config.get_cli_setting", setting)
    assert first_token_timeout_seconds("llama_cpp", stall_timeout=90.0) == 600.0
    assert ("chat_defaults", "first_token_timeout_seconds") in seen
    monkeypatch.setenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", "450")
    assert first_token_timeout_seconds("llama_cpp", stall_timeout=90.0) == 450.0
    # Never shorter than the gap window; a disabled watchdog stays disabled.
    monkeypatch.setenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", "60")
    assert first_token_timeout_seconds("llama_cpp", stall_timeout=120.0) == 120.0
    assert first_token_timeout_seconds("llama_cpp", stall_timeout=0) is None


def test_a_first_token_timeout_names_the_setting_and_a_smaller_model() -> None:
    copy = describe_stream_failure(
        StreamStallError(300, provider="llama_cpp", first_token=True)
    )

    assert "unexpected provider error" not in copy
    assert "300 s" in copy
    assert "chat_defaults.first_token_timeout_seconds" in copy
    assert "smaller model" in copy
    assert "Wait longer" in copy


@pytest.mark.parametrize("provider", ["anthropic", "openai", None])
def test_a_cloud_first_token_timeout_never_blames_a_loading_model(provider) -> None:
    """Review round 2 (R2-F1): a hosted model loads nothing on the user's
    machine -- a reasoning model can think past the window -- so its timeout
    neither says 'may still be loading' nor suggests a smaller model. It still
    names the setting that waits longer."""
    copy = describe_stream_failure(
        StreamStallError(90, provider=provider, first_token=True)
    )

    assert "no first token after 90 s" in copy
    assert "loading" not in copy
    assert "smaller model" not in copy
    assert "Retry" in copy
    assert "chat_defaults.first_token_timeout_seconds" in copy


def test_a_long_wait_for_the_first_token_shows_elapsed_and_a_cold_load_hint() -> None:
    from tldw_chatbook.UI.Console_Modules.agent import console_turn_activity_text

    usage = SimpleNamespace(started_at=0.0, output_tokens=0, source="local")
    snapshot = SimpleNamespace(status="running", steps=(), turn_usage=usage)

    early = console_turn_activity_text(snapshot, now=5.0, self_hosted=True)
    late = console_turn_activity_text(snapshot, now=42.0, self_hosted=True)
    # Live: a cold llama.cpp streams a stray delta or two while it is still
    # processing the prompt -- that is not the answer starting.
    usage.output_tokens = 2
    stray = console_turn_activity_text(snapshot, now=91.0, self_hosted=True)
    assert stray.startswith(_WAITING)
    assert "1m 31s" in stray
    usage.output_tokens = 40
    answering = console_turn_activity_text(snapshot, now=91.0, self_hosted=True)
    assert answering.startswith("Generating…")
    usage.output_tokens = 0

    assert early.startswith("Generating…") and "5s" in early
    assert late.startswith(_WAITING)
    assert "42s" in late
    assert "may be loading" in late


def test_a_first_send_with_no_published_usage_still_times_the_wait() -> None:
    """Live (2026-10-03): the first send of a new conversation showed a bare
    'Generating…' for 230 s -- the bridge had published no usage for it, so
    nothing could time the wait. The view's own run-start time is the base."""
    from tldw_chatbook.UI.Console_Modules.agent import console_turn_activity_text

    unpublished = SimpleNamespace(status="idle", steps=(), turn_usage=None)
    running = SimpleNamespace(status="running", steps=(), turn_usage=None)

    assert console_turn_activity_text(unpublished, now=50.0) == ""
    for snapshot in (unpublished, running):
        line = console_turn_activity_text(snapshot, now=50.0, turn_started_at=10.0)
        assert line.startswith(_WAITING), line
        assert "40s" in line
    finished = SimpleNamespace(status="done", steps=(), turn_usage=None)
    assert console_turn_activity_text(finished, now=50.0, turn_started_at=10.0) == ""


# --- Review round 1 -----------------------------------------------------------


def test_a_whitespace_delta_does_not_end_the_first_token_window() -> None:
    """A-F5: a cold server that sends a blank delta while it is still reading
    the prompt has not started answering; the long first-token window holds
    until real content arrives."""

    async def source():
        yield "\n"
        await asyncio.sleep(0.3)  # longer than the gap window, inside the first
        yield "answer"

    assert asyncio.run(
        _collect(source(), 0.1, first_item_timeout_seconds=1.0)
    ) == ["\n", "answer"]


def test_real_content_still_hands_over_to_the_gap_window() -> None:
    """The control: once the answer has begun, gaps keep the short window."""

    async def source():
        yield " Hi"
        await asyncio.sleep(0.3)
        yield "late"

    with pytest.raises(StreamStallError) as caught:
        asyncio.run(_collect(source(), 0.1, first_item_timeout_seconds=1.0))
    assert caught.value.first_token is False


def _no_first_token_config(monkeypatch) -> None:
    monkeypatch.delenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda _section, _key, default=None: default,
    )


class _RecordingSession:
    def __init__(self) -> None:
        self.timeouts: list[object] = []
        self.adapters: list[object] = []

    def mount(self, _prefix, adapter) -> None:
        self.adapters.append(adapter)

    def post(self, _url, json=None, headers=None, timeout=None, stream=False):
        self.timeouts.append(timeout)

        class _Response:
            status_code = 200
            text = '{"choices":[{"message":{"content":"ok"}}]}'

            @staticmethod
            def json():
                return {"choices": [{"message": {"content": "ok"}}]}

            @staticmethod
            def raise_for_status():
                return None

        return _Response()

    def close(self) -> None:
        return None


def test_a_self_hosted_read_timeout_never_undercuts_the_first_token_window(
    monkeypatch,
) -> None:
    """B-F1 (live, 2026-10-03): a Custom OpenAI-compatible endpoint's 120 s
    HTTP read timeout fired before the 300 s first-token window, urllib3
    re-sent the prompt (llama-server processed it twice), and the 503 that
    followed was retried as transient into a refused trace reservation. The
    read timeout now outlasts the window, so the watchdog -- with its own
    copy -- decides, and a read timeout is never re-sent."""
    from tldw_chatbook.LLM_Calls import LLM_API_Calls_Local as local

    _no_first_token_config(monkeypatch)
    session = _RecordingSession()
    mounted_retries: list[object] = []

    def _factory(*args, **kwargs):
        # Production passes its Retry via mount_retry= (the pooled factory
        # mounts the adapter); the stub records it instead of mounting.
        mounted_retries.append(kwargs.get("mount_retry"))
        return session

    monkeypatch.setattr(local, "create_default_session", _factory, raising=False)
    monkeypatch.setattr(local, "create_pooled_default_session", _factory, raising=False)

    local._chat_with_openai_compatible_local_server(
        api_base_url="http://127.0.0.1:9412/v1",
        model_name="qwen",
        input_data=[{"role": "user", "content": "hi"}],
        streaming=False,
        provider_name="Custom OpenAI",
        timeout=120,
        api_retries=2,
    )

    assert session.timeouts and session.timeouts[0] > 300, session.timeouts
    retry = mounted_retries[0]
    assert retry is not None, "the pooled factory must receive a mount_retry"
    assert retry.read == 0, "a read timeout must not re-send the prompt"


def test_the_custom_hosted_engine_read_timeout_outlasts_the_window(
    monkeypatch,
) -> None:
    """The same floor on the engine path a registry custom endpoint uses."""
    from tldw_chatbook.LLM_Calls import hosted_provider_engine as engine
    from tldw_chatbook.provider_registry import CUSTOM_HOSTED

    _no_first_token_config(monkeypatch)
    monkeypatch.setattr(
        engine,
        "resolve_hosted_request",
        lambda record, **_kwargs: engine.HostedProviderResolution(
            provider="custom-hosted",
            model="qwen",
            api_key="",
            base_url="http://127.0.0.1:9412/v1",
            timeout=120.0,
            retries=1,
            retry_delay=1.0,
            streaming=False,
        ),
    )
    captured: dict[str, object] = {}

    def fake_post(**kwargs):
        captured.update(kwargs)
        return {
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"},
                 "finish_reason": "stop"}
            ]
        }

    monkeypatch.setattr(engine, "owned_json_post", fake_post)
    engine.build_hosted_chat_handler(CUSTOM_HOSTED)(
        input_data=[{"role": "user", "content": "hi"}], streaming=False
    )

    assert captured["config"].timeout > 300


def _bridge_run_with_gateway(tmp_path, monkeypatch, gateway, **over):
    from Tests.Chat.test_console_agent_bridge import _bridge_with_gateway, _run
    from tldw_chatbook.Chat import console_agent_bridge as bridge_mod
    from tldw_chatbook.Chat import stream_stall_watchdog as wd

    wd._SESSION_TRACKERS.clear()
    monkeypatch.setattr(bridge_mod, "_stall_timeout_seconds", lambda: 0.1)
    stalls: list[str] = []
    real = wd.record_session_stall

    def spy(session_id, provider, **kw):
        stalls.append(provider)
        return real(session_id, provider, **kw)

    monkeypatch.setattr(bridge_mod, "record_session_stall", spy)
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(
        tmp_path, gateway
    )
    outcome = _run(bridge, store, session, assistant_id, **over)
    wd._SESSION_TRACKERS.clear()
    return outcome, stalls


class _SlowFirstTokenGateway:
    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        await asyncio.sleep(0.5)  # past the 0.1 s gap window
        yield "hello from a cold model"


def test_the_bridge_gives_a_self_hosted_first_token_its_own_window(
    tmp_path, monkeypatch
) -> None:
    """C-F1: the one line that hands the bridge's real stream path the longer
    window. Deleting it left every other suite green."""
    _no_first_token_config(monkeypatch)

    outcome, stalls = _bridge_run_with_gateway(
        tmp_path / "local", monkeypatch, _SlowFirstTokenGateway()
    )

    assert stalls == []
    assert "hello from a cold model" in (outcome.final_text or "")


def test_the_bridge_keeps_the_stall_window_for_a_cloud_first_token(
    tmp_path, monkeypatch
) -> None:
    from Tests.Chat.test_console_agent_bridge import _test_resolution

    _no_first_token_config(monkeypatch)
    # The token lands at 0.5 s. TASK-34100.3.2's grace after the 0.1 s window
    # would deliver it (code review item 1), so it is shortened to 0.1 s here:
    # the pin is about the window, which a cloud first token shares with the
    # gaps (0.1 s, not the 300 s a self-hosted one gets).
    monkeypatch.setattr(_watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.1)

    outcome, stalls = _bridge_run_with_gateway(
        tmp_path / "cloud",
        monkeypatch,
        _SlowFirstTokenGateway(),
        resolution=_test_resolution(provider="anthropic", execution_key="anthropic"),
    )

    assert stalls == ["anthropic"]
    summaries = " ".join(getattr(step, "summary", "") for step in outcome.steps)
    assert "no first token after 0.1 s" in summaries, summaries


def test_the_read_floor_follows_a_configured_longer_gap_window(monkeypatch) -> None:
    """A stall window configured above 300 s lengthens the first-token
    window too; the read floor follows it."""
    from tldw_chatbook.Chat.stream_stall_watchdog import self_hosted_read_timeout

    _no_first_token_config(monkeypatch)
    monkeypatch.setenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", "400")

    assert self_hosted_read_timeout(120) == 430
    assert self_hosted_read_timeout(900) == 900
    monkeypatch.setenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", "0")  # watchdog off
    assert self_hosted_read_timeout(120) == 120


def test_the_cold_load_hint_is_for_self_hosted_models_only() -> None:
    """A-F6: a cloud reasoning model can think for a while before its first
    visible token; it is not loading anything."""
    from tldw_chatbook.UI.Console_Modules.agent import console_turn_activity_text

    usage = SimpleNamespace(started_at=0.0, output_tokens=0, source="provider")
    snapshot = SimpleNamespace(status="running", steps=(), turn_usage=usage)

    cloud = console_turn_activity_text(snapshot, now=42.0)

    assert cloud.startswith(_WAITING) and "42s" in cloud
    assert "loading" not in cloud


@pytest.mark.parametrize("self_hosted", [True, False])
def test_the_whole_wait_line_fits_the_reply_header_at_120_columns(self_hosted) -> None:
    """B-F3 (live, 120x40): the line rides the assistant row's one-line
    header after 'Assistant  ', and a word that does not fit is dropped.
    Measured with the rail open: 58 cells of activity fit (g5-v-slow1 t125,
    '... · a large' shown, ' local' dropped) and 61 did not (g5-r1-slow
    t110, '... · the model may still be' shown, ' loading' dropped). So the
    whole line stays within 56 cells for every elapsed value under an hour."""
    from rich.cells import cell_len

    from tldw_chatbook.UI.Console_Modules.agent import console_turn_activity_text

    usage = SimpleNamespace(started_at=0.0, output_tokens=3, source="local")
    snapshot = SimpleNamespace(status="running", steps=(), turn_usage=usage)

    for now in (16.0, 99.0, 599.0, 3599.0):
        line = console_turn_activity_text(snapshot, now=now, self_hosted=self_hosted)
        assert line.startswith(_WAITING)
        assert cell_len(line) <= 56, (cell_len(line), line)


class _WaitingController:
    """The controller seams ``console_turn_activity`` reads, for a running
    first send whose bridge has published nothing yet."""

    def __init__(self, provider: str) -> None:
        from tldw_chatbook.UI.Screens.chat_screen import ConsoleRunStatus

        self.run_state = SimpleNamespace(status=ConsoleRunStatus.STREAMING)
        self.store = SimpleNamespace(
            active_session_id="sess-1",
            session_settings=lambda _sid: SimpleNamespace(provider=provider),
        )


def _waiting_view(provider: str):
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

    class _View(ConsoleAgentController):
        def __init__(self) -> None:
            self._controller = _WaitingController(provider)

        @property
        def _console_chat_controller(self):
            return self._controller

        @property
        def _console_agent_bridge(self):
            unpublished = SimpleNamespace(status="idle", steps=(), turn_usage=None)
            return SimpleNamespace(live_snapshot=lambda _cid: unpublished)

        @property
        def _current_console_rail_conversation_id(self):
            return lambda: "conv-1"

    return _View()


@pytest.mark.parametrize(
    ("provider", "hinted"), [("custom", True), ("llama_cpp", True), ("openai", False)]
)
def test_the_view_times_an_unpublished_first_send_from_when_it_saw_it_run(
    monkeypatch, provider, hinted
) -> None:
    """C-F4: the wiring, not just the pure function. The view records when it
    first saw the run and hands that in; the session's provider decides the
    hint. Live, the first send showed a bare 'Generating…' for 230 s."""
    from tldw_chatbook.UI.Console_Modules import agent as agent_module

    clock = [1000.0]
    monkeypatch.setattr(
        agent_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    view = _waiting_view(provider)

    assert view.console_turn_activity().startswith("Generating…")
    clock[0] += 20.0
    line = view.console_turn_activity()

    assert line.startswith(_WAITING), line
    assert "20s" in line
    assert ("may be loading" in line) is hinted


@pytest.mark.parametrize(
    ("streamed", "waiting"),
    [
        ("Sure -- here is the start of a real, streaming answer.", False),
        ("\n ", True),  # a server still reading the prompt sends stray deltas
        ("The", True),
    ],
)
def test_an_unpublished_send_already_streaming_text_is_not_waiting(
    monkeypatch, streamed, waiting
) -> None:
    """Review A-F6: with nothing published by the bridge the view used to
    assume zero output, so a reply that streamed text for over 15 s read
    'Waiting for a reply'. The viewed transcript's streaming assistant row
    is the evidence the answer started (the same 8-token floor, as text)."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.UI.Console_Modules import agent as agent_module

    clock = [1000.0]
    monkeypatch.setattr(
        agent_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    view = _waiting_view("llama_cpp")
    rows = [
        SimpleNamespace(role=ConsoleMessageRole.USER, status="complete", content="hi"),
        SimpleNamespace(
            role=ConsoleMessageRole.ASSISTANT, status="streaming", content=streamed
        ),
    ]
    view._controller.store.read_only_messages_for_session = lambda _sid: list(rows)

    view.console_turn_activity()
    clock[0] += 20.0
    line = view.console_turn_activity()

    assert line.startswith(_WAITING) is waiting, line
    assert "20s" in line


def test_the_streaming_check_copies_the_session_once_per_transcript_change(
    monkeypatch,
) -> None:
    """TASK-41313: the 0.2s tick reads the line on every pass, and past the
    first-token hint that check copies the whole session. It may read the
    session again only after the store's display revision has moved."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.UI.Console_Modules import agent as agent_module

    clock = [1000.0]
    monkeypatch.setattr(
        agent_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    view = _waiting_view("llama_cpp")
    row = SimpleNamespace(
        role=ConsoleMessageRole.ASSISTANT, status="streaming", content="The"
    )
    reads, revision = [], [7]
    store = view._controller.store
    store.read_only_messages_for_session = lambda _sid: reads.append(1) or [row]
    store.display_projection_revision = lambda _sid: revision[0]

    view.console_turn_activity()
    clock[0] += 20.0
    for _ in range(3):
        assert view.console_turn_activity().startswith(_WAITING)
    assert len(reads) == 1

    row.content = "Sure -- here is the start of a real, streaming answer."
    revision[0] += 1
    assert not view.console_turn_activity().startswith(_WAITING)
    assert len(reads) == 2

    # Some store changes do not bump the revision (a resumed attempt back to
    # pending): the answer is still read again within a ~3 s bucket.
    row.status = "pending"
    clock[0] += 3.0
    assert view.console_turn_activity().startswith(_WAITING)
    assert len(reads) == 3


def _thinking(text: str):
    from tldw_chatbook.Provider_Contract.thinking_blocks import (
        DisplayableThinkingBlock,
        ThinkingEnvelope,
    )

    return ThinkingEnvelope(
        blocks=(
            DisplayableThinkingBlock(
                block_id="think-0",
                round_ordinal=0,
                provider="llama_cpp",
                model="qwen3-8b",
                protocol="chat_completions",
                source_format="reasoning_content",
                status="complete",
                text=text,
            ),
        )
    )


@pytest.mark.parametrize(
    ("thinking", "waiting"),
    [
        ("Okay, the user wants a greeting. I should answer briefly and kindly.", False),
        ("Hmm", True),  # a stray delta is not an answer under way
    ],
)
def test_an_unpublished_send_that_is_thinking_is_not_waiting(
    monkeypatch, thinking, waiting
) -> None:
    """Review round 2 (R2-F2): a local reasoning model's thinking streams into
    the assistant row's thinking envelope while the row stays 'pending' with
    no content, so on a first send (nothing published) it read 'Waiting for
    a reply · 40s · model may be loading' while it was generating. The
    published path already counts thinking as live text."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.UI.Console_Modules import agent as agent_module

    clock = [1000.0]
    monkeypatch.setattr(
        agent_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    view = _waiting_view("llama_cpp")
    rows = [
        SimpleNamespace(role=ConsoleMessageRole.USER, status="complete", content="hi"),
        SimpleNamespace(
            role=ConsoleMessageRole.ASSISTANT,
            status="pending",
            content="",
            thinking=_thinking(thinking),
        ),
    ]
    view._controller.store.read_only_messages_for_session = lambda _sid: list(rows)

    view.console_turn_activity()
    clock[0] += 40.0
    line = view.console_turn_activity()

    assert line.startswith(_WAITING) is waiting, line
    assert "40s" in line


# --- TASK-34100.3.2: the first token's grace window ---------------------------
#
# A provider whose refusal is already on its way when the first-token window
# runs out (Moonshot's handler retried an overloaded 429 itself and raised the
# final one after the 90 s window) used to have its read cancelled, so the
# refusal reached nothing. The read now stays open for a short grace window.
# The Console-level pins, through the real controller with only the HTTP call
# replaced, are in Tests/Chat/test_console_stop_silent_provider.py.

#: The watchdog-only tests' window: no dispatch work runs inside it.
UNIT_WINDOW = 0.2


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
    assert time.monotonic() - started < UNIT_WINDOW + 0.2 + 2 * _watchdog.STOP_POLL_SECONDS + 1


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


# Code review item 1 (2026-12-10, on 312b3ce9c3; coordinator ruling): a reply
# whose first token lands inside the grace window is the answer, and it is
# shown. Rounds r1 and r2 ended that turn on the first-token stall instead:
# the answer the app already had was thrown away, the trace held it as
# ``stopped`` and readiness read "Not ready · no reply" for a model that had
# replied (worst for a cold local model answering just after its 300 s
# window). A blank delta is not the answer starting (review round 1, A-F5),
# so one inside the grace still ends on the stall, as does the stream's end.


@pytest.mark.parametrize(
    "first_item",
    ["Hi", SimpleNamespace(kind="thinking")],
    ids=["text", "non-text item"],
)
async def test_a_reply_that_starts_inside_the_grace_window_is_delivered(
    first_item,
) -> None:
    async def late_answer():
        await asyncio.sleep(UNIT_WINDOW + 0.3)  # past the window, in the grace
        yield first_item
        await asyncio.sleep(UNIT_WINDOW / 2)  # later gaps keep the gap window
        yield " there"

    items = await _collect(
        late_answer(),
        UNIT_WINDOW,
        first_item_timeout_seconds=UNIT_WINDOW,
        first_item_grace_seconds=5.0,
        should_stop=lambda: False,
    )

    assert items == [first_item, " there"]


# Re-review item 2 (2026-12-10): a reply whose first streamed chunk is
# whitespace was still lost in the grace. Inside the window a blank delta
# passes through and the wait goes on (A-F5); in the grace the same delta
# ended the turn on the stall. It now passes through there too, and the read
# goes on until the SAME grace deadline: blank deltas never extend it. The
# stream's end, or no item by that deadline, still stalls.


async def test_a_blank_delta_then_text_inside_the_grace_window_is_delivered() -> None:
    async def late_blank_then_text():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        yield "\n"
        await asyncio.sleep(0.02)
        yield "Hello"

    items = await _collect(
        late_blank_then_text(),
        UNIT_WINDOW,
        first_item_timeout_seconds=UNIT_WINDOW,
        first_item_grace_seconds=5.0,
        should_stop=lambda: False,
    )

    assert items == ["\n", "Hello"]


async def test_a_blank_delta_then_the_end_inside_the_grace_window_is_a_stall() -> None:
    async def late_blank_then_end():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        yield "  \n"

    with pytest.raises(StreamStallError) as caught:
        await _collect(
            late_blank_then_end(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=5.0,
            should_stop=lambda: False,
        )

    assert caught.value.first_token is True
    assert caught.value.timeout_seconds == UNIT_WINDOW


async def _until_stall(source, grace: float) -> tuple[list, float, StreamStallError]:
    items: list = []
    started = time.monotonic()
    with pytest.raises(StreamStallError) as caught:
        async for item in watch_content_stalls(
            source,
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=grace,
            should_stop=lambda: False,
        ):
            items.append(item)
    return items, time.monotonic() - started, caught.value


async def test_a_blank_delta_then_silence_inside_the_grace_stalls_at_its_deadline() -> None:
    grace = 1.0

    async def late_blank_then_silence():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        yield "\n"
        await asyncio.Event().wait()
        yield "never"  # pragma: no cover

    items, elapsed, stall = await _until_stall(late_blank_then_silence(), grace)

    assert items == ["\n"]
    assert stall.first_token is True
    # The grace's own deadline (window + grace), not a new one from the blank.
    assert UNIT_WINDOW + grace - 0.05 <= elapsed < UNIT_WINDOW + grace + 0.6, elapsed


async def test_repeated_blank_deltas_never_extend_the_grace_deadline() -> None:
    grace = 1.0

    async def blanks_forever():
        await asyncio.sleep(UNIT_WINDOW + 0.1)
        while True:
            yield " "
            await asyncio.sleep(0.15)

    items, elapsed, stall = await _until_stall(blanks_forever(), grace)

    assert stall.first_token is True
    assert len(items) >= 3 and set(items) == {" "}  # they passed through
    assert UNIT_WINDOW + grace - 0.05 <= elapsed < UNIT_WINDOW + grace + 0.6, elapsed


async def test_after_a_late_first_item_a_gap_gets_the_gap_window_and_no_grace() -> None:
    """The grace is the first item's only: once the reply started, a silent
    gap ends on the mid-stream stall at the gap window."""

    async def late_then_silent():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        yield "Hi"
        await asyncio.Event().wait()
        yield "never"  # pragma: no cover

    started = time.monotonic()
    with pytest.raises(StreamStallError) as caught:
        await _collect(
            late_then_silent(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=5.0,
            should_stop=lambda: False,
        )

    assert caught.value.first_token is False
    assert time.monotonic() - started < UNIT_WINDOW + 0.3 + UNIT_WINDOW + 3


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


def test_the_console_grace_constant_is_short_and_bounded() -> None:
    """A range pin on the constant only: a few seconds, long enough for a
    refusal already in flight, short against the first-token window it
    follows. That Console calls pass it is pinned through the real controller
    in Tests/Chat/test_console_stop_silent_provider.py (review round r1,
    g06-TE-3)."""
    grace = _watchdog.FIRST_TOKEN_OUTCOME_GRACE_SECONDS
    assert 0 < grace <= 15


# Review round r1 (G06-CR1-01): a redirect never waits out the grace window.
# Inside the window it keeps TASK-28227's rule (the read waits for the next
# chunk); once the window has run out, a raised redirect ends the read at once.
# Review round r2 (G06V6-VR2-N1): that stall is marked ``redirected``, so its
# copy can say the correction did not run, instead of a bare "no first token"
# under "Redirect sent — correcting the running turn.". (Ending it quietly, as
# a Stop does, was tried: the call bore no response, so with trace capture on
# the trace refuses the re-ask and the turn ends blocked with nothing said.)


async def test_a_redirect_raised_before_the_window_ends_skips_the_grace() -> None:
    started = time.monotonic()
    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            _blocked_forever(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=30.0,
            should_stop=lambda: False,
            end_grace_when=lambda: True,
        ):
            pass

    assert caught.value.first_token is True
    assert caught.value.redirected is True
    assert caught.value.timeout_seconds == UNIT_WINDOW
    assert time.monotonic() - started < UNIT_WINDOW + 1.5


async def test_a_redirect_raised_inside_the_grace_window_ends_it() -> None:
    started = time.monotonic()
    redirect_at = started + UNIT_WINDOW + 0.3
    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            _blocked_forever(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=30.0,
            should_stop=lambda: False,
            end_grace_when=lambda: time.monotonic() >= redirect_at,
        ):
            pass

    assert caught.value.first_token is True
    assert caught.value.redirected is True
    elapsed = time.monotonic() - started
    assert UNIT_WINDOW + 0.3 <= elapsed < UNIT_WINDOW + 0.3 + _watchdog.STOP_POLL_SECONDS + 1.5


async def test_a_redirect_never_shortens_the_window_itself() -> None:
    """TASK-28227: a redirect is not a cancel. Inside the window the read
    still waits; the redirect only ends the grace that follows it."""

    async def answer_inside_the_window():
        await asyncio.sleep(UNIT_WINDOW / 2)
        yield "Hi"

    items = [
        item
        async for item in watch_content_stalls(
            answer_inside_the_window(),
            UNIT_WINDOW * 5,
            first_item_timeout_seconds=UNIT_WINDOW * 5,
            first_item_grace_seconds=30.0,
            should_stop=lambda: False,
            end_grace_when=lambda: True,
        )
    ]

    assert items == ["Hi"]


@pytest.mark.parametrize(
    ("provider", "reason"),
    [
        ("openai", "the provider hasn't started answering"),
        ("llama_cpp", "the model may still be loading"),
    ],
)
def test_a_redirect_ended_wait_says_the_correction_did_not_run(provider, reason) -> None:
    copy = describe_stream_failure(
        StreamStallError(5, provider=provider, first_token=True, redirected=True)
    )

    assert copy.startswith(
        "no first token after 5 s, so the redirect could not correct this turn"
    )
    assert reason in copy
    assert "Send the correction again" in copy
    assert "chat_defaults.first_token_timeout_seconds" in copy
    # Only a redirect-ended wait says so.
    assert "redirect" not in describe_stream_failure(
        StreamStallError(5, provider=provider, first_token=True)
    )
    # A mid-stream stall is never a redirect-ended first-token wait.
    assert StreamStallError(5, provider, redirected=True).redirected is False


# Review round r1 (G06-CR1-02): only a definite answer leaves the grace window.
# A transport failure that lands there (a read timeout at about the window,
# which the shipped 90 s cloud timeouts make likely) is no answer: it ends on
# the first-token stall, as it did before the grace existed.


async def test_a_failure_that_is_not_an_outcome_ends_on_the_first_token_stall() -> None:
    class ReadTimedOut(Exception):
        pass

    async def late_transport_failure():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        raise ReadTimedOut("Read timed out.")
        yield "never"  # pragma: no cover

    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            late_transport_failure(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=5.0,
            first_item_grace_outcome=lambda exc: not isinstance(exc, ReadTimedOut),
            should_stop=lambda: False,
        ):
            pass

    assert caught.value.first_token is True
    assert caught.value.timeout_seconds == UNIT_WINDOW
    assert caught.value.__cause__ is None  # the transport's text goes nowhere


async def test_a_definite_outcome_inside_the_grace_window_still_propagates() -> None:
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
            first_item_grace_outcome=lambda exc: isinstance(exc, Overloaded),
            should_stop=lambda: False,
        ):
            pass


async def test_a_failure_inside_the_window_propagates_whatever_it_is() -> None:
    """The classifier only judges the grace window; inside the window every
    failure is the stream's outcome, as before."""

    class ReadTimedOut(Exception):
        pass

    async def early_transport_failure():
        raise ReadTimedOut("Connection reset.")
        yield "never"  # pragma: no cover

    with pytest.raises(ReadTimedOut):
        async for _item in watch_content_stalls(
            early_transport_failure(),
            UNIT_WINDOW * 5,
            first_item_timeout_seconds=UNIT_WINDOW * 5,
            first_item_grace_seconds=5.0,
            first_item_grace_outcome=lambda _exc: False,
            should_stop=lambda: False,
        ):
            pass


async def test_a_stream_that_ends_empty_inside_the_grace_window_is_a_stall() -> None:
    """An empty end is an answer, not a refusal: like a late item, it ends on
    the first-token stall rather than as an empty reply."""

    async def late_empty_end():
        await asyncio.sleep(UNIT_WINDOW + 0.3)
        return
        yield "never"  # pragma: no cover

    with pytest.raises(StreamStallError) as caught:
        async for _item in watch_content_stalls(
            late_empty_end(),
            UNIT_WINDOW,
            first_item_timeout_seconds=UNIT_WINDOW,
            first_item_grace_seconds=5.0,
            should_stop=lambda: False,
        ):
            pass

    assert caught.value.first_token is True


@pytest.mark.parametrize(
    ("make", "definite"),
    [
        # The provider's own HTTP answer: a status no client path makes up.
        (lambda e: e.ChatRateLimitError(provider="moonshot"), True),
        (lambda e: e.ChatAuthenticationError(provider="openrouter"), True),
        (lambda e: e.ChatBadRequestError(provider="google", status_code=404), True),
        (lambda e: e.ChatBadRequestError(provider="openai", status_code=402), True),
        (lambda e: e.ChatModelUnavailableError(provider="openai"), True),
        (lambda e: e.ChatProviderError(provider="google", status_code=404), True),
        (lambda e: e.ChatProviderError(provider="anthropic", status_code=529), True),
        # What the client synthesizes for a transport failure (hosted_chat's
        # _transport_error 502/504, chat_api_call's 504/500, the local
        # handlers' 503), an empty reply (502) or a reply it could not read.
        (lambda e: e.ChatProviderError(provider="moonshot", status_code=502), False),
        (lambda e: e.ChatProviderError(provider="moonshot", status_code=504), False),
        (lambda e: e.ChatProviderError(provider="kobold", status_code=503), False),
        (lambda e: e.ChatAPIError(provider="openai", status_code=500), False),
        (lambda e: e.ChatUnreadableReplyError(provider="openai"), False),
        (lambda e: e.ChatConfigurationError(provider="openai", status_code=None), False),
        (lambda e: ConnectionError("Read timed out."), False),
        (lambda e: TimeoutError(), False),
    ],
)
def test_a_definite_provider_refusal_is_one_the_provider_sent(make, definite) -> None:
    import tldw_chatbook.Provider_Contract as errors
    from tldw_chatbook.Chat.provider_failures import is_definite_provider_refusal

    assert is_definite_provider_refusal(make(errors)) is definite


# --- TASK-34100.5 AC#5: a timed-out first reply stays out of Ready -------------
#
# A first reply that never started (a first-token stall with no definite answer
# inside TASK-34100.3.2's grace window) said so in the turn, but the header,
# Settings and the switcher went straight back to 'Ready': the send-outcome
# ledger kept only a 401 and a 404. It now keeps a 'no reply' outcome per
# provider and model, read as 'Not ready · no reply' on every surface. Like the
# 401/404 outcomes it explains the last failure and never refuses the next
# send; a reply, or a save of that provider's settings, clears it.

KEY = "sk-test-first-reply-timeout"
OPENAI = {"api_settings": {"openai": {"api_key": KEY}}}
WORD = "Not ready · no reply"


@pytest.fixture
def _fresh_ledger():
    CONSOLE_SEND_OUTCOMES.clear()
    yield
    CONSOLE_SEND_OUTCOMES.clear()


def _timeout_readiness(provider="openai", model="gpt-4o", config=OPENAI):
    return build_console_settings_readiness(
        ConsoleSessionSettings(provider=provider, model=model),
        app_config=config,
        environ={},
    )


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_timed_out_first_reply_is_kept_per_provider_and_model() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"
    # The key does not scope it: a slow model is slow whatever key reaches it.
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", None) == "no_reply"
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o-mini", KEY) is None
    assert CONSOLE_SEND_OUTCOMES.outcome_for("anthropic", "gpt-4o", KEY) is None


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_reply_clears_it() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"

    CONSOLE_SEND_OUTCOMES.record_success("openai", "gpt-4o", KEY)

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) is None


@pytest.mark.parametrize("status", [429, 500, 503, 400, 403])
@pytest.mark.usefixtures("_fresh_ledger")
def test_a_later_definite_answer_replaces_it(status: int) -> None:
    """The provider answered (even with a refusal): 'no reply' no longer
    explains the last failure, so the header stops saying it."""
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"

    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, status)

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) is None


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_later_404_reads_as_the_404() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"

    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, 404)

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "not_found"


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_later_no_reply_reads_as_no_reply_after_a_404() -> None:
    """Review round r1 (G06-CR1-05): the last failure wins both ways. A 404
    followed by a first reply that never started reads 'no reply', not the
    stale 'model not found' (``outcome_for`` checks the 404 first)."""
    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, 404)
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "not_found"

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"


@pytest.mark.usefixtures("_fresh_ledger")
def test_clear_forgets_it() -> None:
    """``Tests/conftest.py`` clears the ledger after every test."""
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) == "no_reply"

    CONSOLE_SEND_OUTCOMES.clear()

    assert CONSOLE_SEND_OUTCOMES.outcome_for("openai", "gpt-4o", KEY) is None


@pytest.mark.usefixtures("_fresh_ledger")
def test_saving_this_providers_settings_clears_it(monkeypatch) -> None:
    import tldw_chatbook.config as config_module

    def publish(published: dict) -> None:
        generation = config_module.get_runtime_config_generation() + 1
        monkeypatch.setattr(
            config_module, "get_runtime_config_generation", lambda: generation
        )
        monkeypatch.setattr(config_module, "settings", published)

    publish({"api_settings": {"openai": {"api_key": KEY, "model": "gpt-4o"}}})
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    assert _timeout_readiness().blocker == "no_reply_on_send"

    publish(
        {
            "api_settings": {
                "openai": {"api_key": KEY, "model": "gpt-4o", "timeout": 600}
            }
        }
    )

    assert _timeout_readiness().operability == "ready_to_send"


# --- every surface reads one word -----------------------------------------------


@pytest.mark.usefixtures("_fresh_ledger")
def test_readiness_reads_not_ready_no_reply_and_names_the_fix() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    timed_out = _timeout_readiness()

    assert timed_out.blocker == "no_reply_on_send"
    assert timed_out.operability == "not_ready"
    assert readiness_words(timed_out) == WORD
    # Not the connection check's "timed out".
    assert "timed out" not in WORD
    detail = timed_out.detail
    assert "gpt-4o" in detail
    assert "first_token_timeout_seconds" in detail
    assert "404" not in detail and "could not find" not in detail
    # Only that model: another model of the same provider is Ready.
    assert _timeout_readiness(model="gpt-4o-mini").operability == "ready_to_send"


@pytest.mark.usefixtures("_fresh_ledger")
def test_it_explains_the_last_failure_and_never_refuses_the_next_send() -> None:
    from tldw_chatbook.Chat.console_display_state import console_setup_blocker

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    timed_out = _timeout_readiness()

    assert "no_reply_on_send" in SEND_OUTCOME_BLOCKERS
    assert timed_out.refuses_turn is False
    assert not console_setup_blocker(timed_out).text


# Review round r1 (G06-CR1-04): 'no reply' explains a slow last reply and never
# locks. The model exists and the next send goes, so it may still become the
# new-chat default (Ctrl+N, Enter-sets-default, Settings' Make default) and Home
# reads Console as ready to send. A 401 or 404 keeps dev's rule: a pair that
# cannot send never becomes the default.


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_no_reply_model_still_accepts_new_chats() -> None:
    assert _timeout_readiness().accepts_new_chats is True  # ready
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    timed_out = _timeout_readiness()

    assert timed_out.blocker == "no_reply_on_send"
    assert timed_out.native_send_supported is False  # the word still shows
    assert timed_out.accepts_new_chats is True


@pytest.mark.parametrize("status", [401, 404])
@pytest.mark.usefixtures("_fresh_ledger")
def test_a_rejected_key_or_missing_model_still_refuses_new_chats(status) -> None:
    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, status)

    assert _timeout_readiness().accepts_new_chats is False


@pytest.mark.parametrize(("outcome", "refused"), [("no_reply", False), ("404", True)])
@pytest.mark.usefixtures("_fresh_ledger")
def test_make_default_for_new_chats_takes_a_no_reply_model(outcome, refused) -> None:
    """The Settings ▸ Make default gate (``_build_locked_default_mutation``)."""
    from Tests.Chat.test_console_settings_defaults import (
        _ANTHROPIC_MODEL,
        _anthropic_make_default_mutation,
    )

    if outcome == "no_reply":
        CONSOLE_SEND_OUTCOMES.record_no_reply("anthropic", _ANTHROPIC_MODEL)
    else:
        CONSOLE_SEND_OUTCOMES.record_status("anthropic", _ANTHROPIC_MODEL, "test-key", 404)
    assert CONSOLE_SEND_OUTCOMES.outcome_for(
        "anthropic", _ANTHROPIC_MODEL, "test-key"
    ) == ("no_reply" if outcome == "no_reply" else "not_found")

    if refused:
        with pytest.raises(ValueError, match="not ready for new chats"):
            _anthropic_make_default_mutation(0.5, {}, 0.7)
    else:
        mutation = _anthropic_make_default_mutation(0.5, {}, 0.7)
        assert mutation is not None


# Review round r2 (G06-CR2-01, G06-CR2-02): round r1 opened the default to a
# 'no reply' model at the save, but two gates in front of it still read "can
# it send natively": Chat settings' default buttons ("Unavailable: …", Make
# default disabled) and the switcher's "is there a working new-chat default"
# (a card or reopened list then made its pick the default over it).


@pytest.mark.parametrize(
    ("outcome", "refused"), [("no_reply", False), ("404", True), ("401", True)]
)
@pytest.mark.usefixtures("_fresh_ledger")
def test_chat_settings_default_actions_take_a_no_reply_model(outcome, refused) -> None:
    from tldw_chatbook.Chat.console_session_settings import default_save_refusal

    if outcome == "no_reply":
        CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    else:
        CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, int(outcome))
    readiness = _timeout_readiness()
    assert readiness.blocker == {
        "no_reply": "no_reply_on_send",
        "404": "model_unavailable",
        "401": "key_rejected_on_send",
    }[outcome]

    copy = default_save_refusal(readiness, readiness)

    assert copy.startswith("Unavailable: ") is refused
    assert bool(copy) is refused


@pytest.mark.parametrize(
    ("outcome", "working"), [(None, True), ("no_reply", True), ("404", False)]
)
@pytest.mark.usefixtures("_fresh_ledger")
def test_a_no_reply_default_is_a_working_new_chat_default(outcome, working) -> None:
    from tldw_chatbook.UI.Console_Modules.model_switcher import (
        has_working_new_chat_default,
    )

    if outcome == "no_reply":
        CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    elif outcome == "404":
        CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, 404)
    screen = SimpleNamespace(
        _persisted_chat_defaults=lambda: {"provider": "openai", "model": "gpt-4o"},
        _console_default_readiness=lambda provider, model: _timeout_readiness(
            provider=provider, model=model
        ),
    )

    assert has_working_new_chat_default(screen) is working


# Code review item 3 (2026-12-10, on 312b3ce9c3): 'no reply' had the 404's fix,
# "Choose model", on the Chat settings header and the empty chat. Its common
# cause is a cold local load that answers fast next time, so the right move is
# to send again; Console has no send-again recovery action, so 'no reply'
# offers no fix button anywhere and its detail lists the options.


@pytest.mark.usefixtures("_fresh_ledger")
def test_no_reply_offers_no_model_switch_as_its_fix() -> None:
    from tldw_chatbook.Chat.console_session_settings import (
        ConsoleSettingsContextEstimate,
        build_console_settings_summary_state,
    )
    from tldw_chatbook.Widgets.Console.console_settings_summary import (
        build_console_readiness_presentation,
    )

    estimate = ConsoleSettingsContextEstimate(10, 128_000, "10 / 128k")
    settings = ConsoleSessionSettings(provider="openai", model="gpt-4o")
    ready = _timeout_readiness()
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    timed_out = _timeout_readiness()
    presentation = build_console_readiness_presentation(timed_out)

    assert timed_out.blocker == "no_reply_on_send"
    assert timed_out.recovery_action != "select_model"
    # The Chat settings header's button reads as it does when Ready.
    assert presentation.action_label == "Configure"
    assert presentation.action_label == build_console_readiness_presentation(
        ready
    ).action_label
    assert build_console_settings_summary_state(
        settings, estimate, timed_out
    ).action_label == "Configure"
    # No fix button: the empty chat's recovery action is suppressed by it.
    assert presentation.action_target == "none"
    # The detail lists the options instead, sending again first.
    assert "Send again" in timed_out.detail
    assert "choose another model" in timed_out.detail


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_missing_model_keeps_choose_model_as_its_fix() -> None:
    from tldw_chatbook.Widgets.Console.console_settings_summary import (
        build_console_readiness_presentation,
    )

    CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", KEY, 404)
    missing = _timeout_readiness()

    assert missing.recovery_action == "select_model"
    assert build_console_readiness_presentation(missing).action_label == "Choose model"


# Review round r2 (G06-CR2-04): after a timed-out first reply, Home's Details
# read "Model: Ready" while Console's header read "Not ready · no reply": AC#5's
# snap back to Ready on one surface. Home reads the same blocker now, in its
# own vocabulary ("Not ready"), and still offers to start a conversation:
# 'no reply' never locks.


@pytest.mark.parametrize(("outcome", "word"), [(None, "Ready"), ("no_reply", "Not ready")])
@pytest.mark.usefixtures("_fresh_ledger")
def test_home_reads_a_no_reply_default_as_not_ready(outcome, word) -> None:
    from tldw_chatbook.Home.dashboard_state import (
        HomeDashboardInput,
        build_home_triage_state,
    )
    from tldw_chatbook.UI.Screens.home_screen import HomeScreen

    if outcome == "no_reply":
        CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    config = {
        **OPENAI,
        "chat_defaults": {"provider": "openai", "model": "gpt-4o"},
    }
    home = SimpleNamespace(app_instance=SimpleNamespace(app_config=config), app=None)

    ready, not_ready = HomeScreen._home_console_model_state(
        home, background_credentials=False, allow_fresh_load=False
    )
    triage = build_home_triage_state(
        HomeDashboardInput(
            model_ready=ready, model_check_failed=not_ready, console_ready=ready
        )
    )

    assert ready is True  # 'no reply' never locks: Console still sends
    assert triage.header_line == f"Home | {word} · Local"
    assert triage.details_lines[0].startswith(f"Model: {word} |")
    assert f"Agent readiness: Model {word.lower()}," in "\n".join(triage.details_lines)
    # No "Set up" or "Reconnect Console model" over a model that still sends.
    assert triage.canvas.next_action.action_id != "fix_model_setup"


@pytest.mark.usefixtures("_fresh_ledger")
def test_the_switcher_judges_the_timed_out_model_on_its_own_row() -> None:
    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    provider = _timeout_readiness()

    assert "no_reply_on_send" in MODEL_LEVEL_BLOCKERS
    assert model_level_not_ready_words("openai", "gpt-4o", None) == WORD
    assert model_readiness_words(provider, "gpt-4o", provider="openai") == WORD
    assert model_readiness_words(provider, "gpt-4o-mini", provider="openai") == (
        "Ready · not tested"
    )


@pytest.mark.usefixtures("_fresh_ledger")
def test_settings_verdict_reads_the_same_word() -> None:
    from tldw_chatbook.Chat.console_session_settings import verdict_readiness_words
    from tldw_chatbook.Chat.provider_test_evidence import ProviderReadinessSnapshot

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    snapshot = ProviderReadinessSnapshot(
        configuration="configured", endpoint="reachable", model="confirmed"
    )

    assert verdict_readiness_words(snapshot, provider="openai", model="gpt-4o") == WORD


@pytest.mark.usefixtures("_fresh_ledger")
def test_the_settings_summary_calls_it_a_model_problem() -> None:
    from tldw_chatbook.Widgets.Console.console_settings_summary import (
        build_console_readiness_presentation,
    )

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")

    presentation = build_console_readiness_presentation(_timeout_readiness())

    assert presentation.primary_label == WORD
    assert presentation.detail.startswith("Model not ready: ")
    assert "Provider setup needed" not in presentation.detail


@pytest.mark.usefixtures("_fresh_ledger")
def test_the_empty_chat_explains_it_without_locking_the_composer() -> None:
    from tldw_chatbook.Chat.console_onboarding_state import (
        build_console_setup_card_state,
        console_setup_is_blocking,
    )

    CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    readiness = _timeout_readiness()

    card = build_console_setup_card_state(
        readiness=readiness,
        provider_label=readiness.provider_display_name,
        has_model=True,
        first_send_completed=False,
        has_messages=False,
        guidance_dismissed=False,
    )

    assert card.mode == "ready_line"
    assert card.body_copy.startswith(WORD)
    assert console_setup_is_blocking(
        readiness=readiness, has_model=True, first_send_completed=False
    ) is False


@pytest.mark.usefixtures("_fresh_ledger")
def test_the_reason_fits_the_switcher_column() -> None:
    reason = _session_settings._NOT_READY_REASONS["no_reply_on_send"]
    assert len(f"Not ready · {reason}") <= 28


# --- what records it: the first-token stall after the grace window --------------


def _timeout_bridge_run(tmp_path, monkeypatch, gateway, **over):
    """A bridge run on a cloud provider with short windows and grace."""
    from Tests.Chat.test_console_agent_bridge import (
        _bridge_with_gateway,
        _run,
        _test_resolution,
    )
    from tldw_chatbook.Chat import console_agent_bridge as bridge_mod

    _no_first_token_config(monkeypatch)
    _watchdog._SESSION_TRACKERS.clear()
    monkeypatch.setattr(bridge_mod, "_stall_timeout_seconds", lambda: 0.2)
    monkeypatch.setattr(_watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.3)
    bridge, _db, store, session, assistant_id = _bridge_with_gateway(tmp_path, gateway)
    outcome = _run(
        bridge,
        store,
        session,
        assistant_id,
        resolution=_test_resolution(provider="anthropic", execution_key="anthropic"),
        **over,
    )
    _watchdog._SESSION_TRACKERS.clear()
    return outcome


class _NeverAnsweringGateway:
    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        await asyncio.sleep(30)
        yield "never"  # pragma: no cover


class _MidStreamStallGateway:
    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        yield "The answer"
        await asyncio.sleep(30)
        yield "never"  # pragma: no cover


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_first_token_stall_records_no_reply_for_that_calls_model(
    tmp_path, monkeypatch
) -> None:
    """Recorded with the call's own provider and model (the run's override
    model here, not the session resolution's empty one)."""
    _timeout_bridge_run(
        tmp_path, monkeypatch, _NeverAnsweringGateway(), model="claude-test-model"
    )

    assert CONSOLE_SEND_OUTCOMES.outcome_for(
        "anthropic", "claude-test-model", None
    ) == "no_reply"


@pytest.mark.usefixtures("_fresh_ledger")
def test_a_mid_stream_stall_records_nothing(tmp_path, monkeypatch) -> None:
    _timeout_bridge_run(
        tmp_path, monkeypatch, _MidStreamStallGateway(), model="claude-test-model"
    )

    assert CONSOLE_SEND_OUTCOMES.outcome_for(
        "anthropic", "claude-test-model", None
    ) is None
