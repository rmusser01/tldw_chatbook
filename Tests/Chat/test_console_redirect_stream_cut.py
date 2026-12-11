"""The bridge half of TASK-28227: the redirect abort cuts ONLY the primary's
in-flight stream, and a cut prose turn gets a separator so the re-asked
turn's chunks don't glue onto the partial in the same transcript message
(review F2)."""

from __future__ import annotations

import asyncio
import threading

import pytest

from tldw_chatbook.Agents.agent_service import SUBAGENT_SYSTEM_PROMPT
from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

# Every call asks `_is_subagent`, which resolves the `agents.subagent_system`
# internal prompt through `get_cli_setting`; under the per-test config sandbox
# that read raises RecoveryRequired(raw_source_selection_changed) (TASK-42552).
pytestmark = pytest.mark.bootstrap_profile


def _adapter_harness(
    abort,
    chunks=("Looking at ", "the JSON parser", ", the rest"),
    provider_call=None,
):
    emitted = []

    def chat_api_call(**kwargs):
        if provider_call is not None:
            return provider_call(**kwargs)

        def stream():
            for chunk in chunks:
                emitted.append(chunk)
                yield {"choices": [{"delta": {"content": chunk}}]}
            yield {"choices": [{"delta": {"content": ""}, "finish_reason": "stop"}]}

        return stream()

    gateway = ConsoleProviderGateway(chat_api_call_fn=chat_api_call)
    store = ConsoleChatStore()
    session = store.ensure_session()
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    resolution = ConsoleProviderResolution(
        provider="QwenCloud",
        base_url="https://workspace.example.test/compatible-mode/v1",
        model="qwen3.8-max",
        ready=True,
        readiness_key="qwencloud",
        execution_key="qwencloud",
        api_key="qwen-test-key",
        streaming=True,
        api_mode="responses",
    )
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    adapter = _StreamingModelAdapter(
        store=store,
        provider_gateway=gateway,
        resolution=resolution,
        assistant_message_id=assistant.id,
        should_cancel=lambda: False,
        loop=loop,
        native_tools=False,
    )
    adapter._primary_stream_abort = abort
    return adapter, store, assistant.id, loop, emitted


def _shutdown(loop):
    loop.call_soon_threadsafe(loop.stop)


def test_redirect_cut_returns_the_partial_and_separates_the_row():
    emitted: list[str] = []

    def abort():
        # arm once the fake provider has emitted its second content chunk;
        # the consumer polls after processing each one, so the cut lands
        # between chunk 2 and chunk 3
        return len(emitted) >= 2

    adapter, store, message_id, loop, emitted = _adapter_harness(abort)
    try:
        response = adapter.chat_call(
            messages_payload=[
                {"role": "system", "content": "you are the primary console agent"},
                {"role": "user", "content": "analyze"},
            ]
        )
    finally:
        _shutdown(loop)

    content = response["choices"][0]["message"]["content"]
    # The gateway pre-fetches, so the exact cut chunk is timing-dependent;
    # the CONTRACT is truncation: the stream never completes.
    full = "Looking at the JSON parser, the rest"
    assert content in ("Looking at ", "Looking at the JSON parser"), (
        f"stream was not cut: {content!r}"
    )
    assert content != full
    row = store.get_message(message_id).content
    assert row.endswith("\n\n"), (
        f"review F2: no separator -- the re-run would glue onto {row!r}"
    )
    assert row[:-2] == content, f"row {row!r} vs partial {content!r}"


def test_a_subagent_stream_is_never_cut_by_the_primary_abort():
    adapter, store, message_id, loop, _emitted = _adapter_harness(lambda: True)
    try:
        response = adapter.chat_call(
            messages_payload=[
                {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT + "\nchild"},
                {"role": "user", "content": "analyze"},
            ]
        )
    finally:
        _shutdown(loop)

    content = response["choices"][0]["message"]["content"]
    assert content == "Looking at the JSON parser, the rest", (
        f"child stream was cut by the primary's abort probe: {content!r}"
    )


def test_an_uncut_primary_stream_gets_no_separator():
    adapter, store, message_id, loop, _emitted = _adapter_harness(lambda: False)
    try:
        adapter.chat_call(
            messages_payload=[
                {"role": "system", "content": "you are the primary console agent"},
                {"role": "user", "content": "analyze"},
            ]
        )
    finally:
        _shutdown(loop)

    row = store.get_message(message_id).content
    assert not row.endswith("\n\n"), f"spurious separator on a normal turn: {row!r}"


# --- TASK-34100.3.2 review round r1 (G06-CR1-01): a redirect and the grace ------
#
# When the first-token window runs out, the read stays open for a short grace
# window, for a refusal already on its way. A redirect must never wait that
# out: it was raised while the provider was silent, and dev ended the read at
# the window. Only the primary's stream has a redirect; a child keeps its grace.
# Review round r2 (G06V6-VR2-N1): the primary's stall is marked ``redirected``,
# so its copy says the correction did not run; a child's never is.

_WINDOW = 1.0
_GRACE = 8.0


def _silent_harness(abort, release: threading.Event):
    def chat_api_call(**kwargs):
        def stream():
            # A provider that accepted the request and sends nothing until
            # the test ends (the abandoned read is TASK-30015's).
            release.wait(60)
            yield {"choices": [{"delta": {"content": "too late"}}]}

        return stream()

    adapter, _store, _message_id, loop, _emitted = _adapter_harness(
        abort, provider_call=chat_api_call
    )
    return adapter, loop


@pytest.mark.parametrize(
    ("system_prompt", "ends_at_the_window"),
    [
        ("you are the primary console agent", True),
        (SUBAGENT_SYSTEM_PROMPT + "\nchild", False),
    ],
    ids=["primary", "subagent"],
)
def test_a_redirect_during_a_silent_first_token_wait_skips_the_grace_window(
    monkeypatch, system_prompt, ends_at_the_window
):
    import time

    import tldw_chatbook.Chat.stream_stall_watchdog as watchdog
    from tldw_chatbook.Chat.stream_stall_watchdog import StreamStallError

    monkeypatch.setenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", str(_WINDOW))
    monkeypatch.setenv("TLDW_FIRST_TOKEN_TIMEOUT_SECONDS", str(_WINDOW))
    monkeypatch.setattr(
        watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", _GRACE, raising=False
    )
    monkeypatch.setattr(watchdog, "_SESSION_TRACKERS", {})
    release = threading.Event()
    # The redirect is raised while the provider is still silent.
    adapter, loop = _silent_harness(lambda: True, release)
    started = time.monotonic()
    try:
        with pytest.raises(StreamStallError) as caught:
            adapter.chat_call(
                messages_payload=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "analyze"},
                ]
            )
        elapsed = time.monotonic() - started
    finally:
        release.set()
        _shutdown(loop)

    assert caught.value.first_token is True
    # Review round r2: the primary's stall says a redirect ended the wait.
    assert caught.value.redirected is ends_at_the_window
    if ends_at_the_window:
        assert elapsed < _WINDOW + 3.0, elapsed
    else:
        assert elapsed >= _WINDOW + _GRACE, elapsed
