"""TASK-34100.5.2.1: a proprietary thinking block is not reply output.

Live verification on 2026-11-28 (Moonshot ``kimi-k2.6``, first Console reply)
exited the app with ``AttributeError: 'ProprietaryThinkingBlock' object has no
attribute 'text'``. The status-bar sync asks the store whether the live reply
has output yet (``console_run_feedback_copy`` -> ``has_live_reply_output``),
and that check read ``.text`` on every thinking block of the streaming
assistant message. A proprietary block is content-free evidence that the
provider reasoned privately, so it has no text: whenever one was attached
before the first answer chunk, the next status sync crashed.

These tests build the state the crash scrollback shows -- an assistant message
in ``pending``/``streaming`` with empty content whose thinking envelope holds
one proprietary block -- through the store's real seams, and attach the block
the two ways production does: the live ``ThinkingCapture`` the stream loop
feeds, and the canonical V1 envelope parser durable reads go through. The last
test drives the real stream loop end to end with only the network scripted,
which shows that the production ordering reaches that state.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole, ConsoleRunStatus
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_provider_gateway import (
    ProviderProprietaryThinkingEvidence,
)
from tldw_chatbook.Chat.console_thinking_capture import ThinkingCapture
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    DisplayableThinkingBlock,
    ProprietaryThinkingBlock,
    ThinkingEnvelope,
    parse_thinking_blocks_json,
)

#: The provenance the crash scrollback's ProprietaryThinkingBlock carried.
_MOONSHOT = {
    "provider": "moonshot",
    "model": "kimi-k2.6",
    "protocol": "chat_completions",
    "source_format": "reasoning_content",
}


def _proprietary_block_json(*, block_id: str, round_ordinal: int) -> dict:
    return {
        "block_id": block_id,
        "round_ordinal": round_ordinal,
        **_MOONSHOT,
        "status": "complete",
        "visibility": "proprietary",
    }


def _envelope_from_live_capture(owner_id: str) -> ThinkingEnvelope:
    """The envelope the stream loop hands the store for proprietary evidence."""
    capture = ThinkingCapture(assistant_owner_id=owner_id)
    update = capture.observe(ProviderProprietaryThinkingEvidence(**_MOONSHOT))
    assert update.envelope is not None
    return update.envelope


def _envelope_from_parser(_owner_id: str) -> ThinkingEnvelope:
    """The same evidence read back through the canonical V1 envelope parser."""
    return parse_thinking_blocks_json(
        json.dumps(
            {
                "version": 1,
                "blocks": [_proprietary_block_json(block_id="b-0", round_ordinal=0)],
            }
        )
    )


_ENVELOPE_SOURCES = pytest.mark.parametrize(
    "envelope_for",
    [_envelope_from_live_capture, _envelope_from_parser],
    ids=["live-capture", "envelope-parser"],
)


def _streaming_reply(
    envelope_for, *, status: str
) -> tuple[ConsoleChatStore, str, str, int]:
    """A session whose newest message is a live assistant reply, empty so far,
    with a proprietary thinking block already attached."""
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    token = store.begin_generation_attempt(assistant.id)
    store.replace_message_thinking(
        assistant.id,
        envelope_for(assistant.id),
        generation_token=token,
        validated=True,
    )
    if status == "streaming":
        # An empty provider chunk moves the row to "streaming" with no text,
        # which is the exact state in the crash scrollback.
        store.append_stream_chunk(assistant.id, "")
    live = store.get_message(assistant.id)
    assert live.status == status
    assert live.content == ""
    assert live.thinking is not None
    assert [type(block) for block in live.thinking.blocks] == [ProprietaryThinkingBlock]
    return store, session.id, assistant.id, token


@_ENVELOPE_SOURCES
@pytest.mark.parametrize("status", ["pending", "streaming"])
def test_a_proprietary_block_before_any_answer_is_not_live_reply_output(
    envelope_for, status
) -> None:
    store, session_id, _assistant_id, _token = _streaming_reply(
        envelope_for, status=status
    )

    assert store.has_live_reply_output(session_id) is False


@_ENVELOPE_SOURCES
def test_the_first_answer_chunk_after_a_proprietary_block_is_reply_output(
    envelope_for,
) -> None:
    store, session_id, assistant_id, _token = _streaming_reply(
        envelope_for, status="streaming"
    )

    store.append_stream_chunk(assistant_id, "Hello")

    assert store.has_live_reply_output(session_id) is True


def test_displayable_thinking_after_a_proprietary_round_still_counts() -> None:
    """Displayable reasoning keeps counting as the answer under way (R2-F2);
    only the content-free proprietary block is excluded."""
    store, session_id, assistant_id, token = _streaming_reply(
        _envelope_from_parser, status="streaming"
    )
    mixed = parse_thinking_blocks_json(
        json.dumps(
            {
                "version": 1,
                "blocks": [
                    _proprietary_block_json(block_id="b-0", round_ordinal=0),
                    {
                        "block_id": "b-1",
                        "round_ordinal": 1,
                        **_MOONSHOT,
                        "status": "complete",
                        "visibility": "displayable",
                        "text": "Considering the greeting.",
                    },
                ],
            }
        )
    )
    assert [type(block) for block in mixed.blocks] == [
        ProprietaryThinkingBlock,
        DisplayableThinkingBlock,
    ]
    store.replace_message_thinking(
        assistant_id, mixed, generation_token=token, validated=True
    )

    assert store.has_live_reply_output(session_id) is True


#: The copy ``console_send_activity_copy`` shows for a streaming run.
_WAITING = "Waiting for reply…"
_STREAMING = "Streaming reply…"
_STREAMING_RUN = SimpleNamespace(status=ConsoleRunStatus.STREAMING, visible_copy="")


def _status_copy(store: ConsoleChatStore) -> str:
    """The crashed frame: the agent controller's run-feedback copy, which the
    status-bar sync (``_sync_console_mode_bar``) calls every tick."""
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

    agent = ConsoleAgentController(
        SimpleNamespace(),
        app_instance=SimpleNamespace(),
        chat_store_accessor=lambda: store,
        provider_gateway_accessor=lambda: None,
        native_tool_calls_enabled_accessor=lambda: None,
        current_rail_conversation_id=lambda: None,
        current_rail_state_accessor=lambda: None,
        chat_controller_accessor=lambda: SimpleNamespace(store=store),
        sync_native_console_chat_ui_accessor=lambda: None,
        reveal_agent_detail=lambda: None,
    )
    return agent.console_run_feedback_copy(_STREAMING_RUN)


@_ENVELOPE_SOURCES
def test_the_status_bar_copy_waits_then_streams_instead_of_crashing(
    envelope_for,
) -> None:
    store, _session_id, assistant_id, _token = _streaming_reply(
        envelope_for, status="streaming"
    )

    assert _status_copy(store) == _WAITING

    store.append_stream_chunk(assistant_id, "Hello")

    assert _status_copy(store) == _STREAMING


# --- The real stream-loop ordering (review Minor 2) -------------------------
#
# The store-level pins above build the crash state directly. This one shows
# the production ordering reaches it: only the network is scripted. A loopback
# server plays Moonshot's SSE replies; everything from the hosted transport up
# -- ConsoleProviderGateway (proprietary disposition, terminal evidence), the
# streaming request loop with its StreamGate and ThinkingCapture, the agent
# bridge run and the store -- is the real code. The gateway emits
# ProviderProprietaryThinkingEvidence only after the provider stream ends, so
# a round that only calls a tool has its block attached while the reply is
# still empty.
#
# TASK-46263: until then a short answer reached that state too, and this test
# used one. The StreamGate held back the last 11 characters of every reply, so
# "Hi." left it only in flush_tail(), after the block. The gate now releases
# ordinary text with the chunk that brought it, which leaves the tool-only
# round as the way in.

_SHORT_ANSWER = "Hi."


def _sse(*events: dict) -> bytes:
    return (
        b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        + b"data: [DONE]\n\n"
    )


@pytest.mark.bootstrap_profile
@pytest.mark.loopback_network
def test_the_real_stream_loop_attaches_the_block_before_the_answer_and_survives(
    tmp_path, monkeypatch
) -> None:
    import asyncio
    from dataclasses import replace
    from uuid import uuid4

    from Tests.LLM_Calls.test_hosted_chat import _scripted_hosted_server
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
    from tldw_chatbook.Chat.console_endpoint_provenance import (
        ConsoleEndpointProvenance,
    )
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.DB.base_db import operation_owned_connection

    tool_round = _sse(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": "Private.",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_A",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression":"6*7"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
        },
    )
    reply = _sse(
        {
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ]
        },
        {
            "choices": [
                {"index": 0, "delta": {"content": _SHORT_ANSWER}, "finish_reason": None}
            ]
        },
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )
    store = ConsoleChatStore()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    assistant = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    probes: list[tuple[str, str, tuple[str, ...], object, object]] = []

    def probe(label: str) -> None:
        # What the status-bar tick would read at this instant. A raise is
        # recorded, not propagated, so the RED run reports it as a value.
        live = store.get_message(assistant.id)
        blocks = tuple(type(b).__name__ for b in getattr(live.thinking, "blocks", ()))
        try:
            output: object = store.has_live_reply_output(session.id)
            copy: object = _status_copy(store)
        except Exception as error:  # noqa: BLE001 -- the RED evidence
            output = copy = f"{type(error).__name__}: {error}"
        probes.append((label, live.content, blocks, output, copy))

    replace_thinking = store.replace_message_thinking
    append_chunk = store.append_stream_chunk

    def observed_replace_thinking(message_id, envelope, **kwargs):
        result = replace_thinking(message_id, envelope, **kwargs)
        probe("thinking attached")
        return result

    def observed_append_chunk(message_id, chunk):
        append_chunk(message_id, chunk)
        probe(f"answer {chunk!r}")

    monkeypatch.setattr(store, "replace_message_thinking", observed_replace_thinking)
    monkeypatch.setattr(store, "append_stream_chunk", observed_append_chunk)

    db = owned_agent_runs_db(tmp_path / "runs.db", client_id="t")
    try:
        with _scripted_hosted_server(
            [
                {"body": tool_round, "content_type": "text/event-stream"},
                {"body": reply, "content_type": "text/event-stream"},
            ]
        ) as (server, base_url):
            gateway = ConsoleProviderGateway(
                config_provider=lambda: {
                    "api_settings": {
                        "moonshot": {
                            "api_key": "moonshot-test-key",
                            "model": "kimi-k2.6",
                            "api_base_url": base_url,
                            "streaming": True,
                        }
                    }
                },
                environ={},
            )
            resolution = asyncio.run(
                gateway.resolve_for_send(ConsoleProviderSelection(provider="moonshot"))
            )
            assert resolution.ready is True
            assert resolution.thinking_stream_disposition == "proprietary"
            # A session-only endpoint: the tool round then runs without a
            # durable continuation, which this in-memory store cannot keep.
            resolution = replace(
                resolution,
                endpoint_provenance=ConsoleEndpointProvenance.EPHEMERAL_SESSION,
            )
            bridge = ConsoleAgentBridge(
                agent_runs_db=db, store=store, provider_gateway=gateway
            )
            with operation_owned_connection(db):
                _run_id, outcome = bridge.run_reply(
                    conversation_id="conv-1",
                    session_id=session.id,
                    resolution=resolution,
                    assistant_message_id=assistant.id,
                    model="kimi-k2.6",
                    session_system_prompt="",
                    agent_messages=[{"role": "user", "content": "hi"}],
                    should_cancel=lambda: False,
                    work_chain_id=db.automatic_work.create_chain(
                        "conv-1", root_submission_id=uuid4().hex
                    ),
                )
            asyncio.run(gateway.aclose())
        # Two real streamed requests, one for each round: no retry hid a failure.
        assert len(server.requests) == 2
        assert all(
            json.loads(sent["body"])["stream"] is True for sent in server.requests
        )
    finally:
        db.close()

    assert outcome.status == "done"
    assert outcome.final_text == _SHORT_ANSWER
    # The premise: the first round called the tool and said nothing.
    assert [step.kind for step in outcome.steps] == [
        "model",
        "tool_call",
        "tool_result",
        "model",
    ]
    # Ordering: the tool round's block lands while the reply is still empty
    # (the gateway emits the evidence at stream end, and that round has no
    # answer text), and the status tick at that instant neither crashes nor
    # counts it as output. The answer follows in the next round.
    assert probes[0] == (
        "thinking attached",
        "",
        ("ProprietaryThinkingBlock",),
        False,
        _WAITING,
    )
    assert probes[1] == (
        f"answer {_SHORT_ANSWER!r}",
        _SHORT_ANSWER,
        ("ProprietaryThinkingBlock",),
        True,
        _STREAMING,
    )
