"""Regression coverage for workspace tool negotiation and retained evidence (#4711)."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from Tests.Internal_Prompts.conftest import scratch_config  # noqa: F401
from tldw_chatbook.Agents.agent_models import AgentConfig
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.model_retry import is_transient_model_error
from tldw_chatbook.Agents.tool_catalog import ToolCatalogRegistry
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ConsoleProviderStreamSignals,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Provider_Contract import ChatUnreadableReplyError

PRIVATE = "PRIVATE_RESPONSE_SENTINEL"
PROGRESS = "I'll inspect the repository."


@pytest.fixture
def runs(scratch_config):  # noqa: F811
    db = AgentRunsDB(":memory:", "tool-turns", reconcile_on_init=False)
    try:
        yield db
    finally:
        db.close()


def run(runs, chat, *, native=False, provider="vllm", folder=True):
    service = AgentService(db=runs, registry=ToolCatalogRegistry(), chat_call=chat)
    _, outcome = service.run_turn(
        conversation_id="selected",
        messages=[{"role": "user", "content": "Summarize the workspace"}],
        config=AgentConfig(
            model="muse-glimmer-1.5-30b",
            system_prompt="Test",
            workspace_context_note="Attached project" if folder else "No folders",
            workspace_tools_offered=folder,
            native_tools=native,
            provider=provider,
        ),
        api_endpoint=provider,
    )
    return outcome, runs.get_report_event_tail("selected")


def reply(content, reason="stop", **fields):
    return {
        "choices": [
            {"message": {"content": content, **fields}, "finish_reason": reason}
        ]
    }


def test_workspace_text_is_preserved_without_inventing_calls_or_retries(runs):
    requests = []

    def chat(**kwargs):
        requests.append(kwargs)
        return reply(PROGRESS)

    result, rows = run(runs, chat)
    assert len(requests) == 1 and "tools" not in requests[0]
    assert result.status == "done" and result.final_text == PROGRESS
    step = next(row for row in rows if row["event_kind"] == "model")
    assert step["tool_protocol"] == "fenced"
    assert step["tool_call_count"] == 0 and step["finish_reason"] == "stop"
    assert "No tools" in result.tool_notice
    assert "Native tool support" in result.tool_notice
    assert PROGRESS not in str(rows)


def test_default_chat_with_workspace_note_stays_quiet(runs):
    result, _ = run(runs, lambda **kwargs: reply("Hello"), folder=False)
    assert result.status == "done" and result.final_text == "Hello"
    assert not result.tool_notice


@pytest.mark.parametrize("native", [False, True])
def test_report_counts_calls_before_dispatch_and_does_not_export_bodies(runs, native):
    body = {"name": "find_tools", "arguments": {"query": PRIVATE}}
    call = {
        "id": "abc",
        "type": "function",
        "function": {"name": body["name"], "arguments": json.dumps(body["arguments"])},
    }
    first = (
        reply(PROGRESS, "tool_calls", tool_calls=[call])
        if native
        else reply(PROGRESS + "\n```tool_call\n" + json.dumps(body) + "\n```")
    )
    answers = iter((first, reply("Answer", PRIVATE)))
    result, rows = run(
        runs, lambda **kw: next(answers), native=native, provider="openai"
    )
    assert result.status == "done" and result.final_text == "Answer"
    models = [r for r in rows if r["event_kind"] == "model"]
    assert [m["tool_call_count"] for m in models] == [1, 0]
    assert models[0]["tool_protocol"] == ("native" if native else "fenced")
    assert models[1]["finish_reason"] == "other"
    assert PRIVATE not in str(rows)
    assert not result.tool_notice


@pytest.mark.parametrize("native", [True, False])
def test_tool_finish_without_call_never_succeeds_or_retries(runs, native):
    requests = []

    def chat(**kw):
        requests.append(kw)
        return reply(PROGRESS, "tool_calls")

    result, rows = run(runs, chat, native=native, provider="openai")
    assert len(requests) == 1
    assert result.status == "error"
    assert "tool" in result.console_copy.lower()
    assert not any(r["event_kind"] == "tool_execution_started" for r in rows)
    error = next(r for r in rows if r["event_kind"] == "model_error")
    assert error["finish_reason"] == "tool_calls"
    assert error["tool_call_count"] == 0


def test_explicit_parser_error_after_progress_is_terminal_and_private(runs):
    attempts = []

    def chat(**kw):
        attempts.append(kw)
        signals = ConsoleProviderStreamSignals().new_usage_call()
        events = iter(
            [
                'data: {"choices":[{"delta":{"content":"Checking Git"}}]}',
                "data: "
                + json.dumps(
                    {
                        "error": {
                            "code": 500,
                            "type": "server_error",
                            "message": "The model produced output that does not match the expected peg-native format "
                            + PRIVATE,
                        }
                    }
                ),
            ]
        )
        list(
            ConsoleProviderGateway.normalize_provider_response(events, signals=signals)
        )

    result, rows = run(runs, chat)
    assert len(attempts) == 1 and result.status == "error"
    assert "Native tool support" in result.console_copy
    assert "parser" in result.console_copy
    assert PRIVATE not in str(rows) + str(result.console_copy)
    error = next(r for r in rows if r["event_kind"] == "model_error")
    assert (
        error["tool_protocol"] == "fenced" and error["finish_reason"] == "parse_error"
    )


def test_call_finish_reason_is_scoped_and_follows_real_fallback():
    first = ConsoleProviderStreamSignals().new_usage_call()
    second = first.begin_retry_usage_call()
    payload = reply("hello", "length")
    chunks = list(
        ConsoleProviderGateway.normalize_provider_response(
            iter(
                [
                    "data: " + json.dumps(payload),
                    'data: {"choices":[],"usage":{"total_tokens":2}}',
                ]
            ),
            signals=second,
        )
    )
    assert chunks == ["hello"]
    assert first.logical_finish_reason() == "length"
    assert (
        ConsoleProviderStreamSignals().new_usage_call().logical_finish_reason() is None
    )


def test_parser_error_classification_is_narrow():
    with pytest.raises(RuntimeError, match="Provider stream error"):
        list(
            ConsoleProviderGateway.normalize_provider_response(
                iter(['data: {"error":{"message":"server overloaded","code":500}}'])
            )
        )
    with pytest.raises(ChatUnreadableReplyError) as info:
        list(
            ConsoleProviderGateway.normalize_provider_response(
                {
                    "error": {
                        "message": "Failed to parse tool call arguments as JSON: "
                        + PRIVATE
                    }
                }
            )
        )
    assert not is_transient_model_error(info.value)
    assert PRIVATE not in str(info.value)


def test_report_rejects_forged_or_malformed_turn_facts(runs):
    from Tests.Utils.test_bug_report_capture import _app
    from tldw_chatbook.UI.bug_report_capture import (
        BugReportCollector,
        capture_bug_report_context,
    )

    rid = runs.create_run(conversation_id="selected", agent_kind="primary")
    good = dict(
        kind="model", tool_protocol="fenced", finish_reason="stop", tool_call_count=0
    )
    runs.insert_steps_at_indices(
        rid,
        (
            (0, dict(good, index=0)),
            (
                1,
                dict(
                    good,
                    index=1,
                    tool_protocol=PRIVATE,
                    finish_reason=PRIVATE,
                    tool_call_count=True,
                ),
            ),
            (2, dict(good, index=2, kind="tool_result")),
            (3, {"index": 3, "kind": "model"}),
        ),
    )
    rows = runs.get_report_event_tail("selected")
    app = _app()
    collector = BugReportCollector(app, capture_bug_report_context(app))
    facts = [collector._fact("agent", str(i), row).text for i, row in enumerate(rows)]
    assert "tool_protocol=fenced" in facts[0] and "finish_reason=stop" in facts[0]
    assert "tool_call_count=0" in facts[0]
    assert PRIVATE not in str(rows)
    assert all(
        "tool_protocol=" not in f and "tool_call_count=" not in f for f in facts[1:]
    )


@pytest.mark.asyncio
async def test_agent_can_use_exact_verified_window_after_background_refresh(
    monkeypatch,
):
    from tldw_chatbook.Chat.console_context_window import ContextWindowTarget
    from tldw_chatbook.Utils.token_counter import resolve_context_window

    async def handler(request):
        return httpx.Response(200, json={"data": [{"id": "m", "max_model_len": 16384}]})

    from tldw_chatbook.Utils import egress

    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)
    target = ContextWindowTarget("vllm", "vllm", "http://127.0.0.1:8010/v1", "m", "key")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        old = ConsoleProviderResolution(
            provider="vllm",
            execution_key="vllm",
            readiness_key="vllm",
            api_key="key",
            model="m",
            base_url=target.endpoint,
            ready=True,
            context_window=resolve_context_window("vllm", "m"),
        )
        assert not old.context_window.verified
        assert gateway.agent_planning_resolution(old) is old
        found = await gateway._get_context_windows().resolve(target, client)
        assert found.tokens == 16384
        updated = gateway.agent_planning_resolution(old)
        assert updated.context_window == found
        assert gateway.agent_planning_resolution(updated) is updated
        for other in (replace(old, api_key="different"), replace(old, model="another")):
            assert gateway.agent_planning_resolution(other) is other


@pytest.mark.parametrize(
    "mode",
    [
        "progress",
        "parser",
        "native",
        "unexpected",
        "malformed",
        "mixed",
        "missing",
        "bad_index",
    ],
)
def test_streamed_vllm_workspace_turn_through_bridge(tmp_path, scratch_config, mode):  # noqa: F811
    from Tests.Chat.test_console_agent_bridge import _bridge_with_gateway, _run
    from tldw_chatbook.Chat.local_reasoning import ReasoningReplayPolicy

    attempts = []
    native = mode in {"native", "malformed", "mixed", "missing", "bad_index"}

    def adapter(**request):
        attempts.append(request)
        if len(attempts) > 1:
            return iter(
                [
                    'data: {"choices":[{"delta":{"content":"Examined"},"finish_reason":"stop"}]}'
                ]
            )
        chunks = [{"choices": [{"delta": {"content": PROGRESS}}]}]
        if mode == "parser":
            chunks.append(
                {
                    "error": {
                        "code": 500,
                        "message": "The model produced output that does not match the expected peg-native format",
                    }
                }
            )
        elif mode == "missing":
            chunks = [{"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}]
        elif mode != "progress":
            arguments = "{" if mode == "malformed" else '{"query":"files"}'
            chunks.append(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "id1",
                                        "type": "function",
                                        "function": {
                                            "name": "find_tools",
                                            "arguments": arguments,
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "stop"
                            if mode == "unexpected"
                            else "tool_calls",
                        }
                    ]
                }
            )
            calls = chunks[-1]["choices"][0]["delta"]["tool_calls"]
            if mode == "mixed":
                calls.append({"index": 1, "function": {"arguments": "{}"}})
            if mode == "bad_index":
                calls.append({"index": "unknown", "function": {"name": "fs_read"}})
        else:
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        return iter(
            ["data: " + json.dumps(chunk) for chunk in chunks] + ["data: [DONE]"]
        )

    gateway = ConsoleProviderGateway(chat_api_call_fn=adapter)
    resolution = ConsoleProviderResolution(
        provider="vllm",
        execution_key="vllm",
        readiness_key="vllm",
        base_url="http://127.0.0.1:8010/v1",
        ready=True,
        model="muse-glimmer-1.5-30b",
        reasoning_replay=ReasoningReplayPolicy(
            "server_default", "test", native_tools=native
        ),
        streaming=True,
    )
    bridge, runs, store, session, aid = _bridge_with_gateway(tmp_path, gateway)
    try:
        outcome = _run(
            bridge, store, session, aid, resolution=resolution, model=resolution.model
        )
        rows = runs.get_report_event_tail("conv-1")
        assert len(attempts) == (2 if mode == "native" else 1), outcome
        assert bool(attempts[0].get("tools")) is native
        if mode not in {"native", "progress"}:
            assert outcome.status == "error"
            assert "Native tool support" in outcome.console_copy
            error = next(r for r in rows if r["event_kind"] == "model_error")
            assert error["tool_protocol"] == ("native" if native else "fenced")
            assert error["tool_call_count"] == 0
            if mode == "missing":
                assert error["finish_reason"] == "tool_calls"
            assert not any(
                row["event_kind"] == "tool_execution_started" for row in rows
            )
        else:
            assert outcome.status == "done" and outcome.final_text == (
                "Examined" if native else PROGRESS
            )
            models = [r for r in rows if r["event_kind"] == "model"]
            assert models[0]["tool_call_count"] == int(native)
            assert models[0]["finish_reason"] == ("tool_calls" if native else "stop")
    finally:
        runs.close()


def test_context_budget_failure_has_recovery_without_changing_error_record():
    from tldw_chatbook.Agents.agent_models import AgentStep, RunOutcome
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    error = "request exceeds model context budget"
    outcome = RunOutcome(
        status="error", steps=[AgentStep(index=0, kind="error", summary=error)]
    )
    message = ConsoleChatController._agent_failure_visible_copy(outcome)
    assert "context window" in message and "Settings" in message
    assert outcome.steps[0].summary == error


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [True, False])
async def test_no_call_notice_is_only_shown_in_active_chat(
    controller_with_two_sessions, monkeypatch, active
):
    from tldw_chatbook.Agents.agent_models import RunOutcome

    controller, background_id, active_id = controller_with_two_sessions
    session = active_id if active else background_id
    notices = []
    monkeypatch.setattr(
        controller, "_notify_app", lambda message, **kw: notices.append(message)
    )
    notice = "No tools ran."
    outcome = RunOutcome(
        status="done", steps=[], final_text=PROGRESS, tool_notice=notice
    )
    result = await controller._finalize_agent_success(
        "missing", session, outcome, variant_mode=False
    )
    assert result.visible_copy == PROGRESS
    assert [m.content for m in controller.store.messages_for_session(session)] == [
        PROGRESS
    ]
    assert notices == ([notice] if active else [])
