"""Native helper limits reach installed provider dispatch and physical HTTP."""

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from Tests.Chat.response_rules_fixtures import source
from tldw_chatbook.Chat.console_provider_gateway import (
    AuxiliaryCompletionRequest,
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.response_rules.resources import RuleHelperPool
from tldw_chatbook.Provider_Contract import ChatAPIError
from tldw_chatbook.provider_registry import AUDITED_ENDPOINT_KEYS

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.requires_cleanup]


@contextmanager
def _endpoint(*, stall=False, status=200, anthropic_cache=False):
    seen = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if stall:
                release.wait(15)
            data = json.dumps(
                {
                    "id": "offline",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "deepseek-chat",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "answer"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            ).encode()
            response_status = status
            if anthropic_cache:
                response_status = 400 if len(seen) == 1 else 200
                data = json.dumps(
                    {"error": {"message": "cache_control unsupported"}}
                    if response_status == 400
                    else {
                        "id": "offline",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "answer"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                ).encode()
            try:
                self.send_response(response_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def _request(provider, base):
    return AuxiliaryCompletionRequest(
        ConsoleProviderResolution(
            provider=provider,
            execution_key=provider,
            readiness_key=provider,
            model="deepseek-chat" if provider == "deepseek" else "gpt-test",
            base_url=base,
            api_key="offline-fixture",
            ready=True,
            streaming=False,
            max_tokens=64,
        ),
        ({"role": "user", "content": "offline test"},),
        None,
        64,
    )


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_native_helper_deadline_settles_actual_stalled_http(monkeypatch):
    """Dropping the deadline must leave the physical worker occupied and fail."""
    observed = []
    original = requests.adapters.HTTPAdapter.send

    def observe(adapter, request, **kwargs):
        observed.append((kwargs.get("timeout"), adapter.max_retries.total))
        return original(adapter, request, **kwargs)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", observe)
    pool = RuleHelperPool(
        usage_sink=lambda *_: None, current=lambda _: True, clock=time.monotonic
    )
    gateway = ConsoleProviderGateway(environ={})
    with _endpoint(stall=True) as (base, seen):
        try:
            lease = pool.try_acquire(
                source(), purpose="checking", deadline=time.monotonic() + 30
            )
            with pytest.raises((TimeoutError, ChatAPIError)):
                request = _request("deepseek", base)
                request = replace(
                    request, resolution=replace(request.resolution, request_timeout=5)
                )
                await gateway.complete_auxiliary(request, rule_lease=lease)
            # The real server still holds its response. A cancelled awaiter is
            # insufficient: the actual HTTP timeout must retire the worker.
            async with asyncio.timeout(1.5):
                while pool.unsettled_count:
                    await asyncio.sleep(0.01)
            assert len(seen) == 1
            assert len(observed) == 1 and 0 < observed[0][0] <= 5
            assert observed[0][1] == 0
        finally:
            pool.close_admission()
            await gateway.aclose()
    await pool.wait_for_cleanup()


@pytest.mark.parametrize("provider", sorted(AUDITED_ENDPOINT_KEYS))
def test_every_installed_sync_route_clamps_at_the_http_boundary(monkeypatch, provider):
    """Real adapters must neither lose the deadline nor install hidden retries."""
    from tldw_chatbook.Chat import Chat_Functions as dispatch
    from tldw_chatbook.Utils.sensitive_llm_logging import (
        native_rule_transport_timeout,
        sensitive_llm_request,
    )

    seen = []

    def stop_at_transport(adapter, request, **kwargs):
        seen.append((kwargs["timeout"], adapter.max_retries.total))
        raise requests.exceptions.ReadTimeout("offline transport stop")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", stop_at_transport)
    # Give cold configuration preparation the actual allowed helper budget;
    # the separate stalled-server test exercises a tighter pinned deadline.
    with sensitive_llm_request(), native_rule_transport_timeout(30):
        with pytest.raises((ChatAPIError, requests.RequestException, ValueError)):
            dispatch.chat_api_call(
                api_endpoint=provider,
                messages_payload=[{"role": "user", "content": "offline test"}],
                api_key="offline-fixture",
                model="test-model",
                streaming=False,
                api_base_url="http://127.0.0.1:18765/v1",
                max_tokens=64,
            )
    assert len(seen) == 1, f"{provider} did not reach the installed transport once"
    assert 0 < seen[0][0] <= 30
    assert seen[0][1] == 0


def test_native_unreviewed_dispatch_route_refuses_before_handler(monkeypatch):
    from tldw_chatbook.Chat import Chat_Functions as dispatch
    from tldw_chatbook.Provider_Contract import ChatConfigurationError
    from tldw_chatbook.Utils.sensitive_llm_logging import native_rule_transport_timeout

    called = []

    def unbounded_handler(**_kwargs):
        called.append(True)
        return "unbounded"

    monkeypatch.setitem(dispatch.API_CALL_HANDLERS, "unreviewed", unbounded_handler)
    with native_rule_transport_timeout(2), pytest.raises(ChatConfigurationError):
        dispatch.chat_api_call(api_endpoint="unreviewed", messages_payload=[])
    assert called == []
    # An unrelated ordinary route retains its existing extension behavior.
    assert (
        dispatch.chat_api_call(api_endpoint="unreviewed", messages_payload=[])
        == "unbounded"
    )


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.parametrize("status", [200, 500])
async def test_native_http_is_one_shot_and_does_not_change_ordinary_timeouts(
    monkeypatch, status
):
    observed = []
    original = requests.adapters.HTTPAdapter.send

    def observe(adapter, request, **kwargs):
        observed.append((kwargs["timeout"], adapter.max_retries.total))
        return original(adapter, request, **kwargs)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", observe)
    pool = RuleHelperPool(
        usage_sink=lambda *_: None, current=lambda _: True, clock=time.monotonic
    )
    gateway = ConsoleProviderGateway(environ={})
    with _endpoint(status=status) as (base, seen):
        try:
            for native in (False, True, False):
                lease = (
                    pool.try_acquire(
                        source(), purpose="checking", deadline=time.monotonic() + 30
                    )
                    if native
                    else None
                )
                request = _request("deepseek", base)
                if native:
                    request = replace(
                        request,
                        resolution=replace(request.resolution, request_timeout=5),
                    )
                if status == 500:
                    with pytest.raises(ChatAPIError):
                        await gateway.complete_auxiliary(request, rule_lease=lease)
                else:
                    assert (
                        await gateway.complete_auxiliary(request, rule_lease=lease)
                    ).text == "answer"
            assert len(seen) == len(observed) == 3
            assert observed[0][0] == observed[2][0] == 120
            assert 0 < observed[1][0] <= 5
            assert all(retries == 0 for _, retries in observed)
        finally:
            pool.close_admission()
            await pool.wait_for_cleanup()
            await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.parametrize("native", [False, True])
async def test_anthropic_cache_degradation_is_ordinary_only(native):
    pool = RuleHelperPool(
        usage_sink=lambda *_: None, current=lambda _: True, clock=time.monotonic
    )
    gateway = ConsoleProviderGateway(environ={})
    with _endpoint(anthropic_cache=True) as (base, seen):
        request = _request("anthropic", base)
        request = replace(
            request,
            resolution=replace(request.resolution, model="claude-sonnet-4-20250514"),
            messages=(
                {"role": "system", "content": "Keep answers concise."},
                *request.messages,
            ),
        )
        lease = (
            pool.try_acquire(
                source(), purpose="checking", deadline=time.monotonic() + 30
            )
            if native
            else None
        )
        try:
            if native:
                with pytest.raises(ChatAPIError):
                    await gateway.complete_auxiliary(request, rule_lease=lease)
                assert len(seen) == 1
            else:
                assert (await gateway.complete_auxiliary(request)).text == "answer"
                assert len(seen) == 2
                assert "cache_control" not in json.dumps(seen[1][1])
            assert "cache_control" in json.dumps(seen[0][1])
        finally:
            pool.close_admission()
            await pool.wait_for_cleanup()
            await gateway.aclose()


async def _judge_then_plain_helper(resolution, plain, judge_warnings=None):
    """Send one judge request, then the same settings as a plain helper.

    ``judge_warnings`` collects the warnings logged during the judge call.
    """
    from loguru import logger

    from Tests.Chat.response_rules_fixtures import inputs
    from Tests.Chat.test_response_rules_semantic import semantic
    from tldw_chatbook.Chat.response_rules.evaluator import ResponseRuleEvaluator
    from tldw_chatbook.Chat.response_rules.models import MAX_HELPER_OUTPUT_TOKENS

    pool = RuleHelperPool(
        usage_sink=lambda *_: None, current=lambda _: True, clock=time.monotonic
    )
    gateway = ConsoleProviderGateway(environ={})
    try:
        lease = pool.try_acquire(
            source(), purpose="checking", deadline=time.monotonic() + 30
        )
        sink = (
            logger.add(
                lambda message: judge_warnings.append(message.record["message"]),
                level="WARNING",
            )
            if judge_warnings is not None
            else None
        )
        try:
            await ResponseRuleEvaluator(gateway).assess(
                source(), inputs(), (semantic(),), resolution=resolution, lease=lease
            )
        finally:
            if sink is not None:
                logger.remove(sink)
        await pool.wait_for_cleanup(abandon_after=5)
        assert pool.unsettled_count == 0  # one helper per Chat at a time
        control = pool.try_acquire(
            source(), purpose="checking", deadline=time.monotonic() + 30
        )
        try:
            await gateway.complete_auxiliary(
                replace(
                    plain,
                    resolution=resolution,
                    max_output_tokens=MAX_HELPER_OUTPUT_TOKENS,
                ),
                rule_lease=control,
            )
        except (ChatAPIError, ValueError, TypeError, KeyError):
            pass  # The loopback answer is not a valid reply here.
    finally:
        pool.close_admission()
        await pool.wait_for_cleanup()
        await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.parametrize(
    (
        "model",
        "thinking_effort",
        "thinking_budget_tokens",
        "judge_thinking",
        "session_sends",
    ),
    [
        # A fixed-budget model: the session's budget would raise max_tokens;
        # "off" on a model that does not think by default omits thinking.
        ("claude-sonnet-4-20250514", "medium", None, None, "raised"),
        ("claude-sonnet-4-20250514", "max", None, None, "raised"),
        ("claude-sonnet-4-20250514", None, 60_000, None, "raised"),
        # Sonnet 5 thinks by default, so omitting thinking would run it:
        # "off" must reach the wire as disabled, whatever the session set.
        ("claude-sonnet-5", "off", None, {"type": "disabled"}, "disabled"),
        ("claude-sonnet-5", "medium", None, {"type": "disabled"}, "effort"),
    ],
)
async def test_the_judge_reaches_anthropic_with_thinking_off(
    model, thinking_effort, thinking_budget_tokens, judge_thinking, session_sends
):
    """TASK-42910: MAX_JUDGE_CALL_TOKENS bounds a judge call only if the
    output cap the provider receives is the judge's own. A session's
    Anthropic thinking budget at or above that cap makes the adapter raise
    max_tokens to the budget plus 1,024 (5,120 at medium, 33,792 at max), so
    the judge sends thinking "off": disabled where the model thinks by
    default, omitted where it does not. Clearing the settings instead would
    let Sonnet 5 think by default inside the judge's cap. The same settings
    on a plain helper request show what the session itself sends."""
    from tldw_chatbook.Chat.response_rules.models import MAX_HELPER_OUTPUT_TOKENS

    with _endpoint() as (base, seen):
        plain = _request("anthropic", base)
        resolution = replace(
            plain.resolution,
            model=model,
            max_tokens=MAX_HELPER_OUTPUT_TOKENS,
            thinking_effort=thinking_effort,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        await _judge_then_plain_helper(resolution, plain)
    (_, judged), (_, controlled) = seen
    assert judged.get("thinking") == judge_thinking
    assert "output_config" not in judged  # no effort above "off"
    assert judged["max_tokens"] <= MAX_HELPER_OUTPUT_TOKENS
    if session_sends == "raised":
        assert controlled["thinking"]["type"] == "enabled"
        assert (
            controlled["max_tokens"] == controlled["thinking"]["budget_tokens"] + 1024
        )
    elif session_sends == "disabled":
        assert controlled["thinking"] == {"type": "disabled"}
    else:
        assert "thinking" not in controlled
        assert controlled["output_config"] == {"effort": thinking_effort}


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.parametrize("thinking_effort", ["off", "medium"])
async def test_the_judge_omits_thinking_quietly_on_always_on_models(thinking_effort):
    """TASK-42910: Fable 5 cannot turn thinking off, so the judge leaves the
    setting unset there: no thinking key, the judge's own output cap, and
    none of the adapter's "cannot be turned off" warnings that sending "off"
    would log on every judge call."""
    from tldw_chatbook.Chat.response_rules.models import MAX_HELPER_OUTPUT_TOKENS

    warnings = []
    with _endpoint() as (base, seen):
        plain = _request("anthropic", base)
        resolution = replace(
            plain.resolution,
            model="claude-fable-5",
            max_tokens=MAX_HELPER_OUTPUT_TOKENS,
            thinking_effort=thinking_effort,
        )
        await _judge_then_plain_helper(resolution, plain, judge_warnings=warnings)
    (_, judged), _control = seen
    assert "thinking" not in judged
    assert "output_config" not in judged
    assert judged["max_tokens"] <= MAX_HELPER_OUTPUT_TOKENS
    assert [w for w in warnings if "cannot be turned off" in w] == []


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_the_judge_never_writes_the_anthropic_prompt_cache():
    """TASK-42910: the Console stamps prompt_caching on Anthropic sessions,
    which puts a cache_control breakpoint on the last user block, and the run
    budget counts a cache write at 1.25 tokens. The judge is one-shot and
    never reads the entry back, so it sends no per-turn breakpoint, and
    MAX_JUDGE_CALL_TOKENS bounds it in budget units too. The same settings on
    a plain helper request show that the session itself opts in."""
    from tldw_chatbook.Chat.response_rules.models import MAX_HELPER_OUTPUT_TOKENS

    with _endpoint() as (base, seen):
        plain = _request("anthropic", base)
        resolution = replace(
            plain.resolution,
            model="claude-sonnet-4-20250514",
            max_tokens=MAX_HELPER_OUTPUT_TOKENS,
            prompt_caching=True,
        )
        await _judge_then_plain_helper(resolution, plain)
    (_, judged), (_, controlled) = seen
    assert "cache_control" not in json.dumps(judged["messages"])
    assert "cache_control" in json.dumps(controlled["messages"])


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_the_judge_keeps_a_local_session_reasoning_budget():
    """TASK-42910: only Anthropic thinking is turned off for the judge. A
    local llama.cpp server counts reasoning inside max_tokens, so its adapter
    never raises the cap, and a session that caps reasoning with a budget
    keeps that cap (and its effort) on the judge request."""
    from tldw_chatbook.Chat.response_rules.models import MAX_HELPER_OUTPUT_TOKENS

    with _endpoint() as (base, seen):
        plain = _request("llama_cpp", base)
        resolution = replace(
            plain.resolution,
            max_tokens=MAX_HELPER_OUTPUT_TOKENS,
            reasoning_effort="low",
            thinking_budget_tokens=512,
        )
        await _judge_then_plain_helper(resolution, plain)
    judged, controlled = (
        body for path, body in seen if path.endswith("/chat/completions")
    )
    assert judged["reasoning_budget_tokens"] == 512
    assert judged["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert judged["max_tokens"] <= MAX_HELPER_OUTPUT_TOKENS
    assert controlled["reasoning_budget_tokens"] == 512
