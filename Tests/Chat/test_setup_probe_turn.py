"""TASK-34100.28: setup's test message runs as one real Console turn.

Every test here drives the real store, controller and provider gateway over a
saved ChaChaNotes database (``_project_console``); only the provider's HTTP is
replaced, so the request body the provider would get is what is asserted.
The session is a project session with an ``AGENTS.md`` and the agent runtime
on, so a normal turn carries the agent's system prompt (this harness's
provider takes the tool protocol as text, so no native ``tools`` field is
sent either way), project instructions and history -- and a probe turn must
carry none of them: its rows are exactly the minimal prompt and its own
message.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_project_instruction_traces import GUIDANCE, _project_console
from tldw_chatbook.Agents.agent_models import ConsoleSubmissionOrigin
from tldw_chatbook.Agents.first_request_window import PLAIN_CHAT_SYSTEM_PROMPT
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.conversation_local_marks_service import (
    ConversationLocalMarksService,
)
from tldw_chatbook.Chat.console_setup_probe import (
    estimate_setup_probe,
    run_setup_probe,
)
from tldw_chatbook.Chat.console_setup_probe_failures import SetupProbeCategory
from tldw_chatbook.Chat.console_setup_probe_profile import (
    probe_configuration,
    probe_reply_plan,
)
from tldw_chatbook.Chat.console_setup_probe_scope import SetupProbeScope, probe_scope

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508).
pytestmark = pytest.mark.bootstrap_profile

PROMPT = "Say hi in five words."


#: The selection fields a real ``resolve_for_send`` carries to the wire.
_SAMPLING = (
    "max_tokens",
    "reasoning_effort",
    "thinking_effort",
    "thinking_budget_tokens",
    "temperature",
)


@asynccontextmanager
async def _console(tmp_path, monkeypatch, **kwargs):
    """``_project_console`` whose resolution carries the selection's fields.

    The harness resolves every send to one fixed resolution; the real
    gateway copies the selection's cap and reasoning fields onto it, and the
    probe's are what this file pins.
    """
    async with _project_console(tmp_path, monkeypatch, **kwargs) as console:
        fixed = await console.gateway.resolve_for_send(None)

        async def resolve(selection):
            return replace(
                fixed, **{name: getattr(selection, name) for name in _SAMPLING}
            )

        monkeypatch.setattr(console.gateway, "resolve_for_send", resolve)
        yield console


class _History:
    """The controller's prompt-history seam, recording every append."""

    def __init__(self) -> None:
        self.appended: list[str] = []

    async def append(self, text: str) -> None:
        self.appended.append(text)


def _app_for(console, marks=None):
    """The app surface the probe facade reads, over the harness's services."""
    marks = marks or ConversationLocalMarksService(console.db)
    refreshes: list[int] = []
    runtime = SimpleNamespace(
        chat_controller=console.controller,
        console_local_marks_service=lambda: marks,
        request_console_attention_refresh=lambda: refreshes.append(1),
    )
    return SimpleNamespace(
        console_runtime=runtime,
        conversation_local_marks_service=marks,
        local_chat_conversation_service=ChatConversationService(console.db),
        chat_conversation_scope_service=ChatConversationScopeService(
            local_service=ChatConversationService(console.db), server_service=None
        ),
        app_config={},
        refreshes=refreshes,
        marks=marks,
    )


async def _probe(console, prompt=PROMPT, *, preserve_composer=True):
    """Submit one probe on the harness's own (project) session.

    ``preserve_composer=False`` leaves the composer to SETUP_PROBE's own rule
    (review round r1, TE-2); the facade always passes True as well.
    """
    controller = console.controller
    session = console.session
    plan = probe_reply_plan("llama_cpp", "qwen3.7-27b")
    base = controller.resolve_turn_configuration_snapshot(session.id)
    scope = SetupProbeScope(
        session_id=session.id,
        probe_parameters=plan.changed_parameters(base.session_settings),
    )
    with probe_scope(scope):
        result = await controller.submit_draft(
            prompt,
            session_id=session.id,
            origin=ConsoleSubmissionOrigin.SETUP_PROBE,
            preserve_composer=preserve_composer,
            configuration=probe_configuration(base, plan, model="qwen3.7-27b"),
        )
    return result, scope


async def test_a_probe_sends_only_the_minimal_prompt_and_its_own_message(
    tmp_path, monkeypatch
) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        # History the probe must not send.
        first = await console.controller.submit_draft(
            "An earlier question", session_id=console.session.id
        )
        assert first.accepted, first.visible_copy
        normal = console.http_payloads[-1]
        assert any(GUIDANCE in str(row.get("content")) for row in normal["messages"])
        # The control for the agent surface: a normal turn's system prompt is
        # the agent's (tool protocol included), not the minimal one.
        assert normal["messages"][0]["role"] == "system"
        assert normal["messages"][0]["content"] != PLAIN_CHAT_SYSTEM_PROMPT

        result, scope = await _probe(console)

        assert result.accepted, result.visible_copy
        payload = console.http_payloads[-1]
        assert payload["messages"] == [
            {"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT},
        ]
        # A guard only: this harness's provider takes tools as text, so a
        # normal turn sends no native ``tools`` field either (review round r1,
        # F6); the rows above are what pin the agent surface off.
        assert "tools" not in payload and "tool_choice" not in payload
        assert payload["max_tokens"] == 256
        assert scope.dispatched_input_tokens is not None
        assert scope.dispatched_fields["max_tokens"] == 256


async def test_library_evidence_never_reaches_a_probe(tmp_path, monkeypatch) -> None:
    """Review round r1 (TE-6): no retrieval on the wire. Console prepends
    retrieved evidence into the user row itself, so rebuilding the wire rows
    cannot drop it: a probe runs no retrieval at all (as a wake notice runs
    none). The control: the same capture reaches a normal turn's request."""
    evidence = "LIBRARY_EVIDENCE: the probe must never send this."
    async with _console(tmp_path, monkeypatch) as console:
        seen = []

        async def capture(_draft, turn_context):
            seen.append(turn_context.library_authority.policy)
            return SimpleNamespace(context=evidence)

        console.controller._rag_capture_provider = capture
        normal = await console.controller.submit_draft(
            "A normal question", session_id=console.session.id
        )
        assert normal.accepted, normal.visible_copy
        assert any(evidence in str(row.get("content")) for row in console.http_payloads[-1]["messages"])

        result, _scope = await _probe(console)

        assert result.accepted, result.visible_copy
        assert console.http_payloads[-1]["messages"] == [
            {"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT},
        ]
        assert len(seen) == 1  # the normal turn's capture only


async def test_the_next_normal_turn_uses_the_sessions_own_settings(
    tmp_path, monkeypatch
) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        before = console.store.effective_session_settings(console.session.id)
        await console.controller.submit_draft("First", session_id=console.session.id)
        normal_before = console.http_payloads[-1]

        await _probe(console)
        second = await console.controller.submit_draft(
            "Second", session_id=console.session.id
        )

        assert second.accepted, second.visible_copy
        after = console.http_payloads[-1]
        probe_payload = console.http_payloads[-2]
        assert probe_payload["max_tokens"] == 256
        assert console.store.effective_session_settings(console.session.id) == before
        assert after.get("max_tokens") == normal_before.get("max_tokens") != 256
        contents = [str(row.get("content")) for row in after["messages"]]
        assert any(GUIDANCE in text for text in contents)
        # The probe's turn is history now, like any saved turn.
        assert any(PROMPT in text for text in contents)
        assert PLAIN_CHAT_SYSTEM_PROMPT not in contents


async def test_a_probe_never_enters_prompt_history_or_clears_a_composer(
    tmp_path, monkeypatch
) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        history = _History()
        cleared: list[int] = []
        console.controller.prompt_history = history
        console.controller.on_submission_accepted = lambda: cleared.append(1)
        # The probe runs in the viewed tab: the composer callback would fire.
        assert console.store.active_session_id == console.session.id

        # No preserve_composer: SETUP_PROBE's own rule keeps the composer.
        result, _scope = await _probe(console, preserve_composer=False)

        assert result.accepted, result.visible_copy
        assert history.appended == []
        assert cleared == []
        # The same send as a manual turn does both (the control).
        manual = await console.controller.submit_draft(
            "A manual send", session_id=console.session.id
        )
        assert manual.accepted
        assert history.appended == ["A manual send"]
        assert cleared == [1]


async def test_a_probe_in_the_viewed_setup_test_tab_leaves_its_composer(
    tmp_path, monkeypatch
) -> None:
    """Review round r1 (TE-2): when the "Setup test" conversation is already
    the open, viewed tab, the probe reuses that tab as it is: it never
    clears its composer, never enters prompt history, and leaves it open."""
    from tldw_chatbook.Chat.console_setup_probe_conversation import (
        remember_probe_conversation,
    )

    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        tab = console.session
        earlier = await console.controller.submit_draft("Earlier", session_id=tab.id)
        assert earlier.accepted, earlier.visible_copy
        conversation_id = next(
            row.persisted_conversation_id
            for row in console.store.sessions()
            if row.id == tab.id
        )
        assert conversation_id
        remember_probe_conversation(app, conversation_id, "llama_cpp", "qwen3.7-27b")
        history = _History()
        cleared: list[int] = []
        console.controller.prompt_history = history
        console.controller.on_submission_accepted = lambda: cleared.append(1)
        assert console.store.active_session_id == tab.id

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLIED, result
        assert result.conversation_id == conversation_id
        assert cleared == []
        assert history.appended == []
        assert console.store.active_session_id == tab.id
        assert any(row.id == tab.id for row in console.store.sessions())


async def test_a_setup_probe_origin_without_its_profile_is_refused(
    tmp_path, monkeypatch
) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        sent = len(console.http_payloads)

        result = await console.controller.submit_draft(
            PROMPT,
            session_id=console.session.id,
            origin=ConsoleSubmissionOrigin.SETUP_PROBE,
            preserve_composer=True,
        )

        assert not result.accepted
        assert result.visible_copy == "A setup test needs its probe profile."
        assert len(console.http_payloads) == sent


async def test_the_estimate_is_never_below_what_the_probe_sends(
    tmp_path, monkeypatch
) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)

        estimate = await estimate_setup_probe(app, "llama_cpp", "qwen3.7-27b")
        sent_before = len(console.http_payloads)
        assert estimate.ready, estimate.visible_copy
        assert len(console.http_payloads) == sent_before  # nothing was sent
        assert estimate.reply_cap == 256

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLIED, result
        assert result.dispatched_input_tokens is not None
        assert result.dispatched_input_tokens <= estimate.input_tokens
        assert result.dispatched_reply_cap <= estimate.reply_cap


async def test_a_probe_is_saved_and_reused_for_the_same_provider_and_model(
    tmp_path, monkeypatch
) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        active = console.store.active_session_id
        chunks: list[str] = []

        first = await run_setup_probe(
            app, "llama_cpp", "qwen3.7-27b", on_chunk=chunks.append
        )
        second = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")
        other = await run_setup_probe(app, "llama_cpp", "another-model")

        assert first.category is SetupProbeCategory.REPLIED, first
        assert second.category is SetupProbeCategory.REPLIED, second
        assert first.reply == "Fixture reply"
        assert first.conversation_id and second.conversation_id == first.conversation_id
        assert other.conversation_id not in {None, first.conversation_id}
        record = ChatConversationService(console.db).get_conversation_metadata(
            first.conversation_id
        )
        assert record["title"] == "Setup test · llama.cpp · qwen3.7-27b"
        # The second run sent no history: the same two rows again.
        assert console.http_payloads[-2]["messages"] == [
            {"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT},
        ]
        # Console's active tab never moved, and no probe tab was left open.
        assert console.store.active_session_id == active
        assert all(
            row.persisted_conversation_id
            not in {first.conversation_id, other.conversation_id}
            for row in console.store.sessions()
        )
        # The reply streamed to the subscriber with no view mounted.
        assert "".join(chunks) == "Fixture reply"


@pytest.mark.parametrize(
    ("model", "shown"),
    [
        # Review round r2 (V2-5): after setup, a llama.cpp model id is the
        # GGUF's absolute path; the title keeps its file name only, so the
        # home folder never lands in a conversation title.
        (
            "/Users/someone/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        ),
        ("~/models/gpt-oss-20b.gguf", "gpt-oss-20b.gguf"),
        (r"C:\Users\someone\models\qwen.gguf", "qwen.gguf"),
        # A model id with a slash is not a path.
        ("ggml-org/gpt-oss-20b-GGUF", "ggml-org/gpt-oss-20b-GGUF"),
        ("openai/gpt-oss-20b", "openai/gpt-oss-20b"),
        ("gpt-4.1-mini", "gpt-4.1-mini"),
    ],
)
def test_a_probe_title_names_a_model_file_by_its_name(model, shown) -> None:
    from tldw_chatbook.Chat.console_setup_probe_conversation import (
        probe_conversation_title,
        probe_mark_type,
    )

    assert probe_conversation_title("llama_cpp", model) == (
        f"Setup test · llama.cpp · {shown}"
    )
    # The reuse key still holds the full id, not the name shown.
    if shown != model:
        assert probe_mark_type("llama_cpp", model) != probe_mark_type(
            "llama_cpp", shown
        )


async def test_a_renamed_probe_conversation_is_still_reused(tmp_path, monkeypatch) -> None:
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        first = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")
        db = console.db
        record = db.get_conversation_by_id(first.conversation_id)
        db.update_conversation(
            first.conversation_id, {"title": "My renamed test"}, record["version"]
        )

        second = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert second.conversation_id == first.conversation_id


async def test_a_probe_leaves_no_hidden_turn_mark(tmp_path, monkeypatch) -> None:
    from tldw_chatbook.Chat import console_setup_probe_scope as scope_module

    scopes: list[SetupProbeScope] = []
    enter = scope_module.probe_scope

    def recorded(scope):
        scopes.append(scope)
        return enter(scope)

    monkeypatch.setattr(scope_module, "probe_scope", recorded)
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLIED, result
        assert [
            pair
            for pair in app.marks.list_console_unseen_marks()
            if pair[0] == result.conversation_id
        ] == []
        assert app.refreshes
        # Final check: the receipt was recorded WHILE the turn ran, where its
        # own write happened -- what hides it from attention in flight; the
        # metadata fallback alone only covers the end state -- and it is the
        # one the assistant row carries in its metadata.
        (scope,) = scopes
        assert scope.own_receipts, "the probe's own receipt was not recorded in flight"
        assert {pair[0] for pair in scope.own_receipts} == {result.conversation_id}
        rows = console.db.execute_query(
            "SELECT metadata_json FROM messages WHERE conversation_id = ? AND sender = 'assistant'",
            (result.conversation_id,),
        ).fetchall()
        assert any(
            receipt in str(row[0] or "")
            for row in rows
            for _conversation, receipt in scope.own_receipts
        ), "the recorded receipt is the assistant row's own"


def _serve_with(console, handler):
    """Answer the provider's HTTP with ``handler(request, respond)`` (async).

    The request still passes the real controller and gateway, so the probe
    sees its dispatch exactly as in the app; ``respond`` is the harness's
    own fixture reply.
    """
    transport = console.gateway.http_client._transport
    respond = transport.handler

    async def serve(request):
        return await handler(request, respond)

    transport.handler = serve


def _no_reply_for(model="qwen3.7-27b"):
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES

    return CONSOLE_SEND_OUTCOMES.outcome_for("llama_cpp", model, None)


@pytest.fixture
def _ledger():
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES

    CONSOLE_SEND_OUTCOMES.clear()
    yield CONSOLE_SEND_OUTCOMES
    CONSOLE_SEND_OUTCOMES.clear()


async def test_a_first_token_that_never_comes_is_too_slow_and_records_no_reply(
    tmp_path, monkeypatch, _ledger
) -> None:
    """The request went out and nothing came back, through the first-token
    window and TASK-34100.3.2's grace: Console's own stall rule."""
    from tldw_chatbook.Chat import stream_stall_watchdog

    monkeypatch.setattr(stream_stall_watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.3)
    async with _console(tmp_path, monkeypatch, response_mode="stream") as console:
        app = _app_for(console)
        hold = asyncio.Event()

        async def silent(_request, _respond):
            await hold.wait()
            raise AssertionError("the stalled request was not stopped")

        _serve_with(console, silent)
        try:
            result = await run_setup_probe(
                app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0.2
            )
        finally:
            hold.set()

        assert result.category is SetupProbeCategory.FIRST_TOKEN_TOO_SLOW, result
        assert result.dispatched_input_tokens is not None
        assert result.first_token_seconds is None
        # As Console's own first-token stall does (TASK-34100.5 AC#5).
        assert _no_reply_for() == "no_reply"


async def test_the_first_token_window_starts_at_dispatch(
    tmp_path, monkeypatch, _ledger
) -> None:
    """Review round r1 (F2): Console's first-token clock starts when the
    request goes out. Slow work before dispatch (here, readiness resolution)
    is not a slow first token, and records nothing in the shared ledger."""
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        resolve = console.gateway.resolve_for_send

        async def slow_resolve(selection):
            await asyncio.sleep(0.6)
            return await resolve(selection)

        monkeypatch.setattr(console.gateway, "resolve_for_send", slow_resolve)

        result = await run_setup_probe(
            app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0.2
        )

        assert result.category is SetupProbeCategory.REPLIED, result
        assert _no_reply_for() is None


async def test_a_refusal_inside_the_first_token_grace_keeps_its_category(
    tmp_path, monkeypatch, _ledger
) -> None:
    """Review round r1 (F2): a refusal the provider sent, already on its way
    when the window runs out (Moonshot's late 429, TASK-34100.3.2), is that
    refusal, not a slow first token, and records no 'no reply'. Hosted
    OpenAI through the real ``chat_api_call``; only ``requests`` is faked."""
    import json
    import time

    import requests

    posts: list[str] = []

    def late_429(_session, url, *_args, **_kwargs):
        posts.append(url)
        time.sleep(0.6)  # on chat_api_call's worker thread
        response = requests.Response()
        response.status_code = 429
        response.url = url
        response.reason = "Too Many Requests"
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(
            {"error": {"message": "The engine is currently overloaded.", "type": "server_error"}}
        ).encode()
        return response

    monkeypatch.setattr("requests.Session.post", late_429)
    async with _console(tmp_path, monkeypatch, hosted=True) as console:
        app = _app_for(console)

        result = await run_setup_probe(
            app, "openai", "gpt-4.1-mini", first_token_timeout=0.2
        )

        assert posts, "the request went out"
        assert result.category is SetupProbeCategory.RATE_LIMITED, result
        assert _ledger.outcome_for("openai", "gpt-4.1-mini", None) is None


async def test_a_reasoning_delta_starts_the_answer(
    tmp_path, monkeypatch, _ledger
) -> None:
    """Review round r1 (F2): any item the provider streams starts the answer,
    reasoning included (Console's watchdog counts every non-blank item), so a
    model that thinks before it writes is not 'too slow'."""
    import httpx

    from tldw_chatbook.Chat import stream_stall_watchdog

    monkeypatch.setattr(stream_stall_watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", 0.2)
    async with _console(
        tmp_path, monkeypatch, response_mode="stream", structured_thinking=True
    ) as console:
        app = _app_for(console)

        async def think_then_write(_request, _respond):
            async def body():
                yield b'data: {"choices":[{"delta":{"reasoning_content":"Hm."}}]}\n\n'
                await asyncio.sleep(0.8)
                yield b'data: {"choices":[{"delta":{"content":"Hi there!"}}]}\n\n'
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                200, content=body(), headers={"content-type": "text/event-stream"}
            )

        _serve_with(console, think_then_write)

        result = await run_setup_probe(
            app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0.2
        )

        assert result.category is SetupProbeCategory.REPLIED, result
        assert result.reply == "Hi there!"
        assert _no_reply_for() is None


async def test_a_probe_raises_no_background_finish_toast_or_tab_marker(
    tmp_path, monkeypatch
) -> None:
    """A probe's session is never the viewed tab, so the non-active terminal
    notices ("Agent in <chat> finished.", its OS notification and the tab's
    finished marker) would all fire for it; a probe raises none."""
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        outcomes: list[tuple[str, object]] = []
        console.controller.notify_run_outcome = lambda sid, status: outcomes.append(
            (sid, status)
        )

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLIED, result
        assert outcomes == []
        assert console.controller._unvisited_outcomes == {}
        # The control: an ordinary turn finishing in a non-viewed tab toasts.
        other = console.store.create_session(activate=False)
        manual = await console.controller.submit_draft("Hello", session_id=other.id)
        assert manual.accepted, manual.visible_copy
        assert [sid for sid, _status in outcomes] == [other.id]


async def test_a_local_server_that_does_not_answer_is_named(tmp_path, monkeypatch) -> None:
    """Console's readiness refuses a send to an unreachable llama.cpp server
    before dispatch; the probe names it 'local server not answering'."""
    async with _console(tmp_path, monkeypatch) as console:
        from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection

        app = _app_for(console)
        fixed = await console.gateway.resolve_for_send(
            ConsoleProviderSelection(provider="llama_cpp")
        )
        probes: list[str] = []

        async def unreachable(_selection):
            return replace(
                fixed,
                ready=False,
                base_url="http://127.0.0.1:9099",
                visible_copy="Provider blocked: llama.cpp server is not reachable.",
            )

        async def is_reachable(base_url, *, api_key=None):
            probes.append(base_url)
            return False

        monkeypatch.setattr(console.gateway, "resolve_for_send", unreachable)
        monkeypatch.setattr(console.gateway, "_is_reachable", is_reachable)
        sent = len(console.http_payloads)

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.LOCAL_SERVER_NOT_ANSWERING, result
        assert probes == ["http://127.0.0.1:9099"]
        assert len(console.http_payloads) == sent
        # A hosted provider refused before dispatch is not a local server.
        hosted = await run_setup_probe(app, "openai", "gpt-4.1-mini")
        assert hosted.category is SetupProbeCategory.OTHER


async def test_stop_setup_probe_stops_the_turn_through_console(
    tmp_path, monkeypatch
) -> None:
    """Skip test / Esc (spec D5): Console's own stop ends the probe."""
    from tldw_chatbook.Chat.console_setup_probe import stop_setup_probe

    async with _console(tmp_path, monkeypatch, response_mode="stream") as console:
        app = _app_for(console)
        entered = asyncio.Event()
        hold = asyncio.Event()

        async def silent(_resolution, _messages, **_kwargs):
            entered.set()
            await hold.wait()
            yield "late"

        monkeypatch.setattr(console.gateway, "stream_chat", silent)
        probe = asyncio.ensure_future(
            run_setup_probe(app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            assert stop_setup_probe(app) is True
            result = await asyncio.wait_for(probe, timeout=10)
        finally:
            hold.set()

        assert result.category is SetupProbeCategory.STOPPED, result
        assert stop_setup_probe(app) is False


async def test_a_reply_that_could_not_be_saved_is_named(tmp_path, monkeypatch) -> None:
    """D5's "Reply arrived but couldn't be saved" (review round r1, F1/TE-4):
    the reply streamed, then saving it failed. Console's own turn raises the
    store's error; the probe reports the category instead of raising at
    setup, and still cleans up after itself."""
    import sqlite3

    from tldw_chatbook.Chat import console_setup_probe

    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        store = console.store
        persist = store._persist_existing_terminal

        def disk_full(message, *args, **kwargs):
            if message.role.value == "assistant":
                raise sqlite3.OperationalError("database or disk is full")
            return persist(message, *args, **kwargs)

        monkeypatch.setattr(store, "_persist_existing_terminal", disk_full)

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLY_NOT_SAVED, result
        assert result.reply == "Fixture reply"
        assert type(result.failure) is sqlite3.OperationalError
        assert console_setup_probe._RUNNING == {}
        assert [
            pair
            for pair in app.marks.list_console_unseen_marks()
            if pair[0] == result.conversation_id
        ] == []
        # The next test still runs (nothing is left holding the probe slot).
        monkeypatch.setattr(store, "_persist_existing_terminal", persist)
        again = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")
        assert again.category is SetupProbeCategory.REPLIED, again


async def test_a_reply_whose_complete_write_alone_failed_is_not_saved(
    tmp_path, monkeypatch
) -> None:
    """Review round r2 (R2-1): the most common real save failure is
    transient -- only the reply's 'complete' write hits "database is
    locked". Console's direct path then marks the row failed (that write
    succeeds) and returns FAILED with nothing raised and no provider failure.
    The reply streamed, so it is D5's "reply not saved", not "anything else"."""
    import sqlite3

    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        store = console.store
        persist = store._persist_existing_terminal
        calls: list[tuple[str, object]] = []

        def locked_once(message, *args, **kwargs):
            outcome = kwargs.get("terminal_outcome")
            calls.append((message.role.value, outcome))
            if message.role.value == "assistant" and outcome == "complete":
                raise sqlite3.OperationalError("database is locked")
            return persist(message, *args, **kwargs)

        monkeypatch.setattr(store, "_persist_existing_terminal", locked_once)

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        # Console's own handling ran: the failed write followed and held.
        assert ("assistant", "failed") in calls, calls
        assert result.category is SetupProbeCategory.REPLY_NOT_SAVED, result
        assert result.reply == "Fixture reply"


async def test_a_blank_delta_restarts_the_first_token_window(
    tmp_path, monkeypatch, _ledger
) -> None:
    """Review round r2 (R2-2): inside the first-token window Console's
    watchdog restarts the wait on a blank delta (a cold server still reading
    the prompt streams one, A-F5). The probe follows it: the same stream
    that Console would show as a reply is a reply here, and records no
    'no reply' in the shared ledger. The control is Console's own watchdog
    over the same timing."""
    import httpx

    from tldw_chatbook.Chat import stream_stall_watchdog
    from tldw_chatbook.Chat.stream_stall_watchdog import watch_content_stalls

    # Without the restart the stall is final at 1.55 s, before the text
    # (1.9 s); with it the wait runs to 2.3 s. Each side has >= 0.35 s slack.
    window, grace, blank_at, text_at = 1.5, 0.05, 0.75, 1.9
    monkeypatch.setattr(stream_stall_watchdog, "FIRST_TOKEN_OUTCOME_GRACE_SECONDS", grace)
    async with _console(tmp_path, monkeypatch, response_mode="stream") as console:
        app = _app_for(console)

        async def blank_then_write(_request, _respond):
            async def body():
                await asyncio.sleep(blank_at)
                yield b'data: {"choices":[{"delta":{"content":"\\n"}}]}\n\n'
                await asyncio.sleep(text_at - blank_at)
                yield b'data: {"choices":[{"delta":{"content":"Hi there!"}}]}\n\n'
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                200, content=body(), headers={"content-type": "text/event-stream"}
            )

        _serve_with(console, blank_then_write)

        result = await run_setup_probe(
            app, "llama_cpp", "qwen3.7-27b", first_token_timeout=window
        )

        assert result.category is SetupProbeCategory.REPLIED, result
        assert "Hi there!" in result.reply
        assert _no_reply_for() is None

    async def source():
        await asyncio.sleep(blank_at)
        yield "\n"
        await asyncio.sleep(text_at - blank_at)
        yield "Hi there!"

    items = [
        item
        async for item in watch_content_stalls(
            source(),
            window,
            first_item_timeout_seconds=window,
            first_item_grace_seconds=grace,
        )
    ]
    assert items == ["\n", "Hi there!"]


async def test_skip_test_while_the_probe_opens_its_session_sends_nothing(
    tmp_path, monkeypatch
) -> None:
    """Review round r2 (R2-4): Skip test / Esc pressed while the probe is
    still opening its session (hydrating a saved conversation, building the
    cold skill trust) is honoured: nothing is sent and the probe says it
    stopped."""
    from tldw_chatbook.Chat import console_setup_probe
    from tldw_chatbook.Chat import console_setup_probe_conversation as conversation
    from tldw_chatbook.Chat.console_setup_probe import stop_setup_probe

    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        real_open = conversation.open_probe_session
        opening = asyncio.Event()

        async def slow_open(*args, **kwargs):
            opening.set()
            await asyncio.sleep(0.3)  # e.g. hydrating a long saved conversation
            return await real_open(*args, **kwargs)

        monkeypatch.setattr(conversation, "open_probe_session", slow_open)
        sessions_before = {row.id for row in console.store.sessions()}
        sent = len(console.http_payloads)

        probe = asyncio.ensure_future(run_setup_probe(app, "llama_cpp", "qwen3.7-27b"))
        await asyncio.wait_for(opening.wait(), timeout=10)
        skipped = stop_setup_probe(app)
        result = await asyncio.wait_for(probe, timeout=10)

        assert skipped is True
        assert result.category is SetupProbeCategory.STOPPED, result
        assert len(console.http_payloads) == sent
        assert result.dispatched_input_tokens is None
        assert console_setup_probe._RUNNING == {}
        assert {row.id for row in console.store.sessions()} == sessions_before
        assert stop_setup_probe(app) is False


async def test_a_caller_that_goes_away_leaves_a_settled_turn(
    tmp_path, monkeypatch
) -> None:
    """Review round r2 (R2-9): when the caller cancels the probe after
    dispatch, the probe stops its turn and waits (bounded) for it to settle
    before it leaves, then acknowledges its marks and remembers the
    conversation as on the normal path. Nothing is left running."""
    from tldw_chatbook.Chat import console_setup_probe
    from tldw_chatbook.Chat.console_setup_probe_conversation import (
        find_probe_conversation,
    )

    async with _console(tmp_path, monkeypatch, response_mode="stream") as console:
        app = _app_for(console)
        sessions_before = {row.id for row in console.store.sessions()}
        dispatched = asyncio.Event()
        hold = asyncio.Event()

        async def silent(_request, _respond):
            dispatched.set()
            await hold.wait()
            raise AssertionError("the cancelled request was not stopped")

        _serve_with(console, silent)
        probe = asyncio.ensure_future(
            run_setup_probe(app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0)
        )
        try:
            await asyncio.wait_for(dispatched.wait(), timeout=10)
            submits = [
                task
                for task in asyncio.all_tasks()
                if "submit_draft" in repr(task.get_coro())
            ]
            assert submits
            probe.cancel()
            with pytest.raises(asyncio.CancelledError):
                await probe
            pending = [task for task in submits if not task.done()]
        finally:
            hold.set()

        assert pending == []
        conversation_id = find_probe_conversation(app, "llama_cpp", "qwen3.7-27b")
        assert conversation_id
        assert [
            pair
            for pair in app.marks.list_console_unseen_marks()
            if pair[0] == conversation_id
        ] == []
        assert console_setup_probe._RUNNING == {}
        assert {row.id for row in console.store.sessions()} == sessions_before


async def test_first_token_seconds_count_from_dispatch(tmp_path, monkeypatch) -> None:
    """Review round r2 (V2-4, R2-8): the first-token time TASK-34100.29
    shows is measured as the window that judges it is: from dispatch, not
    from submit, so slow work before the request goes out (here readiness
    resolution) is not counted as a slow provider."""
    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        resolve = console.gateway.resolve_for_send

        async def slow_resolve(selection):
            await asyncio.sleep(0.6)
            return await resolve(selection)

        monkeypatch.setattr(console.gateway, "resolve_for_send", slow_resolve)

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLIED, result
        assert result.first_token_seconds is not None
        # Counted from submit it would hold the 0.6 s before dispatch.
        assert 0 <= result.first_token_seconds < 0.6, result.first_token_seconds
        assert result.elapsed_seconds >= 0.6


#: The probe's cap for llama_cpp / qwen3.7-27b (thinking off: 256).
_QWEN_PROBE_CAP = 256


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        # Re-review (Minor 2): no evidence the cap was reached. The finish
        # reason never reaches the probe, and Console's llama.cpp path keeps
        # no usage for the turn (even when the server sends some), so the
        # conservative answer is not a reply. (The evidence rule itself is
        # pinned in test_a_thinking_only_reply_needs_its_output_at_the_cap.)
        ("structured-at-cap", "other"),
        ("structured-no-usage", "other"),
        # The reviewer's case: thinking, then an SSE error event that
        # Console's parser drops. A server error must not read as a reply.
        ("structured-then-error", "other"),
        # An unclosed inline <think> is a capture failure, whose path keeps
        # no usage: no evidence either.
        ("inline-at-cap", "other"),
    ],
)
async def test_a_reply_that_spent_the_whole_cap_thinking_is_a_thinking_only_reply(
    tmp_path, monkeypatch, shape, expected
) -> None:
    """Code review (IMPORTANT 1): a model that thinks through the whole cap
    and stops at the length limit with no visible text answered -- the key
    and model work -- but used its whole test allowance thinking (D5: "empty
    visible text at the length limit counts as replied"). Console fails the
    turn ("Provider stream ended without content." for structured reasoning;
    an unclosed ``<think>`` is a thinking-capture failure); the probe names
    it, and carries Console's copy even though the turn's result has none.
    Re-review (Minor 2): only with evidence the cap was reached (the turn's
    reported output tokens at or above the dispatched cap); otherwise, as for
    a server error after the thinking, it is "anything else". On llama.cpp
    that evidence never exists, so every shape here is "anything else"."""
    import httpx

    from tldw_chatbook.Provider_Contract.thinking_blocks import (
        THINKING_ENVELOPE_VERSION,
    )

    inline = shape.startswith("inline")
    async with _console(
        tmp_path, monkeypatch, response_mode="stream", structured_thinking=not inline
    ) as console:
        app = _app_for(console)
        if inline:
            # A template that thinks inline: Console splits a start-anchored
            # <think> block when the resolution says thinking is displayable.
            resolve = console.gateway.resolve_for_send

            async def displayable(selection):
                return replace(
                    await resolve(selection),
                    thinking_stream_disposition="displayable",
                    thinking_round_trip_version=THINKING_ENVELOPE_VERSION,
                )

            monkeypatch.setattr(console.gateway, "resolve_for_send", displayable)
        field = "content" if inline else "reasoning_content"
        opening = "<think>" if inline else ""
        usage = (
            ',"usage":{"prompt_tokens":20,"completion_tokens":%d,"total_tokens":%d}'
            % (_QWEN_PROBE_CAP, _QWEN_PROBE_CAP + 20)
            if shape.endswith("at-cap")
            else ""
        )

        async def think_through_the_cap(_request, _respond):
            async def body():
                yield (
                    'data: {"choices":[{"delta":{"%s":"%sA greeting, five words."}}]}\n\n'
                    % (field, opening)
                ).encode()
                if shape == "structured-then-error":
                    yield (
                        b'data: {"error":{"code":500,"message":"slot unavailable",'
                        b'"type":"server_error"}}\n\n'
                    )
                    return
                yield (
                    'data: {"choices":[{"delta":{"%s":" Let me count them..."}}]}\n\n'
                    % field
                ).encode()
                yield (
                    'data: {"choices":[{"delta":{},"finish_reason":"length"}]%s}\n\n'
                    % usage
                ).encode()
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                200, content=body(), headers={"content-type": "text/event-stream"}
            )

        _serve_with(console, think_through_the_cap)

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.dispatched_reply_cap == _QWEN_PROBE_CAP
        # Compared by value, so the pre-fix result reads in the failure.
        assert (result.category, bool(result.visible_copy)) == (
            expected,
            True,  # Console's own copy is carried
        ), result
        assert result.reply == ""
        assert result.first_token_seconds is not None  # the thinking started it


@pytest.mark.parametrize(
    ("output", "expected"),
    [(256, "replied_thinking_only"), (300, "replied_thinking_only"), (255, "other"), (None, "other")],
)
def test_a_thinking_only_reply_needs_its_output_at_the_cap(output, expected) -> None:
    """Re-review (Minor 2): the evidence rule. A turn with no visible text,
    whose provider answered, is a thinking-only reply only when the usage
    Console attached to it shows output at or above the dispatched cap (a
    hosted stream that reports usage); anything less is "anything else"."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
    from tldw_chatbook.Chat.console_setup_probe import _outcome, _reached_cap
    from tldw_chatbook.Chat.provider_usage import ProviderUsage

    usage = None if output is None else ProviderUsage(output=output)
    store = SimpleNamespace(get_message=lambda _id: SimpleNamespace(usage=usage))
    at_cap = _reached_cap(store, "a-1", 256)
    scope = SimpleNamespace(
        failure=None, answered_at=1.0, probe_parameters=frozenset()
    )
    result = SimpleNamespace(accepted=True, terminal_status=ConsoleRunStatus.FAILED)

    category = _outcome(
        result,
        scope,
        provider="openrouter",
        timed_out=False,
        stopped=False,
        saved=False,
        replied=False,
        at_cap=at_cap,
    )

    assert category == expected


async def test_skip_while_the_send_waits_to_dispatch_reports_nothing_dispatched(
    tmp_path, monkeypatch, _ledger
) -> None:
    """Code review (Minor 1): "dispatched" means the request went out. A
    probe stopped while its send waits at Console's pre-send pause (trace
    maintenance) sent nothing: it reports no dispatched tokens or cap, and
    writes nothing to the shared readiness ledger."""
    from tldw_chatbook.Chat.console_setup_probe import stop_setup_probe

    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        controller = console.controller
        waiting = asyncio.Event()
        wait = controller._wait_for_trace_maintenance_dispatch

        async def observed_wait():
            waiting.set()
            await wait()

        monkeypatch.setattr(controller, "_wait_for_trace_maintenance_dispatch", observed_wait)
        controller.pause_trace_maintenance_dispatch()
        sent = len(console.http_payloads)
        try:
            probe = asyncio.ensure_future(
                run_setup_probe(app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0)
            )
            await asyncio.wait_for(waiting.wait(), timeout=10)
            assert stop_setup_probe(app) is True
            result = await asyncio.wait_for(probe, timeout=10)
        finally:
            controller.resume_trace_maintenance_dispatch()

        assert result.category is SetupProbeCategory.STOPPED, result
        assert len(console.http_payloads) == sent
        assert result.dispatched_input_tokens is None, result
        assert result.dispatched_reply_cap is None, result
        assert result.dispatched_fields == {}
        assert _no_reply_for() is None


async def test_a_probe_acknowledges_only_its_own_turns_marks(
    tmp_path, monkeypatch
) -> None:
    """Code review (Minor 6): a probe reusing a "Setup test" conversation
    that holds the user's own unseen reply (a turn that finished while its tab
    was not on screen) removes only the mark its own turn left. The user's
    stays for Console's "!" and toast."""
    from tldw_chatbook.Chat.console_setup_probe_conversation import (
        remember_probe_conversation,
    )

    async with _console(tmp_path, monkeypatch) as console:
        app = _app_for(console)
        tab = console.store.create_session(activate=False)
        earlier = await console.controller.submit_draft("Earlier", session_id=tab.id)
        assert earlier.accepted, earlier.visible_copy
        conversation_id = next(
            row.persisted_conversation_id
            for row in console.store.sessions()
            if row.id == tab.id
        )
        users = {
            pair
            for pair in app.marks.list_console_unseen_marks()
            if pair[0] == conversation_id
        }
        assert users, "the user's own reply left an unseen mark"
        remember_probe_conversation(app, conversation_id, "llama_cpp", "qwen3.7-27b")

        result = await run_setup_probe(app, "llama_cpp", "qwen3.7-27b")

        assert result.category is SetupProbeCategory.REPLIED, result
        assert result.conversation_id == conversation_id
        after = {
            pair
            for pair in app.marks.list_console_unseen_marks()
            if pair[0] == conversation_id
        }
        assert after == users


async def test_a_turn_still_settling_after_its_caller_left_stays_hidden(
    tmp_path, monkeypatch
) -> None:
    """Code review (Minor 8): when the caller cancels and the stopped turn
    does not settle within the bounded drain, the probe still leaves, but
    its turn stays a probe turn until it settles: the scope stays in flight
    (no toast, tab marker or "!"), and once it settles the probe releases it
    and acknowledges the marks the turn left."""
    from tldw_chatbook.Chat import console_setup_probe
    from tldw_chatbook.Chat import console_setup_probe_scope as scope_module
    from tldw_chatbook.Chat.console_setup_probe_conversation import (
        find_probe_conversation,
    )

    monkeypatch.setattr(console_setup_probe, "_CALLER_GONE_DRAIN_SECONDS", 0.2)
    async with _console(tmp_path, monkeypatch, response_mode="stream") as console:
        app = _app_for(console)
        outcomes: list[tuple[str, object]] = []
        console.controller.notify_run_outcome = lambda sid, status: outcomes.append(
            (sid, status)
        )
        entered = asyncio.Event()
        settled = asyncio.Event()

        async def slow_to_settle(_resolution, _messages, **_kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()  # never answers
                yield "never"
            finally:
                await asyncio.sleep(1.0)  # the stopped stream takes a while to close
                settled.set()

        monkeypatch.setattr(console.gateway, "stream_chat", slow_to_settle)
        probe = asyncio.ensure_future(
            run_setup_probe(app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0)
        )
        await asyncio.wait_for(entered.wait(), timeout=10)
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe

        # The probe left after its 0.2 s drain; its turn is still settling.
        assert not settled.is_set()
        assert len(scope_module._IN_FLIGHT) == 1
        await asyncio.wait_for(settled.wait(), timeout=10)
        for _ in range(100):
            if not scope_module._IN_FLIGHT:
                break
            await asyncio.sleep(0.02)

        assert scope_module._IN_FLIGHT == []
        assert console_setup_probe._RUNNING == {}
        assert outcomes == []
        conversation_id = find_probe_conversation(app, "llama_cpp", "qwen3.7-27b")
        assert conversation_id
        assert [
            pair
            for pair in app.marks.list_console_unseen_marks()
            if pair[0] == conversation_id
        ] == []


#: A provider's success reply, per wire format, for the hosted wire tests.
_HOSTED_REPLIES = {
    "openai": {
        "id": "resp_probe",
        "object": "response",
        "status": "completed",
        "model": "gpt-5-mini",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hi there, nice to meet!"}],
            }
        ],
        "usage": {"input_tokens": 20, "output_tokens": 6, "total_tokens": 26},
    },
    "anthropic": {
        "id": "msg_probe",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": "Hi there, nice to meet!"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 20, "output_tokens": 6},
    },
}


@pytest.mark.parametrize(
    ("provider", "model", "base_url", "expected"),
    [
        # OpenAI reasoning family: the lowest effort every family accepts,
        # and the minimum thinking budget + 256 as the output cap. Any effort
        # but "none" moves the call to the Responses API.
        (
            "openai",
            "gpt-5-mini",
            "https://api.openai.com/v1",
            {"reasoning": {"effort": "low"}, "max_output_tokens": 1280},
        ),
        # Anthropic, thinks by default: thinking turned off, 256 out.
        (
            "anthropic",
            "claude-sonnet-5",
            "https://api.anthropic.com/v1",
            {"thinking": {"type": "disabled"}, "max_tokens": 256},
        ),
    ],
)
async def test_a_reasoning_model_probe_goes_out_with_its_plan_on_the_wire(
    tmp_path, monkeypatch, provider, model, base_url, expected
) -> None:
    """Review round r1 (TE-6): the probe's cap and reasoning fields reach the
    wire through the real gateway and ``chat_api_call`` handler; only
    ``requests`` is faked."""
    import json

    import requests

    bodies: list[dict] = []

    def post(_session, url, *_args, **kwargs):
        bodies.append(json.loads(kwargs.get("data") or "null") or kwargs.get("json"))
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(_HOSTED_REPLIES[provider]).encode()
        return response

    monkeypatch.setattr("requests.Session.post", post)
    async with _project_console(tmp_path, monkeypatch, hosted=True) as console:
        fixed = await console.gateway.resolve_for_send(None)

        async def resolve(selection):
            return replace(
                fixed,
                provider=provider,
                execution_key=provider,
                base_url=base_url,
                model=selection.explicit_model or fixed.model,
                **{name: getattr(selection, name) for name in _SAMPLING},
            )

        monkeypatch.setattr(console.gateway, "resolve_for_send", resolve)
        app = _app_for(console)

        result = await run_setup_probe(app, provider, model)

        assert len(bodies) == 1, bodies
        body = bodies[0]
        assert body["model"] == model
        for name, value in expected.items():
            assert body[name] == value, (name, body)
        assert "tools" not in body
        assert result.category is SetupProbeCategory.REPLIED, result


#: Hosted non-streaming replies with no assistant text, per model.
_EMPTY_HOSTED_REPLIES = {
    # Chat Completions, an ordinary model: empty content, well under the cap.
    "gpt-4.1-mini": {
        "id": "chatcmpl-empty",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 0, "total_tokens": 20},
    },
    # Responses API, a reasoning model that spent the whole cap thinking.
    "gpt-5-mini": {
        "id": "resp_empty",
        "object": "response",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "model": "gpt-5-mini",
        "output": [{"type": "reasoning", "id": "rs_1", "summary": []}],
        "usage": {
            "input_tokens": 20,
            "output_tokens": 1280,
            "total_tokens": 1300,
            "output_tokens_details": {"reasoning_tokens": 1280},
        },
    },
}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # No text and no evidence of the cap: "anything else".
        ("gpt-4.1-mini", "other"),
        # No text, and the usage shows the cap reached: thinking only.
        ("gpt-5-mini", "replied_thinking_only"),
    ],
)
async def test_a_synthesized_empty_reply_is_not_a_reply(
    tmp_path, monkeypatch, model, expected
) -> None:
    """Coordinator ruling 2026-12-14: when a hosted non-streaming reply has no
    assistant text, Console shows its own synthesized copy ("Provider
    returned no assistant content.") and marks the stream's
    ``synthetic_fallback_emitted``. That copy is not the model's reply: the
    probe reports "anything else" with Console's copy, or a thinking-only
    reply under the same cap evidence rule. Real gateway, ``chat_api_call``
    and OpenAI handler; only ``requests`` is faked."""
    import json

    import requests

    from tldw_chatbook.Chat.console_provider_gateway import NO_PROVIDER_CONTENT_COPY

    def post(_session, url, *_args, **_kwargs):
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(_EMPTY_HOSTED_REPLIES[model]).encode()
        return response

    monkeypatch.setattr("requests.Session.post", post)
    async with _project_console(tmp_path, monkeypatch, hosted=True) as console:
        fixed = await console.gateway.resolve_for_send(None)

        async def resolve(selection):
            return replace(
                fixed,
                model=selection.explicit_model or fixed.model,
                **{name: getattr(selection, name) for name in _SAMPLING},
            )

        monkeypatch.setattr(console.gateway, "resolve_for_send", resolve)
        app = _app_for(console)

        result = await run_setup_probe(app, "openai", model)

        assert (result.category, result.visible_copy) == (
            expected,
            NO_PROVIDER_CONTENT_COPY,
        ), result
        assert result.reply == ""


async def test_a_real_reply_with_a_synthesized_part_is_still_a_reply(
    tmp_path, monkeypatch
) -> None:
    """Final check (Minor 2): Console can show the model's real text AND its
    own copy for a chunk it does not recognize (the iterable-response branch
    of ``normalize_provider_response``), which also marks the stream
    ``synthetic_fallback_emitted``. Text the provider wrote is a reply: the
    probe drops the reply only when nothing but Console's copy streamed. Real
    gateway; the provider call returns the mixed response."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        UNSUPPORTED_PROVIDER_RESPONSE_COPY,
    )

    async with _project_console(tmp_path, monkeypatch, hosted=True) as console:
        fixed = await console.gateway.resolve_for_send(None)

        async def resolve(selection):
            return replace(
                fixed,
                model=selection.explicit_model or fixed.model,
                **{name: getattr(selection, name) for name in _SAMPLING},
            )

        def mixed(**_kwargs):
            # An iterator of chunks: one the provider wrote, one Console
            # cannot read (it shows its unsupported-response copy for it).
            return iter(
                [{"choices": [{"delta": {"content": "Hi there, nice to meet!"}}]}, 42]
            )

        monkeypatch.setattr(console.gateway, "resolve_for_send", resolve)
        monkeypatch.setattr(console.gateway, "_chat_api_call_fn", mixed)
        app = _app_for(console)

        result = await run_setup_probe(app, "openai", "gpt-4.1-mini")

        assert result.category == "replied", result
        assert "Hi there, nice to meet!" in result.reply
        assert UNSUPPORTED_PROVIDER_RESPONSE_COPY in result.reply


#: A config-backed OpenAI provider whose new-chat defaults differ from every
#: probe field: another model, a large cap and sampling the probe drops.
_OPENAI_CONFIG = {
    "api_settings": {
        "openai": {
            "api_key": "sk-probetest" + "0" * 40,
            "model": "gpt-4o-mini",
            "max_tokens": 4096,
            "temperature": 0.7,
            "streaming": False,
        }
    }
}

#: Chat Completions' success reply (the ordinary model's endpoint).
_CHAT_COMPLETIONS_REPLY = {
    "id": "chatcmpl-probe",
    "object": "chat.completion",
    "model": "gpt-4.1-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hi there, nice to meet!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
}


@pytest.mark.parametrize(
    ("model", "path", "reply", "expected", "absent"),
    [
        (
            "gpt-5-mini",
            "/responses",
            _HOSTED_REPLIES["openai"],
            {"reasoning": {"effort": "low"}, "max_output_tokens": 1280},
            ("temperature", "max_tokens"),
        ),
        (
            "gpt-4.1-mini",
            "/chat/completions",
            _CHAT_COMPLETIONS_REPLY,
            {"max_tokens": 256},
            ("reasoning_effort", "reasoning"),
        ),
    ],
)
async def test_the_real_resolver_sends_the_probe_plan_and_the_estimate_matches_it(
    tmp_path, monkeypatch, model, path, reply, expected, absent
) -> None:
    """Review round r2 (R2-6): the probe's selection through the REAL
    ``ConsoleProviderGateway.resolve_for_send`` over a config-backed provider
    (only ``requests`` is faked). The resolver keeps the probe's explicit
    model over the config's default, carries its cap and reasoning fields
    (clamped as for any send), and the prepare-only estimate resolves the
    same request the probe dispatches (AC#5)."""
    import json

    import requests

    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    bodies: list[tuple[str, dict]] = []

    def post(_session, url, *_args, **kwargs):
        bodies.append((url, json.loads(kwargs.get("data") or "null") or kwargs.get("json")))
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(reply).encode()
        return response

    monkeypatch.setattr("requests.Session.post", post)
    async with _project_console(tmp_path, monkeypatch, hosted=True) as console:
        gateway = console.gateway
        # Undo the harness's fixed resolution: the real resolver decides.
        monkeypatch.setattr(
            gateway,
            "resolve_for_send",
            ConsoleProviderGateway.resolve_for_send.__get__(gateway),
        )
        monkeypatch.setattr(gateway, "_config_provider", lambda: _OPENAI_CONFIG)
        monkeypatch.setattr(console.controller, "_provider_config", lambda: _OPENAI_CONFIG)
        app = _app_for(console)

        estimate = await estimate_setup_probe(app, "openai", model)
        assert estimate.ready, estimate.visible_copy
        assert bodies == []  # the estimate sent nothing

        result = await run_setup_probe(app, "openai", model)

        assert result.category is SetupProbeCategory.REPLIED, result
        assert len(bodies) == 1, bodies
        url, body = bodies[0]
        assert url.endswith(path), url
        assert body["model"] == model
        for name, value in expected.items():
            assert body[name] == value, (name, body)
        for name in absent:
            assert name not in body, (name, body)
        fields = result.dispatched_fields
        assert (fields["provider"], fields["model"]) == ("openai", model)
        assert fields["max_tokens"] == estimate.plan.max_tokens
        assert fields["reasoning_effort"] == estimate.plan.reasoning_effort
        # The estimate is the dispatched request's own accounting.
        assert result.dispatched_reply_cap == estimate.reply_cap
        assert result.dispatched_input_tokens is not None
        assert result.dispatched_input_tokens <= estimate.input_tokens
