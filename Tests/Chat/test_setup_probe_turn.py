"""TASK-34100.28: setup's test message runs as one real Console turn.

Every test here drives the real store, controller and provider gateway over a
saved ChaChaNotes database (``_project_console``); only the provider's HTTP is
replaced, so the request body the provider would get is what is asserted.
The session is a project session with an ``AGENTS.md`` and the agent runtime
on, so a normal turn carries tools, project instructions and history -- and
a probe turn must carry none of them.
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
        _console_local_marks_service=lambda: marks,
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


async def _probe(console, prompt=PROMPT):
    """Submit one probe on the harness's own (project) session."""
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
            preserve_composer=True,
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

        result, scope = await _probe(console)

        assert result.accepted, result.visible_copy
        payload = console.http_payloads[-1]
        assert payload["messages"] == [
            {"role": "system", "content": PLAIN_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT},
        ]
        assert "tools" not in payload and "tool_choice" not in payload
        assert payload["max_tokens"] == 256
        assert scope.dispatched_input_tokens is not None
        assert scope.dispatched_fields["max_tokens"] == 256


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

        result, _scope = await _probe(console)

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


async def test_a_first_token_that_never_comes_is_too_slow_and_records_no_reply(
    tmp_path, monkeypatch
) -> None:
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES

    CONSOLE_SEND_OUTCOMES.clear()
    async with _console(tmp_path, monkeypatch, response_mode="stream") as console:
        app = _app_for(console)
        hold = asyncio.Event()

        async def silent(_resolution, _messages, **_kwargs):
            await hold.wait()
            yield "late"

        monkeypatch.setattr(console.gateway, "stream_chat", silent)
        try:
            result = await run_setup_probe(
                app, "llama_cpp", "qwen3.7-27b", first_token_timeout=0.3
            )
        finally:
            hold.set()

        try:
            assert result.category is SetupProbeCategory.FIRST_TOKEN_TOO_SLOW, result
            assert result.first_token_seconds is None
            # As Console's own first-token stall does (TASK-34100.5 AC#5).
            assert (
                CONSOLE_SEND_OUTCOMES.outcome_for("llama_cpp", "qwen3.7-27b", None)
                == "no_reply"
            )
        finally:
            CONSOLE_SEND_OUTCOMES.clear()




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


def test_a_completed_reply_that_was_not_saved_is_named() -> None:
    """D5's "Reply arrived but couldn't be saved": the turn completed, but its
    reply has no saved row (or no saved conversation)."""
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleMessageRole,
        ConsoleRunStatus,
    )
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_setup_probe import _outcome, _saved

    store = ConsoleChatStore()  # no persistence: nothing can be saved
    session = store.create_session(activate=False)
    reply = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    store.append_stream_chunk(reply.id, "Hello!")
    scope = SetupProbeScope(session_id=session.id)
    completed = SimpleNamespace(accepted=True, terminal_status=ConsoleRunStatus.COMPLETED)

    saved, text = _saved(store, session, reply.id)

    assert (saved, text) == (False, "Hello!")
    assert (
        _outcome(completed, scope, provider="openai", timed_out=False, stopped=False, saved=saved)
        is SetupProbeCategory.REPLY_NOT_SAVED
    )
    assert (
        _outcome(completed, scope, provider="openai", timed_out=False, stopped=False, saved=True)
        is SetupProbeCategory.REPLIED
    )
