"""Native reasoning input belongs to the pre-commit compaction decision."""

import asyncio
from dataclasses import replace

import pytest

from Tests.Chat.test_reasoning_prefill_bridge import (
    native_harness,
    ready_preview_runtime,
    record_routes,
    wire_reply,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_skill_cost_report import (
    format_skill_cost_report,
    skill_report_accounting,
)
from tldw_chatbook.Chat.console_turn_preparation import ConsolePreparationPauseKind
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.Utils.token_counter import ContextWindowResolution

pytestmark = pytest.mark.bootstrap_profile

_SEED = PrefillValue(text="so we can " * 264)


def _reply(_ordinal, payload):
    return wire_reply(
        payload,
        {
            "content": "answer",
            "reasoning_content": payload["messages"][-1]["reasoning_content"] + "done",
        },
    )


def _controller(h, window, *, agent=False, ephemeral=False):
    async def resolve(*args, **kwargs):
        return replace(h.resolution, max_tokens=120)

    h.gateway._resolve_for_send_unclassified = resolve
    h.gateway._get_context_windows().cached = lambda _: ContextWindowResolution(
        window, "server metadata", True
    )
    h.gateway._schedule_context_window_refresh = lambda _: None
    session = h.session = h.store.create_session(
        title="Ask threshold", ephemeral=ephemeral
    )
    h.store.replace_session_settings(
        session.id,
        ConsoleSessionSettings(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            pinned_prefill="Answer: ",
        ),
    )
    return session.id, ConsoleChatController(
        store=h.store,
        provider_gateway=h.gateway,
        agent_bridge=h.bridge,
        agent_runtime_enabled=agent,
        provider="llama_cpp",
        model="alias",
    )


def _saved_history(h, sid):
    for _ in range(2):
        h.store.append_message(
            sid, role=ConsoleMessageRole.USER, content="Explain.", persist=True
        )
        h.store.append_message(
            sid,
            role=ConsoleMessageRole.ASSISTANT,
            content="now we go " * 90,
            persist=True,
        )


@pytest.mark.parametrize("large_seed", [False, True])
def test_native_input_can_cross_ask_threshold_before_commit(tmp_path, large_seed):
    with native_harness(tmp_path, False, _reply) as h:
        # After reservation and safety margin the history has 1,468 tokens
        # less the active request. Only the long seed crosses the 80% trigger.
        sid, controller = _controller(h, 2100)
        _saved_history(h, sid)
        state = h.store.reasoning_prefill_state(sid)
        state.set_next(_SEED if large_seed else PrefillValue(text="brief"))
        result = asyncio.run(controller.submit_draft("Go on.", session_id=sid))
        if not large_seed:
            assert result.accepted and len(h.posted) == 1
            return
        assert not result.accepted
        hold = controller.context_compaction_hold(result.preparation_id)
        assert hold is not None and hold.used_tokens >= hold.trigger_tokens > 0
        assert (
            h.store.preparation_for_session(sid).pause_kind
            is ConsolePreparationPauseKind.CONTEXT_COMPACTION
        )
        assert state.inspect()["next_leased"]
        assert h.store.dispatch_recovery_for_session(sid) is None
        assert not any(
            row.status == "failed" for row in h.store.messages_for_session(sid)
        )
        assert not h.posted

        replacement = PrefillValue(text="for a later turn")
        state.set_next(replacement)
        resumed = asyncio.run(controller.send_without_compacting(result.preparation_id))
        assert resumed.accepted and len(h.posted) == 1
        messages = h.posted[0]["messages"]
        assert messages[-1]["reasoning_content"] == _SEED.text
        assert sum(m["content"] == "Answer: " for m in messages) == 1
        assert state.next_value == replacement


def test_resumed_turn_is_admitted_on_the_route_of_its_reserved_seed(
    tmp_path, monkeypatch
):
    """TASK-49483: a held turn's lease hides its seed when it is admitted again."""
    with native_harness(tmp_path, False, _reply) as h:
        sid, controller = _controller(h, 6400, agent=True)
        admitted, dispatched = record_routes(monkeypatch, controller)
        h.store.set_session_project_instruction_state(
            sid,
            replace(
                h.session.project_instruction_state, project_instructions_enabled=False
            ),
        )
        # Enough old turns to be held, in a window the agent request still fits.
        for _ in range(8):
            _saved_history(h, sid)
        ready_preview_runtime(h, monkeypatch)
        state = h.store.reasoning_prefill_state(sid)
        state.set_next(_SEED)
        held = asyncio.run(controller.submit_draft("Go on.", session_id=sid))
        assert controller.context_compaction_hold(held.preparation_id) is not None
        assert state.inspect()["next_leased"]
        result = asyncio.run(controller.send_without_compacting(held.preparation_id))
        assert result.accepted and len(h.posted) == 1
        assert admitted == ["agent", "agent"]
        assert dispatched == ["agent"]


@pytest.mark.parametrize("ephemeral", [False, True])
def test_first_send_refuses_native_mandatory_overflow_before_commit(
    tmp_path, ephemeral
):
    with native_harness(tmp_path, False, _reply) as h:
        sid, controller = _controller(h, 1200, ephemeral=ephemeral)
        state = h.store.reasoning_prefill_state(sid)
        state.set_next(_SEED)
        result = asyncio.run(controller.submit_draft("Go on.", session_id=sid))
        assert not result.accepted
        assert result.visible_copy.startswith("Your message was not sent:")
        assert state.next_value == _SEED and not state.inspect()["next_leased"]
        assert h.store.dispatch_recovery_for_session(sid) is None
        assert not h.posted


def test_temporary_chat_can_trim_older_turns_to_fit_the_native_seed(tmp_path):
    with native_harness(tmp_path, False, _reply) as h:
        sid, controller = _controller(h, 2100, ephemeral=True)
        old = "older history " * 1_000
        h.store.append_message(sid, role=ConsoleMessageRole.USER, content=old)
        h.store.append_message(sid, role=ConsoleMessageRole.ASSISTANT, content="Done.")
        h.store.reasoning_prefill_state(sid).set_next(_SEED)
        result = asyncio.run(controller.submit_draft("Go on.", session_id=sid))
        assert result.accepted and len(h.posted) == 1
        messages = h.posted[0]["messages"]
        assert messages[-1]["reasoning_content"] == _SEED.text
        assert all(message["content"] != old for message in messages)


def test_regenerate_checks_the_pin_before_creating_a_sibling(tmp_path):
    with native_harness(tmp_path, False, _reply) as h:
        sid, controller = _controller(h, 2100)
        _saved_history(h, sid)
        h.store.append_message(
            sid, role=ConsoleMessageRole.USER, content="Go on.", persist=True
        )
        original = h.store.append_message(
            sid,
            role=ConsoleMessageRole.ASSISTANT,
            content="Previous answer.",
            persist=True,
        )
        asyncio.run(h.store.save_reasoning_prefill_pin(sid, _SEED))
        state = h.store.reasoning_prefill_state(sid)
        state.set_next(PrefillValue(text="brief"))
        result = asyncio.run(controller.regenerate_message(original.id))
        assert not result.accepted and result.visible_copy.startswith(
            "Not regenerated:"
        )
        assert not h.posted
        assert not any(
            row.status == "failed" for row in h.store.all_messages_for_session(sid)
        )
        assert state.inspect()["reservation_count"] == 0


@pytest.mark.parametrize("ready", [False, True])
def test_agent_probe_requires_the_complete_native_preview(tmp_path, monkeypatch, ready):
    with native_harness(tmp_path, False, _reply) as h:
        sid, controller = _controller(h, 2200, agent=True)
        h.store.set_session_project_instruction_state(
            sid,
            replace(
                h.session.project_instruction_state, project_instructions_enabled=False
            ),
        )
        _saved_history(h, sid)
        if ready:
            ready_preview_runtime(h, monkeypatch)
        state = h.store.reasoning_prefill_state(sid)
        state.set_next(_SEED)
        configuration = controller.resolve_turn_configuration_snapshot(sid)
        # A later settings change must not turn a reserved agent call into a
        # direct-provider estimate, even when a response prefix is present.
        controller._agent_runtime_enabled = False
        result = asyncio.run(
            controller.submit_draft(
                "Go on.", session_id=sid, configuration=configuration
            )
        )
        if ready:
            assert not h.posted and not result.accepted
            assert "was not sent" in result.visible_copy
            exact = next(p for p in h.prepared if p.reasoning_prefill is not None)
            assert exact.tools and exact.known_overflow
            assert exact.messages[-1]["reasoning_content"] == _SEED.text
            assert sum(m["content"] == "Answer: " for m in exact.messages) == 1
        else:
            assert result.accepted and len(h.posted) == 1
            # Without the live preview, preflight cannot estimate the agent.
            # Dispatch supplies the first exact sample for both reports.
            assert controller._context_accounting_by_session[sid] is None
            dispatched = h.prepared[-1]
            assert dispatched.tools and dispatched.reasoning_prefill is not None
            assert dispatched.messages[-1]["reasoning_content"] == _SEED.text
            assert controller.context_breakdown_accounting(sid) == dispatched.accounting
            assert skill_report_accounting(h.session) == dispatched.accounting
            report = format_skill_cost_report(h.session, {})
            assert "Prepared request" in report and _SEED.text not in report


def test_agent_preflights_use_the_admitted_skill_bundle(tmp_path, monkeypatch):
    with native_harness(tmp_path, False, _reply) as h:
        sid, controller = _controller(h, 32768, agent=True)
        h.store.set_session_project_instruction_state(
            sid,
            replace(
                h.session.project_instruction_state, project_instructions_enabled=False
            ),
        )
        _saved_history(h, sid)
        ready_preview_runtime(h, monkeypatch)
        state = h.store.reasoning_prefill_state(sid)
        state.set_next(_SEED)
        bundle = "Bundled files: docs/notes.md"
        calls = []
        preview = controller._native_agent_preview_request

        def observe(**kwargs):
            calls.append(
                (kwargs.get("skill_bindings"), kwargs.get("skill_bundle_block"))
            )
            return preview(**kwargs)

        async def apply(messages, *args, **kwargs):
            return messages, None, (), ("notes",), bundle

        monkeypatch.setattr(controller, "_native_agent_preview_request", observe)
        monkeypatch.setattr(controller, "_apply_skill_substitution", apply)
        result = asyncio.run(controller.submit_draft("Read notes", session_id=sid))
        assert result.accepted and len(h.posted) == 1
        # Early assessment precedes skill expansion. Both the late assessment
        # and the stream preflight must use the actual expansion.
        bound = [text for bindings, text in calls if bindings == ("notes",)]
        assert len(bound) >= 2
        assert all(text == bundle for text in bound)

        # The report uses dispatch counts with the preflight system-prompt
        # adjustment. Only numeric costs and the observed skill name survive.
        before = controller._context_accounting_by_session[sid]
        actual = h.prepared[-1].accounting
        expected = replace(
            actual,
            system_prompt_delta_tokens=(
                actual.system_tokens
                - before.system_tokens
                + before.system_prompt_delta_tokens
            ),
        )
        assert skill_report_accounting(h.session) == expected
        assert controller.context_breakdown_accounting(sid) == expected
        report = format_skill_cost_report(h.session, {})
        assert "Prepared request" in report and "1 observed" in report
        assert _SEED.text not in report and bundle not in report
