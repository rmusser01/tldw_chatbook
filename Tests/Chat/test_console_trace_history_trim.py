"""A captured send whose history was trimmed to fit the window (TASK-45922).

With compaction Off, or Ask answered "Send without compacting", a chat that
outgrows the model's context window has its oldest messages left out of the
request (the safety window; ADR-052). The trace planner cannot record a
request that drops history it already recorded: only a conversation memory
anchors a rewritten history (ADR-337, 2026-10-27 amendment), so the send
stops at the trace card, and so does every later message while capture is
on. The card used to say only that the trace "could not be saved"; it now
names the trim and what to do.

The plain provider path is the one that trims: every character chat takes
it, and so does a chat with the agent runtime off. Real controller, agent
bridge, gateway, request preparation and trace factory; only the provider's
HTTP is faked. The window is the 32,000-token application fallback that
every model with no listed window gets (the shipped default, OpenAI
``gpt-5.6-terra``, among them).
"""

from __future__ import annotations

import re

import pytest

from Tests.Chat.test_console_trace_action_calls import (
    _calls,
    _console,
    close_idle_handles,  # noqa: F401  (fixture used through pytestmark)
)
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextCompactionMode,
)
from tldw_chatbook.Chat.console_trace_call_recovery import TraceCallProviderContact
from tldw_chatbook.Chat.console_turn_preparation import ConsolePreparationPauseKind
from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
    _trace_call_copy,
    trace_call_recovery_state,
)
from tldw_chatbook.Utils.token_counter import (
    ContextWindowResolution,
    resolve_context_window,
)

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("close_idle_handles"),
]

# About 2,400 tokens a message: the 32,000-token window is outgrown after
# a dozen exchanges.
_LONG = "older words " * 1200
_RUN_COPY = (
    "Trace capture cannot record a chat trimmed to fit the model's context "
    "window. Send without capture, or turn Capture off for this chat."
)
_TRIM_NOTE = re.compile(
    r"Earlier messages were trimmed to fit the model's context window "
    r"\((\d+) dropped\)\."
)


def _character_session(app) -> str:
    """A saved character chat: Console always sends it on the plain path."""
    store = app.store
    character_id = int(app.db.add_character_card({"name": "Ava"}))
    session = store.create_session(
        workspace_id="project-trace",
        title="Chat with Ava",
        settings=app.session.settings,
        assistant_kind="character",
        assistant_id=str(character_id),
        character_id=character_id,
        character_name="Ava",
    )
    store.seed_character_roleplay(
        session.id,
        system_template="You are {{char}}.",
        greeting_template="Hi {{user}}, I am {{char}}.",
        global_default="User",
    )
    assert store.persist_session_if_needed(session.id)
    return session.id


def _status(app, session_id) -> str:
    return app.controller.run_state_for(session_id).status.value


def _trim_counts(app, session_id) -> list[int]:
    """The dropped count of each "Earlier messages were trimmed" note."""
    return [
        int(match.group(1))
        for row in app.store.messages_for_session(session_id)
        if (match := _TRIM_NOTE.fullmatch(row.content))
    ]


async def _send_until_refused(app, session_id) -> None:
    """Send long messages, answering an Ask hold with Send without compacting."""
    controller = app.controller
    for turn in range(30):
        await controller.submit_draft(f"Turn {turn}: {_LONG}", session_id=session_id)
        held = app.store.preparation_for_session(session_id)
        if (
            held is not None
            and held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
        ):
            await controller.send_without_compacting(held.preparation_id)
        if _status(app, session_id) != "completed":
            return
    raise AssertionError("the chat never outgrew the window")


def _assert_names_the_trim(app, session_id):
    """The paused send's run line and card name the trim; returns the pause."""
    paused = app.store.preparation_for_session(session_id)
    assert paused.pause_kind is ConsolePreparationPauseKind.TRACE_CALL
    dropped = _trim_counts(app, session_id)[-1]
    controller = app.controller
    assert controller.run_state_for(session_id).visible_copy == _RUN_COPY
    contact = controller.trace_call_provider_contact(paused.preparation_id)
    assert contact == TraceCallProviderContact("no", history_trimmed=dropped)
    _title, problem, impact = _trace_call_copy(
        trace_call_recovery_state(paused, provider_contact=contact)
    )
    assert problem == (
        "Problem: Earlier messages were left out to fit the model's context "
        f"window ({dropped} dropped), and trace capture cannot record a "
        "request that drops history it already recorded."
    )
    assert impact == (
        "Impact: The provider was not contacted. While Capture is on, later "
        "messages in this chat stop here too. Choose Send without capture for "
        "this one, or turn Capture off for this chat."
    )
    return paused


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "compaction"),
    [("plain_path", "off"), ("character", "off"), ("character", "ask")],
)
async def test_a_trimmed_history_is_refused_and_the_card_says_what_to_do(
    tmp_path, monkeypatch, shape, compaction
):
    # The premise: the fallback window, not a catalog or server window.
    assert resolve_context_window("llama_cpp", "qwen3.7-27b") == (
        ContextWindowResolution(32_000, "application fallback", False)
    )
    async with _console(
        tmp_path, monkeypatch, project=False, plain_path=shape == "plain_path"
    ) as app:
        session_id = _character_session(app) if shape == "character" else app.session.id
        if compaction == "off":
            app.store.set_session_context_policy_overrides(
                session_id,
                ConsoleContextPolicyOverrides(
                    compaction_mode=ContextCompactionMode.OFF
                ),
            )
        controller = app.controller

        await _send_until_refused(app, session_id)

        # The refusal: only the trimmed request stopped, at the trace card.
        assert app.reservation_errors == ["unsupported_surface_change"]
        assert len(_trim_counts(app, session_id)) == 1
        paused = _assert_names_the_trim(app, session_id)
        if compaction == "ask":
            # Reached on the default policy too. Its Send without capture
            # stops at the compaction threshold instead (a separate defect).
            controller.cancel_library_preparation(paused.preparation_id)
            return

        calls, sent = len(_calls(app)), len(app.sent)
        # Retry capture stops at the same card; the provider is not contacted.
        await controller.retry_library_preparation(paused.preparation_id)
        assert _status(app, session_id) == "blocked"
        assert controller.run_state_for(session_id).visible_copy == _RUN_COPY
        assert len(app.sent) == sent

        # Send without capture sends it, and records no call.
        await controller.send_without_capture(paused.preparation_id)
        assert _status(app, session_id) == "completed"
        assert (len(app.sent), len(_calls(app))) == (sent + 1, calls)

        # The next message is trimmed too, and stops at the same card.
        await controller.submit_draft(f"Next: {_LONG}", session_id=session_id)
        assert len(app.sent) == sent + 1
        _assert_names_the_trim(app, session_id)

        # With Capture off for this chat, later messages are sent.
        await controller.send_without_capture(
            app.store.preparation_for_session(session_id).preparation_id
        )
        app.store.replace_session_trace_privacy_override(
            session_id,
            capture_enabled=False,
            pii_redaction_enabled=None,
            expected_policy_revision=controller.capture_policy_snapshot(
                session_id
            ).policy_revision,
        )
        await controller.submit_draft("And now?", session_id=session_id)
        assert _status(app, session_id) == "completed"
        assert (len(app.sent), len(_calls(app))) == (sent + 3, calls)
