"""A UserPromptSubmit hook's context while trace capture is on.

TASK-33620.1.18.1.6 withheld the context while Capture was On, with a notice
in the hook row (owner ruling 2026-11-26, "notice now, full support next").
TASK-33620.1.18.1.9 is the full support: trace capture records the context as
its own ``hook_context`` component, so the context is sent with Capture On
and Off alike, and the notice is gone. These tests keep the controller-level
rules around it (blocking, Send without capture, the dispatch checkpoint) on
the run-hooks engine seam; ``test_console_hook_context_trace_component.py``
drives a real ``[[hooks.hook]]`` command hook.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_project_instruction_traces import _project_console
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK

pytestmark = pytest.mark.bootstrap_profile

HOOK_CONTEXT = "HOOK_CONTEXT_42: the user's lucky number is 7."


class ContextHooks:
    """The run-hooks engine seam the controller calls for UserPromptSubmit."""

    def __init__(self, *, blocked=False):
        self.blocked = blocked
        self.fired = []
        self.notifications = []

    async def fire_async(self, event, **kwargs):
        self.fired.append((event, kwargs.get("data", {}).get("prompt")))
        return SimpleNamespace(
            blocked=self.blocked,
            reason="policy",
            context="" if self.blocked else HOOK_CONTEXT,
        )

    def notify(self, event, **kwargs):
        self.notifications.append((event, kwargs))

    def __call__(self):
        return self


def _hook_rows(app):
    return [
        message.content
        for message in app.store.messages_for_session(app.session.id)
        if getattr(message.metadata, "origin", None) == MESSAGE_ORIGIN_HOOK
    ]


def _sent(payload):
    return [row.get("content") for row in payload["messages"]]


# The fixture's streamed reply never calls a tool, so a tool round is complete-only.
@pytest.mark.parametrize(
    ("response_mode", "tools"),
    [("complete", 0), ("complete", 1), ("stream", 0)],
    ids=["reply", "tool-round", "streamed"],
)
async def test_capture_on_sends_hook_context_and_captures_it(
    tmp_path, monkeypatch, response_mode, tools
):
    async with _project_console(
        tmp_path,
        monkeypatch,
        source_name="NOTES.md",  # no project instructions: the hook alone
        capture_enabled=True,
        tools=tools,
        response_mode=response_mode,
    ) as app:
        hooks = ContextHooks()
        app.controller._ensure_run_hooks = hooks
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)

        assert result.accepted
        assert hooks.fired == [("UserPromptSubmit", "Hello")], "the hook must still run"
        assert app.controller.run_state.status.value == "completed", (
            app.reservation_errors
        )
        assert len(app.http_payloads) == tools + 1
        for payload in app.http_payloads:
            sent = _sent(payload)
            assert sent.index(HOOK_CONTEXT) == sent.index("Hello") + 1
            assert "_chatbook_ephemeral_origin" not in str(payload)
        assert _hook_rows(app) == [HOOK_CONTEXT]
        user = next(
            message
            for message in app.store.messages_for_session(app.session.id)
            if message.content == "Hello"
        )
        captures = ConsoleTraceNativeReader(app.db).read_calls(
            user.persisted_message_id
        )
        assert len(captures) == len(app.http_payloads)


async def test_capture_on_consecutive_sends_each_send_their_hook_context(
    tmp_path, monkeypatch
):
    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        hooks = ContextHooks()
        app.controller._ensure_run_hooks = hooks
        for prompt in ("Hello", "Again"):
            result = await app.controller.submit_draft(
                prompt, session_id=app.session.id
            )
            assert result.accepted
            assert app.controller.run_state.status.value == "completed", (
                app.reservation_errors
            )
        assert [prompt for _event, prompt in hooks.fired] == ["Hello", "Again"]
        # Each request carries only its own turn's context (no replay).
        assert all(
            _sent(payload).count(HOOK_CONTEXT) == 1 for payload in app.http_payloads
        )
        assert _hook_rows(app) == [HOOK_CONTEXT, HOOK_CONTEXT]


async def test_capture_off_still_injects_hook_context(tmp_path, monkeypatch):
    async with _project_console(
        tmp_path, monkeypatch, source_name="NOTES.md", capture_enabled=False
    ) as app:
        hooks = ContextHooks()
        app.controller._ensure_run_hooks = hooks
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)

        assert result.accepted
        assert app.controller.run_state.status.value == "completed"
        sent = _sent(app.http_payloads[-1])
        assert sent.index(HOOK_CONTEXT) == sent.index("Hello") + 1
        assert "_chatbook_ephemeral_origin" not in str(app.http_payloads[-1])
        assert _hook_rows(app) == [HOOK_CONTEXT]


async def test_a_blocking_prompt_hook_still_blocks_under_capture(tmp_path, monkeypatch):
    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        hooks = ContextHooks(blocked=True)
        app.controller._ensure_run_hooks = hooks
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)

        assert not result.accepted
        assert result.visible_copy == "Blocked by hook: policy"
        assert hooks.fired == [("UserPromptSubmit", "Hello")]
        assert not app.http_payloads, "a blocked send reached the provider"


def _refuse_first_trace_reservation(monkeypatch):
    """Make the first Capture-On reservation fail, as a real trace pause does."""
    from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory

    original = ConsoleTraceBoundaryFactory.__call__
    calls = []

    def refuse_once(self, *args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise ValueError("trace_provenance_unavailable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ConsoleTraceBoundaryFactory, "__call__", refuse_once)
    return calls


async def test_send_without_capture_after_a_trace_pause_sends_the_same_context(
    tmp_path, monkeypatch
):
    """Send without capture after a trace pause sends the context the hook gave.

    The hook ran once, under Capture On; its context is already in the frozen
    request, so Send without capture sends that request, the hook row shows
    the context, and the checkpoint says Retry cannot rebuild it (the saved
    rows leave the context out). Under the withholding (TASK-33620.1.18.1.6)
    this kept the context out throughout; TASK-33620.1.18.1.9 sends it.
    """
    import json as _json

    calls = _refuse_first_trace_reservation(monkeypatch)
    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        hooks = ContextHooks()
        app.controller._ensure_run_hooks = hooks
        paused = await app.controller.submit_draft("Hello", session_id=app.session.id)
        assert calls and not app.http_payloads, "the trace pause did not happen"
        assert paused.preparation_id
        seen = []
        stream = app.gateway.stream_chat

        def observed(*args, **kwargs):
            row = (
                app.db.get_connection()
                .execute(
                    "SELECT reconstructability_json FROM console_dispatch_checkpoints"
                )
                .fetchone()
            )
            seen.append(_json.loads(row["reconstructability_json"]))
            return stream(*args, **kwargs)

        monkeypatch.setattr(app.gateway, "stream_chat", observed)

        resumed = await app.controller.send_without_capture(paused.preparation_id)

        assert resumed.accepted, resumed.visible_copy
        assert app.controller.run_state.status.value == "completed"
        assert len(hooks.fired) == 1, "the hook must not run twice"
        assert app.http_payloads, "Send without capture never reached the provider"
        sent = _sent(app.http_payloads[-1])
        assert sent.index(HOOK_CONTEXT) == sent.index("Hello") + 1
        assert _hook_rows(app) == [HOOK_CONTEXT]
        assert seen, "no dispatch checkpoint was observed"
        assert seen[-1]["evidence_reconstructable"] is False


async def test_send_without_capture_at_a_temporary_chat_stop_sends_the_context(
    tmp_path, monkeypatch
):
    """A temporary chat's capture stop comes before the hook, so nothing was withheld.

    Send without capture there runs the hook with capture off, which sends its
    context and shows it in the hook row, as the User Guide says.
    """
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        hooks = ContextHooks()
        app.controller._ensure_run_hooks = hooks
        temporary = app.store.create_session(
            ephemeral=True,
            settings=ConsoleSessionSettings(provider="llama_cpp", model="qwen3.7-27b"),
        )
        app.controller.set_next_trace_privacy(
            temporary.id,
            capture_enabled=True,
            pii_redaction_enabled=False,
            expected_policy_revision=app.controller.capture_policy_snapshot(
                temporary.id
            ).policy_revision,
        )
        paused = await app.controller.submit_draft("Hello", session_id=temporary.id)
        preparation = app.store.preparation_for_session(temporary.id)
        assert not paused.accepted and preparation is not None
        assert hooks.fired == [], "the stop comes before the hook"

        resumed = await app.controller.send_without_capture(preparation.preparation_id)

        assert resumed.accepted, resumed.visible_copy
        assert app.controller.run_state.status.value == "completed"
        assert len(hooks.fired) == 1
        sent = _sent(app.http_payloads[-1])
        assert sent.index(HOOK_CONTEXT) == sent.index("Hello") + 1
        rows = [
            message.content
            for message in app.store.messages_for_session(temporary.id)
            if getattr(message.metadata, "origin", None) == MESSAGE_ORIGIN_HOOK
        ]
        assert rows == [HOOK_CONTEXT]


@pytest.mark.parametrize("capture_enabled", [True, False], ids=["capture-on", "off"])
async def test_checkpoint_reconstructability_follows_the_injected_context(
    tmp_path, monkeypatch, capture_enabled
):
    import json as _json

    async with _project_console(
        tmp_path, monkeypatch, source_name="NOTES.md", capture_enabled=capture_enabled
    ) as app:
        app.controller._ensure_run_hooks = ContextHooks()
        seen = []
        stream = app.gateway.stream_chat

        def observed(*args, **kwargs):
            row = (
                app.db.get_connection()
                .execute(
                    "SELECT reconstructability_json FROM console_dispatch_checkpoints"
                )
                .fetchone()
            )
            seen.append(_json.loads(row["reconstructability_json"]))
            return stream(*args, **kwargs)

        monkeypatch.setattr(app.gateway, "stream_chat", observed)
        result = await app.controller.submit_draft("Hello", session_id=app.session.id)

        assert result.accepted
        assert app.controller.run_state.status.value == "completed"
        assert seen, "no dispatch checkpoint was observed"
        # The context rides the request in both modes, and Retry rebuilds
        # from the saved rows, which leave it out (TASK-33621.70's comparison).
        assert seen[0]["evidence_reconstructable"] is False


async def test_the_dispatching_mode_wins_over_a_capture_flip_during_the_hook(
    tmp_path, monkeypatch
):
    """Capture turned Off while the hook runs: this send still dispatches On."""
    async with _project_console(tmp_path, monkeypatch, source_name="NOTES.md") as app:
        controller = app.controller

        class FlippingHooks(ContextHooks):
            async def fire_async(self, event, **kwargs):
                controller.set_next_trace_privacy(
                    app.session.id,
                    capture_enabled=False,
                    pii_redaction_enabled=False,
                    expected_policy_revision=controller.capture_policy_snapshot(
                        app.session.id
                    ).policy_revision,
                )
                return await super().fire_async(event, **kwargs)

        controller._ensure_run_hooks = FlippingHooks()
        result = await controller.submit_draft("Hello", session_id=app.session.id)

        assert result.accepted
        assert controller.run_state.status.value == "completed", app.reservation_errors
        sent = _sent(app.http_payloads[-1])
        assert sent.index(HOOK_CONTEXT) == sent.index("Hello") + 1
        assert _hook_rows(app) == [HOOK_CONTEXT]
        user = next(
            message
            for message in app.store.messages_for_session(app.session.id)
            if message.content == "Hello"
        )
        assert ConsoleTraceNativeReader(app.db).read_calls(user.persisted_message_id), (
            "the send did not dispatch with Capture On"
        )
