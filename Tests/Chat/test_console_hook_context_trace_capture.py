"""A UserPromptSubmit hook's context while trace capture is on (TASK-33620.1.18.1.6).

Trace capture cannot yet own a turn whose provider request carries a hook's
provider-only context row: the first send was refused before the provider
("trace_turn_unavailable") and a later one would be too
("unsupported_surface_change"). Owner ruling (2026-11-26), "notice now, full
support next": while Capture is On the hook still runs and can still block,
but its context is withheld from the provider and a visible hook row says so;
with Capture Off the context is injected as before. Full support is
TASK-33620.1.18.1.9.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_project_instruction_traces import _project_console
from tldw_chatbook.Chat.console_trace_native_reader import ConsoleTraceNativeReader
from tldw_chatbook.Chat.message_metadata import MESSAGE_ORIGIN_HOOK

pytestmark = pytest.mark.bootstrap_profile

HOOK_CONTEXT = "HOOK_CONTEXT_42: the user's lucky number is 7."
NOTICE = "Hook context not sent: Capture is On. Turn Capture Off to send hook context."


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
async def test_capture_on_withholds_hook_context_with_a_notice(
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
            assert HOOK_CONTEXT not in str(payload), "hook context reached the provider"
            assert "Hello" in _sent(payload)
        assert _hook_rows(app) == [NOTICE]
        user = next(
            message
            for message in app.store.messages_for_session(app.session.id)
            if message.content == "Hello"
        )
        captures = ConsoleTraceNativeReader(app.db).read_calls(
            user.persisted_message_id
        )
        assert len(captures) == len(app.http_payloads)


async def test_capture_on_consecutive_sends_complete_without_hook_context(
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
        assert all(HOOK_CONTEXT not in str(payload) for payload in app.http_payloads)
        assert _hook_rows(app) == [NOTICE, NOTICE]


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
