"""TASK-49480: saving a setting while a reply runs must not stop the queue.

A running agent turn compared the whole config generation (and the identity of
``app.app_config``) with its capture. Any save moved both, so the turn's host
return was refused, its claim stayed held until restart, and the next queued
message stopped at "Start refused".
"""

from __future__ import annotations

import asyncio
import time

import pytest
from textual.widgets import Button

from Tests.Agents.test_agent_runtime import fence
from Tests.UI.test_console_native_chat_flow import (
    CapturingGateway,
    _build_console_send_test_app,
    _select_llamacpp_console,
)
from Tests.UI.test_console_send_admission_off_pump import _record_notices
from Tests.UI.test_console_send_without_mcp_store import _turn_on_agent_runtime
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.UI.Settings_Modules.settings_advanced_config import (
    AdvancedConfigSettings,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


class _HeldFirstReply(CapturingGateway):
    """Hold the first reply until the test releases it; it then calls a tool."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def stream_chat(self, resolution, messages, **kwargs):
        self.sent_messages.append(list(messages))
        if len(self.sent_messages) == 1:
            await self.release.wait()
            yield fence("get_current_datetime", {})
        else:
            yield "accepted"


async def _until(pilot, probe, what, seconds=60) -> None:
    deadline = time.monotonic() + seconds
    while not probe():
        if time.monotonic() > deadline:
            raise AssertionError(what() if callable(what) else what)
        await pilot.pause(0.05)


async def _save_advanced_config(app, old: str, new: str) -> None:
    """Save as Settings > Advanced Config does, adopting the loaded config."""
    model = AdvancedConfigSettings(
        lambda: None, lambda loaded: setattr(app, "app_config", loaded)
    )
    await model.inspect_current()
    assert old in model.state.text, model.state.text
    model.edit(model.state.text.replace(old, new, 1))
    await model.validate()
    await model.save()
    assert model.result.startswith("Saved"), model.result


@pytest.mark.parametrize(
    "line",
    ["agent_runtime = true\nunrelated_probe = true", "agent_runtime = false"],
    ids=["unrelated", "agent_runtime_off"],
)
async def test_a_queued_message_sends_after_a_setting_is_saved_mid_reply(
    monkeypatch, line
):
    gateway = _HeldFirstReply()
    app = _build_console_send_test_app()
    # Starting a queued turn reads the conversation's archive state through it.
    app.local_chat_conversation_service = ChatConversationService(app.chachanotes_db)
    sources = _turn_on_agent_runtime(app, monkeypatch)
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        notices = _record_notices(console)
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        controller = console._ensure_console_chat_controller()
        session_id = controller.store.ensure_session().id

        def queue():
            return controller.prompt_queue_registry.snapshot(session_id)

        try:
            composer.load_draft("first")
            console.query_one("#console-send-message", Button).press()
            await _until(
                pilot, lambda: gateway.sent_messages, lambda: f"no send: {notices}"
            )
            assert len(sources) == 1  # the agent runtime really runs this turn
            composer.load_draft("second")
            console.query_one("#console-send-message", Button).press()
            await _until(
                pilot, lambda: queue().entries, lambda: f"not queued: {notices}"
            )
            (turn,) = controller._hooks_v2_runtime._ordinary_turns
            assert turn.raw_projection is not None  # it offers the raw shell
            await _save_advanced_config(app, "agent_runtime = true", line)
        finally:
            gateway.release.set()
        await _until(
            pilot,
            lambda: len(gateway.sent_messages) == 3,
            lambda: f"queued message not sent: {queue()} {notices}",
        )
        await _until(pilot, lambda: not queue().entries, lambda: str(queue()))
        run_log = "".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in sources[0].root.rglob("*")
            if path.is_file()
        )

    # The running turn could still use a tool and record its run after the save.
    tool_result = str(gateway.sent_messages[1][-1]["content"])
    assert "get_current_datetime" in tool_result and "timezone" in tool_result, tool_result
    assert "tool_result" in run_log and "timezone" in run_log, run_log
    assert gateway.sent_messages[2][-1]["content"] == "second"
