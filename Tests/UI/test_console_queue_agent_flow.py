"""Choosing who gets a queued prompt, on the real Console screen (TASK-41286)."""

import asyncio

import pytest
from textual.widgets import Button, OptionList, Static

from Tests.UI.test_console_native_chat_flow import (
    _build_console_send_test_app,
    _ReadyResolutionGateway,
)
from Tests.UI.test_console_send_acknowledgement import ready_console
from Tests.UI.test_console_send_acknowledgement import until as _until
from Tests.UI.test_console_send_start_window import _settle_custody
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Agents.agent_models import AgentDefinition
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    ConsoleComposerMenuModal,
)
from tldw_chatbook.Widgets.Console.console_queue_agent_modal import (
    ConsoleQueueAgentModal,
)

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def until(predicate):
    await _until(predicate, timeout=60)


class _Gateway(_ReadyResolutionGateway):
    """Main's reply runs until the gate opens."""

    def __init__(self) -> None:
        self.started, self.gate = asyncio.Event(), asyncio.Event()

    async def stream_chat(self, resolution, messages, **kwargs):
        self.started.set()
        await self.gate.wait()
        yield "main reply"


def _strip(console) -> str:
    region = console.query_one("#console-prompt-queue")
    summary = region.query_one("#console-prompt-queue-summary", Static)
    return str(summary.content) if region.display else ""


@pytest.fixture
def console_app(monkeypatch):
    async def no_archive_refusal(_app, _conversation_id):
        return None  # The harness has no conversation service to ask.

    monkeypatch.setattr(
        "tldw_chatbook.Chat.conversation_archive_actions.conversation_send_refusal",
        no_archive_refusal,
    )
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    gateway = _Gateway()
    app.console_provider_gateway_factory = lambda: gateway
    return ConsoleHarness(app), gateway


async def _choose(host, pilot, console, *keys):
    console.query_one("#console-composer-menu", Button).press()
    await until(lambda: isinstance(host.screen, ConsoleComposerMenuModal))
    await until(lambda: host.screen.query("#console-composer-menu-queue-agent"))
    host.screen.query_one("#console-composer-menu-queue-agent", Button).press()
    await until(lambda: isinstance(host.screen, ConsoleQueueAgentModal))
    await until(lambda: host.screen.query(OptionList))
    await pilot.press(*keys)
    await until(lambda: host.screen is console)


async def test_the_chosen_agent_stays_with_its_chat_and_goes_with_the_prompt(console_app):
    host, gateway = console_app
    async with host.run_test(size=(160, 45)) as pilot:
        console, composer = await ready_console(host, pilot, gateway)
        controller = console._ensure_console_chat_controller()
        store, first = controller.store, controller.store.active_session_id
        queue = controller.prompt_queue_registry.snapshot

        def target(session_id):
            [session] = [item for item in store.sessions() if item.id == session_id]
            return session.queued_target_definition_id

        try:
            await pilot.press("enter")
            await until(gateway.started.is_set)
            definition_id = controller._agent_bridge._db.create_agent_definition(
                AgentDefinition(name="researcher", instructions="Read closely.")
            )
            await _choose(host, pilot, console, "down", "enter")
            await until(lambda: _strip(console) == "Next prompt goes to researcher")
            assert composer.has_focus_within

            # The choice belongs to this chat, and is still there on return.
            other = controller.new_session().id
            await console._prompt_queue._sync_ui()
            await until(lambda: _strip(console) == "")
            assert target(other) is None
            controller.switch_session(first)
            await console._prompt_queue._sync_ui()
            await until(lambda: _strip(console) == "Next prompt goes to researcher")

            composer.focus()
            composer.load_draft("read the report")
            await pilot.press("enter")
            await until(lambda: queue(first).total_count == 1)
            [entry] = queue(first).entries
            assert entry.target_definition_id == definition_id
            assert entry.target_display_name == "researcher"
            assert target(first) is None
        finally:
            gateway.gate.set()
            await _settle_custody(console)
