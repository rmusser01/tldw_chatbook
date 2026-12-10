"""Exercise the composer side question during a real Console send lifecycle."""

import asyncio
from dataclasses import replace

import pytest
from textual.widgets import Button, TextArea

from Tests.UI.library_quit_guard_support import _NotesProfile
from Tests.UI.test_console_native_chat_flow import (
    _build_console_send_test_app,
    _configure_native_ready_console,
    _select_llamacpp_console,
    _wait_for_text,
)
from Tests.UI.test_console_selection_end_to_end import _await_condition
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_library_destination import resolve_console_destination
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile


class ConcurrentGateway(ConsoleProviderGateway):
    def __init__(self):
        super().__init__()
        self.primary_started = asyncio.Event()
        self.finish_primary = asyncio.Event()
        self.calls = []

    async def resolve_for_send(self, selection):
        resolution = ConsoleProviderResolution(
            provider=selection.provider,
            base_url=selection.base_url or "http://127.0.0.1:9099",
            model=selection.explicit_model
            or selection.configured_model
            or "local-model",
            execution_key="llama_cpp",
            readiness_key="llama_cpp",
            ready=True,
        )
        return replace(
            resolution, resolved_destination=resolve_console_destination(resolution)
        )

    async def stream_chat(self, resolution, messages, **kwargs):
        if before_dispatch := kwargs.get("before_provider_dispatch"):
            await before_dispatch()
        self.calls.append(getattr(messages, "messages", messages))
        if len(self.calls) == 1:
            yield "The local option costs less."
            self.primary_started.set()
            await self.finish_primary.wait()
            yield " It also works offline."
        else:
            yield "The local option avoids a subscription."


@pytest.fixture
def notes_profile(tmp_path):
    profile = _NotesProfile(tmp_path)
    try:
        yield profile
    finally:
        profile.interop.close_all_user_connections()
        profile.db.close()


@pytest.mark.asyncio
async def test_side_question_during_main_reply_can_save_note_and_extend_existing_draft(
    notes_profile,
):
    gateway = ConcurrentGateway()
    app = _build_console_send_test_app()
    _configure_native_ready_console(app)
    app.notes_scope_service = notes_profile.scope_service
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)
    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _select_llamacpp_console(console)
        composer = console.query_one(ConsoleComposerBar)
        composer.load_draft("Compare subscription and local options")
        console.query_one("#console-send-message", Button).press()
        try:
            # Cold profile setup and the real SQLite commit precede the first delta.
            await asyncio.wait_for(gateway.primary_started.wait(), timeout=90)
            await _wait_for_text(console, pilot, "The local option costs less.")
            composer.load_draft("An existing follow-up")
            await pilot.click("#console-composer-menu")
            await _wait_for_selector(
                host.screen, pilot, "#console-composer-menu-side-question"
            )
            await pilot.click("#console-composer-menu-side-question")
            await pilot.pause()
            side = host.screen
            side.query_one(
                "#console-side-chat-prompt", TextArea
            ).text = "Why did you favor it?"
            await pilot.click("#console-side-chat-send")
            await _await_condition(lambda: len(gateway.calls) == 2)
            sent = str(gateway.calls[1])
            assert "Compare subscription and local options" in sent
            assert "The local option costs less." in sent
            assert "Why did you favor it?" in sent
            assert "An existing follow-up" not in sent
            keep = side.query_one("#console-side-chat-add-to-draft", Button)
            await _await_condition(
                lambda: keep.visible and keep.display and not keep.disabled
            )
            await pilot.click("#console-side-chat-create-note")
            await _await_condition(
                lambda: any(
                    "The local option avoids a subscription." in body
                    for _, body in notes_profile.rows()
                )
            )
            saved = [
                body
                for _, body in notes_profile.rows()
                if "avoids a subscription." in body
            ]
            assert len(saved) == 1
            body, provenance = saved[0].rsplit("\n\n— ", 1)
            assert body == "The local option avoids a subscription."
            assert provenance.startswith("Side question answer, ")
            assert host.screen is side
            assert composer.draft_text() == "An existing follow-up"
            await _await_condition(lambda: not keep.disabled)
            await pilot.click("#console-side-chat-add-to-draft")
            await _await_condition(
                lambda: "avoids a subscription" in composer.draft_text()
            )
            assert composer.draft_text().startswith("An existing follow-up")
            store = console._ensure_console_chat_store()
            gateway.finish_primary.set()
            await _await_condition(
                lambda: any(
                    "It also works offline." in row.content
                    for row in store.iter_read_only_messages_newest_first(
                        store.active_session_id
                    )
                )
            )
            assert host.screen is side
            await pilot.press("escape")
            await _wait_for_text(console, pilot, "It also works offline.")
            history = store.messages_for_session(store.active_session_id)
            assert all(
                "avoids a subscription" not in message.content for message in history
            )
            assert len(gateway.calls) == 2
        finally:
            gateway.finish_primary.set()
