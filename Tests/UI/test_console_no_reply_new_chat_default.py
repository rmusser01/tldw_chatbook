"""A 'no reply' model is still a working new-chat default (TASK-34100.5 review r2).

TASK-34100.5's review round r1 decided that 'Not ready · no reply' (the model's
last first reply never started) says the model was slow, not missing: Ctrl+N
and the switcher's Enter may still make it the default for new chats. Two
gates in front of those saves still read "can it send natively", so:

- G06-CR2-01: Chat settings' "Make default for new chats" stayed disabled
  under "Unavailable: …" for that model.
- G06-CR2-02: Switch model opened from the Get started card (or a list
  reopened from Settings) treated such a default as broken, so its pick
  would also replace the new-chat default.

Both now read ``ConsoleSettingsReadiness.accepts_new_chats``. A key the
provider rejected (401) or a model it could not find (404) is still refused.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from textual.widgets import Button, Static

from Tests.private_profile import private_profile_test

# Imported here, not in the test: its app modules read config as they load, and
# that is refused once a test has its own TLDW_CONFIG_PATH.
from Tests.UI.test_console_session_settings import ModalHarness
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    ConsoleSessionSettings,
    ConsoleSettingsContextEstimate,
)

@pytest.fixture
def _fresh_ledger():
    CONSOLE_SEND_OUTCOMES.clear()
    yield
    CONSOLE_SEND_OUTCOMES.clear()


@pytest.mark.parametrize(
    ("outcome", "refused"), [("no_reply", False), ("404", True)]
)
@pytest.mark.usefixtures("_fresh_ledger")
async def test_chat_settings_make_default_takes_a_no_reply_model(
    outcome, refused
) -> None:
    """G06-CR2-01, through the mounted Chat settings modal."""
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsModal,
    )

    if outcome == "no_reply":
        CONSOLE_SEND_OUTCOMES.record_no_reply("openai", "gpt-4o")
    else:
        CONSOLE_SEND_OUTCOMES.record_status("openai", "gpt-4o", "test-key", 404)
    app = ModalHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        await app.push_screen(
            ConsoleSettingsModal(
                settings=ConsoleSessionSettings(provider="openai", model="gpt-4o"),
                app_config=app.app_config,
                providers_models={"openai": ["gpt-4o"]},
                context_estimate=ConsoleSettingsContextEstimate(
                    10, 128_000, "10 / 128k"
                ),
                can_save=True,
            )
        )
        for _ in range(6):
            await pilot.pause()
        screen = app.screen
        readiness = screen._readiness_for_current_draft(screen._build_draft())
        make = screen.query_one("#console-settings-make-default", Button)
        apply = screen.query_one("#console-settings-save", Button)
        block = screen.query_one("#console-settings-new-chat-default-block", Static)
        block_text = str(block.render())
        block_shown = block.display

    # The modal read the recorded outcome (the precondition of both cases).
    assert readiness.blocker == (
        "no_reply_on_send" if outcome == "no_reply" else "model_unavailable"
    )
    assert make.disabled is refused
    assert block_shown is refused
    assert block_text.startswith("Unavailable: ") is refused
    # Neither outcome refuses the next send: Apply stays available.
    assert apply.disabled is False


@private_profile_test
async def test_the_cards_switcher_keeps_a_no_reply_default(request) -> None:
    """G06-CR2-02, through the Get started card's Switch model.

    New chats start on llama.cpp model-a, whose last first reply never
    started; this chat's own pair (Ollama, no model) needs setup, so the card
    blocks. The default still works, so the card's switcher applies the pick
    to this chat only, writing no configuration, as it does for a Ready
    default (``test_card_pick_applies_to_this_chat_only_while_a_new_chat_
    default_works``)."""
    from Tests.UI.test_console_setup_card_switcher import (
        CONSOLE_SETUP_MODAL_ACTION_ID,
        SAVED_LLAMA,
        _config_bytes,
        _console_app,
        _drain,
        _enter_key,
        _focused_action,
        _Harness,
        _pair,
        _scope,
        _switcher_ready,
        _until,
        _wait_for_selector,
    )
    from tldw_chatbook.UI.Console_Modules import model_switcher
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.Widgets.Console.console_setup_modal import ConsoleSetupModal

    app = _console_app(
        {
            "chat_defaults": {"provider": "llama_cpp", "model": "model-a"},
            "api_settings.llama_cpp": {"api_url": SAVED_LLAMA, "model": "model-a"},
            "api_settings.ollama": {"model": ""},
        },
        {"llama_cpp": ["model-a", "model-b"], "ollama": []},
    )
    harness = _Harness(app)
    async with harness.run_test(size=(211, 44)) as pilot:
        console = harness.screen
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-setup-modal")
        CONSOLE_SEND_OUTCOMES.record_no_reply("llama_cpp", "model-a")
        default = console._console_default_readiness("llama_cpp", "model-a")
        assert default.blocker == "no_reply_on_send"  # the precondition
        store = console._ensure_console_chat_store()
        session_id = store.active_session_id
        store.replace_session_settings(
            session_id,
            replace(
                store.session_settings(session_id),
                provider="ollama",
                model=None,
                source="user",
            ),
        )
        console._sync_console_transcript_guidance()
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        await _until(pilot, lambda: modal.is_blocking, "the Get started card")
        await _focused_action(harness, console, pilot, CONSOLE_SETUP_MODAL_ACTION_ID)
        assert model_switcher.has_working_new_chat_default(console)
        before = _config_bytes()

        await pilot.press("enter")
        switcher = await _switcher_ready(harness, pilot)
        assert _scope(switcher) == model_switcher.SCOPE_THIS_CHAT
        switcher.query_one("#console-popover-find").value = ""
        await pilot.pause()
        row = switcher.highlighted_row()
        assert (row.kind, row.provider, row.model) == ("pair", "llama_cpp", "model-a")
        assert _enter_key(switcher) == "Enter apply to this chat"
        await pilot.press("down", "enter")
        await _until(pilot, lambda: harness.screen is console, "the switcher to close")
        await _drain(app)
        await _until(pilot, lambda: not modal.is_blocking, "the card to unlock")

        assert _pair(console) == ("llama_cpp", "model-b")
        # The 'no reply' default was kept: nothing was written.
        assert _config_bytes() == before
