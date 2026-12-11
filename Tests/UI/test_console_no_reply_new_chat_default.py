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

import pytest
from textual.widgets import Button, Static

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
    from Tests.UI.test_console_session_settings import ModalHarness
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
