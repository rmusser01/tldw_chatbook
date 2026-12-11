"""'No reply' offers no model switch as its fix (TASK-34100.5 code review, item 3).

A model whose last first reply never started reads "Not ready · no reply".
Its readiness carried the 404's recovery, "Choose model", so the Chat settings
header's button and the empty chat's recovery button both pushed a model
switch. The common cause is a cold local load that answers quickly next time,
so the right move is to send again, and Console has no send-again recovery
action. The header's button now reads "Configure", as it does when Ready, and
the empty chat offers no recovery button; the line above it lists the options.
A missing model (404) keeps "Choose model".
"""

from __future__ import annotations

import pytest
from textual.widgets import Button

from Tests.private_profile import private_profile_test

pytestmark = pytest.mark.asyncio

_SAVED_LLAMA = "http://127.0.0.1:9099"


@pytest.mark.parametrize(
    ("outcome", "header", "empty_action"),
    [("no_reply", "Configure", None), ("404", "Choose model", "Choose model")],
)
@private_profile_test
async def test_no_reply_offers_no_model_switch_on_the_header_or_empty_chat(
    request, outcome, header, empty_action
) -> None:
    from Tests.UI.test_console_setup_card_switcher import (
        _console_app,
        _Harness,
        _until,
        _wait_for_selector,
    )
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app = _console_app(
        {
            "chat_defaults": {"provider": "llama_cpp", "model": "model-a"},
            "api_settings.llama_cpp": {"api_url": _SAVED_LLAMA, "model": "model-a"},
        },
        {"llama_cpp": ["model-a", "model-b"]},
    )
    harness = _Harness(app)
    async with harness.run_test(size=(211, 44)) as pilot:
        console = harness.screen
        assert isinstance(console, ChatScreen)
        await _wait_for_selector(console, pilot, "#console-settings-open")
        if outcome == "no_reply":
            CONSOLE_SEND_OUTCOMES.record_no_reply("llama_cpp", "model-a")
        else:
            CONSOLE_SEND_OUTCOMES.record_status("llama_cpp", "model-a", None, 404)
        _settings, readiness = console._active_console_settings_readiness()
        assert readiness.blocker == (  # the precondition
            "no_reply_on_send" if outcome == "no_reply" else "model_unavailable"
        )
        console._sync_console_settings_summary()
        console._sync_console_transcript_guidance()
        button = console.query_one("#console-settings-open", Button)
        await _until(
            pilot, lambda: str(button.label) == header, f"the header to read {header}"
        )
        await pilot.pause()
        actions = [
            str(action.label)
            for action in console.query("#console-empty-provider-action").results(
                Button
            )
        ]

    assert actions == ([] if empty_action is None else [empty_action])


# Re-review (2026-12-10, on e44ab66d13): Chat settings itself still treated
# 'no reply' like a 404. ``connection_blocked`` counts every recovery action
# outside its tuning set as a connection blocker, and ``send_again`` was not
# in it: the modal opened with Connection expanded and focus on the model's
# Change, from the header and from the recovery route alike. It now opens as
# it does for a ready model, collapsed, on the first tuning field.


@pytest.mark.parametrize("route", ["header", "ctrl+o", "recovery"])
@pytest.mark.parametrize(
    ("outcome", "collapsed", "focused"),
    [
        ("no_reply", True, "console-settings-temperature"),
        ("404", False, "console-settings-model-change"),
    ],
)
@private_profile_test
async def test_chat_settings_opens_on_tuning_for_no_reply_and_on_the_fix_for_404(
    request, route, outcome, collapsed, focused
) -> None:
    from textual.widgets import Collapsible

    from Tests.UI.test_console_setup_card_switcher import (
        _console_app,
        _Harness,
        _until,
        _wait_for_selector,
    )
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsModal,
    )

    app = _console_app(
        {
            "chat_defaults": {"provider": "llama_cpp", "model": "model-a"},
            "api_settings.llama_cpp": {"api_url": _SAVED_LLAMA, "model": "model-a"},
        },
        {"llama_cpp": ["model-a", "model-b"]},
    )
    harness = _Harness(app)
    async with harness.run_test(size=(211, 44)) as pilot:
        console = harness.screen
        await _wait_for_selector(console, pilot, "#console-settings-open")
        if outcome == "no_reply":
            CONSOLE_SEND_OUTCOMES.record_no_reply("llama_cpp", "model-a")
        else:
            CONSOLE_SEND_OUTCOMES.record_status("llama_cpp", "model-a", None, 404)
        console._sync_console_settings_summary()
        console._sync_console_transcript_guidance()
        await pilot.pause()
        if route == "header":
            # The Chat settings header's button (in the Inspector, collapsed at
            # this size): its own handler, with the real button.
            button = console.query_one("#console-settings-open", Button)
            await console.on_console_settings_open(Button.Pressed(button))
        elif route == "ctrl+o":
            await pilot.press("ctrl+o")
        else:
            await console._open_console_provider_recovery()
        await _until(
            pilot,
            lambda: isinstance(harness.screen, ConsoleSettingsModal),
            "Chat settings",
        )
        modal = harness.screen
        disclosure = modal.query_one(
            "#console-settings-connection-disclosure", Collapsible
        )
        await _until(
            pilot,
            lambda: getattr(harness.focused, "id", None) == focused,
            f"focus on #{focused}",
        )
        is_collapsed = disclosure.collapsed

    assert is_collapsed is collapsed


# Re-review (2026-12-10): the same check found the gate behind the message
# actions. ``_console_provider_blocker_copy`` treated every not-ready readiness
# but an active run as a provider setup gap, so after a timed-out first reply
# the message actions Retry/Resend, Regenerate, Continue and edit-resend were
# refused with "Model not ready: the model sent no reply to the last message",
# and the Inspector said "Send is blocked until setup is finished." -- for a
# model the next send goes to. On dev the readiness read Ready there and
# nothing was refused. 'No reply' is not a setup gap; a 404's refusal and rows
# are pre-existing (TASK-34100.70) and kept as the control.


@pytest.mark.parametrize(("outcome", "refused"), [("no_reply", False), ("404", True)])
@private_profile_test
async def test_no_reply_never_refuses_a_retry_or_reads_as_a_setup_block(
    request, outcome, refused
) -> None:
    from Tests.UI.test_console_setup_card_switcher import (
        _console_app,
        _Harness,
        _wait_for_selector,
    )
    from tldw_chatbook.Chat.console_session_settings import CONSOLE_SEND_OUTCOMES

    app = _console_app(
        {
            "chat_defaults": {"provider": "llama_cpp", "model": "model-a"},
            "api_settings.llama_cpp": {"api_url": _SAVED_LLAMA, "model": "model-a"},
        },
        {"llama_cpp": ["model-a", "model-b"]},
    )
    harness = _Harness(app)
    async with harness.run_test(size=(211, 44)) as pilot:
        console = harness.screen
        await _wait_for_selector(console, pilot, "#console-settings-open")
        if outcome == "no_reply":
            CONSOLE_SEND_OUTCOMES.record_no_reply("llama_cpp", "model-a")
        else:
            CONSOLE_SEND_OUTCOMES.record_status("llama_cpp", "model-a", None, 404)
        _settings, readiness = console._active_console_settings_readiness()
        assert readiness.refuses_turn is False  # neither refuses a send
        controller = console._ensure_console_chat_controller()
        # The gate Retry/Resend, Regenerate, Continue and edit-resend read.
        refusal = console._message._generation_refusal_copy(
            controller, controller.store.active_session_id
        )
        inspector = console._derive_console_inspector_state(None)
        labels = [row.label for row in inspector.rows]

    assert bool(refusal) is refused, refusal
    assert ("Blocked impact" in labels) is refused, labels
