"""Chat settings' Max tokens for a reasoning model (TASK-47851, A2 review round 1).

The review found that a chat set to 4,096 read as the provider table's 4,096
(the THIS_CHAT layer was decided by value), so the send carried 32,768 while
the field showed 4,096; and that an untouched field showed 4,096 while 32,768
was sent. The modal is mounted under the production stylesheets and driven
with real keys; Apply's draft is the one both surfaces submit.
"""

from __future__ import annotations

import pytest
from textual.widgets import Input, Static

from Tests.UI.test_console_settings_core_first import CoreFirstHarness, _settings
from Tests.UI.test_console_settings_model_change import pick_modal, settle
from tldw_chatbook.Chat import console_provider_support as support
from tldw_chatbook.Chat.console_settings_apply import (
    ConsoleSettingsAction,
    committed_explicit_fields,
)
from tldw_chatbook.Widgets.Console.console_settings_field_row import field_control_id

pytestmark = pytest.mark.bootstrap_profile

MAX_TOKENS = f"#{field_control_id('max_tokens')}"


@pytest.fixture(autouse=True)
def _reasoner(monkeypatch):
    monkeypatch.setattr(support, "_SERVER_REASONING", {}, raising=False)
    monkeypatch.setattr(support, "_REASONING_OBSERVED", set(), raising=False)
    support.note_reasoning_observed("llama_cpp", "model-a")


def _harness() -> CoreFirstHarness:
    app = CoreFirstHarness()
    app.app_config.pop("chat_defaults")  # Max tokens comes from the provider table
    app.app_config["api_settings"]["llama_cpp"]["max_tokens"] = 4096
    return app


def _row(modal, part: str) -> str:
    return str(modal.query_one(f"{MAX_TOKENS}-{part}", Static).content)


def _apply_draft(modal):
    return modal._submission_for_action(ConsoleSettingsAction.APPLY_TO_CHAT).draft


@pytest.mark.asyncio
async def test_an_inherited_max_tokens_names_what_the_send_carries():
    app = _harness()
    modal = pick_modal(app, _settings(max_tokens=4096))
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)

        assert modal.query_one(MAX_TOKENS, Input).value == "4096"
        assert _row(modal, "source") == "auto · 32,768"
        assert _row(modal, "help").startswith("Sends 32,768 for this reasoning model")
        assert committed_explicit_fields(_apply_draft(modal)) == ()


@pytest.mark.asyncio
async def test_a_typed_4096_is_the_chats_own():
    app = _harness()
    modal = pick_modal(app, _settings(max_tokens=4096))
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)
        field = modal.query_one(MAX_TOKENS, Input)
        field.focus()
        await pilot.press("end", *["backspace"] * 4, *"4096")
        await settle(pilot, app)

        assert _row(modal, "source") == "edited *"
        assert committed_explicit_fields(_apply_draft(modal)) == ("max_tokens",)


@pytest.mark.asyncio
async def test_a_chat_that_set_4096_reads_as_this_chat():
    app = _harness()
    modal = pick_modal(app, _settings(max_tokens=4096, explicit_fields=("max_tokens",)))
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)

        assert _row(modal, "source") == "this chat"
        assert committed_explicit_fields(_apply_draft(modal)) == ("max_tokens",)


@pytest.mark.asyncio
async def test_high_says_it_is_sent_as_xhigh_where_only_xhigh_is_listed():
    """A2 review round 1: Chat settings' label for TASK-47850's alias."""
    from textual.widgets import Select

    support.record_server_reasoning_caps(
        "http://127.0.0.1:9099",
        {"reasoning_effort_levels": ["low", "medium", "xhigh"]},
        model="model-a",
    )
    app = _harness()
    modal = pick_modal(app, _settings())
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)
        select = modal.query_one(f"#{field_control_id('reasoning_effort')}", Select)

        assert ("High (sent as xhigh)", "high") in select._options
        assert ("Medium", "medium") in select._options
