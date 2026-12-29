"""Chat settings' Max tokens for a reasoning model (TASK-47851, review round 1).

The review found that a chat set to 4,096 read as the provider table's 4,096
(the THIS_CHAT layer was decided by value), so the send carried 32,768 while
the field showed 4,096; and that an untouched field showed 4,096 while 32,768
was sent. The modal is mounted under the production stylesheets and driven
with real keys; Apply's draft is the one both surfaces submit.
"""

from __future__ import annotations

from dataclasses import replace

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
    """TASK-47850 review round 1: Chat settings' label for TASK-47850's alias."""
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


@pytest.mark.asyncio
async def test_chat_settings_and_the_send_read_one_server_for_llamafile():
    """PR #4333 review: the send resolved an endpoint only for llama.cpp, so a
    llamafile chat with no Endpoint of its own looked up no ``/props`` report
    while Chat settings read the configured URL's. The editor said "High (sent
    as xhigh)" and "auto · 8,192" for a send that carried high and 4,096."""
    from textual.widgets import Select

    from Tests.UI.test_console_settings_core_first import _modal
    from tldw_chatbook.Chat.console_chat_controller import (
        build_console_provider_selection_from_settings,
    )

    url = "http://127.0.0.1:8081"
    support.record_server_reasoning_caps(
        f"{url}/props",
        {"reasoning_effort_levels": ["low", "medium", "xhigh"]},
        16384,
        model="model-a",
    )
    app = _harness()
    app.app_config["api_settings"]["local_llamafile"] = {
        "api_url": f"{url}/v1/chat/completions",
        "max_tokens": 4096,
    }
    chat = _settings("local_llamafile", reasoning_effort="high", max_tokens=4096)
    assert chat.base_url is None  # the chat names no Endpoint of its own
    sent = build_console_provider_selection_from_settings(
        chat, app_config=app.app_config, workspace_context=None
    )
    modal = _modal(app, chat)
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)
        select = modal.query_one(f"#{field_control_id('reasoning_effort')}", Select)
        offered = select._options
        source = _row(modal, "source")

    assert (sent.reasoning_effort, sent.max_tokens) == ("xhigh", 8192)
    assert ("High (sent as xhigh)", "high") in offered
    assert source == "auto · 8,192"


@pytest.mark.asyncio
async def test_the_field_names_the_budget_a_known_window_bounds():
    """TASK-47851: the gateway holds an auto budget to the window the send uses
    (a saved Context window override, say), so the row says so too."""
    from tldw_chatbook.Chat.console_session_settings import (
        ConsoleSettingsContextEstimate,
    )

    app = _harness()
    estimate = ConsoleSettingsContextEstimate(
        10, 32768, "10 / 32k", token_limit_verified=True
    )
    modal = pick_modal(app, _settings(max_tokens=4096), context_estimate=estimate)
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)

        assert _row(modal, "source") == "auto · 16,384"


@pytest.mark.asyncio
async def test_chat_settings_reads_the_server_apply_stores(monkeypatch):
    """PR #4333 review round 3: with a llama.cpp override set, a chat with no
    Endpoint reaches the override, but Apply stores the field's configured URL
    (TASK-56389), and the applied chat sends there. The effort list and the Max
    tokens row read the override's server (round 2), so a level picked from its
    list was filtered by the other server at send. They read Apply's server."""
    from textual.widgets import Select

    override, configured = "http://127.0.0.1:9931", "http://127.0.0.1:8080"
    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", override)
    support.record_server_reasoning_caps(
        override,
        {"reasoning_effort_levels": ["low", "medium", "xhigh"]},
        16384,
        model="model-a",
    )
    support.record_server_reasoning_caps(
        configured,
        {"reasoning_effort_levels": ["low", "medium", "high"]},
        65536,
        model="model-a",
    )
    app = _harness()
    app.app_config["api_settings"]["llama_cpp"]["api_url"] = configured
    chat = replace(_settings(max_tokens=4096), base_url=None)  # names no Endpoint
    modal = pick_modal(app, chat)
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)
        select = modal.query_one(f"#{field_control_id('reasoning_effort')}", Select)
        offered = select._options
        source = _row(modal, "source")
        stored = _apply_draft(modal).settings.base_url

    assert stored == configured  # TASK-56389; the reads below follow it
    assert ("High", "high") in offered
    assert not any("sent as" in label for label, _value in offered)
    assert source == "auto · 32,768"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("typed", "stored", "high", "source"),
    [
        ("", None, ("High (sent as xhigh)", "high"), "auto · 8,192"),
        ("http://127.0.0.1:7070", "http://127.0.0.1:7070", None, "auto · 16,384"),
    ],
    ids=["cleared", "typed"],
)
async def test_an_edited_endpoint_is_the_server_chat_settings_reads(
    monkeypatch, typed, stored, high, source
):
    """PR #4333 review round 3: a cleared Endpoint is stored blank, so the send
    reads the override, while the rows read the configured URL; a typed one
    updated the Max tokens row but not the effort list. Both now read the
    server the field names, as Apply stores it."""
    from textual.widgets import Select

    override, configured = "http://127.0.0.1:9931", "http://127.0.0.1:8080"
    monkeypatch.setenv("TLDW_CONSOLE_LLAMA_CPP_BASE_URL", override)
    for url, levels, window in (
        (override, ["low", "medium", "xhigh"], 16384),
        (configured, ["low", "medium", "high"], 65536),
        ("http://127.0.0.1:7070", ["low", "medium"], 32768),
    ):
        support.record_server_reasoning_caps(
            url, {"reasoning_effort_levels": levels}, window, model="model-a"
        )
    app = _harness()
    app.app_config["api_settings"]["llama_cpp"]["api_url"] = configured
    modal = pick_modal(app, replace(_settings(max_tokens=4096), base_url=None))
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)
        field = modal.query_one("#console-settings-base-url", Input)
        field.focus()
        await pilot.press("end", *["backspace"] * len(field.value))
        field.insert_text_at_cursor(typed)
        await settle(pilot, app)
        select = modal.query_one(f"#{field_control_id('reasoning_effort')}", Select)
        offered = select._options
        shown = _row(modal, "source")
        draft = _apply_draft(modal).settings.base_url

    assert draft == stored
    if high:
        assert high in offered
    else:
        assert not any(value == "high" for _label, value in offered)
    assert shown == source


@pytest.mark.asyncio
async def test_an_unverified_window_bounds_the_named_budget_as_the_gateway_does():
    """PR #4333 review round 2: before the window is confirmed the gateway
    bounds the auto budget by it and applies the estimated cap; the row did not."""
    from tldw_chatbook.Chat.console_session_settings import (
        ConsoleSettingsContextEstimate,
    )

    app = _harness()
    estimate = ConsoleSettingsContextEstimate(
        10, 32768, "10 / 32k", token_limit_verified=False
    )
    modal = pick_modal(app, _settings(max_tokens=4096), context_estimate=estimate)
    async with app.run_test(size=(211, 44)) as pilot:
        await app.push_screen(modal)
        await settle(pilot, app)

        assert _row(modal, "source") == "auto · 15,729"
