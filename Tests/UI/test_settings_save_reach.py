"""Settings ▸ Providers & Models says who a save reaches (TASK-33007.4).

ADR-095 as amended 2026-09-26 (D1): a saved default reaches new chats and an
open chat nobody has used yet; a chat with messages or edits keeps its own
pair and switches in Console with Alt+M. The card's Applies-to row names the
open Console chat and the pair it will use; the Inspector says the same in
blocks (Applies to, Next new chat will use, the focused field, Key), and keeps
config keys in one closed "config key" disclosure.

The last test runs the whole app on a private profile: a live Console store,
the real Settings save writer, and Ctrl+T in Console.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.widgets import Collapsible, Input, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import _active_destination_screen, _static_text
from Tests.UI.test_screen_navigation import _build_test_app
from Tests.UI.test_settings_category_sweep import (
    _click_settings_category,
    _settle_settings,
)
from Tests.UI.test_settings_connect_rows import _pick_model
from Tests.UI.test_settings_narrow_layout import _region_rows, _SettingsCssHarness
from tldw_chatbook.Chat.console_session_settings import blank_console_session_settings
from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

_SIZE = (211, 44)
#: The helper's 2 s default is under one Settings or Console mount on a CI
#: runner (#3057's UI lane timed out with the awaited row already painted).
_MOUNT_TIMEOUT = 30.0
_FAKE_KEY = "sk-proj-abcdefghijklmnop1234"
#: Rewritten on purpose (TASK-33007 capture fix 4): the row is one line with
#: a dated model id, so "(Ctrl+T, temporary, workspace)" moved to the
#: Inspector's New chats row.
_NEW_CHATS = "new chats;"
PROVIDERS_MODELS = SettingsCategoryId.PROVIDERS_MODELS


def _app():
    app = _build_test_app()
    app.app_config["chat_defaults"] = {
        "provider": "openai",
        "model": "gpt-4o",
        "temperature": 0.4,
        "max_tokens": 2048,
    }
    app.app_config["api_settings"] = {"openai": {"api_key": _FAKE_KEY}}
    app.providers_models = {"OpenAI": ["gpt-4o", "gpt-4.1"]}
    return app


async def _open_providers(host, pilot):
    await _settle_settings(pilot)
    await _click_settings_category(pilot, "providers-models")
    await host.workers.wait_for_complete()
    await pilot.pause()
    return _active_destination_screen(host)


def _text(screen, selector: str) -> str:
    return _static_text(screen.query_one(selector, Static))


async def _wait_until(pilot, predicate, what: str, *, attempts: int = 250) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _inspector_sections(screen) -> list[str]:
    body = screen.query_one("#settings-impact-pane-body")
    return [
        _static_text(widget)
        for widget in body.query(".destination-section")
        if widget.display
    ]


@pytest.mark.asyncio
@private_profile_test
async def test_applies_to_row_sits_under_the_default_model_and_says_no_chat_is_open(
    request,
):
    """AC#1: directly under Default model; with no Console chat, it says so."""
    host = _SettingsCssHarness(_app(), "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open_providers(host, pilot)
        model_row = screen.query_one("#settings-model-row")
        applies_row = screen.query_one("#settings-model-applies-row")

        assert applies_row.region.y == model_row.region.bottom
        assert applies_row.region.height == 1
        assert _static_text(applies_row.query_one(".settings-input-label")) == (
            "Applies to"
        )
        assert _text(screen, "#settings-model-applies-to") == (
            f"{_NEW_CHATS} no Console chat is open."
        )


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("size", [_SIZE, (235, 52)], ids=["211x44", "235x52"])
async def test_applies_to_is_one_row_with_a_dated_model_id(request, size):
    """Capture 03 (fix 4): with a dated model id the row wrapped to two lines
    at both sizes. It says the same in one row."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    app = _app()
    app.app_config["chat_defaults"]["model"] = "o4-mini-2025-04-16"
    store = ConsoleChatStore()
    store.create_session(title="Chat 1")
    app.console_runtime.set_chat_store(store)
    host = _SettingsCssHarness(app, "settings")
    async with host.run_test(size=size) as pilot:
        screen = await _open_providers(host, pilot)
        row = screen.query_one("#settings-model-applies-row")
        text = (
            f"{_NEW_CHATS} open chat “Chat 1” is unused and will use "
            "OpenAI · o4-mini-2025-04-16."
        )

        assert _text(screen, "#settings-model-applies-to") == text
        assert row.region.height == 1
        assert text in _region_rows(screen, row)[0]


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("size", [_SIZE, (235, 52)], ids=["211x44", "235x52"])
async def test_a_row_too_long_for_one_line_breaks_before_the_pair(request, size):
    """AC#1, capture 03 (fix 4): the pair is the point of the row. A long
    title gives way to it, and a row still too long for one line breaks
    before the pair, never inside it ("Anthropic" ending one line and
    "· claude-sonnet-4-5." starting the next). Textual wraps at a no-break
    space too, so the row has to choose the break itself."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    app = _app()
    store = ConsoleChatStore()
    own = ConsoleSessionSettings(
        provider="openrouter",
        model="meta-llama/llama-3.1-405b-instruct:free-preview-2025-07-23",
    )
    session = store.create_session(
        title="Refactor the settings screen into region modules",
        settings=own,
        canonical_settings_baseline=own,
    )
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    app.console_runtime.set_chat_store(store)
    host = _SettingsCssHarness(app, "settings")
    async with host.run_test(size=size) as pilot:
        screen = await _open_providers(host, pilot)
        pair = "OpenRouter · meta-llama/llama-3.1-405b-instruct:free-preview-2025-07-23"
        assert _text(screen, "#settings-model-applies-to") == (
            f"{_NEW_CHATS} open chat “Refactor the settings s…” keeps {pair}."
        )
        row = screen.query_one("#settings-model-applies-row")
        painted = [line.strip() for line in _region_rows(screen, row)]

        assert row.region.height == 2, painted
        assert painted[0].endswith("“Refactor the settings s…” keeps"), painted
        assert painted[1].startswith(f"{pair}."), painted


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    ("generation", "message", "says"),
    [
        pytest.param(
            1,
            False,
            # Review of PR #3057 (R1 #28), rewritten on purpose: the row
            # said two things the chat lacks and not what it will use.
            "does not take this default, so it has no model.",
            id="before-make-default",
        ),
        pytest.param(
            0,
            True,
            "has no settings of its own and will use {pair}.",
            id="with-messages",
        ),
        pytest.param(0, False, "is unused and will use {pair}.", id="unused"),
    ],
)
async def test_an_open_chat_with_no_settings_of_its_own_is_described_not_crashed(
    request, generation, message, says
):
    """Final review finding 1: the store admits a chat with no settings
    snapshot (``create_session`` and an agent-created chat default to none).
    Once a Console "Make default" has run, rendering the Applies-to row for
    one raised AttributeError at card compose and on every keystroke; and one
    with messages must never read "unused"."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    app = _app()
    store = ConsoleChatStore()
    session = store.create_session(title="Old chat")
    assert session.settings is None
    if message:
        store.append_message(session.id, role=ConsoleMessageRole.USER, content="hi")
    app.console_runtime.set_chat_store(store)
    app.console_new_chat_default_generation = generation
    host = _SettingsCssHarness(app, "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open_providers(host, pilot)
        chat = f"{_NEW_CHATS} open chat “Old chat” "

        assert _text(screen, "#settings-model-applies-to") == chat + says.format(
            pair="OpenAI · gpt-4o"
        )

        # Choosing another model re-says the row.
        await _pick_model(pilot, screen, "gpt-4.1")
        assert _text(screen, "#settings-model-applies-to") == chat + says.format(
            pair="OpenAI · gpt-4.1"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_inspector_leads_with_reach_then_the_next_new_chat_then_the_field(
    request,
):
    """AC#2, AC#3: Applies to, Next new chat will use, the focused field, Key
    (spec mock (c) order); the next chat reads saved config, and a dirty form
    says its edits apply only after save."""
    app = _app()
    host = _SettingsCssHarness(app, "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open_providers(host, pilot)

        assert _inspector_sections(screen)[:4] == [
            "Applies to",
            "Next new chat will use",
            "Focused field guide",
            "Key",
        ]
        assert [
            _text(screen, f"#settings-provider-applies-{row}")
            for row in ("new", "unused", "work", "switch")
        ] == [
            "New chats: yes (Ctrl+T, temporary, workspace)",
            "Unused open chats: follow the saved default",
            "Chats with work: keep their own; switch there with Alt+M",
            "Model defaults: chats that switch to this model pick them up",
        ]

        saved = blank_console_session_settings(app.app_config)
        assert (saved.model, saved.temperature, saved.max_tokens) == (
            "gpt-4o",
            0.4,
            2048,
        )
        assert _text(screen, "#settings-provider-next-chat-pair") == "OpenAI · gpt-4o"
        assert _text(screen, "#settings-provider-next-chat-values") == (
            "T 0.4 · max 2048 · stream On"
        )
        note = screen.query_one("#settings-provider-next-chat-note", Static)
        assert note.display is False

        await _pick_model(pilot, screen, "gpt-4.1")

        assert screen._category_has_unsaved_changes(PROVIDERS_MODELS)
        assert note.display is True
        # Capture finding 1, rewritten on purpose: a wrapped note left a lone
        # "(s)." at the Inspector's top, under the focus scroll's pin of the
        # field guide. Capture round 2 (findings 1, 2, 7), rewritten on
        # purpose again: the Inspector now stops on a heading, so the note
        # may wrap, whole and in view, and it names the unsaved field.
        await pilot.pause()
        assert _static_text(note) == (
            "Unsaved: Model. Edits apply only after save (s)."
        )
        view = screen.query_one("#settings-impact-pane-body").scrollable_content_region
        assert view.y <= note.region.y and note.region.bottom <= view.bottom
        # The next new chat still gets the saved pair until s is pressed.
        assert _text(screen, "#settings-provider-next-chat-pair") == "OpenAI · gpt-4o"


@pytest.mark.asyncio
@private_profile_test
async def test_focused_field_shows_help_and_range_and_its_key_only_when_opened(
    request,
):
    """AC#4, AC#5: the guide shows help and range; the config key -- and the
    catalog, key-policy, manual-entry, sampling-route and endpoint-key facts
    the card no longer prints -- sit in one closed disclosure, which keeps
    naming the focused field's key when it is opened."""
    host = _SettingsCssHarness(_app(), "settings")
    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open_providers(host, pilot)
        card = screen.query_one("#settings-providers-models-card")
        for gone in (
            "#settings-provider-catalog",
            "#settings-provider-catalog-policy",
            "#settings-provider-manual-entry-policy",
            "#settings-provider-sampling-route",
            "#settings-provider-endpoint-key",
        ):
            assert not card.query(gone), gone

        screen.query_one("#settings-provider-endpoint-value", Input).focus()
        await pilot.pause()

        guide = [
            _text(screen, f"#settings-provider-field-guide-{index}")
            for index in range(4)
        ]
        assert guide[0] == "Focused setting: Endpoint"
        assert guide[1] == "Purpose: Server address the requests go to."
        assert guide[3].startswith("Validation: an http:// or https:// address")
        assert not screen.query("#settings-provider-field-guide-4")
        assert not any(row.startswith("Saved as") for row in guide)

        disclosure = screen.query_one("#settings-provider-config-key", Collapsible)
        assert disclosure.collapsed is True
        assert str(disclosure.title) == "config key"
        assert disclosure.region.height == 1
        # Capture finding 18: the Inspector's open rows print no config key.
        # Its "Owns" list printed eight, each split at a dot over two lines
        # ("api_settings.<provider>." / "endpoint"); every field's key is in
        # this disclosure ("Saved as") once the field has focus.
        body = screen.query_one("#settings-impact-pane-body")
        shown = [
            _static_text(row)
            for row in body.query(Static)
            if disclosure not in row.ancestors
        ]
        keyed = [
            row for row in shown if "api_settings." in row or "chat_defaults." in row
        ]
        assert keyed == [], keyed
        inside = [
            "".join(_text(screen, selector).split())
            for selector in (
                "#settings-provider-config-key-saved-as",
                "#settings-provider-endpoint-key",
                "#settings-provider-catalog",
                "#settings-provider-catalog-policy",
                "#settings-provider-manual-entry-policy",
                "#settings-provider-sampling-route",
            )
        ]
        assert inside[0] == "Savedas:api_settings.openai.api_base_url"
        assert inside[1] == "Endpointkey:api_settings.openai.api_base_url"
        assert inside[2].startswith("Providercatalog")
        for selector in (
            "#settings-provider-config-key-saved-as",
            "#settings-provider-catalog",
        ):
            assert disclosure in screen.query_one(selector).ancestors

        screen.query_one("#settings-impact-pane-body").scroll_to_widget(
            disclosure, animate=False
        )
        await pilot.pause()
        await pilot.click("#settings-provider-config-key CollapsibleTitle")
        await _wait_until(pilot, lambda: not disclosure.collapsed, "the disclosure")

        assert pilot.app.focused.parent is disclosure
        assert "".join(
            _text(screen, "#settings-provider-config-key-saved-as").split()
        ) == ("Savedas:api_settings.openai.api_base_url")
        assert _text(screen, "#settings-provider-field-guide-0") == (
            "Focused setting: Endpoint"
        )


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("work", ["untouched", "message"])
async def test_saving_default_b_states_its_reach_and_a_new_chat_takes_it(
    request, monkeypatch, work
):
    """AC#7: the whole app on a private profile -- a live Console store whose
    active chat is on provider A, the real Settings save writer, and Ctrl+T
    in Console. The Applies-to row must say what the Console then does."""
    from tldw_chatbook import config as config_module
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.provider_readiness import provider_config_key
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import SettingsConfigAdapter
    from Tests.UI.test_console_session_settings import (
        _build_live_config_test_app,
        _wait_for_screen,
    )
    from Tests.UI.test_destination_shells import _wait_for_selector

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    adapter = SettingsConfigAdapter()
    for section, values in (
        ("splash_screen", {"enabled": False}),
        ("first_run", {"setup_completed": True}),
        ("chat_defaults", {"provider": "llama_cpp", "model": "model-a"}),
        ("api_settings.llama_cpp", {"api_url": "http://127.0.0.1:9099"}),
        ("api_settings.openai", {"api_key": _FAKE_KEY}),
    ):
        assert adapter.save_values(section, values), section
    config_module.load_settings(force_reload=True)
    app = _build_live_config_test_app()

    async with app.run_test(size=_SIZE) as pilot:
        app.providers_models = {"OpenAI": ["gpt-4.1"], "llama_cpp": ["model-a"]}
        app.post_message(NavigateToScreen("chat"))
        console = await _wait_for_screen(app, pilot, "ChatScreen")
        await _wait_for_selector(
            console, pilot, "#console-settings-summary", timeout=_MOUNT_TIMEOUT
        )
        store = console._ensure_console_chat_store()
        chat_id = store.active_session_id
        chat = console._session._ensure_active_console_session_settings()
        assert (provider_config_key(chat.provider), chat.model) == (
            "llama_cpp",
            "model-a",
        )
        title = next(s.title for s in store.sessions() if s.id == chat_id)
        if work == "message":
            store.append_message(
                chat_id, role=ConsoleMessageRole.USER, content="Keep my settings."
            )

        app.post_message(NavigateToScreen("settings", {"category": PROVIDERS_MODELS}))
        screen = await _wait_for_screen(app, pilot, "SettingsScreen")
        await _wait_for_selector(
            screen, pilot, "#settings-model-applies-to", timeout=_MOUNT_TIMEOUT
        )
        await pilot.pause()
        keeps = f"{_NEW_CHATS} open chat “{title}” keeps llama.cpp · model-a."
        if work == "untouched":
            assert _text(screen, "#settings-model-applies-to") == (
                f"{_NEW_CHATS} open chat “{title}” is unused and will use "
                "llama.cpp · model-a."
            )
        else:
            assert _text(screen, "#settings-model-applies-to") == keeps

        screen.query_one("#settings-provider-value", Select).value = "openai"
        await pilot.pause()
        field = screen.query_one(
            "#settings-model-picker #model-search-picker-input", Input
        )
        field.focus()
        await pilot.pause()
        await pilot.press(*"gpt-4.1", "enter")
        await _wait_until(
            pilot,
            lambda: screen.query_one("#settings-model-value", Input).value == "gpt-4.1",
            "the picker to stage gpt-4.1",
        )
        screen.set_focus(None)
        await pilot.pause()
        await pilot.press("s")
        await _wait_until(
            pilot,
            lambda: not screen._category_has_unsaved_changes(PROVIDERS_MODELS),
            "the save to finish",
        )
        await pilot.pause()
        saved = config_module.load_settings(force_reload=True)["chat_defaults"]
        assert (saved["provider"], saved["model"]) == ("openai", "gpt-4.1")

        if work == "untouched":
            assert _text(screen, "#settings-model-applies-to") == (
                f"{_NEW_CHATS} open chat “{title}” is unused and will use "
                "OpenAI · gpt-4.1."
            )
        else:
            assert _text(screen, "#settings-model-applies-to") == keeps
        assert _text(screen, "#settings-provider-next-chat-pair") == (
            "OpenAI · gpt-4.1"
        )

        app.post_message(NavigateToScreen("chat"))
        console = await _wait_for_screen(app, pilot, "ChatScreen")
        await _wait_for_selector(
            console, pilot, "#console-settings-summary", timeout=_MOUNT_TIMEOUT
        )
        store = console._ensure_console_chat_store()
        assert store.active_session_id == chat_id
        held = console._session._ensure_active_console_session_settings()
        expected_held = (
            ("openai", "gpt-4.1") if work == "untouched" else ("llama_cpp", "model-a")
        )
        assert (provider_config_key(held.provider), held.model) == expected_held

        await pilot.press("ctrl+t")
        await _wait_until(
            pilot,
            lambda: store.active_session_id not in (None, chat_id),
            "Ctrl+T to open a new chat",
        )
        new_chat = store.session_settings(store.active_session_id)
        assert (provider_config_key(new_chat.provider), new_chat.model) == (
            "openai",
            "gpt-4.1",
        )


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    "elsewhere",
    [None, "settings", "context", "discovery", "discovery-away-back"],
    ids=[
        "own-save", "settings-elsewhere", "context-elsewhere", "during-discovery",
        "during-retry-away-and-back",
    ],
)
async def test_a_blank_chats_settings_draft_survives_its_own_credential_save(
    request, monkeypatch, elsewhere
):
    """TASK-36534: the whole app on a private profile and the real router. A
    blank chat's Chat settings picks a keyless provider's model and edits
    Temperature; Configure credential's own Settings save makes that model the
    default, which the blank chat takes (D1). Return reopens the draft intact.
    A change made elsewhere meanwhile to the same chat's settings is refused,
    a Context view edit too: it leaves the chat unused, so D1 still moves it."""
    from dataclasses import replace

    from Tests.UI.test_console_session_settings import (
        _build_live_config_test_app,
        _wait_for_screen,
    )
    from Tests.UI.test_destination_shells import _wait_for_selector
    from tldw_chatbook import config as config_module
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
        ContextCompactionMode,
    )
    from tldw_chatbook.Chat.provider_readiness import provider_config_key
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Screens.settings_config_adapter import SettingsConfigAdapter
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsModal,
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    adapter = SettingsConfigAdapter()
    for section, values in (
        ("splash_screen", {"enabled": False}),
        ("first_run", {"setup_completed": True}),
        ("chat_defaults", {"provider": "openai", "model": "gpt-4o-mini"}),
    ):
        assert adapter.save_values(section, values), section
    config_module.load_settings(force_reload=True)
    app = _build_live_config_test_app()

    async with app.run_test(size=_SIZE) as pilot:
        app.providers_models = {"OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-4.1"]}
        app.post_message(NavigateToScreen("chat"))
        console = await _wait_for_screen(app, pilot, "ChatScreen")
        await _wait_for_selector(
            console, pilot, "#console-settings-summary", timeout=_MOUNT_TIMEOUT
        )
        store = console._ensure_console_chat_store()
        chat_id = store.active_session_id
        # An earlier save the blank chat already took (D1), as first-run
        # setup's would be: the handoff starts after that convergence.
        assert adapter.save_values("chat_defaults", {"model": "gpt-4o"})
        blank = console._session._ensure_active_console_session_settings()
        assert (provider_config_key(blank.provider), blank.model) == (
            "openai",
            "gpt-4o",
        )
        assert await console._open_console_settings() is True
        await _wait_until(
            pilot, lambda: isinstance(app.screen, ConsoleSettingsModal), "Chat settings"
        )
        first = app.screen
        await _wait_until(
            pilot,
            lambda: getattr(first, "_unsaved_baseline", None) is not None,
            "Chat settings to settle",
        )
        first._model_picked(("openai", "gpt-4.1"))  # pick mode's result
        await pilot.pause()
        temperature = first.query_one("#console-settings-temperature", Input)
        temperature.focus()
        temperature.value = "0.9"
        await pilot.pause()
        labels = first._unsaved_field_labels()
        assert set(labels) == {"Model", "Temperature"}
        await pilot.click("#console-settings-configure-credential")

        settings = await _wait_for_screen(app, pilot, "SettingsScreen")
        await _wait_for_selector(
            settings, pilot, "#settings-provider-api-key", timeout=_MOUNT_TIMEOUT
        )
        # Before the save, so the save's convergence comes after the edit.
        if elsewhere == "settings":  # the same chat, edited in another view
            store.replace_session_settings(chat_id, replace(blank, temperature=0.2))
        elif elsewhere == "context":
            store.set_session_context_policy_overrides(
                chat_id,
                ConsoleContextPolicyOverrides(
                    compaction_mode=ContextCompactionMode.ASK
                ),
            )
        settings.query_one("#settings-provider-api-key", Input).value = _FAKE_KEY
        await pilot.pause()
        settings.action_settings_save_category(allow_text_entry_focus=True)
        await _wait_until(
            pilot,
            lambda: settings.query_one("#settings-provider-return").has_focus,
            "the save to offer Return",
        )
        saved = config_module.load_settings(force_reload=True)["chat_defaults"]
        assert (saved["provider"], saved["model"]) == ("openai", "gpt-4.1")
        attempts: list[bool] = []
        if elsewhere in ("discovery", "discovery-away-back"):
            away = store.create_session(activate=False) if elsewhere == "discovery-away-back" else None
            retry_target = None
            discover = console._providers_models_for_console_settings
            reopen = console._reopen_suspended_console_settings
            consume = console._consume_pending_conversation_settings_return
            set_timer = console.set_timer
            resume_fired = asyncio.Event()
            resume_overlapped = False
            retained_draft = console._suspended_conversation_settings

            def observe_resume_timer(delay, callback=None, **kwargs):
                if (
                    callback != consume
                    or delay != console.CONSUMER_SETTLE_HEDGE_SECONDS
                ):
                    return set_timer(delay, callback, **kwargs)

                def observe_consume():
                    nonlocal resume_overlapped
                    target = console._pending_conversation_settings_return_target
                    claim = console._pending_conversation_settings_return_claim
                    resume_overlapped = (
                        console._conversation_settings_return_restore_in_progress
                        and target is not None
                        and claim is not None
                        and claim.revision == target.return_revision
                    )
                    consume()
                    resume_fired.set()

                return set_timer(delay, observe_consume, **kwargs)

            async def discovering(*args, **kwargs):
                nonlocal retry_target
                if not attempts:
                    assert adapter.save_values("chat_defaults", {"max_tokens": 1234})
                    console._session._ensure_active_console_session_settings()
                    result = await discover(*args, **kwargs)
                    await resume_fired.wait()
                    return result
                result = await discover(*args, **kwargs)
                if away is not None and len(attempts) == 1:
                    retry_target = console._pending_conversation_settings_return_target
                    before_selection = store.active_session_epoch()
                    store.switch_session(away.id)
                    store.switch_session(chat_id)
                    assert store.active_session_epoch() == before_selection + 2
                return result

            monkeypatch.setattr(console, "set_timer", observe_resume_timer)

            async def recording(*args, **kwargs):
                attempts.append(await reopen(*args, **kwargs))
                return attempts[-1]

            monkeypatch.setattr(
                console, "_providers_models_for_console_settings", discovering
            )
            monkeypatch.setattr(
                console, "_reopen_suspended_console_settings", recording
            )
        settings.query_one("#settings-provider-return").press()

        refused = (
            "Chat settings changed while credentials were open. "
            "The earlier draft was not restored."
        )

        def was_refused() -> bool:
            return any(n.message == refused for n in app._notifications)

        def reopened() -> bool:
            return isinstance(app.screen, ConsoleSettingsModal) and (
                app.screen is not first
            )

        if elsewhere == "discovery-away-back":
            await _wait_until(
                pilot,
                lambda: reopened() or (
                    len(attempts) >= 2
                    and not console._conversation_settings_return_restore_in_progress
                ),
                "the superseded second discovery to retire",
            )
            assert retry_target is not None
            assert not reopened(), "the old retry opened over a newer A-to-B-to-A selection"
            # A scheduled consume from this visit can arrive after the
            # first worker relinquishes its claim.
            consume()
            assert not console._conversation_settings_return_restore_in_progress
            assert attempts == [False, False]
            assert store.active_session_id == chat_id
            assert console._suspended_conversation_settings is retained_draft
            assert console._pending_conversation_settings_return_target is retry_target
            assert app.pending_handoffs.exact_revision_status(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN, retry_target.return_revision
            ) == "pending"
            return

        try:
            await _wait_until(pilot, lambda: was_refused() or reopened(), "Return")
        except AssertionError as error:
            if elsewhere == "discovery":
                error.add_note(
                    f"Native resume seen={resume_fired.is_set()}, "
                    f"overlapped={resume_overlapped}, attempts={attempts}, "
                    f"pending={console._pending_conversation_settings_return_target is not None}, "
                    f"worker_active={console._conversation_settings_return_restore_in_progress}, "
                    f"draft_retained={console._suspended_conversation_settings is retained_draft}"
                )
            raise
        if elsewhere in ("settings", "context"):
            assert was_refused()
            assert not any(
                isinstance(screen, ConsoleSettingsModal) for screen in app.screen_stack
            )
            if elsewhere == "settings":
                assert store.session_settings(chat_id).temperature == 0.2
            else:  # still unused, so D1 still moves the chat to the new default
                await _wait_until(
                    pilot,
                    lambda: store.session_settings(chat_id).model == "gpt-4.1",
                    "the unused chat to take the new default",
                )
            return
        assert not was_refused()
        returned = app.screen
        await _wait_until(
            pilot,
            lambda: getattr(returned, "_unsaved_baseline", None) is not None,
            "the reopened Chat settings to settle",
        )
        # The blank chat took the new default (D1); the draft came back whole.
        converged = store.session_settings(chat_id)
        assert (provider_config_key(converged.provider), converged.model) == (
            "openai",
            "gpt-4.1",
        )
        assert returned._current_model_value() == "gpt-4.1"
        assert returned.query_one("#console-settings-temperature", Input).value == "0.9"
        # Its markers compare with the converged chat: Model now equals the
        # chat's own, so only the Temperature edit is still unsaved.
        assert returned._unsaved_field_labels() == ("Temperature",)
        if elsewhere == "discovery":
            # The first try had followed the chat as it was before discovery
            # moved it, so it did not open; the retry follows it as it is now.
            assert attempts[0] is False
            assert returned._build_draft().max_tokens == 1234
            assert store.session_settings(chat_id).max_tokens == 1234


@pytest.mark.asyncio
@private_profile_test
async def test_a_field_left_alone_follows_the_handoffs_own_save(request, monkeypatch):
    """TASK-36534 review: Configure credential's Settings save also moves a
    URL provider's Endpoint, which the unused chat takes (D1). The reopened
    draft shows the new Endpoint, not as an unsaved edit and not the old URL
    for Apply to write back; the Temperature edit stays edited and marked."""
    from Tests.UI.test_console_session_settings import (
        _build_live_config_test_app,
        _wait_for_screen,
    )
    from Tests.UI.test_destination_shells import _wait_for_selector
    from tldw_chatbook import config as config_module
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import SettingsConfigAdapter
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsModal,
    )

    old_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    new_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    config_module.load_cli_config_and_ensure_existence(force_reload=True)
    adapter = SettingsConfigAdapter()
    for section, values in (
        ("splash_screen", {"enabled": False}),
        ("first_run", {"setup_completed": True}),
        ("chat_defaults", {"provider": "qwencloud", "model": "qwen3.8-max"}),
        ("api_settings.qwencloud", {"api_base_url": old_url}),
    ):
        assert adapter.save_values(section, values), section
    config_module.load_settings(force_reload=True)
    app = _build_live_config_test_app()

    async with app.run_test(size=_SIZE) as pilot:
        app.post_message(NavigateToScreen("chat"))
        console = await _wait_for_screen(app, pilot, "ChatScreen")
        await _wait_for_selector(
            console, pilot, "#console-settings-summary", timeout=_MOUNT_TIMEOUT
        )
        store = console._ensure_console_chat_store()
        chat_id = store.active_session_id
        assert console._session._ensure_active_console_session_settings().base_url == (
            old_url
        )
        assert await console._open_console_settings() is True
        await _wait_until(
            pilot, lambda: isinstance(app.screen, ConsoleSettingsModal), "Chat settings"
        )
        first = app.screen
        await _wait_until(
            pilot,
            lambda: getattr(first, "_unsaved_baseline", None) is not None,
            "Chat settings to settle",
        )
        temperature = first.query_one("#console-settings-temperature", Input)
        temperature.focus()
        temperature.value = "0.9"
        await pilot.pause()
        assert first._unsaved_field_labels() == ("Temperature",)
        await pilot.click("#console-settings-configure-credential")

        settings = await _wait_for_screen(app, pilot, "SettingsScreen")
        await _wait_for_selector(
            settings, pilot, "#settings-provider-api-key", timeout=_MOUNT_TIMEOUT
        )
        settings.query_one("#settings-provider-api-key", Input).value = _FAKE_KEY
        settings.query_one("#settings-provider-endpoint-value", Input).value = new_url
        await pilot.pause()
        settings.action_settings_save_category(allow_text_entry_focus=True)
        await _wait_until(
            pilot,
            lambda: settings.query_one("#settings-provider-return").has_focus,
            "the save to offer Return",
        )
        settings.query_one("#settings-provider-return").press()
        await _wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, ConsoleSettingsModal) and app.screen is not first
            ),
            "Chat settings to reopen",
        )
        returned = app.screen
        await _wait_until(
            pilot,
            lambda: getattr(returned, "_unsaved_baseline", None) is not None,
            "the reopened Chat settings to settle",
        )
        assert store.session_settings(chat_id).base_url == new_url  # D1
        endpoint = returned.query_one("#console-settings-base-url", Input).value
        assert endpoint == new_url
        assert returned._build_draft().base_url != old_url
        assert returned.query_one("#console-settings-temperature", Input).value == "0.9"
        assert returned._unsaved_field_labels() == ("Temperature",)


def test_a_held_settings_revision_spans_only_convergence(monkeypatch):
    """TASK-36534: ``settings_revision_held`` accepts a suspended draft's
    revision only while saved-default convergence alone moved the chat since:
    at the run's start, inside it and at its end. An edit made elsewhere ends
    the run, so a revision before it never holds again, even after the next
    convergence."""
    from types import SimpleNamespace

    import tldw_chatbook.UI.Console_Modules.session as session_module
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
        ContextCompactionMode,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.UI.Console_Modules.session import (
        ConsoleSessionController,
        settings_revision_held,
    )

    store = ConsoleChatStore()
    unused = ConsoleSessionSettings(provider="openai", model="gpt-4o-mini")
    chat = store.create_session(settings=unused, canonical_settings_baseline=unused).id
    controller = SimpleNamespace(
        _screen=SimpleNamespace(),
        _console_new_chat_default_generation=lambda: 0,
        _provider_readiness_app_config=dict,  # a new mapping per read
        _pristine_defaults_checked=None,
        _default_convergences={},
        _notify_stale_default_provider_swap=lambda *_args: None,
    )

    def converge(model: str, target: str = chat) -> None:
        monkeypatch.setattr(
            session_module,
            "blank_console_session_settings",
            lambda _config: ConsoleSessionSettings(provider="openai", model=model),
        )
        session = next(s for s in store.sessions() if s.id == target)
        ConsoleSessionController._maybe_refresh_stale_default_console_settings(
            controller, store, session
        )
        assert store.session_settings(target).model == model

    def held(revision: int) -> bool:
        return settings_revision_held(controller, store, chat, revision)

    start = store.session_settings_revision(chat)
    assert held(start) and not held(start + 1)
    converge("gpt-4o")
    converge("gpt-4.1")
    assert [held(start + step) for step in range(4)] == [True, True, True, False]
    # Another unused chat converging meanwhile leaves this chat's run alone.
    other = store.create_session(settings=unused, canonical_settings_baseline=unused)
    converge("gpt-4.1", other.id)
    assert [held(start + step) for step in range(4)] == [True, True, True, False]

    store.set_session_context_policy_overrides(  # the same chat, edited elsewhere
        chat, ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.ASK)
    )
    edited = store.session_settings_revision(chat)
    assert edited == start + 3
    assert [held(start + step) for step in range(4)] == [False, False, False, True]

    converge("gpt-5")
    assert [held(start + step) for step in range(5)] == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert settings_revision_held(None, store, chat, edited + 1)
    assert not settings_revision_held(None, store, chat, edited)


def test_a_suspended_draft_follows_only_what_moved_under_its_own_pair():
    """TASK-36534 review: a field the draft left alone follows the chat only
    when the chat's own value moved since the capturing modal opened, and
    only while the draft and the chat hold the same pair. A pick's rebased
    values stay when nothing moved, or when the chat moved to another pair."""
    from dataclasses import replace

    from tldw_chatbook.Chat.console_context_policy import (
        ConsoleContextPolicyOverrides,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsDraftSnapshot,
    )
    from tldw_chatbook.Widgets.Console.console_settings_unsaved import (
        chat_settings_values,
        followed_suspended_draft,
    )

    old_url, new_url = "http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"
    opened = ConsoleSessionSettings(
        provider="vllm", model="old-model", base_url=old_url, temperature=0.7
    )
    picked = ConsoleSessionSettings(
        provider="vllm", model="picked-model", base_url=old_url, temperature=0.4
    )

    def values(settings):
        return chat_settings_values(settings, ConsoleContextPolicyOverrides(), None)

    def snapshot(draft, edited, committed):
        return ConsoleSettingsDraftSnapshot(
            settings=draft,
            context_policy_overrides=ConsoleContextPolicyOverrides(),
            raw_values={
                "console-settings-base-url": old_url,
                "console-settings-temperature": "0.9",
            },
            provider_model_drafts={draft.provider: draft.model},
            provider_base_url_drafts={draft.provider: old_url},
            active_view="model",
            scroll_anchor=0,
            focus_control_id=None,
            disclosure_state={
                "advanced_generation": False,
                "connection_details": False,
            },
            unsaved_baseline={
                label: value
                for label, value in values(opened).items()
                if label in edited
            },
            unsaved_committed=committed,
        )

    # A pick's rebase in a chat that did not move: nothing follows it back.
    kept = snapshot(picked, {"Model"}, values(opened))
    assert followed_suspended_draft(kept, opened) is kept
    # A draft that carries no committed values never follows.
    legacy = snapshot(picked, {"Model"}, None)
    assert followed_suspended_draft(legacy, replace(opened, base_url=new_url)) is legacy
    # The chat moved to another pair: the pick keeps its own values.
    other = ConsoleSessionSettings(
        provider="ollama", model="other-model", base_url="http://127.0.0.1:11434/v1"
    )
    moved_away = snapshot(picked, {"Model"}, values(opened))
    assert followed_suspended_draft(moved_away, other) is moved_away
    # Same pair, the Endpoint moved: it follows; the Temperature edit stays.
    left_alone = snapshot(opened, {"Temperature"}, values(opened))
    followed = followed_suspended_draft(left_alone, replace(opened, base_url=new_url))
    assert followed.settings.base_url == new_url
    assert "console-settings-base-url" not in followed.raw_values
    assert "vllm" not in followed.provider_base_url_drafts
    assert followed.raw_values["console-settings-temperature"] == "0.9"
    assert followed.settings.temperature == opened.temperature
    # Same pair, a field left alone that the chat did not move: it stays,
    # though it differs from the chat (a pick's rebase, say); the Endpoint,
    # which the chat did move, follows.
    rebased = snapshot(replace(opened, temperature=0.4), set(), values(opened))
    only_url = followed_suspended_draft(rebased, replace(opened, base_url=new_url))
    assert (only_url.settings.base_url, only_url.settings.temperature) == (
        new_url,
        0.4,
    )
    # The same pair spelled another way is still the chat's pair, picked or not.
    respelled = replace(opened, provider="VLLM", base_url=new_url)
    for edited in ({"Model"}, {"Temperature"}):
        spelled = followed_suspended_draft(
            snapshot(opened, edited, values(opened)), respelled
        )
        assert (spelled.settings.provider, spelled.settings.base_url) == (
            "vllm",
            new_url,
        )


@pytest.mark.parametrize("after_return", ["kept-invalid", "fixed"])
@pytest.mark.asyncio
async def test_an_invalid_context_edit_still_counts_after_the_round_trip(
    after_return,
):
    """TASK-36534 review: an invalid Context and memory value is an edit the
    suspended draft carries. The reopened Chat settings still asks about it
    (TASK-33003.5); fixed back to the chat's value, nothing is unsaved."""
    from Tests.UI.test_console_settings_unsaved_guard import (
        _gesture,
        _GuardHarness,
        _modal,
        _open,
    )

    app = _GuardHarness()
    first = _modal(focus_context=True)
    async with app.run_test(size=_SIZE) as pilot:
        await _open(app, pilot, first)
        trigger = first.query_one("#console-context-trigger-percent", Input)
        chat_value = trigger.value
        trigger.value = "not a percent"
        await pilot.pause()
        await pilot.pause()
        assert first._unsaved_field_labels() == ("Context and memory",)
        snapshot = first.capture_suspended_draft()
        app.pop_screen()
        await pilot.pause()

        returned = _modal(suspended_draft=snapshot)
        await _open(app, pilot, returned)
        if after_return == "fixed":
            returned.query_one(
                "#console-context-trigger-percent", Input
            ).value = chat_value
            await pilot.pause()
            await pilot.pause()
            assert returned._unsaved_field_labels() == ()
            return
        assert returned._unsaved_field_labels() == ("Context and memory",)
        await _gesture(pilot, "escape")
        assert app.screen is returned  # Esc asks instead of discarding

@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("return_to_origin", [False, True], ids=["other-chat", "away-and-back"])
async def test_settings_return_does_not_adopt_a_selection_from_its_initial_sync(request, monkeypatch, return_to_origin):
    """A newer selection during a mounted return owns the chat and its focus."""
    from textual.worker import NoActiveWorker, get_current_worker

    from Tests.UI.test_console_native_chat_flow import (
        _configure_native_ready_console,
        _conversation_settings_return_snapshot,
        _stage_console_settings_return,
    )
    from Tests.UI.test_destination_shells import _wait_for_selector
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import ConsoleHarness
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    issued_sync_finished = asyncio.Event()
    allow_return = asyncio.Event()
    async with host.run_test(size=_SIZE) as pilot:
        console = host.screen
        await _wait_for_selector(console, pilot, "#console-native-composer", timeout=_MOUNT_TIMEOUT)
        await _wait_until(pilot, lambda: not console.console_pending_startup_work(), "Console startup to settle")
        store = console._ensure_console_chat_store()
        origin = store.ensure_session()
        prior = store.create_session(title="Chat before return")
        other = store.create_session(title="New selection", activate=False)
        assert store.active_session_id == prior.id

        snapshot = _conversation_settings_return_snapshot()
        console._suspended_conversation_settings = snapshot
        console._suspended_conversation_settings_token = 1
        target = _stage_console_settings_return(
            app,
            session_id=origin.id,
            settings_revision=store.session_settings_revision(origin.id),
            snapshot=snapshot,
        )
        synchronize = console._sync_native_console_chat_ui

        async def hold_issued_sync(*args, **kwargs):
            result = await synchronize(*args, **kwargs)
            try:
                return_worker = get_current_worker().group == "conversation-settings-return"
            except NoActiveWorker:
                return_worker = False
            if return_worker and not issued_sync_finished.is_set():
                assert store.active_session_id == origin.id
                issued_sync_finished.set()
                await allow_return.wait()
            return result

        monkeypatch.setattr(console, "_sync_native_console_chat_ui", hold_issued_sync)
        console.apply_navigation_context(target.to_context())
        try:
            await _wait_until(pilot, issued_sync_finished.is_set, "issued return synchronization")
            selected_epoch = store.active_session_epoch()
            store.switch_session(other.id)
            if return_to_origin:
                store.switch_session(origin.id)
            latest_session = origin if return_to_origin else other
            latest_epoch = store.active_session_epoch()
            assert latest_epoch > selected_epoch
        finally:
            allow_return.set()

        await _wait_until(
            pilot,
            lambda: not console._conversation_settings_return_restore_in_progress,
            "superseded return to release its claim",
        )
        assert host.screen is console
        console._consume_pending_conversation_settings_return()
        assert not console._conversation_settings_return_restore_in_progress
        assert (store.active_session_id, store.active_session_epoch()) == (
            latest_session.id,
            latest_epoch,
        )
        assert console._suspended_conversation_settings is snapshot
        assert console._pending_conversation_settings_return_target == target
        assert app.pending_handoffs.exact_revision_status(
            HandoffChannel.CONVERSATION_SETTINGS_RETURN, target.return_revision
        ) == "pending"
