"""Settings ▸ Providers & Models ▸ Advanced: one-row disclosures, one frame level (TASK-33007.6).

Mounted with the real application stylesheet at 211x44, the size the spec's
mockup (c) is drawn at. The rarely used controls fold into closed one-row
disclosures under Model defaults; each title says its state, each row of the
opened Saved model list and Catalog refresh says its state in words, and the
card draws no frame inside the detail pane.
"""

from __future__ import annotations

from itertools import pairwise
from unittest.mock import patch

import pytest
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Collapsible, Input, SelectionList, Static
from textual.widgets._collapsible import CollapsibleTitle

import tldw_chatbook.UI.Screens.settings_screen as settings_screen_module
from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import _active_destination_screen
from Tests.UI.test_screen_navigation import _build_test_app
from Tests.UI.test_settings_category_sweep import (
    _click_settings_category,
    _settle_settings,
)
from Tests.UI.test_settings_configuration_hub import (
    FakeSettingsModelDiscoveryScope,
    ModelDiscoveryResult,
    PersistenceResult,
    _discovered_model,
)
from Tests.UI.test_settings_connect_rows import _until
from Tests.UI.test_settings_narrow_layout import _region_rows, _SettingsCssHarness
from Tests.UI.test_settings_session_summary_save import (
    _Config as _SessionSummaryConfig,
)
from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
    AUTO_REFRESH_PROVIDER_LIST_KEYS,
)
from tldw_chatbook.UI.Screens.settings_context_memory import model_context_window_state

_SIZE = (211, 44)
#: AC#1: the Advanced disclosures in the card's order.
_ADVANCED = (
    ("settings-advanced-context-window", "Context window"),
    ("settings-advanced-saved-models", "Saved model list"),
    ("settings-advanced-catalog-refresh", "Catalog refresh"),
    # dev's task-34384 setting, ported into Phase 7's Advanced on rebase.
    ("settings-advanced-session-summary", "Session summary on quit"),
    ("settings-advanced-custom-endpoints", "Custom endpoints"),
    ("settings-snapshot-controls", "Prompt-cache snapshots"),
)
_SAVED = ("gpt-saved-a", "gpt-saved-b")
_DISCOVERED = ("gpt-saved-a", "gpt-new-1", "gpt-new-2")


def _app(*, discovered=()):
    """Build an OpenAI app with two saved models and a fake discovery scope.

    Args:
        discovered: Model ids the fake endpoint lists.

    Returns:
        The app.
    """
    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": "gpt-4.1"}
    app.app_config["api_settings"] = {
        "openai": {"api_base_url": "https://first.invalid/v1"},
    }
    app.providers_models = {"OpenAI": list(_SAVED)}
    app.llm_provider_catalog_scope_service = FakeSettingsModelDiscoveryScope(
        result=ModelDiscoveryResult(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint_fingerprint="fixture",
            status="success",
            models=tuple(_discovered_model(name) for name in discovered),
        )
    )
    return app


async def _open(host, pilot):
    await _settle_settings(pilot)
    await _click_settings_category(pilot, "providers-models")
    await host.workers.wait_for_complete()
    await pilot.pause()
    return _active_destination_screen(host)


def _framed(widget: Widget) -> bool:
    """Return True when the widget draws any border edge."""
    styles = widget.styles
    edges = (styles.border_top, styles.border_right, styles.border_bottom)
    return any(edge[0] not in ("", "none") for edge in (*edges, styles.border_left))


def _title(screen, disclosure_id: str) -> str:
    return str(screen.query_one(f"#{disclosure_id}", Collapsible).title)


def _prompts(selection: SelectionList) -> list[str]:
    return [
        str(selection.get_option_at_index(index).prompt)
        for index in range(selection.option_count)
    ]


@pytest.mark.asyncio
@private_profile_test
async def test_advanced_follows_model_defaults_as_closed_one_row_disclosures(request):
    """AC#1, AC#2, AC#8: after Model defaults, the Advanced header, then the
    closed one-row disclosures in order, each titled with a summary; Prompt-
    cache snapshots is no longer above Connect; the card and its groups draw
    no frame while other categories keep theirs."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        card = screen.query_one("#settings-providers-models-card")
        children = list(card.children)
        defaults = screen.query_one("#settings-generation-defaults")
        header = screen.query_one("#settings-advanced-title", Static)
        at = children.index(defaults)
        assert children[at + 1] is header
        assert str(header.render()) == "Advanced"
        end = at + 2 + len(_ADVANCED)
        assert [child.id for child in children[at + 2 : end]] == [
            disclosure_id for disclosure_id, _name in _ADVANCED
        ]
        assert children[end:] == []
        connect = screen.query_one("#settings-provider-connect-title")
        assert children.index(connect) == 0
        for disclosure_id, name in _ADVANCED:
            disclosure = screen.query_one(f"#{disclosure_id}", Collapsible)
            assert disclosure.collapsed, disclosure_id
            title = str(disclosure.title)
            assert title.startswith(f"{name} · ") and title != f"{name} · ", title
            assert disclosure.query_one(CollapsibleTitle).region.height == 1
            assert disclosure.region.height == 1, disclosure_id
            assert not _framed(disclosure), disclosure_id
        for section in (
            "#settings-provider-connect-title",
            "#settings-default-model-title",
        ):
            assert screen.query_one(section).region.height == 1
        assert header.region.height == 1

        assert not _framed(card)
        for group in ("#settings-model-catalog-group", "#settings-custom-endpoints"):
            widget = screen.query_one(group)
            assert widget.has_class("settings-instant-apply-group")
            assert not _framed(widget), group

        await _click_settings_category(pilot, "appearance")
        assert _framed(screen.query_one("#settings-appearance-card"))


@pytest.mark.asyncio
@private_profile_test
async def test_saved_model_list_counts_and_each_row_says_selected_and_saved(request):
    """AC#1, AC#3, AC#4: the title counts saved against discovered models;
    Discover, Save selected and Clear still work inside the disclosure; each
    row says in words whether it is selected and whether it is already saved."""
    app = _app(discovered=_DISCOVERED)
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        disclosure_id = "settings-advanced-saved-models"
        assert _title(screen, disclosure_id) == (
            "Saved model list · 2 saved in config · none discovered"
        )
        screen.query_one(f"#{disclosure_id}", Collapsible).collapsed = False
        await pilot.pause()
        screen.query_one("#settings-discover-provider-models", Button).press()
        # press() only posts the handler that starts the worker, so there may
        # be no worker yet to wait for: wait for what the worker shows.
        discovered = "Saved model list · 2 saved in config · 3 discovered, 2 not saved"
        await _until(pilot, lambda: _title(screen, disclosure_id) == discovered)
        await host.workers.wait_for_complete()
        await pilot.pause()

        selection = screen.query_one("#settings-discovered-models-list", SelectionList)
        assert _title(screen, disclosure_id) == discovered
        assert [prompt.split(" · ")[:3] for prompt in _prompts(selection)] == [
            ["not selected", "gpt-saved-a", "saved"],
            ["not selected", "gpt-new-1", "not saved"],
            ["not selected", "gpt-new-2", "not saved"],
        ]

        selection.focus()
        await pilot.pause()
        selection.highlighted = 1
        await pilot.press("space")
        await pilot.pause()
        assert selection.selected == ["gpt-new-1"]
        assert [prompt.split(" · ")[0] for prompt in _prompts(selection)] == [
            "not selected",
            "selected",
            "not selected",
        ]
        assert _title(screen, disclosure_id).endswith(" · 1 selected")

        screen.query_one("#settings-save-discovered-provider-models", Button).press()
        scope = app.llm_provider_catalog_scope_service
        await _until(pilot, lambda: bool(scope.persist_calls))
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert [call["model_ids"] for call in scope.persist_calls] == [["gpt-new-1"]]

        # Clear (parent AC#9, ADR-002): Enter on it drops the discovered list
        # and keeps the saved one.
        saved = {key: list(value) for key, value in app.providers_models.items()}
        clear = screen.query_one("#settings-clear-discovered-provider-models", Button)
        assert not clear.disabled
        clear.focus()
        await pilot.press("enter")
        await _until(
            pilot,
            lambda: bool(scope.clear_calls) and not screen._model_discovery_models,
        )
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert len(scope.clear_calls) == 1
        assert not screen._model_discovery_models
        assert _title(screen, disclosure_id).endswith(" · none discovered")
        listed = screen.query_one("#settings-discovered-models-list", SelectionList)
        assert listed.option_count == 0
        assert clear.disabled
        assert app.providers_models == saved


@pytest.mark.asyncio
@private_profile_test
async def test_a_discovered_model_id_with_brackets_is_listed_literally(request):
    """A served model id may hold "[" and "]". The discovered list builds a
    row from each id, and a SelectionList parses a ``str`` prompt as markup:
    "local[/]q4" raised MarkupError and "name[q4].gguf" lost its "[q4]"."""
    ids = ("local[/]q4", "name[q4].gguf")
    app = _app(discovered=ids)
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        disclosure_id = "settings-advanced-saved-models"
        screen.query_one(f"#{disclosure_id}", Collapsible).collapsed = False
        await pilot.pause()
        screen.query_one("#settings-discover-provider-models", Button).press()

        def listed() -> list[str]:
            selection = screen.query_one(
                "#settings-discovered-models-list", SelectionList
            )
            return [prompt.split(" · ")[1] for prompt in _prompts(selection)]

        await _until(pilot, lambda: len(listed()) == len(ids))
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert listed() == list(ids)


@pytest.mark.asyncio
# The app is built in-process and both config calls are patched, so the node
# keeps the collection-time profile: under the per-test sandbox the app's
# config read raises RecoveryRequired, here and in the UI Fast Lane.
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("startup", [True, False])
async def test_catalog_refresh_rows_say_on_off_and_whether_choices_apply(startup):
    """AC#5, AC#6: one row per provider with On/Off words, the instant-apply
    label, and -- while startup refresh is Off -- a line and a title saying the
    per-provider choices are not in effect."""
    saved = {
        "model_catalog": {
            "auto_refresh_enabled": startup,
            "stale_after_hours": 6,
            "auto_refresh_disabled": ["openai"],
            "write_to_config": ["openrouter"],
        }
    }
    host = _SettingsCssHarness(_app(), "settings")

    def save(section_values):
        # The written section is what the next load reads, as on disk.
        saved.update(section_values)
        return True

    with (
        patch.object(settings_screen_module, "load_settings", return_value=saved),
        patch.object(
            settings_screen_module, "save_settings_to_cli_config", side_effect=save
        ) as save_mock,
    ):
        async with host.run_test(size=_SIZE) as pilot:
            screen = await _open(host, pilot)
            disclosure_id = "settings-advanced-catalog-refresh"
            total = len(AUTO_REFRESH_PROVIDER_LIST_KEYS)
            title = _title(screen, disclosure_id)
            if startup:
                assert title == (
                    "Catalog refresh · applies immediately · startup refresh On · "
                    f"every 6 h · {total - 1} of {total} providers"
                )
            else:
                assert title == (
                    "Catalog refresh · applies immediately · startup refresh Off · "
                    "per-provider choices not in effect"
                )
            disclosure = screen.query_one(f"#{disclosure_id}", Collapsible)
            disclosure.collapsed = False
            await pilot.pause()

            group = screen.query_one("#settings-model-catalog-group")
            hint = screen.query_one("#settings-model-catalog-instant-hint", Static)
            assert "applies immediately" in str(hint.render())
            assert hint in group.query(Static)
            startup_off = screen.query_one(
                "#settings-model-catalog-startup-off", Static
            )
            assert startup_off.display is (not startup)
            master = screen.query_one("#settings-model-catalog-auto-refresh", Checkbox)
            assert (
                master.label.plain == f"Refresh on startup {'On' if startup else 'Off'}"
            )
            openai = screen.query_one("#settings-mc-auto-openai", Checkbox)
            assert openai.label.plain == "OpenAI: refresh Off"
            write = screen.query_one("#settings-mc-write-openrouter", Checkbox)
            assert write.label.plain == "save to config On"
            for provider in AUTO_REFRESH_PROVIDER_LIST_KEYS:
                row = screen.query_one(f"#settings-mc-auto-{provider.lower()}").parent
                assert row.region.height == 1, provider
                assert len(row.query(Checkbox)) == 2, provider
            # #3057 capture finding 4 (10c): an off box drew the X an on one
            # does, only darker ("▐X▌ save to config Off"); the glyph says it.
            for box in group.query(Checkbox):
                inner = box._button.plain[1]
                assert inner != "X" and (inner != " ") is box.value, box.id

            master.toggle()
            toggled = f"Refresh on startup {'Off' if startup else 'On'}"
            await _until(pilot, lambda: master.label.plain == toggled)
            await host.workers.wait_for_complete()
            await pilot.pause()
            assert master.label.plain == toggled
            assert startup_off.display is startup
            assert ("startup refresh Off" in _title(screen, disclosure_id)) is startup
            openai.toggle()
            # The row re-says its word once the toggle's write is queued; one
            # pause was too short on a loaded runner.
            await _until(pilot, lambda: openai.label.plain == "OpenAI: refresh On")
            assert openai.label.plain == "OpenAI: refresh On"
            # Instant apply: written straight away, never staged.
            assert save_mock.called
            assert screen._provider_draft() is None or not (
                screen._provider_draft().dirty_keys
            )


@pytest.mark.asyncio
@private_profile_test
async def test_advanced_titles_follow_the_context_window_and_snapshot_drafts(request):
    """AC#1: titles are live -- a typed context-window override and a ticked
    snapshot box re-say their titles; an opened disclosure stays open across
    a card rebuild."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        context_id = "settings-advanced-context-window"
        before = _title(screen, context_id)
        assert before.startswith("Context window · ") and "tokens" in before
        assert "no override" in before
        assert _title(screen, "settings-snapshot-controls") == (
            "Prompt-cache snapshots · llama.cpp only · Off"
        )
        assert _title(screen, "settings-advanced-custom-endpoints") == (
            "Custom endpoints · no named endpoints · applies immediately"
        )

        screen.query_one(f"#{context_id}", Collapsible).collapsed = False
        await pilot.pause()
        field = screen.query_one("#settings-model-context-window", Input)
        field.value = "4242"
        await pilot.pause()
        assert _title(screen, context_id) == "Context window · 4,242 tokens · edited *"

        screen.query_one("#settings-snapshot-controls", Collapsible).collapsed = False
        await pilot.pause()
        screen.query_one("#settings-snapshot-enabled", Checkbox).value = True
        await pilot.pause()
        assert _title(screen, "settings-snapshot-controls").startswith(
            "Prompt-cache snapshots · llama.cpp only · On"
        )

        await _click_settings_category(pilot, "appearance")
        await _click_settings_category(pilot, "providers-models")
        assert not screen.query_one(f"#{context_id}", Collapsible).collapsed
        assert not screen.query_one(
            "#settings-snapshot-controls", Collapsible
        ).collapsed
        assert screen.query_one(
            "#settings-advanced-saved-models", Collapsible
        ).collapsed


#: TASK-33007 #12: one fact, one word. The Settings title for a known and an
#: unknown model; Chat settings' MODEL row says the same
#: (test_console_settings_model_change.CONTEXT_WINDOW_WORDS).
CONTEXT_WINDOW_TITLES = {
    "gpt-4o": "Context window · 128,000 tokens · detected, no override",
    "gpt-9-unlisted": (
        "Context window · unknown, 32,000 assumed · enter the model's documented limit"
    ),
}


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize("model", sorted(CONTEXT_WINDOW_TITLES))
async def test_context_window_title_says_what_chat_settings_says(request, model):
    """TASK-33007 #12: Settings read "unknown" where Chat settings read "~32k
    context" for the same model. Both now read the shared resolver: a known
    window shows its size, and a fallback is "unknown" with the size the
    Console assumes. The field stays blank, so nothing assumed is saved."""
    app = _app()
    app.app_config["chat_defaults"] = {"provider": "openai", "model": model}
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        context_id = "settings-advanced-context-window"
        assert _title(screen, context_id) == CONTEXT_WINDOW_TITLES[model]
        field = screen.query_one("#settings-model-context-window", Input)
        assert field.value == ("128000" if model == "gpt-4o" else "")


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    ("query", "field_id", "disclosure_id"),
    [
        (
            "context window",
            "settings-model-context-window",
            "settings-advanced-context-window",
        ),
        (
            "refresh after",
            "settings-model-catalog-stale-hours",
            "settings-advanced-catalog-refresh",
        ),
        ("snapshot keep", "settings-snapshot-keep", "settings-snapshot-controls"),
    ],
)
async def test_field_search_opens_the_closed_disclosure_it_lands_in(
    request, query, field_id, disclosure_id
):
    """AC#10: '/' reaches a field inside a closed Advanced disclosure, opens
    that disclosure and focuses the field at a real region."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        assert screen.query_one(f"#{disclosure_id}", Collapsible).collapsed
        # Esc releases the rail first: "/" typed into an Input is a slash.
        search = screen.query_one("#settings-category-search", Input)
        await pilot.press("escape", "slash")
        await _until(pilot, lambda: host.focused is search)
        assert host.focused is search
        await pilot.press(*query, "enter")
        await _until(pilot, lambda: getattr(host.focused, "id", None) == field_id)
        focused = host.focused
        assert focused is not None and focused.id == field_id, f"focused={focused!r}"
        assert not screen.query_one(f"#{disclosure_id}", Collapsible).collapsed
        assert focused.region.height > 0


@pytest.mark.asyncio
@private_profile_test
async def test_opening_the_model_picker_keeps_the_card_width(request):
    """With Advanced closed the card fits the pane, and the open Model picker
    pushes it past the fold. The pane keeps its scrollbar gutter, so focusing
    and leaving the picker never changes the card's width: a changing width
    re-laid out the whole card and delayed the picker's blur restore by
    ~150 ms (measured with the gutter removed)."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        body = screen.query_one("#settings-detail-pane-body")
        card = screen.query_one("#settings-providers-models-card")
        assert body.max_scroll_y == 0, "the closed card should fit the pane"
        at_rest = card.region.width

        screen.query_one("#model-search-picker-input", Input).focus()
        await pilot.pause()
        await pilot.pause()
        assert body.max_scroll_y > 0, "the open picker should pass the fold"
        assert card.region.width == at_rest

        screen.set_focus(None)
        await pilot.pause()
        await pilot.pause()
        assert card.region.width == at_rest


@pytest.mark.asyncio
@private_profile_test
async def test_compact_workbench_stacks_only_the_rows_it_stacked_before_the_fold(
    request,
):
    """R20 at <=100 columns: the rows that moved into Context window still
    stack label over field (TASK-32593), while Catalog refresh's per-provider
    rows keep their own two-row stack with no gap between providers, as
    before the fold. A card-wide descendant selector gave every provider row
    a margin, 25 rows more at 100x40 (fix round 1, finding 4)."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=(80, 24)) as pilot:
        screen = await _open(host, pilot)
        assert screen.query_one("#settings-workbench").has_class(
            "settings-workbench-compact"
        )
        for disclosure_id in (
            "settings-advanced-context-window",
            "settings-advanced-catalog-refresh",
        ):
            screen.query_one(f"#{disclosure_id}", Collapsible).collapsed = False
        await pilot.pause()
        await pilot.pause()

        context_row = screen.query_one("#settings-model-context-window").parent
        assert context_row.styles.layout.name == "vertical"
        rows = [
            screen.query_one(f"#settings-mc-auto-{provider.lower()}").parent
            for provider in AUTO_REFRESH_PROVIDER_LIST_KEYS
        ]
        for upper, lower in pairwise(rows):
            assert lower.virtual_region.y == upper.virtual_region.bottom, (
                upper.query_one(Checkbox).id,
                upper.styles.margin,
            )


def _context_window_row(screen):
    """Open Context window and return its row's parts and the body's children."""
    field = screen.query_one("#settings-model-context-window", Input)
    row = field.parent
    contents = screen.query_one("#settings-advanced-context-window").query_one(
        "Contents"
    )
    return field, row, [child for child in contents.children if child.display]


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    ("provider", "assumed"), [("openai", "32,000"), ("anthropic", "200,000")]
)
async def test_an_unknown_context_window_opens_to_one_row_and_no_reset(
    request, provider, assumed
):
    """Captures review note 11: opened for a model nothing detected, Context
    window is one Label | field | Source word | help row in the Source-word
    column Model defaults uses; no prose wraps, and no disabled "Reset to
    detected" offers a detected value the title says is unknown. Finding 12:
    its help names the size the Console assumes in the title's words (the
    application fallback for OpenAI, the provider's for Anthropic)."""
    app = _app()
    app.app_config["chat_defaults"] = {
        "provider": provider,
        "model": "made-up-model-x",
    }
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        context_id = "settings-advanced-context-window"
        assert _title(screen, context_id).startswith(
            f"Context window · unknown, {assumed} assumed"
        )
        screen.query_one(f"#{context_id}", Collapsible).collapsed = False
        await pilot.pause()
        await pilot.pause()
        field, row, shown = _context_window_row(screen)
        assert shown == [row], [child.id for child in shown]
        assert row.region.height == 1
        source = screen.query_one("#settings-model-context-window-source", Static)
        help_line = screen.query_one("#settings-model-context-window-status", Static)
        assert source.parent is row and help_line.parent is row
        assert str(source.render()) == "not set"
        assert (
            str(help_line.render())
            == f"unknown, {assumed} assumed · budgets use it until set"
        )
        reset = screen.query_one("#settings-model-context-window-reset", Button)
        assert not reset.display
        temperature = screen.query_one("#settings-model-profile-temperature-source")
        assert source.region.x == temperature.region.x
        assert (
            field.region.width
            == screen.query_one("#settings-model-profile-temperature").region.width
        )


@pytest.mark.asyncio
@private_profile_test
async def test_a_detected_context_window_says_its_source_and_an_edit(request):
    """Review note 11: a detected window reads "detected" with a one-line
    help and keeps Reset in its row; a typed value reads "edited *" and names
    the detected value it overrides."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        screen.query_one(
            "#settings-advanced-context-window", Collapsible
        ).collapsed = False
        await pilot.pause()
        await pilot.pause()
        field, row, shown = _context_window_row(screen)
        assert shown == [row], [child.id for child in shown]
        detected = int(field.value)
        source = screen.query_one("#settings-model-context-window-source", Static)
        help_line = screen.query_one("#settings-model-context-window-status", Static)
        reset = screen.query_one("#settings-model-context-window-reset", Button)
        assert reset.display and reset.disabled and reset.parent is row
        assert row.region.height == 1 and reset.region.height == 1
        assert str(source.render()) == "detected"
        assert str(help_line.render()) == "total token capacity, not a chat length"

        field.value = "4242"
        await pilot.pause()
        assert str(source.render()) == "edited *"
        assert str(help_line.render()) == f"detected {detected:,}"
        assert row.region.height == 1


@pytest.mark.asyncio
@private_profile_test
async def test_a_context_window_override_reads_saved_and_reset_stages_detected(request):
    """Review note 11: a saved override reads "saved in config" and names the
    detected value; Reset to detected, in the row, stages that value and the
    row then reads "edited *"."""
    app = _app()
    app.app_config["model_capabilities"] = {
        "models": {"gpt-4.1": {"context_window": 4242}}
    }
    detected = model_context_window_state(
        app.app_config, "openai", "gpt-4.1"
    ).detected_tokens
    assert detected and detected != 4242
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        screen.query_one(
            "#settings-advanced-context-window", Collapsible
        ).collapsed = False
        await pilot.pause()
        await pilot.pause()
        field, row, _shown = _context_window_row(screen)
        source = screen.query_one("#settings-model-context-window-source", Static)
        help_line = screen.query_one("#settings-model-context-window-status", Static)
        reset = screen.query_one("#settings-model-context-window-reset", Button)
        assert field.value == "4242"
        assert str(source.render()) == "saved in config"
        assert str(help_line.render()) == f"override · detected {detected:,}"
        assert reset.display and not reset.disabled and reset.parent is row

        reset.press()
        await pilot.pause()
        assert field.value == str(detected)
        assert reset.disabled
        assert str(source.render()) == "edited *"
        assert str(help_line.render()) == f"detected {detected:,}"


@pytest.mark.asyncio
@private_profile_test
async def test_session_summary_on_quit_is_a_one_row_disclosure_that_says_its_state(
    request, monkeypatch
):
    """Rebase onto dev: task-34384 added "Session summary on quit" inside the
    card Phase 7 rebuilt. It joins Advanced as a closed one-row disclosure
    whose title says its state, keeps its instant-apply writes, and re-says
    the state when toggled."""
    # The title reads the saved values (C8), so the fake save keeps them.
    config = _SessionSummaryConfig(monkeypatch)
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        disclosure_id = "settings-advanced-session-summary"
        assert _title(screen, disclosure_id) == (
            "Session summary on quit · applies immediately · Off"
        )
        disclosure = screen.query_one(f"#{disclosure_id}", Collapsible)
        assert disclosure.collapsed and disclosure.region.height == 1

        disclosure.collapsed = False
        await pilot.pause()
        enabled = screen.query_one("#settings-session-summary-enabled", Checkbox)
        enabled.value = True
        on = "Session summary on quit · applies immediately · On · 3 s"
        await _until(pilot, lambda: _title(screen, disclosure_id) == on)
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert _title(screen, disclosure_id) == on
        assert config.writes and config.writes[-1]["enabled"] is True


async def _discover(host, pilot, screen) -> None:
    """Open the Saved model list, press Discover models, wait for the list."""
    disclosure_id = "settings-advanced-saved-models"
    screen.query_one(f"#{disclosure_id}", Collapsible).collapsed = False
    await pilot.pause()
    screen.query_one("#settings-discover-provider-models", Button).press()
    await _until(pilot, lambda: bool(screen._model_discovery_models))
    await host.workers.wait_for_complete()
    await pilot.pause()


@pytest.mark.asyncio
@private_profile_test
async def test_discovery_reports_once_in_its_toast(request):
    """Capture round 2, finding 6: a discovery reported twice, the card line
    "Discovered 3 models from llama.cpp." and the toast "Provider model
    discovery finished.". As for a revert (ruling F5 (a)), the toast is the
    one report and says what was found; the card line is cleared (the
    title already counts the listing)."""
    app = _app(discovered=_DISCOVERED)
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _discover(host, pilot, screen)

        messages = [str(note.message) for note in host._notifications]
        assert "Provider model discovery finished." not in messages
        assert messages.count("Discovered 3 models from OpenAI.") == 1
        toast = next(
            note
            for note in host._notifications
            if str(note.message) == "Discovered 3 models from OpenAI."
        )
        assert not toast.markup  # a custom endpoint's name may hold "["
        status = screen.query_one("#settings-model-discovery-status", Static)
        assert not status.display
        assert "Discovered 3" not in str(status.renderable)


@pytest.mark.asyncio
@private_profile_test
async def test_a_failed_discovery_reports_once_on_its_line(request):
    """Capture fix 2, finding 2: a failed discovery reported twice, its reason
    on the line above Discover models and the toast "Provider model discovery
    failed.". The line beside the button just pressed is the one report."""
    from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
        ModelDiscoveryError,
    )

    app = _app()
    app.llm_provider_catalog_scope_service = FakeSettingsModelDiscoveryScope(
        result=ModelDiscoveryResult(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint_fingerprint="fixture",
            status="error",
            error=ModelDiscoveryError(
                kind="request_failed",
                message="The endpoint refused the request.",
                recovery_hint="Check the API key, then run Discover again.",
            ),
        )
    )
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        screen.query_one(
            "#settings-advanced-saved-models", Collapsible
        ).collapsed = False
        await pilot.pause()
        screen.query_one("#settings-discover-provider-models", Button).press()
        status = screen.query_one("#settings-model-discovery-status", Static)
        await _until(pilot, lambda: "refused" in str(status.renderable))
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert status.display and str(status.renderable) == (
            "The endpoint refused the request. "
            "Check the API key, then run Discover again."
        )
        messages = [str(note.message) for note in host._notifications]
        assert not any("discovery" in message.lower() for message in messages), messages


@pytest.mark.asyncio
@private_profile_test
async def test_the_saved_model_list_names_every_saved_model(request):
    """Capture round 2, finding 5 (10a, 10b): the title said "2 saved in
    config", yet the open list showed only the saved model the server
    served; the other appeared only in the picker. The open disclosure names
    the saved models it does not list: all of them before a discovery, then
    the ones the server does not serve, in the picker's words."""
    app = _app(discovered=_DISCOVERED)
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        line = screen.query_one("#settings-saved-models-not-listed", Static)
        screen.query_one(
            "#settings-advanced-saved-models", Collapsible
        ).collapsed = False
        await pilot.pause()
        assert line.display
        assert str(line.renderable) == "Saved: gpt-saved-a, gpt-saved-b"

        await _discover(host, pilot, screen)
        assert line.display
        assert str(line.renderable) == "Saved, not served now: gpt-saved-b"
        assert line.region.height >= 1


_EDGED_BUTTONS = (
    "model-search-picker-custom",
    "settings-discover-provider-models",
    "settings-save-discovered-provider-models",
    "settings-clear-discovered-provider-models",
)


def _edged(button: Button) -> bool:
    styles = button.styles
    return styles.border_left[0] == "tall" and styles.border_right[0] == "tall"


@pytest.mark.asyncio
@private_profile_test
async def test_the_cards_buttons_draw_an_edge(request):
    """Capture round 2, finding 10 (02a, 10b, 06c): "Custom ID", "Discover
    models" and "Edit in Internal Prompts…" were flat blocks one shade
    darker than the card with no edge, beside fields that draw one. Like
    Textual's own buttons they draw an edge on both sides (an input's is on
    its left only); Discover's row partners match it."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        for button_id in _EDGED_BUTTONS:
            assert _edged(screen.query_one(f"#{button_id}", Button)), button_id
        screen.query_one(
            "#settings-advanced-saved-models", Collapsible
        ).collapsed = False
        await pilot.pause()
        discover = screen.query_one("#settings-discover-provider-models", Button)
        detail = screen.query_one("#settings-detail-pane-body")
        detail.scroll_to_widget(discover, animate=False)
        await pilot.pause()
        painted = _region_rows(screen, discover)[0]
        assert painted.startswith("▊") and painted.endswith("▎"), painted

        await _click_settings_category(pilot, "console-behavior")
        await pilot.pause()
        screen = _active_destination_screen(host)
        prompt = screen.query_one(
            "#settings-console-context-edit-summary-prompt", Button
        )
        assert _edged(prompt)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_SIZE, (235, 52)])
@private_profile_test
async def test_custom_id_keeps_its_edge_on_one_row(request, size):
    """Capture fix 3, finding 1 (02a, 02, 10a): the edges finding 10 added
    took two of Custom ID's twelve cells, so its label wrapped to "Custom" /
    "ID" and the open picker grew a row. With its edges the label still
    reads on one row."""
    host = _SettingsCssHarness(_app(), "settings")

    async with host.run_test(size=size) as pilot:
        screen = await _open(host, pilot)
        screen.query_one("#model-search-picker-input", Input).focus()
        await pilot.pause()
        custom = screen.query_one("#model-search-picker-custom", Button)
        await _until(pilot, lambda: custom.region.height > 0)
        painted = _region_rows(screen, custom)
        assert custom.region.height == 1, painted
        assert "Custom ID" in painted[0], painted
        assert painted[0].startswith("▊") and painted[0].endswith("▎"), painted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved", "receipt"),
    [
        (("gpt-new-1",), "Added gpt-new-1 to OpenAI's model list."),
        (
            ("gpt-new-1", "gpt-new-2"),
            "Added gpt-new-1 and gpt-new-2 to OpenAI's model list.",
        ),
        (
            (),
            (
                "The selected models are already in OpenAI's model list. To make "
                "one the default, choose it in Default model."
            ),
        ),
    ],
)
@private_profile_test
async def test_add_to_model_list_names_the_provider_in_its_receipt(
    request, monkeypatch, saved, receipt
):
    """Capture fix 3, finding 6: Save selected's line printed the config key
    and "model(s)", "Saved 1 discovered model(s) to openai.". It names the
    provider by its display name, as the discovery toast does. Round 1,
    finding 4: the line is the one report; the toast "Discovered models
    saved." came with it, even for a save that wrote nothing.

    TASK-35011 (C4 residual), rewritten on purpose in the Add to model list
    vocabulary: it names the models added, or says they were already listed
    and how a model becomes the default."""
    app = _app(discovered=_DISCOVERED)
    app.llm_provider_catalog_scope_service.persistence_result = PersistenceResult(
        provider="openai",
        provider_list_key="openai",
        status="saved",
        saved_model_ids=saved,
        message="Saved 1 discovered model(s) to openai.",
    )
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _discover(host, pilot, screen)
        listing = screen.query_one("#settings-discovered-models-list", SelectionList)
        listing.select("gpt-new-1")
        await pilot.pause()
        toasts: list[str] = []
        monkeypatch.setattr(host, "notify", lambda message, **_: toasts.append(message))
        screen.query_one("#settings-save-discovered-provider-models", Button).press()
        await _until(
            pilot, lambda: app.llm_provider_catalog_scope_service.persist_calls
        )
        await host.workers.wait_for_complete()
        await pilot.pause()

        status = screen.query_one("#settings-model-discovery-status", Static)
        assert str(status.renderable) == receipt
        assert toasts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selected", "line"),
    [
        ((), "Select discovered models to add."),
        (("gpt-new-1",), "Config is not writable."),
    ],
    ids=["nothing-selected", "refused"],
)
@private_profile_test
async def test_add_to_model_list_that_adds_nothing_reports_on_its_line_only(
    request, monkeypatch, selected, line
):
    """Capture fix 3 round 1, finding 4: with nothing selected, or a save the
    service refused, Save selected wrote its line and also toasted ("Select
    discovered models before saving.", "Discovered model save failed.").
    As for discovery, the line beside the button just pressed is the one
    report."""
    app = _app(discovered=_DISCOVERED)
    app.llm_provider_catalog_scope_service.persistence_result = PersistenceResult(
        provider="openai",
        provider_list_key="OpenAI",
        status="error",
        message=line,
    )
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=_SIZE) as pilot:
        screen = await _open(host, pilot)
        await _discover(host, pilot, screen)
        listing = screen.query_one("#settings-discovered-models-list", SelectionList)
        for model_id in selected:
            listing.select(model_id)
        await pilot.pause()
        toasts: list[str] = []
        monkeypatch.setattr(host, "notify", lambda message, **_: toasts.append(message))
        screen.query_one("#settings-save-discovered-provider-models", Button).press()
        status = screen.query_one("#settings-model-discovery-status", Static)
        await _until(pilot, lambda: str(status.renderable) == line)
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert str(status.renderable) == line
        assert toasts == []
