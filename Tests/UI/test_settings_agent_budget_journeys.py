"""Console budget saves must agree with the next run and remain editable."""

import asyncio
import tomllib
from pathlib import Path

import pytest
from textual.widgets import Button, Input, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_rag_result_focus import _assert_painted
from Tests.UI.test_settings_overview_search_journeys import _category, _painted
from Tests.UI.test_settings_provider_keyboard_journeys import (
    _edit,
    _revert,
    _settle,
    _tab_to,
)
from Tests.UI.test_settings_speech_tts_panel import _StyledDestinationHarness

STEPS = "#settings-console-agent-max-steps"
BUDGET_VALUES = (
    ("agent_max_total_tokens", "3219876", "max_total_tokens", 3219876),
    ("agent_max_wall_seconds", "120.5", "max_wall_seconds", 120.5),
    ("agent_max_tool_call_seconds", "0", "max_tool_call_seconds", 0),
    ("agent_max_model_turns", "200", "max_model_turns", 200),
    ("agent_max_steps", "598", "max_steps", 598),
    ("agent_max_subagents", "3", "max_subagents", 3),
    ("agent_max_subagent_result_chars", "700", "max_subagent_result_chars", 700),
)


@pytest.mark.asyncio
@private_profile_test
async def test_mcp_warning_tracks_inheritance_revert_and_saved_deadline(request):
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import workspace_run_budget

    assert config.apply_settings_mutation_to_cli_config(
        {
            "mcp": {"tool_call_timeout_seconds": 100.0},
            "console": {"agent_max_tool_call_seconds": 75.0},
        }
    ).fully_applied
    app = _build_test_app()
    app.workspace_registry_service.create_workspace(
        workspace_id="research", name="Research", assistant_defaults=None
    )
    host = _StyledDestinationHarness(app, "settings")
    selector = "#settings-console-agent-max-tool-call-seconds"
    async with host.run_test(size=(80, 24)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        scope = screen.query_one("#settings-console-budget-scope", Select)
        hint = screen.query_one(selector + "-help", Static)
        assert "105 seconds" in str(hint.renderable)
        scope.value = "research"
        await _settle(host, pilot)
        assert "General" in str(hint.renderable)
        control = screen.query_one(selector, Input)
        control.focus()
        await _settle(host, pilot)
        await _edit(host, pilot, selector, "105")
        assert "Warning" not in str(hint.renderable)
        await _revert(host, pilot, discard=True)
        assert control.value == ""
        assert "105 seconds" in str(hint.renderable)
        control.focus()
        await _settle(host, pilot)
        await _edit(host, pilot, selector, "90")
        hint.scroll_visible(animate=False)
        await _settle(host, pilot)
        visible = " ".join(_painted(host, hint).split())
        assert "Workspace" in visible and "105 seconds" in visible
        assert "Warning" in visible and "twice" in visible
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert workspace_run_budget("research").max_tool_call_seconds == 90
        assert workspace_run_budget(None).max_tool_call_seconds == 75


@pytest.mark.asyncio
@private_profile_test
async def test_workspace_budget_retries_and_preserves_other_saved_values(
    request, monkeypatch
):
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import workspace_run_budget

    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(
        workspace_id="alpha", name="Alpha", assistant_defaults=None
    )
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())
    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        scope = screen.query_one("#settings-console-budget-scope", Select)
        general = scope.value
        scope.value = "alpha"
        await _settle(host, pilot)
        assert not screen._category_has_unsaved_changes(screen.active_category)
        assert screen.has_unsaved_editor_state() is False
        steps = screen.query_one(STEPS, Input)
        # A numeric value equal to General is an explicit override too.
        steps.value = "25000"
        await _settle(host, pilot)
        scope.value = general
        await _settle(host, pilot)
        steps.value = "30000"
        await _settle(host, pilot)
        assert config.apply_settings_mutation_to_cli_config(
            {"console.workspace_budgets.alpha": {"agent_max_subagents": 0}}
        ).fully_applied
        before = await asyncio.to_thread(path.read_bytes)

        def fail(*args, **kwargs):
            raise OSError("write failed")

        with monkeypatch.context() as patch:
            patch.setattr(config, "_write_raw_cli_config_unlocked", fail)
            screen.action_settings_save_category()
            await _settle(host, pilot)
        assert await asyncio.to_thread(path.read_bytes) == before
        assert screen._category_has_unsaved_changes(screen.active_category)
        screen.action_settings_save_category()
        await _settle(host, pilot)
        assert workspace_run_budget("alpha").max_steps == 25000
        assert workspace_run_budget(None).max_steps == 30000
        assert workspace_run_budget("alpha").max_subagents == 0
        scope.value = "alpha"
        await _settle(host, pilot)
        assert steps.value == "25000"
        assert (
            screen.query_one("#settings-console-agent-max-subagents", Input).value
            == "0"
        )


@pytest.mark.asyncio
@pytest.mark.timeout(180)
@private_profile_test
async def test_workspace_budget_scope_edits_preview_save_and_inherit(request, tmp_path):
    from Tests.Chat.test_console_agent_bridge import _bridge, _run
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import workspace_run_budget

    app = _build_test_app()
    registry = app.workspace_registry_service
    for key, name in (("alpha.docs", "Alpha"), ("beta", "Beta")):
        registry.create_workspace(workspace_id=key, name=name, assistant_defaults=None)
    # Keep the same bridge across the keyboard saves to catch stale configuration.
    bridge, db, store, session, assistant_id = _bridge(tmp_path, [["Done"]])
    request.addfinalizer(db.close)
    session.workspace_id = "beta"
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())
    launches = "#settings-console-agent-max-subagents"
    turns = "#settings-console-agent-max-model-turns"
    async with host.run_test(size=(80, 24)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        scope = screen.query_one("#settings-console-budget-scope", Select)
        general = scope.value

        async def edit(selector, value):
            screen.query_one(selector, Input).focus()
            await _settle(host, pilot)
            await _edit(host, pilot, selector, value)

        async def save():
            await pilot.press("escape", "s")
            await _settle(host, pilot)

        await edit(turns, "40")
        scope.focus()
        await _settle(host, pilot)
        await pilot.press("enter", "down", "enter")
        await _settle(host, pilot)
        assert scope.value == "alpha.docs"
        assert screen.query_one(turns, Input).value == ""
        assert "General" in str(screen.query_one(turns + "-help", Static).renderable)
        await edit(launches, "0")
        preview = screen.query_one(launches + "-help", Static)
        preview.scroll_visible(animate=False)
        await _settle(host, pilot)
        painted = " ".join(_painted(host, preview).split())
        assert "Workspace" in painted and "40 × (1 + 0) = 40" in painted
        scope.value = "beta"
        await _settle(host, pilot)
        assert screen.query_one(launches, Input).value == ""
        await edit(turns, "5")
        assert workspace_run_budget("beta").max_model_turns == 2000
        await save()
        assert workspace_run_budget("beta").max_model_turns == 5
        assert workspace_run_budget("alpha.docs").max_model_turns == 40
        assert workspace_run_budget("alpha.docs").max_subagents == 0
        assert not screen._category_has_unsaved_changes(screen.active_category)
        scope.value = "alpha.docs"
        await _settle(host, pilot)
        assert screen.query_one(launches, Input).value == "0"
        await edit(STEPS, "200000")
        await save()
        assert "199999" in screen._console_behavior_result.replace(",", "")
        await _revert(host, pilot, discard=True)
        assert screen.query_one(STEPS, Input).value == ""
        await edit(launches, "")
        scope.value = general
        await _settle(host, pilot)
        assert screen.query_one(turns, Input).value == "40"
        await edit(launches, "3")
        await save()
        assert workspace_run_budget("alpha.docs").max_subagents == 3
        assert workspace_run_budget("beta").max_model_turns == 5
        tables = tomllib.loads(await asyncio.to_thread(path.read_text))["console"]
        assert tables["workspace_budgets"].get("alpha.docs", {}) == {}
        assert tables["workspace_budgets"]["beta"] == {"agent_max_model_turns": 5}

    # The chat uses Beta's turn override and inherits General's helper limit.
    outcome = await asyncio.to_thread(_run, bridge, store, session, assistant_id)
    assert outcome.status == "done"
    (primary,) = db.list_runs("conv-1")
    assert primary["budget"]["max_model_turns"] == 5
    assert primary["budget"]["max_subagents"] == 3


@pytest.mark.asyncio
@private_profile_test
async def test_zero_helpers_preview_and_invalid_result_length_on_narrow_screen(request):
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import console_run_budget

    host = _StyledDestinationHarness(_build_test_app(), "settings")
    path = Path(config.get_cli_config_path())
    launches = "#settings-console-agent-max-subagents"
    chars = "#settings-console-agent-max-subagent-result-chars"
    async with host.run_test(size=(80, 24)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        original = await asyncio.to_thread(path.read_bytes)
        screen.query_one(launches, Input).focus()
        await _settle(host, pilot)
        await _edit(host, pilot, launches, "0")
        preview = screen.query_one(launches + "-help", Static)
        preview.scroll_visible(animate=False)
        await _settle(host, pilot)
        assert "2,000 × (1 + 0) = 2,000" in " ".join(_painted(host, preview).split())
        await _edit(host, pilot, chars, "0")
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert await asyncio.to_thread(path.read_bytes) == original
        assert "at least 1" in screen._console_behavior_result
        assert console_run_budget().max_subagents == 2


@pytest.mark.asyncio
@private_profile_test
async def test_legacy_turn_capacity_allows_unrelated_edits_and_shows_actual_turns(
    request,
):
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import workspace_run_budget

    assert config.apply_settings_mutation_to_cli_config(
        {"console": {"agent_max_model_turns": 10, "agent_max_steps": 7}}
    ).fully_applied
    app = _build_test_app()
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())
    turns = "#settings-console-agent-max-model-turns"
    async with host.run_test(size=(80, 24)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        assert screen.query_one(turns, Input).value == "10"
        assert "3 turns" in str(screen.query_one(turns + "-help", Static).renderable)
        helpers = "#settings-console-agent-max-subagents"
        screen.query_one(helpers, Input).focus()
        await _settle(host, pilot)
        await _edit(host, pilot, helpers, "1")
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        saved = tomllib.loads(await asyncio.to_thread(path.read_text))["console"]
        assert saved["agent_max_model_turns"] == 10
        assert saved["agent_max_steps"] == 7
        budget = workspace_run_budget(None)
        assert (budget.max_model_turns, budget.max_steps, budget.max_subagents) == (
            3,
            7,
            1,
        )


@pytest.mark.asyncio
@private_profile_test
async def test_turn_capacity_blocks_hidden_workspace_and_keeps_drafts(request):
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import workspace_run_budget

    assert config.apply_settings_mutation_to_cli_config(
        {
            "console": {
                "agent_max_model_turns": 3,
                "agent_max_steps": 10,
                "workspace_budgets": {"lab": {"agent_max_steps": 7}},
            }
        }
    ).fully_applied
    app = _build_test_app()
    app.workspace_registry_service.create_workspace(
        workspace_id="lab", name="Research [/old]", assistant_defaults=None
    )
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())
    turns = "#settings-console-agent-max-model-turns"
    async with host.run_test(size=(80, 24)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        scope = screen.query_one("#settings-console-budget-scope", Select)
        before = await asyncio.to_thread(path.read_bytes)

        async def edit(selector, value):
            screen.query_one(selector, Input).focus()
            await _settle(host, pilot)
            await _edit(host, pilot, selector, value)

        async def save():
            await pilot.press("escape", "s")
            await _settle(host, pilot)

        await edit(turns, "4")
        await save()
        assert await asyncio.to_thread(path.read_bytes) == before
        assert "Research [/old]" in screen._console_behavior_result
        # The name is shown literally: parsed as markup it would end the app.
        result = screen.query_one("#settings-console-behavior-result", Static)
        assert "Research [/old]" in str(result.render())
        assert "10 steps" in screen._console_behavior_result
        assert screen.query_one(turns, Input).value == "4"
        assert workspace_run_budget(None).max_model_turns == 3
        scope.value = "lab"
        await _settle(host, pilot)
        warning = screen.query_one(
            "#settings-console-agent-budget-step-warning", Static
        )
        warning.scroll_visible(animate=False)
        await _settle(host, pilot)
        assert "10 steps" in " ".join(_painted(host, warning).split())
        await edit(STEPS, "")
        assert not str(warning.renderable)
        await save()
        assert workspace_run_budget(None).max_model_turns == 4
        assert workspace_run_budget("lab").max_steps == 10
        assert workspace_run_budget("lab").max_model_turns == 4
        saved = tomllib.loads(await asyncio.to_thread(path.read_text))["console"]
        assert "agent_max_steps" not in saved["workspace_budgets"].get("lab", {})


@pytest.mark.asyncio
@private_profile_test
async def test_over_limit_steps_are_refused_without_saving_a_different_runtime_budget(
    request,
):
    """A 200000-step save must not report success then run with 25000 steps."""
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import console_run_budget

    app = _build_test_app()
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())
    async with host.run_test(size=(80, 24)) as pilot:
        await _category(host, pilot, "Console Behavior")
        original = await asyncio.to_thread(path.read_bytes)
        original_runtime = console_run_budget().max_steps
        await _edit(host, pilot, STEPS, "200000")
        await pilot.press("escape", "s")
        await _settle(host, pilot)

        assert await asyncio.to_thread(path.read_bytes) == original, (
            "Settings wrote a step budget that the runtime silently replaces"
        )
        assert console_run_budget().max_steps == original_runtime
        assert host.screen.query_one(STEPS, Input).value == "200000"
        assert host.screen._category_has_unsaved_changes(host.screen.active_category)
        assert "199999" in host.screen._console_behavior_result.replace(",", "")


@pytest.mark.asyncio
@private_profile_test
async def test_legacy_over_limit_steps_display_the_runtime_fallback(request):
    """The field must not promise a legacy raw value that the run cannot use."""
    from Tests.UI.test_settings_agent_run_budget import _Screen
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import console_run_budget
    from tldw_chatbook.UI.Screens.settings_screen import AGENT_BUDGET_FIELDS_BY_KEY

    result = config.apply_settings_mutation_to_cli_config(
        {"console": {"agent_max_steps": 200000}}
    )
    assert result.file_replaced
    assert console_run_budget().max_steps == 25000
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_steps"]
    assert (
        _Screen({"agent_max_steps": 200000})._loaded_agent_budget_value(field) == 25000
    )


@pytest.mark.asyncio
# Two full keyboard passes through seven fields plus recovery and resize.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
@pytest.mark.parametrize("size", [(170, 48), (80, 24)])
@private_profile_test
async def test_budget_keyboard_save_revert_recovery_and_next_run_agree(
    request, monkeypatch, theme, size
):
    """A painted edit must survive navigation and retry, then reach the real resolver."""
    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import (
        UNLIMITED_TOOL_CALL_DEADLINE_SECONDS,
        console_run_budget,
    )
    from tldw_chatbook.UI.Screens import settings_screen as module

    app = _build_test_app()
    host = _StyledDestinationHarness(app, "settings")
    host.theme = theme
    path = Path(config.get_cli_config_path())
    fields = module.AGENT_BUDGET_FIELDS_BY_KEY

    def assert_values(screen):
        for key, _text, _attribute, value in BUDGET_VALUES:
            assert (
                float(screen.query_one(f"#{fields[key].widget_id}", Input).value)
                == value
            )

    async def save(pilot):
        if isinstance(host.screen.focused, Input):
            await pilot.press("escape")
            await pilot.pause()
        assert not isinstance(host.screen.focused, Input)
        await pilot.press("s")
        await _settle(host, pilot)

    async def focus_field(pilot, selector):
        host.screen.query_one(selector, Input).focus()
        await _settle(host, pilot)

    async def edit_values(pilot):
        # Start at the first budget field, then Tab through all seven in order.
        await focus_field(pilot, f"#{fields[BUDGET_VALUES[0][0]].widget_id}")
        for key, text, _attribute, _value in BUDGET_VALUES:
            selector = f"#{fields[key].widget_id}"
            await _edit(host, pilot, selector, text)
            control = host.screen.query_one(selector, Input)
            label = control.parent.query_one(".settings-input-label", Static)
            _assert_painted(host.screen, label)
            assert str(label.renderable) in _painted(host, label)
            assert control.value in _painted(host, control)

    async with host.run_test(size=size) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        before = await asyncio.to_thread(path.read_bytes)
        initial_budget = console_run_budget()
        initial_steps = screen.query_one(STEPS, Input).value
        estimate = "#settings-console-agent-max-subagents-help"
        initial_preview = str(screen.query_one(estimate, Static).renderable)
        assert "2,000 × (1 + 2) = 6,000" in initial_preview
        assert not screen._category_has_unsaved_changes(screen.active_category)

        # An empty or below-floor field keeps the exact draft and cannot write.
        wall = f"#{fields['agent_max_wall_seconds'].widget_id}"
        await focus_field(pilot, f"#{fields['agent_max_total_tokens'].widget_id}")
        await _edit(host, pilot, wall, "0")
        await save(pilot)
        assert await asyncio.to_thread(path.read_bytes) == before
        assert screen.query_one(wall, Input).value == "0"
        assert "at least 1" in screen._console_behavior_result

        await edit_values(pilot)
        assert "200 × (1 + 3) = 800" in str(
            screen.query_one(estimate, Static).renderable
        )
        assert await asyncio.to_thread(path.read_bytes) == before
        assert console_run_budget() == initial_budget
        warning = screen.query_one(
            "#settings-console-agent-budget-step-warning", Static
        )
        assert not str(warning.renderable)
        screen.query_one(STEPS, Input).focus()
        await _settle(host, pilot)
        await _edit(host, pilot, STEPS, "400")
        assert "134 turns" in str(warning.renderable)
        assert "134 × (1 + 3) = 536" in str(
            screen.query_one(estimate, Static).renderable
        )
        await save(pilot)
        assert "598 steps" in screen._console_behavior_result
        assert await asyncio.to_thread(path.read_bytes) == before
        assert screen.query_one(STEPS, Input).value == "400"
        await focus_field(pilot, STEPS)
        await _edit(host, pilot, STEPS, "598")

        await _category(host, pilot, "Overview")
        await _category(host, pilot, "Console Behavior")
        assert_values(screen)
        await _revert(host, pilot, discard=False)
        assert_values(screen)
        await _revert(host, pilot, discard=True)
        assert screen.query_one(STEPS, Input).value == initial_steps
        assert str(screen.query_one(estimate, Static).renderable) == initial_preview
        assert not screen._category_has_unsaved_changes(screen.active_category)
        assert await asyncio.to_thread(path.read_bytes) == before

        await edit_values(pilot)
        real_writer = config.apply_settings_mutation_to_cli_config

        writes = []

        def fail(*args, **kwargs):
            writes.append(args)
            return config.ConfigMutationResult(False, False, "before_replace")

        monkeypatch.setattr(config, "apply_settings_mutation_to_cli_config", fail)
        monkeypatch.setattr(module, "apply_settings_mutation_to_cli_config", fail)
        await save(pilot)
        assert await asyncio.to_thread(path.read_bytes) == before
        assert console_run_budget() == initial_budget
        assert screen._category_has_unsaved_changes(screen.active_category)
        assert len(writes) == 1, screen._console_behavior_result
        assert "Failed" in screen._console_behavior_result
        assert_values(screen)

        monkeypatch.setattr(
            config, "apply_settings_mutation_to_cli_config", real_writer
        )
        monkeypatch.setattr(
            module, "apply_settings_mutation_to_cli_config", real_writer
        )
        await save(pilot)
        saved = tomllib.loads(await asyncio.to_thread(path.read_text))["console"]
        runtime = console_run_budget()
        for key, _text, attribute, value in BUDGET_VALUES:
            assert saved[key] == value
            assert app.app_config["console"][key] == value
            expected = (
                UNLIMITED_TOOL_CALL_DEADLINE_SECONDS
                if key == "agent_max_tool_call_seconds"
                else value
            )
            assert getattr(runtime, attribute) == expected
        assert not screen._category_has_unsaved_changes(screen.active_category)
        receipt = screen.query_one("#settings-console-behavior-result", Static)
        receipt.scroll_visible(animate=False)
        await _settle(host, pilot)
        _assert_painted(screen, receipt)
        assert "console behavior settings saved." in " ".join(
            _painted(host, receipt).lower().split()
        )

        # The supported maximum is usable, and zero keeps the token unlimited mode.
        await focus_field(pilot, STEPS)
        await _edit(host, pilot, STEPS, "199999")
        tokens = f"#{fields['agent_max_total_tokens'].widget_id}"
        await focus_field(pilot, tokens)
        await _edit(host, pilot, tokens, "0")
        await save(pilot)
        assert console_run_budget().max_steps == 199999
        assert console_run_budget().max_total_tokens == 0
        saved = tomllib.loads(await asyncio.to_thread(path.read_text))["console"]
        assert saved["agent_max_steps"] == 199999
        await _category(host, pilot, "Overview")
        await _category(host, pilot, "Console Behavior")
        # Recheck Tab order within the budget section after remounting.
        await focus_field(pilot, f"#{fields['agent_max_model_turns'].widget_id}")
        control = await _tab_to(host, pilot, STEPS)
        assert control.value == "199999"
        help_text = screen.query_one(f"{STEPS}-help", Static)
        assert "199,999" in str(help_text.renderable)
        assert screen.query_one("#settings-save-category", Button).disabled
        other_size = (170, 48) if size == (80, 24) else (80, 24)
        for resized in (other_size, size):
            await pilot.resize_terminal(*resized)
            await _settle(host, pilot)
            focused = screen.query_one(STEPS, Input)
            assert screen.focused is focused
            _assert_painted(screen, focused)
            assert "199999" in _painted(host, focused)
