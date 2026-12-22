# Tests/UI/test_settings_agent_run_budget.py
"""TASK-18600: the Agent run budget section in Settings > Console Behavior.

These exercise the screen's own staging/validation logic directly rather
than through a mounted app: the fields are table-driven, so what is
worth pinning is the table's contract (every field reaches config, floors
are refused rather than clamped, the derived step-floor warning fires) and
not repeated copies of a widget-mounting test.
"""

from __future__ import annotations

import pytest
from textual.widgets import Input

from Tests.private_profile import private_profile_test
from tldw_chatbook.state.settings_config_models import (
    SettingsCategoryId,
)
from tldw_chatbook.UI.Screens.settings_screen import (
    AGENT_BUDGET_FIELDS,
    AGENT_BUDGET_FIELDS_BY_KEY,
    AGENT_BUDGET_KEYS,
    CONSOLE_BEHAVIOR_CONSOLE_KEYS,
    CONSOLE_BEHAVIOR_SAVE_ORDER,
    SettingsScreen,
)


class _Screen:
    """The budget methods under test, bound to a bare object.

    Use a local settings snapshot for pure staging and validation logic.
    """

    def __init__(self, saved: dict | None = None):
        self._saved = saved or {}
        self._settings_drafts: dict = {}
        self.mcp = {}

    def _app_config_mapping(self) -> dict:
        return {"console": self._saved, "mcp": self.mcp}

    def _console_settings(self) -> dict:
        return self._saved

    # bind the real implementations
    _loaded_agent_budget_value = SettingsScreen._loaded_agent_budget_value
    _agent_budget_value = SettingsScreen._agent_budget_value
    _normalise_agent_budget_value = SettingsScreen._normalise_agent_budget_value
    # These two are @staticmethod on the real screen; re-wrapping keeps them
    # static here, otherwise copying them onto this class rebinds them as
    # instance methods and `self` arrives as the first argument.
    _format_agent_budget_number = staticmethod(
        SettingsScreen._format_agent_budget_number
    )
    _stage_agent_budget_value = SettingsScreen._stage_agent_budget_value
    _humanise_seconds = staticmethod(SettingsScreen._humanise_seconds)
    _agent_budget_hint = SettingsScreen._agent_budget_hint
    _agent_budget_help_text = SettingsScreen._agent_budget_help_text
    _agent_budget_step_floor_warning = SettingsScreen._agent_budget_step_floor_warning


# -- the table's contract ---------------------------------------------------


@private_profile_test
def test_run_and_helper_limits_are_exposed(request):
    """AC#1: the section covers every limit the owner asked for, and the
    per-tool-call ceiling that makes a long wall budget actually usable."""
    assert set(AGENT_BUDGET_KEYS) == {
        "agent_max_model_turns",
        "agent_max_subagents",
        "agent_max_subagent_result_chars",
        "agent_max_steps",
        "agent_max_wall_seconds",
        "agent_max_total_tokens",
        "agent_max_tool_call_seconds",
    }


@private_profile_test
def test_every_field_is_wired_into_the_console_save_path(request):
    """A field in the table but absent from these two collections would
    render, stage, and then silently fail to save."""
    for key in AGENT_BUDGET_KEYS:
        assert key in CONSOLE_BEHAVIOR_CONSOLE_KEYS, key
        assert key in CONSOLE_BEHAVIOR_SAVE_ORDER, key


@private_profile_test
def test_field_ids_and_keys_are_unique(request):
    assert len({f.widget_id for f in AGENT_BUDGET_FIELDS}) == len(AGENT_BUDGET_FIELDS)
    assert len({f.key for f in AGENT_BUDGET_FIELDS}) == len(AGENT_BUDGET_FIELDS)


@private_profile_test
def test_the_token_budget_is_presented_first(request):
    """It is the limit that actually stops a run, so it leads the section
    rather than sitting under two backstops nobody will hit."""
    assert AGENT_BUDGET_FIELDS[0].key == "agent_max_total_tokens"


# -- loading and staging ----------------------------------------------------


@private_profile_test
def test_saved_values_are_loaded(request):
    screen = _Screen({"agent_max_model_turns": 55, "agent_max_wall_seconds": 12.5})
    assert (
        screen._loaded_agent_budget_value(
            AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
        )
        == 55
    )
    assert (
        screen._loaded_agent_budget_value(
            AGENT_BUDGET_FIELDS_BY_KEY["agent_max_wall_seconds"]
        )
        == 12.5
    )


@private_profile_test
def test_unset_values_fall_back_to_the_shipped_default(request):
    screen = _Screen({})
    for field in AGENT_BUDGET_FIELDS:
        assert screen._loaded_agent_budget_value(field) == field.default


@private_profile_test
def test_staging_a_value_marks_the_draft_dirty(request):
    screen = _Screen({})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
    screen._stage_agent_budget_value(field, "77")
    draft = screen._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR]
    assert draft.values["agent_max_model_turns"] == 77
    assert draft.is_dirty


@private_profile_test
def test_staging_back_to_the_saved_value_clears_the_draft(request):
    """Otherwise Save stays enabled after a user types a change and undoes
    it, and 'no changes to save' never fires."""
    screen = _Screen({"agent_max_model_turns": 40})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
    screen._stage_agent_budget_value(field, "41")
    assert SettingsCategoryId.CONSOLE_BEHAVIOR in screen._settings_drafts
    screen._stage_agent_budget_value(field, "40")
    assert SettingsCategoryId.CONSOLE_BEHAVIOR not in screen._settings_drafts


@private_profile_test
def test_invalid_text_is_kept_staged_rather_than_discarded(request):
    """Mid-edit text ('1', on the way to '1000') must survive a re-render;
    the save path re-normalises and reports the error."""
    screen = _Screen({})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
    screen._stage_agent_budget_value(field, "not-a-number")
    draft = screen._settings_drafts[SettingsCategoryId.CONSOLE_BEHAVIOR]
    assert draft.values["agent_max_model_turns"] == "not-a-number"


# -- validation -------------------------------------------------------------


@private_profile_test
def test_below_floor_values_are_refused_not_clamped(request):
    """AC#4: silently clamping is how a 2000-turn budget quietly becomes
    something the user never chose."""
    screen = _Screen({})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
    with pytest.raises(ValueError) as exc:
        screen._normalise_agent_budget_value(field, "0")
    assert "at least" in str(exc.value)


@private_profile_test
def test_zero_is_valid_where_it_means_unlimited(request):
    screen = _Screen({})
    for key in ("agent_max_total_tokens", "agent_max_tool_call_seconds"):
        field = AGENT_BUDGET_FIELDS_BY_KEY[key]
        assert screen._normalise_agent_budget_value(field, "0") == 0


@private_profile_test
def test_non_finite_input_is_refused(request):
    screen = _Screen({})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_wall_seconds"]
    for bad in ("inf", "nan"):
        with pytest.raises(ValueError):
            screen._normalise_agent_budget_value(field, bad)


@private_profile_test
def test_large_values_are_accepted(request):
    """No ceiling: the whole point of the task is long expensive runs."""
    screen = _Screen({})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_total_tokens"]
    assert screen._normalise_agent_budget_value(field, "999999999") == 999999999


# -- the live hints ---------------------------------------------------------


@private_profile_test
def test_mcp_warning_uses_execution_and_result_wait_only(request):
    screen = _Screen()
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_tool_call_seconds"]

    def preview(value):
        screen._stage_agent_budget_value(field, value)
        return screen._agent_budget_help_text(field)

    warning = preview("64.99")
    assert "Warning" in warning and "65 seconds" in warning
    assert "retry" in warning.lower() and "twice" in warning
    assert "186" not in warning
    screen.mcp = {"approval_timeout_seconds": 900}
    for value in ("65", "66", "0", ""):
        assert "Warning" not in preview(value)
    screen.mcp["tool_call_timeout_seconds"] = "90.5"
    assert "95.5 seconds" in preview("95.49")
    assert "Warning" not in preview("95.5")
    screen.mcp["tool_call_timeout_seconds"] = 60.00001
    assert "65.00001 seconds" in preview("65")
    screen.mcp["tool_call_timeout_seconds"] = float("inf")
    assert "check the MCP timeout" in preview("65")
    screen.mcp["tool_call_timeout_seconds"] = "invalid"
    assert "65 seconds" in preview("60")
    assert "Warning" not in preview("65")
    assert "Warning" not in screen._agent_budget_help_text(
        AGENT_BUDGET_FIELDS_BY_KEY["agent_max_wall_seconds"]
    )


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (86400.0, "1d"),
        (3600.0, "1h"),
        (1800.0, "30m"),
        (90.0, "1m 30s"),
        (45.0, "45s"),
        (0.0, "unlimited"),
    ],
)
@private_profile_test
def test_seconds_are_rendered_as_a_readable_duration(request, seconds, expected):
    """86400 is not a number anyone reads as a day at a glance, and this
    field exists to be set to large values deliberately."""
    assert _Screen()._humanise_seconds(seconds) == expected


@private_profile_test
def test_the_unlimited_token_budget_says_what_it_costs_you(request):
    """Unlimited tokens remove the spending backstop despite loop detection."""
    screen = _Screen({"agent_max_total_tokens": 0})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_total_tokens"]
    hint = screen._agent_budget_hint(field)
    assert "unlimited" in hint
    assert "backstop" in hint


@private_profile_test
def test_an_invalid_value_is_explained_in_place(request):
    screen = _Screen({})
    field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
    screen._stage_agent_budget_value(field, "0")
    assert "at least" in screen._agent_budget_help_text(field)


# -- the derived step floor -------------------------------------------------


@private_profile_test
def test_no_warning_when_the_step_budget_clears_the_derived_floor(request):
    screen = _Screen({})  # shipped defaults: 25000 steps vs 5998 needed
    assert screen._agent_budget_step_floor_warning() == ""


@private_profile_test
def test_warning_when_the_step_budget_will_bind_first(request):
    """An older profile keeps both inputs visible and previews attainable turns."""
    screen = _Screen({"agent_max_model_turns": 2000, "agent_max_steps": 100})
    warning = screen._agent_budget_step_floor_warning()
    assert warning
    assert "5998" in warning
    assert "2000" in warning
    launches = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_subagents"]
    assert "34 × (1 + 2) = 102" in screen._agent_budget_help_text(launches)
    steps = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_steps"]
    screen._stage_agent_budget_value(steps, "5998")
    assert screen._agent_budget_step_floor_warning() == ""
    assert "2,000 × (1 + 2) = 6,000" in screen._agent_budget_help_text(launches)
    screen._stage_agent_budget_value(
        AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"], "66668"
    )
    warning = screen._agent_budget_step_floor_warning().replace(",", "")
    assert "66667" in warning and "199999" in warning


@private_profile_test
def test_hidden_workspace_turn_edit_and_cleared_override_use_staged_general(request):
    from tldw_chatbook.UI.Settings_Modules.workspace_budgets import validate_turn_limits

    turns = "agent_max_model_turns"
    steps = "agent_max_steps"
    table = "workspace_budgets"
    screen = _Screen({turns: 3, steps: 7, table: {"lab": {turns: 5, steps: 13}}})
    screen._budget_workspaces = {"lab": "Research"}
    screen._budget_scope = ""
    with pytest.raises(ValueError, match="Research.*16 steps"):
        validate_turn_limits(screen, {table: {"lab": {turns: 6, steps: 13}}})
    with pytest.raises(ValueError, match="Research.*13 steps"):
        validate_turn_limits(screen, {table: {"lab": {turns: 5}}})
    validate_turn_limits(screen, {steps: 13, table: {"lab": {turns: 5}}})


@private_profile_test
def test_the_warning_is_recomputed_from_staged_values(request):
    """It is a function of TWO fields, so editing either must update it --
    including before anything is saved."""
    screen = _Screen({})
    screen._stage_agent_budget_value(
        AGENT_BUDGET_FIELDS_BY_KEY["agent_max_steps"], "10"
    )
    assert screen._agent_budget_step_floor_warning()


@private_profile_test
def test_no_warning_while_a_field_is_mid_edit(request):
    """An empty or half-typed field must not flash a warning derived from
    a number the user has not finished entering."""
    screen = _Screen({})
    screen._stage_agent_budget_value(AGENT_BUDGET_FIELDS_BY_KEY["agent_max_steps"], "")
    assert screen._agent_budget_step_floor_warning() == ""


# -- it actually mounts -----------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_the_budget_section_mounts_in_console_behavior(request):
    """compose() builds these rows in a loop over the spec table, which
    is the one part of this feature the pure staging tests above cannot
    reach: a bad `with Horizontal(...)` nesting or a duplicate id would
    crash compose and leave the whole category unmounted."""
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
        _build_test_app,
        _wait_for_selector,
    )
    from Tests.UI.test_settings_configuration_hub import _open_settings_category

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        for field in AGENT_BUDGET_FIELDS:
            await _wait_for_selector(screen, pilot, f"#{field.widget_id}", timeout=8.0)
        await _wait_for_selector(
            screen, pilot, "#settings-console-agent-budget-step-warning", timeout=8.0
        )


@pytest.mark.asyncio
@private_profile_test
async def test_opening_the_category_does_not_create_a_draft(request):
    """Mounting must not stage anything. Textual fires Input.Changed when a
    widget is created with an initial `value`, so any input could open
    the category already dirty -- which would enable
    Save with nothing changed and make 'revert' meaningless."""
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
        _build_test_app,
        _wait_for_selector,
    )
    from Tests.UI.test_settings_configuration_hub import _open_settings_category

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        await _wait_for_selector(
            screen, pilot, f"#{AGENT_BUDGET_FIELDS[0].widget_id}", timeout=8.0
        )
        await pilot.pause()
        draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
        staged_budget_keys = (
            set(draft.values) & set(AGENT_BUDGET_KEYS) if draft else set()
        )
        assert not staged_budget_keys, (
            f"opening the category staged {sorted(staged_budget_keys)}"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_an_edit_saves_and_reaches_the_run_budget_resolver(request, monkeypatch):
    """The full integration the staging tests cannot cover: a user edit in
    the mounted screen is staged, saved through the real save path, written
    into the app config the resolver reads, and `console_run_budget()`
    then returns the saved number. Any broken link in that chain -- a field
    that stages but does not save, a key saved under a different name, a
    resolver reading a different key -- fails here with the exact number
    that got lost.
    """
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
        _build_test_app,
        _wait_for_selector,
    )
    from Tests.UI.test_settings_configuration_hub import (
        _open_settings_category,
        _wait_for_settings_text,
    )
    from tldw_chatbook.Chat import console_agent_bridge
    from tldw_chatbook.UI.Screens import settings_screen as settings_screen_module

    app = _build_test_app()
    app.app_config["console"] = {}
    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(190, 55)) as pilot:
        await _open_settings_category(pilot, "#settings-category-console-behavior")
        screen = _active_destination_screen(host)
        tokens_field = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_total_tokens"]
        await _wait_for_selector(
            screen, pilot, f"#{tokens_field.widget_id}", timeout=8.0
        )
        widget = screen.query_one(f"#{tokens_field.widget_id}", Input)
        widget.value = "1234567"
        screen.handle_console_agent_budget_changed(Input.Changed(widget, widget.value))
        await pilot.pause()
        await pilot.click("#settings-save-category")
        await _wait_for_settings_text(screen, pilot, "Console behavior settings saved.")

    # The save path persisted the staged value under the resolver's key...
    assert saved == [{"console": {"agent_max_total_tokens": 1234567}}]
    assert app.app_config["console"]["agent_max_total_tokens"] == 1234567
    # ...and the resolver returns it when the config it reads holds it.
    # `console_run_budget()` reads the on-disk config cache via
    # `get_cli_setting`, not this harness's in-memory `app.app_config`, so
    # pin the read to what the adapter just persisted -- the assertion is
    # that the resolver honours a saved value with no restart, which is
    # AC#2 of the task this closes.
    written = dict(app.app_config["console"])

    def _fake_get(section, key, default=None, *a, **k):
        if section != "console":
            return default
        return written.get(key, default)

    monkeypatch.setattr("tldw_chatbook.config.get_cli_setting", _fake_get, raising=True)
    budget = console_agent_bridge.console_run_budget()
    assert budget.max_total_tokens == 1234567


@private_profile_test
def test_helper_preview_tracks_drafts_and_invalid_values(request):
    screen = _Screen({"agent_max_model_turns": 20})
    launches = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_subagents"]
    chars = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_subagent_result_chars"]
    turns = AGENT_BUDGET_FIELDS_BY_KEY["agent_max_model_turns"]
    assert "20 × (1 + 2) = 60" in screen._agent_budget_help_text(launches)
    screen._stage_agent_budget_value(launches, "0")
    assert "20 × (1 + 0) = 20" in screen._agent_budget_help_text(launches)
    screen._stage_agent_budget_value(turns, "7")
    assert "7 × (1 + 0) = 7" in screen._agent_budget_help_text(launches)
    screen._stage_agent_budget_value(turns, "")
    assert "×" not in screen._agent_budget_help_text(launches)
    for field, bad in ((launches, "-1"), (chars, "0"), (chars, "1.5")):
        with pytest.raises(ValueError):
            screen._normalise_agent_budget_value(field, bad)


def test_invalid_draft_of_an_archived_workspace_does_not_block_saving():
    """Its field is gone from the screen, so nobody could correct the value."""
    from tldw_chatbook.UI.Settings_Modules.workspace_budgets import validate_tables

    screen = _Screen({"workspace_budgets": {"old": {"agent_max_steps": 40}}})
    screen._budget_workspaces = {"lab": "Lab"}
    tables = {
        "old": {"agent_max_steps": "0", "agent_max_model_turns": "9"},
        "gone": {"agent_max_steps": ""},
        "lab": {"agent_max_steps": "70"},
    }
    # Only the invalid value reverts to what was saved; valid edits go through.
    assert validate_tables(screen, tables) == {
        "old": {"agent_max_steps": 40, "agent_max_model_turns": 9},
        "lab": {"agent_max_steps": 70},
    }
    screen._budget_workspaces["old"] = "Old"
    with pytest.raises(ValueError, match="Old — Steps"):
        validate_tables(screen, tables)
