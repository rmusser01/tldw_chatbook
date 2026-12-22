"""Workspace-specific Console budget drafts and literal TOML writes (ADR-405)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ...config import (
    MAX_CONSOLE_AGENT_MAX_STEPS,
    LiteralSettingsMutation,
    apply_literal_settings_transaction_to_cli_config,
    console_steps_for_turns,
    console_turn_capacity,
    workspace_budget_overrides,
)
from ...state.settings_config_models import SettingsCategoryId

if TYPE_CHECKING:
    from ..Screens.settings_screen import AgentBudgetField, SettingsScreen

TABLE = "workspace_budgets"
_TURNS = "agent_max_model_turns"
_STEPS = "agent_max_steps"


def preview_turn_limits(screen: SettingsScreen) -> tuple[int, int]:
    """Resolve the selected draft, rejecting incomplete input in either field."""
    from ..Screens.settings_screen import AGENT_BUDGET_FIELDS_BY_KEY

    def value(key: str) -> int:
        field = AGENT_BUDGET_FIELDS_BY_KEY[key]
        return int(
            screen._normalise_agent_budget_value(
                field, screen._agent_budget_value(field)
            )
        )

    return value(_TURNS), value(_STEPS)


def budget_hint(screen: SettingsScreen, field: AgentBudgetField) -> str:
    """Show the effective deadline, turn capacity or helper cost for the draft."""
    value = screen._agent_budget_value(field)
    try:
        numeric = screen._normalise_agent_budget_value(field, value)
    except ValueError as exc:
        return str(exc)
    if field.is_float:
        if numeric == 0:
            return "0 = unlimited."
        if field.key == "agent_max_tool_call_seconds":
            from ...MCP.tool_results import (
                RESULT_WAIT_SLACK_SECONDS,
                tool_call_timeout_seconds,
            )

            mcp = screen._app_config_mapping().get("mcp")
            raw = (
                mcp.get("tool_call_timeout_seconds")
                if isinstance(mcp, Mapping)
                else None
            )
            window = tool_call_timeout_seconds(raw) + RESULT_WAIT_SLACK_SECONDS
            if not math.isfinite(window):
                return "Warning — check the MCP timeout. Retrying could run the action twice."
            if numeric < window:
                threshold = str(window).removesuffix(".0")
                return (
                    f"Warning — MCP can take {threshold} seconds. "
                    "Retrying after a timeout could run the action twice."
                )
        return f"= {screen._humanise_seconds(numeric)}."
    if field.key == "agent_max_total_tokens" and numeric == 0:
        return "0 = unlimited - no runaway-spend backstop."
    if field.key in ("agent_max_model_turns", "agent_max_subagents"):
        try:
            turns, steps = preview_turn_limits(screen)
            capacity = console_turn_capacity(steps)
            if field.key == "agent_max_model_turns":
                if turns > capacity:
                    return f"Step limit allows {capacity} turns."
                return ""
            turns = min(turns, capacity)
            helpers = int(numeric)
            total = turns * (1 + helpers)
            return (
                f"Worst-case provider turns for the main run and helpers "
                f"are {turns:,} × (1 + {helpers:,}) = {total:,}."
            )
        except ValueError:
            if field.key == "agent_max_subagents":
                return "Provider turn estimate unavailable."
    return ""


def turn_limit_message(turns: int, steps: int) -> str:
    """Explain how to fit single-tool rounds into the supported step range."""
    capacity = console_turn_capacity(steps)
    if turns <= capacity:
        return ""
    needed = console_steps_for_turns(turns)
    if needed > MAX_CONSOLE_AGENT_MAX_STEPS:
        maximum = console_turn_capacity(MAX_CONSOLE_AGENT_MAX_STEPS)
        return (
            f"The maximum of {MAX_CONSOLE_AGENT_MAX_STEPS:,} steps supports "
            f"{maximum:,} turns. Lower the turn limit to {capacity} for {steps} steps."
        )
    return (
        f"{turns} turns need at least {needed} steps. "
        f"With {steps} steps, use at most {capacity} turns."
    )


def validate_turn_limits(screen: SettingsScreen, changes: dict) -> None:
    """Validate changed pairs after applying all edits, even in hidden scopes."""
    if not changes.keys() & {_TURNS, _STEPS, TABLE}:
        return
    from ..Screens.settings_screen import AGENT_BUDGET_FIELDS_BY_KEY

    keys = (_TURNS, _STEPS)
    saved = {
        key: int(screen._loaded_agent_budget_value(AGENT_BUDGET_FIELDS_BY_KEY[key]))
        for key in keys
    }
    general = {key: changes.get(key, saved[key]) for key in keys}
    if general != saved:
        message = turn_limit_message(general[_TURNS], general[_STEPS])
        if message:
            raise ValueError(f"General defaults — {message}")

    before = loaded_tables(screen)
    after = changes.get(TABLE, before)
    for scope, name in screen._budget_workspaces.items():
        previous = before.get(scope, {})
        row = after.get(scope, {})
        if not previous and not row:
            continue
        if all(
            row.get(key) == previous.get(key)
            and (key in row or general[key] == saved[key])
            for key in keys
        ):
            continue
        message = turn_limit_message(
            row.get(_TURNS, general[_TURNS]), row.get(_STEPS, general[_STEPS])
        )
        if message:
            raise ValueError(f"{name} — {message}")


def loaded_tables(screen: SettingsScreen) -> dict:
    """Keep only editable, valid limits in the draft baseline."""
    saved = screen._console_settings().get(TABLE)
    if not isinstance(saved, Mapping):
        return {}
    return {
        key: row
        for key in saved
        if isinstance(key, str) and (row := workspace_budget_overrides(saved, key))
    }


def current_tables(screen: SettingsScreen) -> dict:
    """Read staged overrides without materializing inherited defaults."""
    draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
    if draft and TABLE in draft.values:
        return draft.values[TABLE]
    return loaded_tables(screen)


def current_row(screen: SettingsScreen) -> dict:
    """Resolve only the visible workspace while rendering live hints."""
    draft = screen._settings_drafts.get(SettingsCategoryId.CONSOLE_BEHAVIOR)
    if draft and TABLE in draft.values:
        return draft.values[TABLE].get(screen._budget_scope, {})
    return workspace_budget_overrides(
        screen._console_settings().get(TABLE), screen._budget_scope
    )


def with_edit(tables: dict, scope: str, key: str, value: object) -> dict:
    """Apply one override without mutating previously captured draft snapshots."""
    updated = dict(tables)
    row = dict(updated.get(scope, {}))
    if value == "":
        row.pop(key, None)
    else:
        row[key] = value
    if row:
        updated[scope] = row
    else:
        updated.pop(scope, None)
    return updated


def input_text(screen: SettingsScreen, field: AgentBudgetField) -> str:
    """Inherited values appear in help and placeholders, leaving the input empty."""
    scope = screen._budget_scope
    if scope:
        return str(current_row(screen).get(field.key, ""))
    return str(screen._agent_budget_value(field))


def validate_tables(screen: SettingsScreen, tables: dict) -> dict:
    """Validate all edited workspaces, including ones hidden by the selector."""
    from ..Screens.settings_screen import AGENT_BUDGET_FIELDS_BY_KEY

    validated = {}
    saved = loaded_tables(screen)
    for scope, row in tables.items():
        limits = {}
        for key, value in row.items():
            try:
                limits[key] = screen._normalise_agent_budget_value(
                    AGENT_BUDGET_FIELDS_BY_KEY[key], value
                )
            except ValueError as exc:
                if scope in screen._budget_workspaces:
                    name = screen._budget_workspaces[scope]
                    raise ValueError(f"{name} — {exc}") from exc
                # Archived since the edit: no field is left to correct it in.
                if key in saved.get(scope, {}):
                    limits[key] = saved[scope][key]
        if limits:
            validated[scope] = limits
    return validated


def save_sections(sections: dict, baseline: dict) -> dict | None:
    """Commit general settings with only changed workspace keys under one lock."""
    console = dict(sections["console"])
    tables = console.pop(TABLE)
    sets = {(name,): values for name, values in sections.items()}
    sets[("console",)] = console
    deletes = {}
    for scope in tables.keys() | baseline.keys():
        path = ("console", TABLE, scope)
        before, after = baseline.get(scope, {}), tables.get(scope, {})
        sets[path] = {k: v for k, v in after.items() if before.get(k) != v}
        deletes[path] = tuple(before.keys() - after.keys())
    result = apply_literal_settings_transaction_to_cli_config(
        lambda _: LiteralSettingsMutation(sets, deletes)
    )
    if not result.caches_reloaded or result.settings_view is None:
        return None
    return dict(result.settings_view.get("console", {}).get(TABLE, {}))
