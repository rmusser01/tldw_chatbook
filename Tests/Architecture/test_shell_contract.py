"""Contract tests for the ADR-385 Rule 7 generated shell contract JSON."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest
from textual.color import Color

from tldw_chatbook.app import TldwCli
from tldw_chatbook.Canvas.control_protocol import CONTROL_PROTOCOL_VERSION
from tldw_chatbook.css.Themes.themes import (
    _ink,
    agentic_terminal_theme,
    ensure_readable_text_hues,
)
from tldw_chatbook.Logs.protocol import (
    LOGS_PROTOCOL_SCHEMA_VERSION,
    MAX_LOGS_FILTER_TEXT_CHARS,
)
from tldw_chatbook.UI.Logs_Window import LogsWindow
from tldw_chatbook.UI.Navigation.shell_destinations import (
    ARTIFACTS_COMPATIBILITY_SHORTCUT,
    MCP_COMPATIBILITY_SHORTCUT,
    SHELL_DESTINATION_ORDER,
    SHELL_DESTINATION_SHORTCUTS,
    registered_shell_route_ids,
    resolve_shell_route,
)
from tldw_chatbook.Utils.logs_service import LEVEL_FILTERS

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "shell_contract.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_shell_contract.py"
HEX_6_RE = re.compile(r"^#[0-9A-F]{6}$")


def _load_checker_module():
    spec = importlib.util.spec_from_file_location("check_shell_contract", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_shell_contract_reproduces_byte_for_byte() -> None:
    """Committed shell_contract.json matches stdlib generation from live sources."""
    checker = _load_checker_module()
    ok, message = checker.check_shell_contract(REPO_ROOT, CONTRACT_PATH)
    assert ok, message


@pytest.mark.unit
def test_shell_contract_matches_live_routes_keybindings_and_protocol() -> None:
    """Generated routes, keybindings, and protocol constants stay lockstep with Python."""
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    assert data["protocol"] == {
        "control_protocol_version": CONTROL_PROTOCOL_VERSION,
        "logs_protocol_schema_version": LOGS_PROTOCOL_SCHEMA_VERSION,
        "max_logs_filter_text_chars": MAX_LOGS_FILTER_TEXT_CHARS,
    }

    # Destinations match SHELL_DESTINATION_ORDER + SHELL_DESTINATION_SHORTCUTS in exact order.
    dests = data["routes"]["destinations"]
    assert [d["destination_id"] for d in dests] == [
        d.destination_id for d in SHELL_DESTINATION_ORDER
    ]
    for exported, live in zip(dests, SHELL_DESTINATION_ORDER, strict=True):
        assert exported["label"] == live.label
        assert exported["accessible_label"] == live.accessible_label
        assert exported["primary_route"] == live.primary_route
        assert exported["shortcut"] == SHELL_DESTINATION_SHORTCUTS[live.destination_id]
        assert exported["purpose"] == live.purpose
        assert exported["tooltip"] == live.tooltip
        assert exported["navigation_priority"] == live.navigation_priority
        assert exported["legacy_routes"] == list(live.legacy_routes)
        assert exported["related_routes"] == list(live.related_routes)

    assert data["routes"]["compatibility_shortcuts"] == {
        "artifacts": ARTIFACTS_COMPATIBILITY_SHORTCUT,
        "mcp": MCP_COMPATIBILITY_SHORTCUT,
    }

    # Every registered shell route alias resolves identically to resolve_shell_route().
    exported_aliases = data["routes"]["route_aliases"]
    assert sorted(exported_aliases.keys()) == list(registered_shell_route_ids())
    for route_id, entry in exported_aliases.items():
        resolved = resolve_shell_route(route_id)
        assert entry == {
            "destination_id": resolved.destination_id,
            "canonical_route": resolved.canonical_route,
        }

    # Global bindings match live TldwCli.BINDINGS (excluding generated destination shortcuts).
    live_global = [
        (b.key, b.action, b.description, b.show, b.priority)
        for b in TldwCli.BINDINGS
        if not b.action.startswith("shell_destination(")
    ]
    exported_global = [
        (b["key"], b["action"], b["description"], b["show"], b["priority"])
        for b in data["keybindings"]["global"]
    ]
    assert exported_global == live_global

    # Logs bindings (including show/priority), footer hints, and level filters match live sources.
    logs_kb = data["keybindings"]["logs"]
    assert [
        (b["key"], b["action"], b["description"], b["show"], b["priority"])
        for b in logs_kb["bindings"]
    ] == [
        (b.key, b.action, b.description, b.show, b.priority)
        for b in LogsWindow.BINDINGS
    ]
    assert [(h["key"], h["label"]) for h in logs_kb["footer_hints"]] == list(
        LogsWindow.LOGS_SHORTCUTS
    )
    assert [
        (f["chip_id"], f["label"], set(f["levels"])) for f in logs_kb["level_filters"]
    ] == [
        (chip_id, label, set(levels)) for chip_id, label, levels in LEVEL_FILTERS
    ]


@pytest.mark.unit
def test_shell_contract_theme_matches_live_textual_runtime_and_contrast_floors() -> None:
    """Every exported color matches Textual's live runtime color system bit-for-bit."""
    checker = _load_checker_module()
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    theme = data["theme"]

    assert theme["default_theme"] == "agentic_terminal"
    assert theme["dark"] is True

    # Build the real Textual runtime theme & ColorSystem for agentic_terminal.
    live_theme = ensure_readable_text_hues(copy.deepcopy(agentic_terminal_theme))
    generated = live_theme.to_color_system().generate()
    surface = Color.parse(generated["surface"])

    def _runtime_hex(var_name: str) -> str:
        raw = generated.get(var_name)
        if raw is None:
            raw = live_theme.variables[var_name]
        if raw.startswith("auto") or len(raw) == 9:
            return _ink(raw, surface).hex.upper()
        return Color.parse(raw).hex.upper()

    # Palette matches Textual's generated base colors exactly.
    for key, exported_hex in theme["palette"].items():
        assert exported_hex == _runtime_hex(key), (
            f"palette.{key}: exported {exported_hex} != runtime {_runtime_hex(key)}"
        )

    # Every semantic color matches Textual's exact live composited color.
    expected_semantic = {
        "background": _runtime_hex("background"),
        "surface": _runtime_hex("surface"),
        "panel": _runtime_hex("panel"),
        "surface_raised": _runtime_hex("surface"),
        "surface_sunken": _runtime_hex("surface-darken-1"),
        "border": _runtime_hex("tldw-boundary"),
        "control_edge": _runtime_hex("tldw-boundary"),
        "text_primary": _runtime_hex("text"),
        "text_muted": _runtime_hex("text-muted"),
        "text_disabled": _runtime_hex("text-disabled"),
        "focus_bg": _runtime_hex("block-cursor-blurred-background"),
        "focus_fg": _runtime_hex("text"),
        "focus_accent": _runtime_hex("primary"),
        "active_fg": _runtime_hex("text-primary"),
        "value_fg": _runtime_hex("text-accent"),
        "status_ready": _runtime_hex("success"),
        "status_ready_readable": _runtime_hex("text-success"),
        "status_running": _runtime_hex("primary"),
        "status_info": _runtime_hex("accent"),
        "status_warning": _runtime_hex("warning"),
        "status_warning_readable": _runtime_hex("text-warning"),
        "status_error": _runtime_hex("error"),
        "status_error_readable": _runtime_hex("text-error"),
        "status_paused": _runtime_hex("warning"),
        "footer_key": _runtime_hex("footer-key-foreground"),
    }
    sem = theme["semantic_colors"]
    assert sem == expected_semantic
    for name, value in sem.items():
        assert HEX_6_RE.fullmatch(value), f"semantic_colors.{name} = {value!r} is not #RRGGBB"

    # Every $ds-* token is fully resolved (no leaked '$' variable references) and hex uppercase.
    tokens = theme["tokens"]
    assert len(tokens) >= 150
    for tok_name, tok_entry in tokens.items():
        resolved = tok_entry["resolved"]
        assert "$" not in resolved, f"Unresolved TCSS reference in ${tok_name}: {resolved!r}"
        if resolved.startswith("#"):
            assert HEX_6_RE.fullmatch(resolved), f"Non-canonical hex in ${tok_name}: {resolved!r}"

    # Readable foregrounds clear WCAG AA (4.5:1) against both surface and panel;
    # focus_fg clears AA on focus_bg; boundary clears WCAG 1.4.11 non-text 3:1.
    surfaces = (
        checker._hex_to_rgb(sem["surface"]),
        checker._hex_to_rgb(sem["panel"]),
    )
    for role in (
        "text_primary",
        "text_muted",
        "active_fg",
        "value_fg",
        "status_ready_readable",
        "status_warning_readable",
        "status_error_readable",
    ):
        rgb = checker._hex_to_rgb(sem[role])
        for s_rgb in surfaces:
            assert checker._contrast_ratio(rgb, s_rgb) >= 4.5, (
                f"{role} ({sem[role]}) failed WCAG AA contrast"
            )

    assert (
        checker._contrast_ratio(
            checker._hex_to_rgb(sem["focus_fg"]),
            checker._hex_to_rgb(sem["focus_bg"]),
        )
        >= 4.5
    )

    border_rgb = checker._hex_to_rgb(sem["border"])
    for s_rgb in surfaces:
        assert checker._contrast_ratio(border_rgb, s_rgb) >= 3.0


@pytest.mark.unit
def test_shell_contract_checker_detects_drift(tmp_path: Path) -> None:
    """Negative control: tampering with the committed file makes check_shell_contract fail."""
    checker = _load_checker_module()
    tampered = tmp_path / "shell_contract.json"
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    data["theme"]["semantic_colors"]["status_error"] = "#000000"
    tampered.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    ok, msg = checker.check_shell_contract(REPO_ROOT, tampered)
    assert ok is False
    assert "drifted" in msg
