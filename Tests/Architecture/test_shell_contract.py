"""Contract tests for the ADR-385 Rule 7 generated shell contract JSON."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from tldw_chatbook.Canvas.control_protocol import CONTROL_PROTOCOL_VERSION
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

    # Logs bindings, footer hints, and level filters match live LogsWindow + LogsViewService.
    logs_kb = data["keybindings"]["logs"]
    assert [(b["key"], b["action"], b["description"]) for b in logs_kb["bindings"]] == [
        (b.key, b.action, b.description) for b in LogsWindow.BINDINGS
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
def test_shell_contract_theme_tokens_and_contrast_floors() -> None:
    """Every $ds-* token is exported and readable semantic colors clear WCAG contrast."""
    checker = _load_checker_module()
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    theme = data["theme"]

    assert theme["default_theme"] == "agentic_terminal"
    assert theme["dark"] is True

    # Every $ds-* token in _variables.tcss is present.
    tokens = theme["tokens"]
    assert len(tokens) >= 150
    assert "ds-surface-panel" in tokens
    assert "ds-status-error-readable" in tokens
    assert "ds-space-inline" in tokens
    assert tokens["ds-space-inline"]["resolved"] == "1"

    # Every semantic color is a concrete 6-digit uppercase hex color.
    sem = theme["semantic_colors"]
    for name, value in sem.items():
        assert HEX_6_RE.fullmatch(value), f"semantic_colors.{name} = {value!r} is not #RRGGBB"

    # Readable foregrounds clear WCAG AA (4.5:1) against both surface and panel;
    # boundary clears WCAG 1.4.11 non-text 3:1.
    surfaces = (
        checker._hex_to_rgb(sem["surface"]),
        checker._hex_to_rgb(sem["panel"]),
    )
    for role in (
        "text_primary",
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
