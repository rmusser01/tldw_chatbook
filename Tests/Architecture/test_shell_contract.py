"""Contract tests for the ADR-385 Rule 7 generated shell contract JSON."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest
from textual.color import Color
from textual.css.parse import substitute_references
from textual.css.tokenize import tokenize, tokenize_values

from tldw_chatbook.app import TldwCli
from tldw_chatbook.Canvas.control_protocol import CONTROL_PROTOCOL_VERSION
from tldw_chatbook.css.Themes.themes import (
    _contrast_ratio as theme_contrast_ratio,
    _ink,
    agentic_terminal_theme,
    ensure_readable_text_hues,
)
from tldw_chatbook.Logs.protocol import (
    LOGS_PROTOCOL_SCHEMA_VERSION,
    MAX_LOGS_FILTER_TEXT_CHARS,
)
from tldw_chatbook.UI.Logs_Window import LogsWindow
from tldw_chatbook.UI.Screens.logs_screen import LogsScreen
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

    # Logs bindings (including show/priority), LogsScreen mirror, footer hints, and level filters.
    assert list(LogsScreen.BINDINGS) == list(LogsWindow.BINDINGS)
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
    """Every exported color and all $ds-* tokens match Textual's live runtime engine."""
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    theme = data["theme"]

    assert theme["default_theme"] == "agentic_terminal"
    assert theme["dark"] is True

    # Build the real Textual runtime theme & ColorSystem for agentic_terminal.
    live_theme = ensure_readable_text_hues(copy.deepcopy(agentic_terminal_theme))
    generated = live_theme.to_color_system().generate()
    surface = Color.parse(generated["surface"])
    panel = Color.parse(generated["panel"])

    # Resolve _variables.tcss through Textual's actual CSS tokenizer + reference substitutor
    # using the live agentic_terminal non-ds-* variable table.
    base_css_vars = {**generated, **live_theme.variables}
    non_ds_vars = {k: v for k, v in base_css_vars.items() if not k.startswith("ds-")}
    css_var_tokens = tokenize_values(non_ds_vars)
    tcss_path = REPO_ROOT / "tldw_chatbook" / "css" / "core" / "_variables.tcss"
    tcss_text = tcss_path.read_text(encoding="utf-8")
    out_toks = list(
        substitute_references(tokenize(tcss_text, (str(tcss_path), "")), css_var_tokens)
    )

    live_ds_raw: dict[str, str] = {}
    current_name: str | None = None
    current_parts: list[str] = []
    for tok in out_toks:
        if tok.name == "variable_name":
            current_name = tok.value.lstrip("$").rstrip(":").strip()
            current_parts = []
        elif tok.name == "variable_value_end" and current_name is not None:
            if current_name.startswith("ds-"):
                live_ds_raw[current_name] = " ".join("".join(current_parts).split())
            current_name = None
            current_parts = []
        elif current_name is not None:
            current_parts.append(tok.value)

    def _resolve_live_value(raw: str, bg: Color) -> str:
        text = raw.strip()
        if text.startswith("auto ") or (
            text.startswith("#") and (len(text) == 9 or "%" in text)
        ):
            return _ink(text, bg).hex.upper()
        if text.startswith("#") or text.startswith("rgb(") or text.startswith("rgba("):
            return Color.parse(text).hex.upper()
        return text

    # Palette matches Textual's generated base colors exactly.
    for key, exported_hex in theme["palette"].items():
        expected_hex = _resolve_live_value(base_css_vars[key], surface)
        assert exported_hex == expected_hex, (
            f"palette.{key}: exported {exported_hex} != runtime {expected_hex}"
        )

    # Every $ds-* token in _variables.tcss is exported with exact Textual-resolved value.
    tokens = theme["tokens"]
    assert set(tokens.keys()) == set(live_ds_raw.keys())
    for tok_name, live_raw in sorted(live_ds_raw.items()):
        resolved = tokens[tok_name]["resolved"]
        assert "$" not in resolved, f"Unresolved TCSS reference in ${tok_name}: {resolved!r}"
        expected_val = _resolve_live_value(live_raw, surface)
        assert resolved == expected_val, (
            f"token ${tok_name}: exported {resolved!r} != Textual runtime {expected_val!r}"
        )
        if resolved.startswith("#"):
            assert HEX_6_RE.fullmatch(resolved), f"Non-canonical hex in ${tok_name}: {resolved!r}"

    # Every semantic color derives from Textual's live resolved $ds-* tokens (with
    # focus_fg composited against focus_bg rather than surface).
    focus_bg_hex = _resolve_live_value(live_ds_raw["ds-focus-bg"], surface)
    focus_bg_color = Color.parse(focus_bg_hex)
    expected_semantic = {
        "background": _resolve_live_value(base_css_vars["background"], surface),
        "surface": _resolve_live_value(base_css_vars["surface"], surface),
        "panel": _resolve_live_value(live_ds_raw["ds-surface-panel"], surface),
        "surface_raised": _resolve_live_value(live_ds_raw["ds-surface-raised"], surface),
        "surface_sunken": _resolve_live_value(live_ds_raw["ds-surface-sunken"], surface),
        "border": _resolve_live_value(live_ds_raw["ds-grid-line"], surface),
        "control_edge": _resolve_live_value(live_ds_raw["ds-control-edge"], surface),
        "text_primary": _resolve_live_value(live_ds_raw["ds-text-primary"], surface),
        "text_muted": _resolve_live_value(live_ds_raw["ds-text-muted"], surface),
        "text_disabled": _resolve_live_value(live_ds_raw["ds-text-disabled"], surface),
        "focus_bg": focus_bg_hex,
        "focus_fg": _resolve_live_value(live_ds_raw["ds-focus-fg"], focus_bg_color),
        "focus_accent": _resolve_live_value(live_ds_raw["ds-focus-accent"], surface),
        "active_fg": _resolve_live_value(live_ds_raw["ds-active-fg"], surface),
        "value_fg": _resolve_live_value(live_ds_raw["ds-value-fg"], surface),
        "status_ready": _resolve_live_value(live_ds_raw["ds-status-ready"], surface),
        "status_ready_readable": _resolve_live_value(live_ds_raw["ds-status-ready-readable"], surface),
        "status_running": _resolve_live_value(live_ds_raw["ds-status-running"], surface),
        "status_info": _resolve_live_value(live_ds_raw["ds-status-info"], surface),
        "status_warning": _resolve_live_value(live_ds_raw["ds-status-warning"], surface),
        "status_warning_readable": _resolve_live_value(live_ds_raw["ds-status-warning-readable"], surface),
        "status_error": _resolve_live_value(live_ds_raw["ds-status-error"], surface),
        "status_error_readable": _resolve_live_value(live_ds_raw["ds-status-error-readable"], surface),
        "status_paused": _resolve_live_value(live_ds_raw["ds-status-paused"], surface),
        "footer_key": _resolve_live_value(base_css_vars["footer-key-foreground"], surface),
    }
    sem = theme["semantic_colors"]
    assert sem == expected_semantic
    for name, value in sem.items():
        assert HEX_6_RE.fullmatch(value), f"semantic_colors.{name} = {value!r} is not #RRGGBB"

    # Contrast verification uses themes.py::_contrast_ratio + Color.parse directly
    # (never the generator's own helper) and includes footer_key.
    for role in (
        "text_primary",
        "text_muted",
        "active_fg",
        "value_fg",
        "status_ready_readable",
        "status_warning_readable",
        "status_error_readable",
        "footer_key",
    ):
        fg = Color.parse(sem[role])
        for surf in (surface, panel):
            assert theme_contrast_ratio(fg, surf) >= 4.5, (
                f"{role} ({sem[role]}) failed WCAG AA contrast"
            )

    assert (
        theme_contrast_ratio(Color.parse(sem["focus_fg"]), Color.parse(sem["focus_bg"]))
        >= 4.5
    )

    for role in ("border", "control_edge"):
        edge = Color.parse(sem[role])
        for surf in (surface, panel):
            assert theme_contrast_ratio(edge, surf) >= 3.0


@pytest.mark.unit
def test_shell_contract_checker_detects_drift_crlf_and_malformed_tcss(tmp_path: Path) -> None:
    """Negative controls: tampered JSON, CRLF bytes, duplicate/malformed TCSS, and 3-digit hex."""
    checker = _load_checker_module()
    tampered = tmp_path / "shell_contract.json"
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    data["theme"]["semantic_colors"]["status_error"] = "#000000"
    tampered.write_bytes(
        (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    )
    ok, msg = checker.check_shell_contract(REPO_ROOT, tampered)
    assert ok is False
    assert "drifted" in msg

    # CRLF line endings must fail byte-exact check with a clear diagnostic.
    crlf_copy = tmp_path / "shell_contract_crlf.json"
    crlf_copy.write_bytes(CONTRACT_PATH.read_bytes().replace(b"\n", b"\r\n"))
    ok_crlf, msg_crlf = checker.check_shell_contract(REPO_ROOT, crlf_copy)
    assert ok_crlf is False
    assert "CRLF" in msg_crlf

    # TCSS parser fails closed on unrecognized statements, trailing garbage, and duplicates.
    with pytest.raises(ValueError, match="Unrecognized TCSS declaration"):
        checker._parse_tcss_tokens("$not-ds: 1;", Path("fake.tcss"))
    with pytest.raises(ValueError, match="Unterminated"):
        checker._parse_tcss_tokens("$ds-a: 1; trailing", Path("fake.tcss"))
    with pytest.raises(ValueError, match="Duplicate TCSS token"):
        checker._parse_tcss_tokens("$ds-a: 1;\n$ds-a: 2;", Path("fake.tcss"))
    # Line comments with `# ` are stripped cleanly while hex colors stay intact.
    parsed = checker._parse_tcss_tokens(
        "# header comment\n$ds-a: #4cf; # trailing comment\n", Path("fake.tcss")
    )
    assert parsed == {"ds-a": "#4cf"}
    # 3-digit hex expands to canonical 6-digit #RRGGBB; unrecognized color fails loudly.
    assert checker._resolve_color_over_bg("#4cf", (16, 26, 42)) == "#44CCFF"
    with pytest.raises(ValueError, match="Unsupported Textual color"):
        checker._resolve_color_over_bg("not-a-color", (16, 26, 42))
