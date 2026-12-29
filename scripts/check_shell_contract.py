#!/usr/bin/env python3
"""Generate and verify the ADR-385 Rule 7 shared shell contract JSON.

ADR-385 Rule 7 ("Generated, not copied"):
    Route ids, key bindings, and theme tokens the Rust ratatui shell needs are
    generated directly from their Python and TCSS sources into one canonical
    JSON file (``Tests/fixtures/protocol/shell_contract.json``) that both the
    Python tests and the Rust shell consume.

This script is strictly stdlib-only (no ``tldw_chatbook`` import, no Textual
import, no config/profile side effects) so it runs in milliseconds inside
``./scripts/preflight.sh`` and the install-free ``derived-artifacts.yml`` job.

To stay stdlib-only without importing Textual, the default ``agentic_terminal``
derived colors mirror Textual's exact ``ColorSystem._generate()`` CIE-Lab /
``Color.blend()`` / ``themes.py::ensure_readable_text_hues()`` math. Live
runtime parity with Textual is pinned bit-for-bit by
``Tests/Architecture/test_shell_contract.py``.

Usage:
    python scripts/check_shell_contract.py          # verify in-sync (exit 0/1)
    python scripts/check_shell_contract.py --write  # regenerate committed JSON
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any

SHELL_CONTRACT_SCHEMA_VERSION = 1

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_REL_PATH = Path("Tests/fixtures/protocol/shell_contract.json")

#: Single authoritative source-file table (used by both extractors and output metadata).
SOURCE_PATHS: dict[str, str] = {
    "control_protocol": "tldw_chatbook/Canvas/control_protocol.py",
    "logs_protocol": "tldw_chatbook/Logs/protocol.py",
    "shell_destinations": "tldw_chatbook/UI/Navigation/shell_destinations.py",
    "logs_window": "tldw_chatbook/UI/Logs_Window.py",
    "logs_service": "tldw_chatbook/Utils/logs_service.py",
    "app": "tldw_chatbook/app.py",
    "app_command_providers": "tldw_chatbook/app_command_providers.py",
    "variables_tcss": "tldw_chatbook/css/core/_variables.tcss",
    "themes": "tldw_chatbook/css/Themes/themes.py",
}

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"(?m)(^|[ \t])# .*$")
_TOKEN_STMT_RE = re.compile(r"^\s*\$(ds-[a-zA-Z0-9_-]+)\s*:\s*(.+?)\s*$", re.DOTALL)
_VAR_REF_RE = re.compile(r"^\$([a-zA-Z0-9_-]+)$")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")
_HEX_6_RE = re.compile(r"^#[0-9A-F]{6}$")
_HEX_8_RE = re.compile(r"^#[0-9a-fA-F]{8}$")
_HEX_ALPHA_PCT_RE = re.compile(
    r"^(#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3}))\s+(\d+(?:\.\d+)?)%$"
)
_AUTO_ALPHA_PCT_RE = re.compile(r"^auto(?:\s+(\d+(?:\.\d+)?)%)?$")
_RGB_FUNC_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*(\d+(?:\.\d+)?))?\s*\)$"
)


# ---------------------------------------------------------------------------
# Pure-stdlib AST helpers
# ---------------------------------------------------------------------------


def _parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_module_assignment(tree: ast.Module, name: str) -> ast.expr:
    matches: list[ast.expr] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    matches.append(node.value)
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == name
                and node.value is not None
            ):
                matches.append(node.value)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 top-level assignment for {name!r}, found {len(matches)}"
        )
    return matches[0]


def _find_class_assignment(tree: ast.Module, class_name: str, attr_name: str) -> ast.expr:
    matches: list[ast.expr] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name) and target.id == attr_name:
                            matches.append(item.value)
                elif isinstance(item, ast.AnnAssign):
                    if (
                        isinstance(item.target, ast.Name)
                        and item.target.id == attr_name
                        and item.value is not None
                    ):
                        matches.append(item.value)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 assignment for {class_name}.{attr_name}, found {len(matches)}"
        )
    return matches[0]


def _eval_expr(node: ast.expr, env: dict[str, Any] | None = None) -> Any:
    """Safely evaluate literal/name/subscript AST expressions against ``env``."""
    lookup = env or {}
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in lookup:
            return lookup[node.id]
        raise ValueError(f"Unresolved AST symbol {node.id!r}")
    if isinstance(node, ast.Tuple):
        return tuple(_eval_expr(elt, lookup) for elt in node.elts)
    if isinstance(node, ast.List):
        return [_eval_expr(elt, lookup) for elt in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_expr(elt, lookup) for elt in node.elts}
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                raise ValueError("Dict unpacking is not supported in shell contract source")
            out[_eval_expr(k_node, lookup)] = _eval_expr(v_node, lookup)
        return out
    if isinstance(node, ast.Subscript):
        container = _eval_expr(node.value, lookup)
        index = _eval_expr(node.slice, lookup)
        return container[index]
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in (
            "MappingProxyType",
            "frozenset",
            "tuple",
            "list",
            "set",
            "dict",
        ):
            if len(node.args) > 1 or node.keywords:
                raise ValueError(f"Unexpected call shape for {node.func.id}")
            if not node.args:
                empty_map: dict[str, Any] = {
                    "frozenset": frozenset(),
                    "tuple": (),
                    "list": [],
                    "set": set(),
                    "dict": {},
                    "MappingProxyType": {},
                }
                return empty_map[node.func.id]
            val = _eval_expr(node.args[0], lookup)
            if node.func.id == "frozenset":
                return frozenset(val)
            if node.func.id == "tuple":
                return tuple(val)
            if node.func.id == "list":
                return list(val)
            if node.func.id == "set":
                return set(val)
            return dict(val)
    raise ValueError(f"Unsupported AST expression {ast.dump(node)}")


def _parse_binding_call(
    node: ast.expr, env: dict[str, Any]
) -> dict[str, Any]:
    """Parse one ``Binding(...)`` AST node; fails loudly on unexpected list items.

    Captures the 5 shell-relevant ``Binding`` fields (``key``, ``action``,
    ``description``, ``show``, ``priority``); Textual-only fields such as
    ``key_display``, ``tooltip``, ``id``, and ``system`` are intentionally omitted.
    """
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Binding"
    ):
        raise ValueError(f"Expected Binding(...) call, got {ast.dump(node)}")
    positional = [_eval_expr(arg, env) for arg in node.args]
    kw: dict[str, Any] = {}
    for k in node.keywords:
        if k.arg is None:
            raise ValueError("Keyword unpacking (**kwargs) is not supported in Binding(...)")
        kw[k.arg] = _eval_expr(k.value, env)
    # Textual Binding positional order: (key, action, description, show, key_display, priority, ...)
    key = kw.get("key", positional[0] if len(positional) > 0 else "")
    action = kw.get("action", positional[1] if len(positional) > 1 else "")
    description = kw.get("description", positional[2] if len(positional) > 2 else "")
    show = bool(kw.get("show", positional[3] if len(positional) > 3 else True))
    priority = bool(kw.get("priority", positional[5] if len(positional) > 5 else False))
    return {
        "key": str(key),
        "action": str(action),
        "description": str(description),
        "show": show,
        "priority": priority,
    }


# ---------------------------------------------------------------------------
# Color / CIE-Lab / WCAG helpers (pure stdlib; exact match to Textual 8.x
# Color.blend, Color.lighten, ColorSystem._generate, and themes.py guards)
# ---------------------------------------------------------------------------


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    raw = value.strip()
    if not _HEX_COLOR_RE.fullmatch(raw):
        raise ValueError(f"Invalid hex color {value!r}")
    digits = raw[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _bt601_brightness(rgb: tuple[int, int, int]) -> float:
    return (299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2]) / 255000.0


def _contrast_pole(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (255, 255, 255) if _bt601_brightness(rgb) < 0.5 else (0, 0, 0)


def _resolve_color_over_bg(raw_value: str, bg: tuple[int, int, int]) -> str:
    """Resolve a Textual color literal into canonical opaque #RRGGBB over ``bg``."""
    raw = raw_value.strip()
    if _HEX_COLOR_RE.fullmatch(raw):
        return _rgb_to_hex(_hex_to_rgb(raw))
    if _HEX_8_RE.fullmatch(raw):
        digits = raw[1:]
        fg = (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))
        alpha = int(digits[6:8], 16) / 255.0
        return _rgb_to_hex(_blend_rgb(bg, fg, alpha))
    hex_pct = _HEX_ALPHA_PCT_RE.fullmatch(raw)
    if hex_pct:
        fg = _hex_to_rgb(hex_pct.group(1))
        alpha = max(0.0, min(1.0, float(hex_pct.group(2)) / 100.0))
        return _rgb_to_hex(_blend_rgb(bg, fg, alpha))
    auto_pct = _AUTO_ALPHA_PCT_RE.fullmatch(raw)
    if auto_pct:
        pct = 100.0 if auto_pct.group(1) is None else float(auto_pct.group(1))
        alpha = max(0.0, min(1.0, pct / 100.0))
        return _rgb_to_hex(_blend_rgb(bg, _contrast_pole(bg), alpha))
    rgb_fn = _RGB_FUNC_RE.fullmatch(raw)
    if rgb_fn:
        fg = (int(rgb_fn.group(1)), int(rgb_fn.group(2)), int(rgb_fn.group(3)))
        alpha = 1.0 if rgb_fn.group(4) is None else max(0.0, min(1.0, float(rgb_fn.group(4))))
        return _rgb_to_hex(_blend_rgb(bg, fg, alpha))
    raise ValueError(f"Unsupported Textual color expression {raw_value!r}")


def _looks_like_color_literal(value: str) -> bool:
    raw = value.strip()
    return bool(
        raw.startswith("#")
        or raw.startswith("rgb(")
        or raw.startswith("rgba(")
        or raw.startswith("auto ")
    )


def _blend_rgb(
    base: tuple[int, int, int], target: tuple[int, int, int], factor: float
) -> tuple[int, int, int]:
    """Exact replica of ``textual.color.Color.blend`` (truncating ``int()``)."""
    if factor <= 0.0:
        return base
    if factor >= 1.0:
        return target
    return (
        int(base[0] + (target[0] - base[0]) * factor),
        int(base[1] + (target[1] - base[1]) * factor),
        int(base[2] + (target[2] - base[2]) * factor),
    )


def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Exact replica of ``textual.color.rgb_to_lab``."""
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    r = pow((r + 0.055) / 1.055, 2.4) if r > 0.04045 else r / 12.92
    g = pow((g + 0.055) / 1.055, 2.4) if g > 0.04045 else g / 12.92
    b = pow((b + 0.055) / 1.055, 2.4) if b > 0.04045 else b / 12.92

    x = (r * 41.24 + g * 35.76 + b * 18.05) / 95.047
    y = (r * 21.26 + g * 71.52 + b * 7.22) / 100.0
    z = (r * 1.93 + g * 11.92 + b * 95.05) / 108.883

    off = 16.0 / 116.0
    x = pow(x, 1.0 / 3.0) if x > 0.008856 else 7.787 * x + off
    y = pow(y, 1.0 / 3.0) if y > 0.008856 else 7.787 * y + off
    z = pow(z, 1.0 / 3.0) if z > 0.008856 else 7.787 * z + off

    return (116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z))


def _lab_to_rgb(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    """Exact replica of ``textual.color.lab_to_rgb(...).clamped``."""
    l_val, a_val, b_val = lab
    y = (l_val + 16.0) / 116.0
    x = a_val / 500.0 + y
    z = y - b_val / 200.0

    off = 16.0 / 116.0
    y = pow(y, 3) if y > 0.2068930344 else (y - off) / 7.787
    x = 0.95047 * pow(x, 3) if x > 0.2068930344 else 0.122059 * (x - off)
    z = 1.08883 * pow(z, 3) if z > 0.2068930344 else 0.139827 * (z - off)

    r = x * 3.2406 + y * -1.5372 + z * -0.4986
    g = x * -0.9689 + y * 1.8758 + z * 0.0415
    b = x * 0.0557 + y * -0.2040 + z * 1.0570

    r = 1.055 * pow(r, 1.0 / 2.4) - 0.055 if r > 0.0031308 else 12.92 * r
    g = 1.055 * pow(g, 1.0 / 2.4) - 0.055 if g > 0.0031308 else 12.92 * g
    b = 1.055 * pow(b, 1.0 / 2.4) - 0.055 if b > 0.0031308 else 12.92 * b

    return (
        max(0, min(255, int(r * 255))),
        max(0, min(255, int(g * 255))),
        max(0, min(255, int(b * 255))),
    )


def _lighten_rgb(rgb: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    """Exact replica of ``textual.color.Color.lighten(amount)``."""
    l_val, a_val, b_val = _rgb_to_lab(rgb)
    return _lab_to_rgb((l_val + amount * 100.0, a_val, b_val))


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(val: int) -> float:
        c = val / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(rgb[0]) + 0.7152 * channel(rgb[1]) + 0.0722 * channel(rgb[2])


def _contrast_ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    la, lb = _relative_luminance(a), _relative_luminance(b)
    lo, hi = min(la, lb), max(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _blend_to_contrast_floor(
    color: tuple[int, int, int],
    pole: tuple[int, int, int],
    surfaces: tuple[tuple[int, int, int], ...],
    ratio: float,
    steps: int = 20,
) -> tuple[int, int, int]:
    for step in range(steps + 1):
        cand = _blend_rgb(color, pole, step / steps)
        if all(_contrast_ratio(cand, s) >= ratio for s in surfaces):
            return cand
    return pole


# ---------------------------------------------------------------------------
# Source extractors
# ---------------------------------------------------------------------------


def _extract_protocol_versions(repo_root: Path) -> dict[str, int]:
    control_tree = _parse_python(repo_root / SOURCE_PATHS["control_protocol"])
    logs_tree = _parse_python(repo_root / SOURCE_PATHS["logs_protocol"])
    return {
        "control_protocol_version": int(
            _eval_expr(_find_module_assignment(control_tree, "CONTROL_PROTOCOL_VERSION"))
        ),
        "logs_protocol_schema_version": int(
            _eval_expr(_find_module_assignment(logs_tree, "LOGS_PROTOCOL_SCHEMA_VERSION"))
        ),
        "max_logs_filter_text_chars": int(
            _eval_expr(_find_module_assignment(logs_tree, "MAX_LOGS_FILTER_TEXT_CHARS"))
        ),
    }


def _extract_routes(repo_root: Path) -> dict[str, Any]:
    path = repo_root / SOURCE_PATHS["shell_destinations"]
    tree = _parse_python(path)

    order_expr = _find_module_assignment(tree, "SHELL_DESTINATION_ORDER")
    if not isinstance(order_expr, ast.Tuple):
        raise ValueError("SHELL_DESTINATION_ORDER must be a tuple literal")

    shortcuts: dict[str, str] = _eval_expr(
        _find_module_assignment(tree, "SHELL_DESTINATION_SHORTCUTS")
    )
    artifacts_shortcut = str(
        _eval_expr(_find_module_assignment(tree, "ARTIFACTS_COMPATIBILITY_SHORTCUT"))
    )
    mcp_shortcut = str(
        _eval_expr(_find_module_assignment(tree, "MCP_COMPATIBILITY_SHORTCUT"))
    )
    routable_legacy: set[str] = set(
        _eval_expr(_find_module_assignment(tree, "_ROUTABLE_LEGACY_ROUTES"))
    )
    canonical_overrides: dict[str, str] = dict(
        _eval_expr(_find_module_assignment(tree, "_CANONICAL_ROUTE_OVERRIDES"))
    )

    destinations: list[dict[str, Any]] = []
    route_aliases: dict[str, dict[str, str]] = {}

    field_names = (
        "destination_id",
        "label",
        "primary_route",
        "purpose",
        "tooltip",
        "legacy_routes",
        "related_routes",
        "palette_aliases",
        "full_label",
        "navigation_priority",
    )

    for elt in order_expr.elts:
        if not (
            isinstance(elt, ast.Call)
            and isinstance(elt.func, ast.Name)
            and elt.func.id == "ShellDestination"
        ):
            raise ValueError(f"Expected ShellDestination(...), got {ast.dump(elt)}")
        fields: dict[str, Any] = {
            "legacy_routes": (),
            "related_routes": (),
            "palette_aliases": (),
            "full_label": None,
            "navigation_priority": 50,
        }
        for idx, arg in enumerate(elt.args):
            fields[field_names[idx]] = _eval_expr(arg)
        for kw in elt.keywords:
            if kw.arg is None:
                raise ValueError(
                    "Keyword unpacking (**kwargs) is not supported in ShellDestination(...)"
                )
            fields[kw.arg] = _eval_expr(kw.value)

        dest_id = str(fields["destination_id"])
        label = str(fields["label"])
        full_label = fields["full_label"]
        accessible_label = str(full_label) if full_label else label
        primary_route = str(fields["primary_route"])
        legacy_routes = [str(r) for r in fields["legacy_routes"]]
        related_routes = [str(r) for r in fields["related_routes"]]

        if dest_id not in shortcuts:
            raise ValueError(f"Missing shortcut in SHELL_DESTINATION_SHORTCUTS for {dest_id!r}")

        destinations.append(
            {
                "destination_id": dest_id,
                "label": label,
                "accessible_label": accessible_label,
                "primary_route": primary_route,
                "shortcut": shortcuts[dest_id],
                "purpose": str(fields["purpose"]),
                "tooltip": str(fields["tooltip"]),
                "legacy_routes": legacy_routes,
                "related_routes": related_routes,
                "navigation_priority": int(fields["navigation_priority"]),
            }
        )

        # Replicate _ROUTE_MAP construction in shell_destinations.py
        route_aliases[primary_route] = {
            "destination_id": dest_id,
            "canonical_route": primary_route,
        }
        if dest_id not in related_routes:
            route_aliases[dest_id] = {
                "destination_id": dest_id,
                "canonical_route": primary_route,
            }
        for rel in related_routes:
            route_aliases[rel] = {
                "destination_id": dest_id,
                "canonical_route": rel,
            }
        for leg in legacy_routes:
            canonical = canonical_overrides.get(
                leg,
                leg if leg in routable_legacy else primary_route,
            )
            route_aliases[leg] = {
                "destination_id": dest_id,
                "canonical_route": canonical,
            }

    expected_dest_ids = {d["destination_id"] for d in destinations}
    if set(shortcuts) != expected_dest_ids:
        raise ValueError(
            "SHELL_DESTINATION_SHORTCUTS keys drifted from SHELL_DESTINATION_ORDER: "
            f"extra={sorted(set(shortcuts) - expected_dest_ids)}, "
            f"missing={sorted(expected_dest_ids - set(shortcuts))}"
        )

    # Explicit module-level _ROUTE_MAP statements (fail closed on unsupported mutations).
    for node in tree.body:
        refs_route_map = any(
            isinstance(sub, ast.Name) and sub.id == "_ROUTE_MAP"
            for sub in ast.walk(node)
        )
        if not refs_route_map:
            continue
        # Allow initial empty _ROUTE_MAP declaration and the SHELL_DESTINATION_ORDER loop
        # and function definitions that read _ROUTE_MAP.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_ROUTE_MAP":
            if node.value is not None and _eval_expr(node.value) == {}:
                continue
            raise ValueError(f"Unsupported _ROUTE_MAP AnnAssign: {ast.dump(node)}")
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Name) and node.iter.id == "SHELL_DESTINATION_ORDER":
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "_ROUTE_MAP"
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "ResolvedShellRoute"
        ):
            key = str(_eval_expr(node.targets[0].slice))
            args = [_eval_expr(a) for a in node.value.args]
            rkw: dict[str, Any] = {}
            for k in node.value.keywords:
                if k.arg is None:
                    raise ValueError("Keyword unpacking is not supported in ResolvedShellRoute(...)")
                rkw[k.arg] = _eval_expr(k.value)
            dest = rkw.get("destination_id", args[0] if len(args) > 0 else None)
            canon = rkw.get("canonical_route", args[1] if len(args) > 1 else None)
            if dest is None or canon is None:
                raise ValueError(f"Incomplete ResolvedShellRoute for {key!r}")
            route_aliases[key] = {
                "destination_id": str(dest),
                "canonical_route": str(canon),
            }
            continue
        raise ValueError(f"Unsupported _ROUTE_MAP statement in shell_destinations.py: {ast.dump(node)}")

    return {
        "destinations": destinations,
        "compatibility_shortcuts": {
            "artifacts": artifacts_shortcut,
            "mcp": mcp_shortcut,
        },
        "route_aliases": dict(sorted(route_aliases.items())),
    }


def _extract_keybindings(repo_root: Path) -> dict[str, Any]:
    shell_tree = _parse_python(repo_root / SOURCE_PATHS["shell_destinations"])
    cmd_tree = _parse_python(repo_root / SOURCE_PATHS["app_command_providers"])
    app_tree = _parse_python(repo_root / SOURCE_PATHS["app"])
    logs_win_tree = _parse_python(repo_root / SOURCE_PATHS["logs_window"])
    logs_svc_tree = _parse_python(repo_root / SOURCE_PATHS["logs_service"])

    env = {
        "ARTIFACTS_COMPATIBILITY_SHORTCUT": _eval_expr(
            _find_module_assignment(shell_tree, "ARTIFACTS_COMPATIBILITY_SHORTCUT")
        ),
        "MCP_COMPATIBILITY_SHORTCUT": _eval_expr(
            _find_module_assignment(shell_tree, "MCP_COMPATIBILITY_SHORTCUT")
        ),
        "FOCUS_TOGGLE_PALETTE_ENTRY": _eval_expr(
            _find_module_assignment(cmd_tree, "FOCUS_TOGGLE_PALETTE_ENTRY")
        ),
    }

    # TldwCli.BINDINGS is one or more `[Binding(...), ...]` lists combined with
    # `[Binding(...) for destination in SHELL_DESTINATION_ORDER]`.
    app_bindings_expr = _find_class_assignment(app_tree, "TldwCli", "BINDINGS")

    def _flatten_add(expr: ast.expr) -> list[ast.expr]:
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return _flatten_add(expr.left) + _flatten_add(expr.right)
        return [expr]

    global_bindings: list[dict[str, Any]] = []
    for term in _flatten_add(app_bindings_expr):
        if isinstance(term, ast.List):
            global_bindings.extend(_parse_binding_call(elt, env) for elt in term.elts)
        elif isinstance(term, ast.ListComp):
            if not (
                len(term.generators) == 1
                and isinstance(term.generators[0].iter, ast.Name)
                and term.generators[0].iter.id == "SHELL_DESTINATION_ORDER"
            ):
                raise ValueError(
                    f"Unsupported comprehension in TldwCli.BINDINGS: {ast.dump(term)}"
                )
        else:
            raise ValueError(
                f"Unsupported operand in TldwCli.BINDINGS: {ast.dump(term)}"
            )

    logs_bindings_expr = _find_class_assignment(logs_win_tree, "LogsWindow", "BINDINGS")
    if not isinstance(logs_bindings_expr, ast.List):
        raise ValueError("Expected list literal for LogsWindow.BINDINGS")
    logs_bindings = [_parse_binding_call(elt, env) for elt in logs_bindings_expr.elts]

    logs_shortcuts_raw = _eval_expr(
        _find_class_assignment(logs_win_tree, "LogsWindow", "LOGS_SHORTCUTS")
    )
    logs_footer_hints = [
        {"key": str(k), "label": str(label)} for k, label in logs_shortcuts_raw
    ]

    level_filters_raw = _eval_expr(_find_module_assignment(logs_svc_tree, "LEVEL_FILTERS"))
    level_filters = [
        {
            "chip_id": str(chip_id),
            "label": str(label),
            "levels": sorted(str(lvl) for lvl in levels),
        }
        for chip_id, label, levels in level_filters_raw
    ]

    return {
        "global": global_bindings,
        "logs": {
            "bindings": logs_bindings,
            "footer_hints": logs_footer_hints,
            "level_filters": level_filters,
        },
    }


def _extract_theme_and_tokens(repo_root: Path) -> dict[str, Any]:
    themes_tree = _parse_python(repo_root / SOURCE_PATHS["themes"])
    theme_call = _find_module_assignment(themes_tree, "agentic_terminal_theme")
    if not (
        isinstance(theme_call, ast.Call)
        and isinstance(theme_call.func, ast.Name)
        and theme_call.func.id == "Theme"
    ):
        raise ValueError("Expected agentic_terminal_theme = Theme(...)")

    theme_kw: dict[str, Any] = {}
    for kw in theme_call.keywords:
        if kw.arg is None:
            raise ValueError("Keyword unpacking (**kwargs) is not supported in Theme(...)")
        theme_kw[kw.arg] = _eval_expr(kw.value)

    theme_name = str(theme_kw["name"])
    is_dark = bool(theme_kw["dark"])
    raw_vars: dict[str, str] = {
        str(k): str(v) for k, v in dict(theme_kw.get("variables", {})).items()
    }

    base_keys = (
        "primary",
        "secondary",
        "accent",
        "foreground",
        "background",
        "surface",
        "panel",
        "success",
        "warning",
        "error",
    )
    # Textual's ColorSystem._generate() emits each base color via color.lighten(0.0).hex
    # (a CIE-Lab round-trip), so mirror that exact transformation for runtime parity.
    raw_base_rgb: dict[str, tuple[int, int, int]] = {
        k: _hex_to_rgb(str(theme_kw[k])) for k in base_keys
    }
    palette: dict[str, str] = {
        k: _rgb_to_hex(_lighten_rgb(rgb, 0.0)) for k, rgb in raw_base_rgb.items()
    }

    surface_rgb = _hex_to_rgb(palette["surface"])
    panel_rgb = _hex_to_rgb(palette["panel"])
    background_rgb = _hex_to_rgb(palette["background"])
    primary_raw_rgb = raw_base_rgb["primary"]
    bg_contrast_pole = _contrast_pole(background_rgb)
    mean_surface_brightness = (
        _bt601_brightness(surface_rgb) + _bt601_brightness(panel_rgb)
    ) / 2.0
    contrast_text_rgb = (255, 255, 255) if mean_surface_brightness < 0.5 else (0, 0, 0)
    contrast_surfaces = (surface_rgb, panel_rgb)

    # Derived base variables matching Textual's ColorSystem._generate() +
    # themes.py::ensure_readable_text_hues(). Raw Textual expressions are kept in
    # raw_derived_vars so compositing against a non-surface background (e.g.
    # focus_fg on focus_bg) evaluates `auto NN%` / alpha over the true background.
    raw_derived_vars: dict[str, str] = dict(palette)
    raw_derived_vars["text"] = raw_vars["text"] if "text" in raw_vars else "auto 87%"
    raw_derived_vars["text-muted"] = (
        raw_vars["text-muted"] if "text-muted" in raw_vars else "auto 60%"
    )
    raw_derived_vars["text-disabled"] = (
        raw_vars["text-disabled"] if "text-disabled" in raw_vars else "auto 38%"
    )
    raw_derived_vars["footer-key-foreground"] = (
        raw_vars["footer-key-foreground"]
        if "footer-key-foreground" in raw_vars
        else palette["accent"]
    )

    derived_vars: dict[str, str] = dict(palette)
    for var_key in ("text", "text-muted", "text-disabled", "footer-key-foreground"):
        derived_vars[var_key] = _resolve_color_over_bg(raw_derived_vars[var_key], surface_rgb)

    # Textual generates text-<hue> as contrast_text.tint(hue.with_alpha(0.66)),
    # i.e. contrast_text.blend(hue, 0.66) using int() truncation, then
    # ensure_readable_text_hues lifts to WCAG AA (>= 4.5:1) if needed (unless
    # explicitly overridden in raw_vars, which themes.py preserves).
    for hue_key in ("primary", "accent", "success", "warning", "error"):
        var_name = f"text-{hue_key}"
        if var_name in raw_vars:
            raw_derived_vars[var_name] = raw_vars[var_name]
            derived_vars[var_name] = _resolve_color_over_bg(raw_vars[var_name], surface_rgb)
        else:
            tinted = _blend_rgb(bg_contrast_pole, raw_base_rgb[hue_key], 0.66)
            readable = _blend_to_contrast_floor(
                tinted, contrast_text_rgb, contrast_surfaces, 4.5
            )
            hex_val = _rgb_to_hex(readable)
            raw_derived_vars[var_name] = hex_val
            derived_vars[var_name] = hex_val

    # Textual ColorSystem luminosity_spread=0.15 => step=0.075 per shade.
    surface_raw_rgb = raw_base_rgb["surface"]
    surface_lighten_1 = _lighten_rgb(surface_raw_rgb, 0.075)
    surface_lighten_2 = _lighten_rgb(surface_raw_rgb, 0.15)
    surface_darken_1 = _lighten_rgb(surface_raw_rgb, -0.075)
    derived_vars["surface-lighten-1"] = _rgb_to_hex(surface_lighten_1)
    derived_vars["surface-lighten-2"] = _rgb_to_hex(surface_lighten_2)
    derived_vars["surface-darken-1"] = _rgb_to_hex(surface_darken_1)
    raw_derived_vars["surface-lighten-1"] = derived_vars["surface-lighten-1"]
    raw_derived_vars["surface-lighten-2"] = derived_vars["surface-lighten-2"]
    raw_derived_vars["surface-darken-1"] = derived_vars["surface-darken-1"]

    # block-cursor-blurred-background = primary.with_alpha(0.3) -> hex #RRGGBB4C
    # (alpha byte int(0.3 * 255) = 76), composited over surface.
    if "block-cursor-blurred-background" in raw_vars:
        raw_derived_vars["block-cursor-blurred-background"] = raw_vars[
            "block-cursor-blurred-background"
        ]
        derived_vars["block-cursor-blurred-background"] = _resolve_color_over_bg(
            raw_vars["block-cursor-blurred-background"], surface_rgb
        )
    else:
        focus_alpha_byte = int(0.3 * 255)
        raw_focus = (
            f"#{primary_raw_rgb[0]:02X}{primary_raw_rgb[1]:02X}"
            f"{primary_raw_rgb[2]:02X}{focus_alpha_byte:02X}"
        )
        raw_derived_vars["block-cursor-blurred-background"] = raw_focus
        derived_vars["block-cursor-blurred-background"] = _resolve_color_over_bg(
            raw_focus, surface_rgb
        )
    raw_derived_vars["tldw-focus-fill"] = raw_derived_vars[
        "block-cursor-blurred-background"
    ]
    derived_vars["tldw-focus-fill"] = derived_vars["block-cursor-blurred-background"]

    # themes.py:441-445: tldw-boundary starts from explicit tldw-boundary var or
    # surface-lighten-2, then blends toward pole to WCAG 3.0.
    if "tldw-boundary" in raw_vars:
        boundary_seed = _hex_to_rgb(
            _resolve_color_over_bg(raw_vars["tldw-boundary"], surface_rgb)
        )
    else:
        boundary_seed = surface_lighten_2
    derived_vars["tldw-boundary"] = _rgb_to_hex(
        _blend_to_contrast_floor(boundary_seed, contrast_text_rgb, contrast_surfaces, 3.0)
    )
    raw_derived_vars["tldw-boundary"] = derived_vars["tldw-boundary"]

    # Parse every $ds-* declaration in tldw_chatbook/css/core/_variables.tcss strictly.
    tcss_path = repo_root / SOURCE_PATHS["variables_tcss"]
    raw_tokens = _parse_tcss_tokens(tcss_path.read_text(encoding="utf-8"), tcss_path)

    def resolve_token_raw(value: str, seen: frozenset[str] = frozenset()) -> str:
        ref = _VAR_REF_RE.match(value)
        if ref:
            target = ref.group(1)
            if target in seen:
                raise ValueError(f"Cycle detected while resolving token ${target}")
            if target in raw_tokens:
                return resolve_token_raw(raw_tokens[target], seen | {target})
            if target in raw_derived_vars:
                return raw_derived_vars[target]
            raise ValueError(f"Unresolved TCSS variable reference ${target!r}")
        if "$" in value:
            raise ValueError(
                f"Unsupported compound TCSS variable expression {value!r}; "
                "extend check_shell_contract.py to resolve it explicitly"
            )
        return value

    def resolve_token(
        value: str,
        seen: frozenset[str] = frozenset(),
        *,
        bg: tuple[int, int, int] = surface_rgb,
    ) -> str:
        terminal = resolve_token_raw(value, seen)
        if _looks_like_color_literal(terminal):
            return _resolve_color_over_bg(terminal, bg)
        return terminal

    tokens: dict[str, dict[str, str]] = {}
    for name in sorted(raw_tokens):
        raw_val = raw_tokens[name]
        tokens[name] = {
            "raw": raw_val,
            "resolved": resolve_token(raw_val, frozenset({name})),
        }

    # Semantic color map strictly derived from the parsed $ds-* tokens & base palette.
    def _req_hex(token_name: str, *, bg: tuple[int, int, int] | None = None) -> str:
        if bg is not None:
            val = resolve_token(raw_tokens[token_name], frozenset({token_name}), bg=bg)
        else:
            val = tokens[token_name]["resolved"]
        if not _HEX_6_RE.fullmatch(val):
            raise ValueError(
                f"Expected token ${token_name} to resolve to a #RRGGBB hex color, got {val!r}"
            )
        return val

    focus_bg = _req_hex("ds-focus-bg")
    focus_fg = _req_hex("ds-focus-fg", bg=_hex_to_rgb(focus_bg))

    semantic_colors = {
        "background": palette["background"],
        "surface": palette["surface"],
        "panel": _req_hex("ds-surface-panel"),
        "surface_raised": _req_hex("ds-surface-raised"),
        "surface_sunken": _req_hex("ds-surface-sunken"),
        "border": _req_hex("ds-grid-line"),
        "control_edge": _req_hex("ds-control-edge"),
        "text_primary": _req_hex("ds-text-primary"),
        "text_muted": _req_hex("ds-text-muted"),
        "text_disabled": _req_hex("ds-text-disabled"),
        "focus_bg": focus_bg,
        "focus_fg": focus_fg,
        "focus_accent": _req_hex("ds-focus-accent"),
        "active_fg": _req_hex("ds-active-fg"),
        "value_fg": _req_hex("ds-value-fg"),
        "status_ready": _req_hex("ds-status-ready"),
        "status_ready_readable": _req_hex("ds-status-ready-readable"),
        "status_running": _req_hex("ds-status-running"),
        "status_info": _req_hex("ds-status-info"),
        "status_warning": _req_hex("ds-status-warning"),
        "status_warning_readable": _req_hex("ds-status-warning-readable"),
        "status_error": _req_hex("ds-status-error"),
        "status_error_readable": _req_hex("ds-status-error-readable"),
        "status_paused": _req_hex("ds-status-paused"),
        "footer_key": derived_vars["footer-key-foreground"],
    }

    # Enforce WCAG AA (4.5:1) and WCAG 1.4.11 non-text (3.0:1) contrast floors inside preflight.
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
        fg_rgb = _hex_to_rgb(semantic_colors[role])
        for surf_name, surf_rgb in (("surface", surface_rgb), ("panel", panel_rgb)):
            ratio = _contrast_ratio(fg_rgb, surf_rgb)
            if ratio < 4.5:
                raise ValueError(
                    f"semantic_colors.{role} ({semantic_colors[role]}) failed WCAG AA "
                    f"against {surf_name} ({ratio:.2f} < 4.5)"
                )
    focus_ratio = _contrast_ratio(_hex_to_rgb(focus_fg), _hex_to_rgb(focus_bg))
    if focus_ratio < 4.5:
        raise ValueError(
            f"semantic_colors.focus_fg ({focus_fg}) failed WCAG AA against focus_bg "
            f"({focus_bg}) ({focus_ratio:.2f} < 4.5)"
        )
    for role in ("border", "control_edge"):
        edge_rgb = _hex_to_rgb(semantic_colors[role])
        for surf_name, surf_rgb in (("surface", surface_rgb), ("panel", panel_rgb)):
            ratio = _contrast_ratio(edge_rgb, surf_rgb)
            if ratio < 3.0:
                raise ValueError(
                    f"semantic_colors.{role} ({semantic_colors[role]}) failed WCAG 3:1 "
                    f"against {surf_name} ({ratio:.2f} < 3.0)"
                )

    return {
        "default_theme": theme_name,
        "dark": is_dark,
        "palette": palette,
        "semantic_colors": semantic_colors,
        "tokens": tokens,
    }


def _parse_tcss_tokens(tcss_text: str, source_path: Path) -> dict[str, str]:
    """Strictly parse all semicolon-delimited ``$ds-*`` declarations from TCSS."""
    no_blocks = _COMMENT_RE.sub("", tcss_text)
    stripped = _LINE_COMMENT_RE.sub(r"\1", no_blocks)
    parts = stripped.split(";")
    trailing = parts.pop()
    if trailing.strip():
        raise ValueError(
            f"Unterminated or unexpected trailing TCSS content in {source_path}: {trailing.strip()!r}"
        )
    raw_tokens: dict[str, str] = {}
    for stmt in parts:
        cleaned = stmt.strip()
        if not cleaned:
            continue
        match = _TOKEN_STMT_RE.match(cleaned)
        if not match:
            raise ValueError(
                f"Unrecognized TCSS declaration in {source_path}: {cleaned!r}"
            )
        name = match.group(1)
        value = " ".join(match.group(2).split())
        if name in raw_tokens:
            raise ValueError(f"Duplicate TCSS token definition ${name} in {source_path}")
        raw_tokens[name] = value
    if not raw_tokens:
        raise ValueError(f"No $ds-* tokens parsed from {source_path}")
    return raw_tokens


def build_shell_contract(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Build the complete ADR-385 Rule 7 shell contract from repository sources."""
    return {
        "schema_version": SHELL_CONTRACT_SCHEMA_VERSION,
        "sources": list(SOURCE_PATHS.values()),
        "protocol": _extract_protocol_versions(repo_root),
        "routes": _extract_routes(repo_root),
        "keybindings": _extract_keybindings(repo_root),
        "theme": _extract_theme_and_tokens(repo_root),
    }


def render_shell_contract_json(repo_root: Path = REPO_ROOT) -> str:
    """Render the shell contract in canonical deterministic JSON format."""
    data = build_shell_contract(repo_root)
    return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def check_shell_contract(
    repo_root: Path = REPO_ROOT,
    output_path: Path | None = None,
) -> tuple[bool, str]:
    """Compare committed shell contract JSON against freshly generated output."""
    target = output_path or (repo_root / OUTPUT_REL_PATH)
    expected = render_shell_contract_json(repo_root)
    if not target.is_file():
        return (
            False,
            f"Missing generated shell contract at {target}; run: "
            "python scripts/check_shell_contract.py --write",
        )
    expected_bytes = expected.encode("utf-8")
    actual_bytes = target.read_bytes()
    if actual_bytes == expected_bytes:
        data = json.loads(expected)
        return (
            True,
            (
                "shell contract verified: "
                f"{len(data['routes']['destinations'])} destinations, "
                f"{len(data['routes']['route_aliases'])} route aliases, "
                f"{len(data['theme']['tokens'])} $ds-* tokens "
                f"(theme={data['theme']['default_theme']})."
            ),
        )
    if actual_bytes.replace(b"\r\n", b"\n") == expected_bytes:
        return (
            False,
            f"Shell contract {target} has non-LF line endings (CRLF detected).\n"
            "Regenerate with: python scripts/check_shell_contract.py --write",
        )
    actual = actual_bytes.decode("utf-8")
    diff_lines = list(
        difflib.unified_diff(
            actual.splitlines(),
            expected.splitlines(),
            fromfile=str(target),
            tofile="<generated>",
            n=2,
        )
    )
    preview = "\n".join(diff_lines[:40])
    return (
        False,
        f"Shell contract {target} drifted from its Python/TCSS sources.\n"
        "Regenerate with: python scripts/check_shell_contract.py --write\n"
        f"{preview}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify Tests/fixtures/protocol/shell_contract.json (ADR-385 Rule 7)."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate Tests/fixtures/protocol/shell_contract.json from source files.",
    )
    args = parser.parse_args(argv)

    target = REPO_ROOT / OUTPUT_REL_PATH
    if args.write:
        rendered = render_shell_contract_json(REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(rendered.encode("utf-8"))
        data = json.loads(rendered)
        print(
            f"Wrote {target} "
            f"({len(data['routes']['destinations'])} destinations, "
            f"{len(data['theme']['tokens'])} $ds-* tokens)."
        )
        return 0

    ok, message = check_shell_contract(REPO_ROOT, target)
    print(message, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
