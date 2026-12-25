# tldw_chatbook/UI/MCP_Modules/mcp_permissions_mode.py
"""Permissions mode canvas: the allow/ask/deny matrix, kill switch, and
policy preview for the MCP Hub (Phase 4).

`MCPPermissionsMode` renders whatever `PermRow` list + kill-switch value +
preview sentence the workbench hands it -- it never touches the permission
store (T1's `MCPPermissionStore`) itself. The workbench is the SINGLE
writer: a Space press or a kill-switch toggle here only posts a message;
the workbench resolves the next state (T2's `cycle_ui_state`/`cycle_global`
already ran, client-side, to compute it) and mutates the store via T4's
typed `UnifiedMCPControlPlaneService` methods, then resyncs this canvas
with the freshly resolved matrix. Mirrors `mcp_tools_mode.py`'s "render
whatever the workbench hands you" contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.events import DescendantFocus, Key, Resize
from textual.message import Message
from textual.widgets import Button, DataTable, Input, Select, Static

from tldw_chatbook.MCP.permission_store import (
    DEFAULT_GLOBAL,
    EffectiveToolState,
    cycle_global,
    cycle_ui_state,
)
from tldw_chatbook.UI.Widgets.table_click_select import DataTableClickSelectMixin

if TYPE_CHECKING:
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool


_TABLE_COLUMNS = ("Tool", "State", "Tags")
# UX batch item 11: the Tags column is omitted entirely when no row in the
# current matrix carries a real tag -- mirrors `mcp_servers_mode.py`'s own
# per-source `_TABLE_COLUMNS_NO_SCOPE` precedent (Task 11 there): columns
# are rebuilt from scratch on every `update_matrix()` call.
_TABLE_COLUMNS_NO_TAGS = _TABLE_COLUMNS[:-1]

# task-35151: one-shot mount-echo sentinel -- the same per-instance pattern
# MCPRail's selects use (see `_ECHO_CONSUMED` in mcp_rail.py for the full
# rationale). A `Select(allow_blank=False)` ALWAYS posts one Changed for its
# constructor-time first option on mount, and that echo can be DELIVERED
# after a deep link has already selected a non-default profile (reverting
# it to "default"); consuming exactly one matching echo per Select instance
# drops the echo while a genuine default -> X -> default round trip still
# dispatches. Local twin of the rail's sentinel so the two stay consumable
# independently.
_ECHO_CONSUMED = object()

# UX batch item 10: tool rows are indented two spaces under their pinned
# "Server default — X" row -- Console/Library hierarchy idiom (label prefix
# only; row keys are unaffected).
_TOOL_ROW_INDENT = "  "

# UX batch item 4: a fixed, dimmed marker-key line under the policy preview
# -- explains the matrix's own State-column glyphs (bullet/warning/flag) and
# gives Space-cycling minimal discoverability. Static content (not derived
# from any PermRow), so it's set once at compose time rather than threaded
# through `update_matrix()`.
_LEGEND_TEXT = (
    "• override · ⚠ definition changed · ⚑ high-risk floor · "
    "≡ exact-input allows · "
    "(session) approved until Chatbook exits · "
    "Space cycles Inherit → Ask → Allow → Off"
)

# T8: exact copy pinned by the server-source governance section below --
# tests assert this verbatim, so any copy change must happen here (single
# source of truth), not by editing a literal string at each call site.
_SERVER_PROFILES_POINTER = (
    "Server-side profiles are managed in the tldw_server webui. The matrix "
    "above is chatbook's client-side gate and still applies."
)

# Wave C (F8): shown under the profile selector whenever a non-default
# tool-policy profile is selected -- the matrix reads as the whole story
# otherwise, but Console applies the profile (and persona policy may floor
# tools on top of it).
_PROFILE_HINT_TEXT = (
    "Console agents run with this profile; persona policy may still floor "
    "some tools to Ask."
)

# task-35154 (spec amendment A7 item 2): the mode's opening line, pinned
# verbatim like `_SERVER_PROFILES_POINTER` above (tests assert this exact
# copy, so any rewording happens HERE). Users flip a tool gate in Servers,
# watch this matrix not change, and conclude it is broken -- the two
# layers do different jobs: a gate off in Servers means the tool does not
# exist for agents (it can still be LISTED here -- catalog visibility is
# not the gate), while Allow/Ask/Off in this matrix governs only tools
# that pass the gate. Plain-language per the TASK-35018/35019 copy rule:
# names what the user sees (Servers, Allow/Ask/Off, this list), no config
# keys, no "registration gate" jargon. "Console agents" is this surface's
# own term (see `_PROFILE_HINT_TEXT` above).
_GATE_VS_PERMISSION_EXPLAINER = (
    "Tools turned off in Servers do not exist for Console agents — "
    "Allow/Ask/Off in this list only governs tools that are turned on."
)

# Wave C (F3): cap on how many undiscovered server names the discovery
# hint names inline before collapsing to "+N more" -- the hint is one dim
# line under the legend, not a second table.
_UNDISCOVERED_NAME_CAP = 3


def _tool_has_arg_rules(
    servers_payload: Mapping[str, Any],
    server_key: str,
    tool_name: str,
    *,
    ancestor_servers: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """Whether the STORE payload carries any EXACT-INPUT allow rule for
    one tool (task-32281) -- same raw-payload read shape as
    `_raw_tool_state()` immediately above, checked alongside it so the
    matrix's ``≡`` marker never needs its own store round-trip
    (`servers_payload` is the caller's already-loaded profile slice).

    Review round 1 (Minor 1): counts only ``args_json``-shaped rules --
    the same filter `MCPPermissionStore.list_tool_arg_rules()` applies
    (a hand-written ``{"field": ..., "pattern": ...}`` glob rule is
    never returned there either). Picked over the alternative (listing
    glob rules read-only in the inspector too) as the cheaper fix: it
    keeps the marker and the list it's advertising in agreement without
    adding a second rendering path for a rule shape this UI has never
    offered a way to CREATE (only `add_tool_arg_rule()`'s exact-input
    writer feeds this surface; glob rules are hand-edited-file-only).

    Qodo #2597 #1: `ancestor_servers` carries the rest of the selected
    profile's inheritance chain (the `default` profile's own `servers`
    slice, when a named profile is selected), because an INHERITED rule
    is just as live as a locally stored one -- `arg_rule_allows()`
    honors it and `list_tool_arg_rules()` now lists it, so the matrix
    must mark it too. Answering "does ANY chain profile carry a rule"
    needs no shadowing logic: the resolver stops at the first profile
    carrying rules, which is a profile carrying rules either way.
    """

    def _entry_has_rules(servers: Mapping[str, Any]) -> bool:
        server_entry = servers.get(server_key)
        if not isinstance(server_entry, Mapping):
            return False
        tools_entry = server_entry.get("tools")
        if not isinstance(tools_entry, Mapping):
            return False
        tool_entry = tools_entry.get(tool_name)
        if not isinstance(tool_entry, Mapping):
            return False
        rules = tool_entry.get("arg_rules")
        # `servers_payload` here may be a FROZEN snapshot (`_tool_policy_
        # inventory()`'s `read_profile_inventory_snapshot()`/`read_
        # snapshot_strict()` path, via `permission_store._freeze_
        # snapshot()`, which turns every list into a tuple) -- accept both.
        if not isinstance(rules, (list, tuple)):
            return False
        return any(
            isinstance(rule, Mapping)
            and isinstance(rule.get("args_json"), str)
            and rule.get("args_json")
            for rule in rules
        )

    return any(
        _entry_has_rules(servers) for servers in (servers_payload, *ancestor_servers)
    )


def _build_permission_preview(
    selected_server_key: str | None,
    rows: list[PermRow],
    tools_by_server: dict[str, list[HubTool]],
    labels_by_key: dict[str, str],
    effective: dict[tuple[str, str], EffectiveToolState],
    global_label: str,
    *,
    extra_override_rows: Sequence[PermRow] = (),
) -> str:
    """One plain-language sentence -- UX batch item 9: Library counts-
    line vocabulary (lowercase state words, no noun, " · " separators,
    no trailing period -- `library_ingest_state._queue_counts_line()`'s
    own precedent), scoped to the rail's currently selected server when
    that server has any discovered tools:
    `"<label>: N allow · M ask · K off — global default: <word>"`.

    With no selection (or the selected server has no discovered
    tools): `"global default: <word>"`, plus a
    `" · N overrides across M servers"` suffix when at least one
    explicit server- or tool-level override exists anywhere in `rows`
    OR `extra_override_rows` (omitted entirely when there are none,
    rather than a "0 overrides" segment nobody needs).

    Fix 2 (PR #906 review): `extra_override_rows` -- the built-in
    section's own `PermRow`s, when the caller has them
    (`_build_permission_rows()`'s own `extra_override_rows`) -- is
    counted into this suffix alongside `rows` so a persistent built-in
    override is reflected here too, matching `update_matrix()`'s own
    documented contract that this sentence "ALWAYS summarizes the
    full, UNFILTERED matrix". It plays no part in the rail-scoped
    branch immediately below: that branch only ever triggers for a
    SELECTED MCP server (`self._selected_server_key`), which the
    built-in section's pseudo server key can never be (the rail never
    lists it -- see `_builtin_permission_matrix_rows()`'s docstring).
    """
    global_word = global_label.lower()
    server_key = selected_server_key
    tools = tools_by_server.get(server_key) if server_key else None
    if tools:
        counts = {"allow": 0, "ask": 0, "deny": 0}
        for tool in tools:
            tool_effective = effective.get((tool.server_key, tool.name))
            state = tool_effective.state if tool_effective is not None else "ask"
            counts[state] = counts.get(state, 0) + 1
        label = labels_by_key.get(server_key, server_key)
        return (
            f"{label}: {counts['allow']} allow · {counts['ask']} ask · "
            f"{counts['deny']} off — global default: {global_word}"
        )
    override_rows = [
        row
        for row in rows
        if row.kind in ("server", "tool") and row.cycle_current is not None
    ] + [
        row
        for row in extra_override_rows
        if row.kind in ("server", "tool") and row.cycle_current is not None
    ]
    if not override_rows:
        return f"global default: {global_word}"
    override_servers = {row.server_key for row in override_rows}
    override_word = "override" if len(override_rows) == 1 else "overrides"
    server_word = "server" if len(override_servers) == 1 else "servers"
    return (
        f"global default: {global_word} · {len(override_rows)} {override_word} "
        f"across {len(override_servers)} {server_word}"
    )


def _undiscovered_servers_hint(snapshots: list) -> str | None:
    """One-line hint naming KNOWN servers with no discovered tools.

    Wave C (F3): a saved-but-unconnected server contributes zero rows to
    the matrix (registration/discovery precedes permission -- an
    undiscovered tool has nothing to permit yet), so "where is docs?" had
    no answer at the point of confusion. Local-source snapshots only (the
    built-in row is never "connected", and server-source records embed
    their own tool lists); `tool_count` None or 0 counts as undiscovered.
    Returns None when every known server has tools (nothing to explain).
    """
    from tldw_chatbook.MCP.readiness import ReadinessSnapshot

    disconnected: list[str] = []
    connected: list[str] = []
    for snap in snapshots:
        if not (isinstance(snap, ReadinessSnapshot) and snap.source == "local"):
            continue
        if snap.tool_count:
            continue
        # Qodo #2620 #5: zero tools on a CONNECTED local profile means a
        # failed/empty discovery -- readiness maps that to Refresh, not
        # Connect -- so the two cases name different verbs.
        (connected if snap.is_connected else disconnected).append(snap.label)
    if not disconnected and not connected:
        return None
    parts = []
    for names, verb in (
        (disconnected, "Connect"),
        (connected, "Refresh the discovery for"),
    ):
        if not names:
            continue
        shown = names[:_UNDISCOVERED_NAME_CAP]
        text = ", ".join(shown)
        if len(names) > len(shown):
            text += f", +{len(names) - len(shown)} more"
        parts.append(f"{verb} {text}")
    return (
        f"No tools yet — {'; '.join(parts)} in Servers mode to configure "
        "their permissions."
    )


# Task 1 (MCP Hub Phase 6): concrete Rich styles for `state_text()` -- the
# semantic-state-word coloring shared by every DataTable cell across the Hub
# (Servers/Tools/Permissions/Audit/Findings). A DataTable cell is plain Rich
# renderable content, not a widget of its own, so it cannot carry a CSS class
# the way `mcp_rail.py`'s rows (a Button, styled via `STATE_CSS_CLASSES`) or
# `mcp_inspector.py`'s readiness/permission Statics can -- `rich.text.Text(...,
# style=…)` needs a CONCRETE style, and Textual's `$ds-status-*`/`$success`/
# `$warning`/`$error`/`$accent` design tokens (`css/core/_variables.tcss`)
# only resolve inside a stylesheet, never inside a Python-constructed `Text`.
# Every theme in `css/Themes/themes.py` (plus the two built-in Textual
# themes) picks its own hex for those tokens, so there is no single "the"
# resolved value to read at import time -- these are a deliberate,
# theme-independent APPROXIMATION of the same four semantics (ready=success/
# green, warning=warning/amber, error=error/red, info=accent/blue-ish), the
# same concrete-named-color fallback `Widgets/status_widget.py`'s
# `StatusMessage.format()` already uses for its own Rich `Text` styling.
# `error` intentionally stays a plain (not `bright_`) red -- the Tools/
# Permissions "Off" state this also colors is a deliberate, common user
# choice, not necessarily a fault, so it should read as "blocked" rather
# than "alarm". `muted` has no color at all (the `dim` attribute only) --
# used for a "—" no-data placeholder, the same visual weight `$text-muted`
# gets elsewhere in this module (see `#mcp-perm-legend`'s BUNDLED_CSS rule
# above).
_STATE_TEXT_STYLES: dict[str, str] = {
    "ready": "green",
    "warning": "yellow",
    "error": "red",
    "info": "cyan",
    "muted": "dim",
}


def state_text(label: str, kind: str) -> Text:
    """Style one already-formatted state-cell label with its semantic color.

    Shared by every DataTable cell across the Hub that renders a state word
    (Servers Status, Tools/Permissions State, Audit Decision/Outcome,
    Findings Severity) -- the single place `kind -> style` is defined, so no
    call site duplicates the color table. `label` is rendered VERBATIM
    (already fully formatted -- e.g. `format_tool_state_label()`'s "Ask ⚠",
    or a `ReadinessSnapshot.badge_text()` glyph+label pair) and markup is
    never parsed (`Text()`'s plain constructor -- the same discipline every
    other cell in these tables already uses, see e.g. `mcp_servers_mode.py`'s
    own markup-injection comment) -- a user/remote-controlled label can't
    inject styling this way.

    Args:
        label: The cell's already-formatted text, rendered as-is.
        kind: One of `"ready"|"warning"|"error"|"info"|"muted"`. Anything
            else falls back to no style at all (plain text) rather than
            raising -- mirrors `EffectiveToolState.ui_label`'s own
            defensive fallback for a state value this code hasn't seen.

    Returns:
        `label` wrapped in a `rich.text.Text`, styled per `kind` (or
        unstyled plain text for an unrecognized `kind`). Never parses
        markup out of `label`.
    """
    return Text(label, style=_STATE_TEXT_STYLES.get(kind, ""))


def tool_state_kind(effective: EffectiveToolState) -> str:
    """Map one resolved tool verdict to `state_text()`'s kind bucket.

    Allow is the "safe" ready state, ask is worth a second look (warning),
    deny ("Off" in the UI) is blocked (error). `config_changed`/
    `risk_floored` downgrades both resolve `effective.state` to `"ask"`
    themselves (see `permission_store.resolve_effective_state()`) before
    this ever runs, so the ⚠/⚑ marker `format_tool_state_label()` bakes into
    the label is orthogonal to this color -- no extra branch needed for
    either.

    Args:
        effective: The resolved tool verdict (`.state` is one of
            `"allow"|"ask"|"deny"`, or anything else for an unrecognized
            value).

    Returns:
        `state_text()`'s `kind` bucket -- `"ready"`, `"warning"`, or
        `"error"` for a recognized `effective.state`, else `"muted"`.
    """
    return {"allow": "ready", "ask": "warning", "deny": "error"}.get(
        effective.state, "muted"
    )


def format_tool_state_label(effective: EffectiveToolState) -> str:
    """Format a tool row's State cell: the UI label plus its origin marker.

    T8: module-level (was `MCPWorkbench._tool_state_label`, a staticmethod
    in mcp_workbench.py) so both `MCPToolsMode` (the cross-server catalog's
    own State column) and `MCPWorkbench` (this canvas's own matrix rows,
    `PermRow.state_label`) render an `EffectiveToolState` identically
    without either duplicating the marker-precedence logic or importing
    from the other (mcp_workbench.py composes both mode canvases, so a
    mode canvas importing back from it would be circular) -- this widget
    module has no dependents of its own, so it's the natural shared home.

    Precedence mirrors `resolve_effective_state()`'s own downgrade order
    (T2) -- `config_changed` and `risk_floored` are mutually exclusive (the
    former only ever fires for an explicit `tool_override`, the latter only
    for an *inherited* origin), so checking both ahead of the plain
    override bullet is unambiguous: "Ask ⚠" (rug-pull downgrade), "Ask ⚑"
    (high-risk floor), "Allow •" (a plain, undowngraded explicit override),
    or a bare label (plain inherited value, no marker at all).
    """
    if effective.config_changed:
        return f"{effective.ui_label} ⚠"
    if effective.risk_floored:
        return f"{effective.ui_label} ⚑"
    if effective.origin == "tool_override":
        return f"{effective.ui_label} •"
    return effective.ui_label


def _profile_text(value: Any) -> str:
    """Defensive string coercion for one raw governance-profile field --
    mirrors `hub_tool_catalog.py`'s own `_text()` helper (not imported
    directly: that module is tool-catalog-specific and this is a
    permissions-only concern)."""
    return str(value).strip() if value is not None else ""


def _profile_display_text(profile: Mapping[str, Any]) -> str:
    """Render one raw `permission_profiles` entry's name/id defensively --
    the wire shape isn't pinned down (server-side product, versioned
    independently), so every key is optional, mirroring
    `hub_tool_catalog.server_tools_from_inventory()`'s own tolerant-of-
    missing-keys reads."""
    name = _profile_text(profile.get("name")) or _profile_text(profile.get("label"))
    profile_id = _profile_text(profile.get("id")) or _profile_text(
        profile.get("profile_id")
    )
    if name and profile_id:
        return f"{name} ({profile_id})"
    if name:
        return name
    if profile_id:
        return profile_id
    return "Unnamed profile"


# Row-key formats (spec-verbatim, see task-6-brief.md): the pinned global
# row is a fixed literal key; a pinned server-default row is
# "__server__::<server_key>"; a tool row's key is `HubTool.tool_id`
# ("<server_key>::<name>") -- built inline below from `PermRow.server_key`/
# `tool_name` rather than importing `HubTool` just for its property.
_GLOBAL_ROW_KEY = "__global__"


def _server_row_key(server_key: str) -> str:
    return f"__server__::{server_key}"


@dataclass(frozen=True)
class PermRow:
    """One rendered matrix row -- the workbench's render-ready projection
    of the pinned global/server-default row or a tool row.

    Attributes:
        kind: One of `"global"|"server"|"tool"`.
        server_key: The owning server's stable key (`""` for the pinned
            global row, which owns no server).
        server_label: Human-readable server label (`""` for the global
            row).
        tool_name: Tool name for a `"tool"` row; `None` for `"global"`/
            `"server"` rows.
        state_label: Fully formatted State-cell text -- the origin marker
            (override bullet `"•"`, rug-pull `"⚠"`, risk-floor `"⚑"`, or no
            marker at all for a plain inherited value) is already baked in
            by the workbench (T2's `EffectiveToolState`); this widget
            renders it verbatim, never re-derives it.
        tags_label: Tags-cell text (comma-joined tags, or `"—"` for a
            tagless tool or a pinned global/server row).
        cycle_current: The raw STORE value this row's Space press cycles
            FROM -- `None`|`"allow"`|`"ask"`|`"deny"`, i.e. exactly what
            `cycle_ui_state()`/`cycle_global()` (T2) expect as input. This
            is NOT the same as the resolved state `state_label` describes:
            an inherited tool row's `cycle_current` is `None` (nothing set
            at the tool level yet) even though its `state_label` shows the
            resolved "Ask"/"Allow"/"Off" it inherited.
    """

    kind: str
    server_key: str
    server_label: str
    tool_name: str | None
    state_label: str
    tags_label: str
    cycle_current: str | None


@dataclass(frozen=True)
class PermissionProfileContext:
    """Immutable authority captured by one permissions render."""

    profile_id: str
    selector_generation: int
    policy_digest: str
    revision: int | None
    policy_chain_digest: str = ""


@dataclass(frozen=True)
class ToolPolicyProfileOption:
    """One local Tool-policy selector entry."""

    profile_id: str
    origin: str
    available: bool = True


# `PermRow.state_label` never carries the raw resolved state (`allow`/
# `ask`/`deny`) itself -- only the already-formatted UI word
# (`EffectiveToolState.ui_label`, "Allow"/"Ask"/"Off" -- or "Unknown" for
# a gate_error-origin fail-closed verdict, task-2870) plus an
# optional trailing marker glyph. The matrix's rows (global/server/tool, all
# built by `mcp_workbench.py`'s `_build_permission_rows()`) don't carry an
# `EffectiveToolState` object the way `mcp_tools_mode.py`'s `_apply_filter()`
# does -- resolving `state_text()`'s kind from the label's own leading word
# instead avoids threading a new field through `PermRow` (and every
# `mcp_workbench.py` construction site) for a value fully determined by the
# word already there.
_STATE_LABEL_KIND: dict[str, str] = {"Allow": "ready", "Ask": "warning", "Off": "error"}


def _perm_row_kind(state_label: str) -> str:
    return _STATE_LABEL_KIND.get(state_label.split(" ", 1)[0], "muted")


def _row_key(row: PermRow) -> str:
    if row.kind == "global":
        return _GLOBAL_ROW_KEY
    if row.kind == "server":
        return _server_row_key(row.server_key)
    return f"{row.server_key}::{row.tool_name}"


def _kill_switch_label(value: bool) -> str:
    """Render the kill-switch toggle Button's label.

    UX batch items 2+3: Console/Library deliberately avoid Textual
    Checkbox/Switch (see `library_skills_canvas.skill_user_invocable_label()`
    and the rationale docstring at `library_notes_canvas.py`'s sync-panel
    compose method -- neither control renders reliably in this app's
    canvases). Spelling the boolean out in the label itself also resolves
    the checked-polarity trap a Checkbox would have here (checked == tool
    calls BLOCKED, an inverted "checked means on" reading) and the
    invisible-unchecked-glyph CSS problem the old Checkbox needed a
    defensive `min-height` bundle workaround for (T6/T9) -- both moot for a
    Button.

    task-545/T6: worded as a global tool kill switch, not an MCP-only one
    -- `BuiltinToolGate._kill_switch()` reads the exact same
    `service.get_kill_switch()`/`set_kill_switch()` pair this Button
    drives, so flipping it also disables every built-in tool
    (calculator/datetime today), not just MCP-sourced ones. The label
    said "block MCP tools in chat" before built-in gating existed; that
    reading is now misleading (the switch already blocks both), so it
    reads as "tool calls" here to cover both -- the tooltip already used
    this same "chat tool calls" phrasing (see `compose()` below).

    task-2242: title-cased plain label ("Block all tool calls in chat:
    On/Off") -- the old lowercase "block tool calls in chat: no" read as
    telegraphic chrome for a global toggle. The built-in-tools blast
    radius sits on the persistent `#mcp-perm-kill-switch-hint` line under
    the button (a tooltip only shows on hover).
    """
    return f"Block all tool calls in chat: {'On' if value else 'Off'} ▸"


def _tool_column_text(row: PermRow) -> str:
    if row.kind == "global":
        return "Global default"
    if row.kind == "server":
        return f"Server default — {row.server_label}"
    return f"{_TOOL_ROW_INDENT}{row.tool_name or ''}"


class MCPPermissionsTable(DataTable):
    """Report matrix geometry after enclosing scrollbars settle."""

    class Resized(Message, namespace="mcp_permissions_table"):
        """The matrix viewport changed independently of its outer canvas."""

    def on_resize(self, event: Resize) -> None:
        """Notify the parent that the permission matrix viewport changed.

        Args:
            event: Resize notification for this table.
        """
        self.post_message(self.Resized())


class MCPPermissionsMode(DataTableClickSelectMixin, VerticalScroll):
    """Canvas for the Permissions mode: kill switch, matrix, policy preview."""

    BUNDLED_CSS = """
    MCPPermissionsMode {
        width: 1fr;
        height: 100%;
        min-height: 0;
        overflow-y: auto;
        overflow-x: hidden;
    }
    /* Task 4 (MCP Hub Phase 6): the free-text filter Input sits directly
    above the matrix table -- this canvas has exactly one filter control
    (unlike MCPToolsMode's paired text+server-Select bar), so no wrapping
    toolbar/Horizontal is needed; Textual's own Input defaults (width:
    100%, height: 3, bordered) already give it sane geometry as a lone
    child of this Vertical -- verified empirically (both with and without
    an explicit `height: auto` override, the Input's OUTER geometry
    resolves to the same 3-row bordered box either way). Pinned here
    anyway as the single source of truth for its intended (auto-hugging,
    single-line) shape, mirroring every other geometry rule in this
    block. T6 note: any BUNDLE-layer override (mirrors this file's own
    `#mcp-perm-table`/`#mcp-perm-preview` rules in `_agentic_terminal.tcss`,
    T9) is that task's own dual-layer CSS pass -- added only if the real
    bundled stylesheet is later found to collapse this Input's geometry,
    same "verify against the bundled-CSS harness before landing a bundle
    fix" discipline `mcp_audit_mode.py`'s own filter-Input comment
    documents for its sibling Selects. No bundle edit lands with this
    task. */
    #mcp-perm-filter-text {
        height: auto;
        min-height: 0;
    }
    /* Mirrors MCPToolsMode/MCPServersMode's own #mcp-tools-table /
    #mcp-servers-table rule (T7, P3 UX batch): height: auto + max-height so
    the table hugs its own row count instead of ballooning to fill the
    canvas, leaving room for the preview strip below it. */
    #mcp-perm-table {
        height: auto;
        max-height: 70%;
        min-height: 4;
    }
    #mcp-perm-preview {
        height: auto;
        min-height: 0;
    }
    /* UX batch item 4: the legend is a single dimmed hint line -- same
    muted tier as the disabled-inspector-action-button color
    (mcp_inspector.py's Button.mcp-inspector-action:disabled) and Library's
    own `.library-prompt-field-hint` (library_skills_canvas.py). Uses the
    raw `$text-muted` token rather than the project's `$ds-text-muted`
    alias, same rationale as mcp_inspector.py's own disabled-button rule:
    this widget's unit tests mount it without the app-wide tcss bundle
    where the `$ds-*` aliases are defined. */
    #mcp-perm-legend {
        height: auto;
        min-height: 0;
        color: $text-muted;
    }
    /* Wave C (F8): the non-default-profile hint is the same quiet, dimmed
    one-liner tier as the kill-switch hint below. */
    #mcp-perm-profile-hint {
        height: auto;
        min-height: 0;
        color: $text-muted;
        padding: 0 1;
    }
    /* task-2242: the kill-switch scope hint is the same quiet, dimmed
    one-liner tier as the legend below the matrix. */
    #mcp-perm-kill-switch-hint {
        height: auto;
        min-height: 0;
        color: $text-muted;
        padding: 0 1;
    }
    /* task-35154: the gate-vs-permission explainer is the same quiet,
    dimmed one-liner tier as the kill-switch hint -- informational chrome
    above the profile selector, never a competing headline. */
    #mcp-perm-explainer {
        height: auto;
        min-height: 0;
        color: $text-muted;
        padding: 0 1;
    }
    /* T8: the server-source governance section is a plain read-only
    listing (a handful of Static rows at most) -- hugs its own content,
    same rationale as #mcp-perm-preview immediately above. */
    #mcp-perm-server-profiles-slot {
        height: auto;
        min-height: 0;
    }
    /* TASK-18928: the suggestion-review table hugs its row count like
    #mcp-perm-table, capped so a long review list can never crowd out the
    matrix above it. */
    #mcp-perm-suggestions-table {
        height: auto;
        max-height: 12;
        min-height: 0;
    }
    #mcp-perm-suggestions-label,
    #mcp-perm-suggestions-hint {
        height: auto;
        min-height: 0;
        color: $text-muted;
    }
    """

    BINDINGS = [
        Binding("space", "cycle_state", "Cycle permission", show=False),
        # TASK-18928: suggestion-review actions (htop-style single letters,
        # ADR-299). All four act ONLY while the suggestions table holds
        # focus (see `_focused_suggestion_row`), so they can never fire
        # from the permission matrix and vice versa.
        Binding("a", "accept_suggestion", "Accept suggestion", show=False),
        Binding("d", "dismiss_suggestion", "Dismiss suggestion", show=False),
        Binding("r", "restore_suggestion", "Restore dismissed", show=False),
        Binding("c", "clear_suggestion_dismissals", "Clear dismissals", show=False),
    ]

    class RecoveryReviewRequested(Message, namespace="mcp_permissions_mode"):
        """Request explicit review of the current restored MCP roots."""

    class StateCycleRequested(Message, namespace="mcp_permissions_mode"):
        """Posted by a Space press on the matrix's cursor row.

        `row_kind` is `"global"|"server"|"tool"`; `new_state` is whatever
        `cycle_ui_state()`/`cycle_global()` (T2) resolved from the row's own
        `cycle_current` -- `None` is legal for a `"server"`/`"tool"` row
        (Inherit) but never for `"global"` (T2's `cycle_global` has no
        Inherit rung). The WORKBENCH mutates the store via T4's typed
        methods and resyncs this canvas; this widget never touches the
        store itself.
        """

        def __init__(
            self,
            row_kind: str,
            server_key: str,
            tool_name: str | None,
            new_state: str | None,
            profile_context: PermissionProfileContext | None = None,
        ) -> None:
            super().__init__()
            self.row_kind = row_kind
            self.server_key = server_key
            self.tool_name = tool_name
            self.new_state = new_state
            self.profile_context = profile_context

    class ToolPolicyProfileSelected(Message, namespace="mcp_permissions_mode"):
        """Requests selection of one local Tool policy profile."""

        def __init__(self, profile_id: str) -> None:
            super().__init__()
            self.profile_id = profile_id

    class KillSwitchToggled(Message, namespace="mcp_permissions_mode"):
        """Posted once per press of `#mcp-perm-kill-switch` (a Library-style
        toggle Button, not a Checkbox -- see `_kill_switch_label()`).
        `value` is the NEXT state (`not` whatever `update_matrix()` last
        synced this widget to) -- the workbench applies it and resyncs this
        canvas with the resolved value, same single-writer contract as
        `StateCycleRequested`."""

        def __init__(self, value: bool) -> None:
            super().__init__()
            self.value = value

    # -- TASK-18928: suggestion review messages (single-writer contract --
    # the workbench applies every mutation through the control-plane
    # service and resyncs this canvas; the widget never touches the store).

    class SuggestionAcceptRequested(Message, namespace="mcp_permissions_mode"):
        """Accept one mined suggestion: persist a real Always-allow entry."""

        def __init__(
            self,
            server_key: str,
            tool_name: str,
            *,
            definition_hash: str = "",
            profile_context: PermissionProfileContext | None = None,
        ) -> None:
            super().__init__()
            self.server_key = server_key
            self.tool_name = tool_name
            self.definition_hash = definition_hash
            self.profile_context = profile_context

    class SuggestionDismissRequested(Message, namespace="mcp_permissions_mode"):
        """Dismiss one suggestion so it is not re-proposed."""

        def __init__(self, server_key: str, tool_name: str) -> None:
            super().__init__()
            self.server_key = server_key
            self.tool_name = tool_name

    class SuggestionRestoreRequested(Message, namespace="mcp_permissions_mode"):
        """Restore one dismissed suggestion (it may be proposed again)."""

        def __init__(self, server_key: str, tool_name: str) -> None:
            super().__init__()
            self.server_key = server_key
            self.tool_name = tool_name

    class SuggestionDismissalsClearRequested(Message, namespace="mcp_permissions_mode"):
        """Clear every remembered dismissal (the review surface's reset)."""

        def __init__(self) -> None:
            super().__init__()

    class RowSelected(Message, namespace="mcp_permissions_mode"):
        """Posted when the user selects a matrix row (Enter/click on the
        DataTable's cursor row) -- mirrors `MCPToolsMode.on_data_table_row_
        selected()`'s own Enter/click precedent (not every cursor move, see
        `action_cycle_state()`'s Space-only bare-cursor-move handling
        above). Carries the resolved `PermRow`'s identity so `MCPWorkbench`
        can route it without re-parsing the row key: `row_kind` is
        `"global"|"server"|"tool"`; `server_key`/`tool_name` are `""`/`None`
        for the pinned global row, the owning server key (`tool_name=None`)
        for a pinned server-default row, and the tool's own fields for a
        `"tool"` row.
        """

        def __init__(
            self,
            row_kind: str,
            server_key: str,
            tool_name: str | None,
            profile_context: PermissionProfileContext | None = None,
        ) -> None:
            super().__init__()
            self.row_kind = row_kind
            self.server_key = server_key
            self.tool_name = tool_name
            self.profile_context = profile_context

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Task 4 (MCP Hub Phase 6): `self._all_rows` is the full, deduped
        # `PermRow` list from the last `update_matrix()` call (was
        # `self._rows` pre-filter, when the table always rendered every
        # row it was given) -- the filter's own source of truth to
        # re-narrow from on every Input.Changed, mirroring
        # `MCPToolsMode._tools`/`_apply_filter()`'s cached-full-list
        # shape. `self._rows_by_key` is still keyed from ALL rows (not
        # just the currently visible ones) -- a Space press or row
        # selection only ever needs to resolve a row key the table
        # actually rendered, which is always a subset of this map, so it
        # never needs to be filter-aware itself. `self._visible_rows` is
        # the currently RENDERED (post-filter) subset, in table order --
        # `select_tool_row()`'s own cursor-index math needs the table's
        # actual order, not the full unfiltered one.
        self._all_rows: list[PermRow] = []
        self._rows_by_key: dict[str, PermRow] = {}
        self._visible_rows: list[PermRow] = []
        # TASK-18928: suggestion-review row identities (row key ->
        # (server_key, tool_name, dismissed, definition_hash)), rebuilt by
        # `populate_suggestions()` alongside its table.
        self._suggestion_rows_by_key: dict[str, tuple[str, str, bool, str]] = {}
        self._suggestion_profile_context: PermissionProfileContext | None = None
        # UX batch item 11: whether ANY row in the current (unfiltered)
        # matrix carries a real tag -- cached once per `update_matrix()`
        # call and reused by every `_apply_filter()` re-render so the Tags
        # column doesn't flicker in/out as a filter narrows the visible
        # rows to an all-tagless subset. Mirrors `MCPToolsMode._has_tags`'s
        # own identical rationale.
        self._has_tags: bool = False
        # The filter Input's own current text -- persisted across
        # `update_matrix()` resyncs (a background resync must not silently
        # clear whatever the user was mid-typing), same contract as
        # `MCPToolsMode._filter_text`.
        self._filter_text: str = ""
        # UX batch items 2+3: the kill switch's current state, tracked here
        # (a Button carries no `.value` of its own the way a Checkbox did)
        # -- `update_matrix()` is the single writer; a press posts
        # `KillSwitchToggled(not self._kill_switch)`.
        self._kill_switch: bool = False
        self._profile_context: PermissionProfileContext | None = None
        self._profile_select_sync = False
        self._tool_column_width: int | None = None
        self._initial_scroll_reset_done: bool = False
        self._keep_top_on_initial_focus: bool = False

    def compose(self) -> ComposeResult:
        # task-35154: the mode opens with the one-line gate-vs-permission
        # explainer (see `_GATE_VS_PERMISSION_EXPLAINER` above) -- FIRST
        # child, so it is read before the profile selector and the matrix.
        yield Static(
            _GATE_VS_PERMISSION_EXPLAINER, id="mcp-perm-explainer", markup=False
        )
        yield Static(
            "Tool policy profile", id="mcp-perm-tool-profile-label", markup=False
        )
        profile_select = Select(
            [("default · local", "default")],
            value="default",
            id="mcp-perm-tool-profile",
            allow_blank=False,
        )
        # task-35151: pin the mount-echo value this instance was actually
        # constructed with -- `on_select_changed` consumes at most one
        # matching Changed per instance (see `_ECHO_CONSUMED` above).
        profile_select._mcp_mount_echo_value = "default"
        yield profile_select
        # Wave C (F8): populated by `set_profile_hint()` -- hidden while
        # empty (the default profile needs no Console-context caveat).
        hint = Static("", id="mcp-perm-profile-hint", markup=False)
        hint.display = False
        yield hint
        yield Button(
            "Review restored MCP roots",
            id="mcp-perm-recovery-review",
            classes="console-action-secondary",
            compact=True,
        )
        yield Static(
            "Review creates fresh Ask/local defaults. Historical rules and grants "
            "remain inactive. Connecting and granting tools are separate actions.",
            markup=False,
        )
        yield Button(
            _kill_switch_label(self._kill_switch),
            id="mcp-perm-kill-switch",
            classes="console-action-secondary",
            compact=True,
            tooltip=(
                "Master kill switch for chat tool calls — takes effect with "
                "the chat bridge. Does not affect Hub tool tests."
            ),
        )
        # task-2242/task-32285: the kill switch's blast radius is stated
        # persistently, not just in the tooltip -- it gates BUILT-IN tools
        # too (see `_kill_switch_label()`), which "tool calls in chat"
        # alone does not tell the user. The old copy named only
        # calculator/date-time; the switch's real reach is every chat
        # tool call, including the file/note built-ins
        # (`_GATEABLE_BUILTINS`, `Agents/tool_catalog.py`) and local
        # workspace tools (`LocalToolProvider`'s own kill-switch check
        # reads the same `service.get_kill_switch()` this button drives).
        yield Static(
            "Also blocks the app's own built-in tools (calculator, "
            "date/time, file and note tools).",
            id="mcp-perm-kill-switch-hint",
            markup=False,
        )
        # Task 4 (MCP Hub Phase 6): free-text matrix filter -- no
        # constructor `value=`, so mounting this Input never fires a
        # spurious `Input.Changed` echo (see `on_input_changed()`'s own
        # docstring below for why no mount-echo guard is needed here,
        # unlike the filter Select in `mcp_tools_mode.py`).
        yield Input(placeholder="Filter tool or server…", id="mcp-perm-filter-text")
        table = MCPPermissionsTable(id="mcp-perm-table")
        table.cursor_type = "row"
        yield table
        yield Static("", id="mcp-perm-preview", markup=False)
        yield Static(_LEGEND_TEXT, id="mcp-perm-legend", markup=False)
        # TASK-18928: suggestion review (approval-history mining). The whole
        # section hides while there is nothing to review -- no dead chrome.
        suggestions_label = Static("", id="mcp-perm-suggestions-label", markup=False)
        suggestions_label.display = False
        yield suggestions_label
        suggestions_table = DataTable(id="mcp-perm-suggestions-table")
        suggestions_table.cursor_type = "row"
        suggestions_table.display = False
        yield suggestions_table
        suggestions_hint = Static("", id="mcp-perm-suggestions-hint", markup=False)
        suggestions_hint.display = False
        yield suggestions_hint
        # T8: dedicated slot container for the server-source governance
        # listing -- mirrors `MCPToolsMode`'s own
        # `#mcp-tools-filter-server-slot` pattern (a persistent empty
        # container that `update_server_profiles()` remove+remounts into),
        # so the section can be entirely ABSENT (not merely hidden) for
        # local/builtin sources without `compose()` itself needing to know
        # the source.
        yield Vertical(id="mcp-perm-server-profiles-slot")

    async def on_mount(self) -> None:
        table = self.query_one("#mcp-perm-table", DataTable)
        table.add_columns(*_TABLE_COLUMNS)
        suggestions_table = self.query_one("#mcp-perm-suggestions-table", DataTable)
        suggestions_table.add_columns("Server / tool", "Approvals", "Status")

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Reveal the focused descendant after its layout settles.

        Args:
            event: Textual notification that a descendant received focus.
        """
        if getattr(event.widget, "id", None) != "mcp-perm-table":
            self._keep_top_on_initial_focus = False
        self.call_after_refresh(self.reveal_focused_control)

    def on_key(self, event: Key) -> None:
        """Release initial top-pin once the user actively navigates inside."""
        self._keep_top_on_initial_focus = False

    def on_resize(self, event: Resize) -> None:
        """Refit the table and reveal focus after the new viewport is laid out.

        Args:
            event: Canvas resize notification, allowed to propagate.
        """
        self._keep_top_on_initial_focus = False
        self.call_after_refresh(self._reflow_table)
        self.call_after_refresh(self.reveal_focused_control)

    def on_mcp_permissions_table_resized(
        self, event: MCPPermissionsTable.Resized
    ) -> None:
        """Consume matrix geometry changes and defer reflow and focus reveal.

        Args:
            event: Table resize message, stopped after scheduling updates.
        """
        event.stop()
        self.call_after_refresh(self._reflow_table)
        self.call_after_refresh(self.reveal_focused_control)

    def _measured_tool_width(self, table: DataTable) -> int | None:
        """Reserve readable State cells before allowing Tool labels to wrap."""
        if table.content_region.width <= 0:
            return None
        state_width = max(
            [Text("State").cell_len]
            + [Text(row.state_label).cell_len for row in self._all_rows]
        )
        tool_width = max(
            [Text("Tool").cell_len]
            + [Text(_tool_column_text(row)).cell_len for row in self._all_rows]
        )
        # ds-runtime: available table cells minus measured State text, both
        # columns' native padding and the scrollbar that wrapping may reveal.
        budget = max(
            1,
            table.content_region.width
            - table.styles.scrollbar_size_vertical
            - state_width
            - 4 * table.cell_padding,
        )
        return budget if tool_width > budget else None

    def _reflow_table(self) -> None:
        """Rebuild only when resize changes wrapping, retaining row authority."""
        if not self.is_attached or not self._all_rows:
            return
        table = self.query_one("#mcp-perm-table", DataTable)
        if self._measured_tool_width(table) != self._tool_column_width:
            self._render_rows(self._visible_rows)
            self.call_after_refresh(self.reveal_focused_control)

    def focus_matrix_keeping_top(self) -> None:
        """Focus `#mcp-perm-table` while keeping the top controls visible at y=0."""
        self._keep_top_on_initial_focus = True
        table = self.query_one("#mcp-perm-table", DataTable)
        self.screen.set_focus(table, scroll_visible=False)
        self.scroll_home(animate=False, immediate=True)
        self.call_after_refresh(self.scroll_home, animate=False, immediate=True)

    def reveal_focused_control(self) -> None:
        """Reveal the current child after layout without overriding newer focus."""
        if (
            not self.is_attached
            or not self.display
            or self.app.screen is not self.screen
        ):
            return
        if self._keep_top_on_initial_focus:
            self.scroll_home(animate=False, immediate=True)
            return
        focused = self.app.focused
        if focused is not None and self in focused.ancestors:
            focused.scroll_visible(animate=False, immediate=True)
            if isinstance(focused, DataTable) and focused.row_count:
                focused._scroll_cursor_into_view(animate=False)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Enable permission cycling only while the matrix owns focus.

        Args:
            action: Action name being checked by Textual.
            parameters: Action arguments forwarded for other framework actions.

        Returns:
            Whether cycling is allowed, or the inherited action availability.
        """
        if action == "cycle_state":
            return self.app.focused is self.query_one("#mcp-perm-table", DataTable)
        return super().check_action(action, parameters)

    # -- data -----------------------------------------------------------

    async def update_matrix(
        self,
        rows: list[PermRow],
        *,
        kill_switch: bool,
        preview: str,
        echo: str | None = None,
        gate_breadcrumb: str | None = None,
        discovery_hint: str | None = None,
        profile_context: PermissionProfileContext | None = None,
    ) -> None:
        """Rebuild the matrix from a fresh `PermRow` list.

        task-3240: `gate_breadcrumb`, when given, renders as a second line
        under the fixed `_LEGEND_TEXT` -- the PRIMARY discoverability
        breadcrumb for `[tools]`/`[console]` registration gates that are
        off (`Agents.builtin_tool_gate.tool_gate_breadcrumb()`). This is
        the always-visible legend, not a filterable `PermRow`: the matrix
        filter hides zero-tool sections exactly when the breadcrumb would
        matter most, and this Static is never filtered. Recomputed on
        every call, same "the next ordinary render is how it clears"
        contract as `echo` -- `None` (the default) shows the bare legend.

        `rows` is rendered in the exact order given -- pinning/grouping/
        sorting is the workbench's job (it derives rows from
        `_last_hub_tools` + `effective_tool_states()`); this widget is
        render-only, same division of labor as `MCPToolsMode.update_tools()`
        versus `filter_tools()`.

        Task 3 (MCP Hub Phase 6): `echo`, when given, is prepended verbatim
        to `preview` for this one render -- the workbench's transient
        mutation-confirmation copy (`"{tool_name} → {ui_label} · "` after a
        Space-cycle/re-allow, `"kill switch → on/off · "` after a kill-switch
        toggle), already carrying its own trailing `" · "` separator so no
        extra punctuation is added here. `None` (every full `_sync_children()`
        pass, i.e. every resync that isn't itself a standalone mutation
        resync) renders `preview` unprefixed -- this is how a previously
        shown echo clears: there is no separate "clear" call, just the next
        ordinary render passing `echo=None`. Plain state, not persisted
        anywhere -- a resize/redraw with no new `update_matrix()` call simply
        keeps whatever this Static already shows.

        Minor 7 (DuplicateKey guard parity): two `PermRow`s sharing the
        same `_row_key()` identity would raise Textual's `DuplicateKey`
        out of `table.add_row()` (in `_render_rows()`, below) and crash
        every future resync of this canvas -- the same persistent-crash-
        loop class `MCPToolsMode._apply_filter()`'s own `seen_keys` guard
        exists for. Deduped ONCE, first occurrence wins, before anything
        (`self._all_rows`, `self._rows_by_key`, the table itself) is built
        from it, so all three stay consistent with each other.

        Task 4 (MCP Hub Phase 6): the preview Static set at the end of
        this method ALWAYS summarizes the full, UNFILTERED matrix (`rows`/
        `echo` as given) -- it is never touched by `_apply_filter()`, so
        typing into `#mcp-perm-filter-text` narrows only the table below,
        never this sentence, and a previously rendered echo simply
        survives any later re-filter untouched (no re-render of this
        Static happens at all until the NEXT `update_matrix()` call).

        Args:
            rows: The full `PermRow` list, rendered in the exact order
                given (grouping/sorting is the workbench's job).
            kill_switch: The current kill-switch state, relabeled onto the
                toggle Button (the single writer is the workbench).
            preview: The plain-language policy sentence for the strip
                below the matrix; always summarizes the FULL unfiltered
                matrix, never the filter-narrowed subset.
            echo: Transient mutation-confirmation copy prefixed onto
                `preview` for this one render; `None` (every full-resync
                pass) renders `preview` unprefixed -- that is how a
                previous echo clears.
            gate_breadcrumb: An extra legend line for off registration
                gates; `None` shows no extra line.
            discovery_hint: An extra legend line naming known servers
                with no discovered tools; same render/clear contract as
                `gate_breadcrumb` (the lines stack, legend first).
            profile_context: The immutable authority this render was
                captured under; round-tripped on every mutation message
                so a stale render cannot write into another profile.
        """
        deduped: list[PermRow] = []
        seen_keys: set[str] = set()
        for row in rows:
            key = _row_key(row)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(row)
        rows = deduped

        self._profile_context = profile_context

        self._all_rows = rows
        self._rows_by_key = {_row_key(row): row for row in rows}
        # UX batch item 11: computed ONCE from the full (unfiltered) batch
        # -- see `self._has_tags`'s own docstring in `__init__`.
        self._has_tags = any(row.tags_label not in ("—", "") for row in rows)

        # UX batch items 2+3: a Button has no `.value` echo to guard against
        # (unlike the old Checkbox's `prevent(Checkbox.Changed)` -- setting
        # `.label` posts no message at all) -- just track the state and
        # relabel.
        self._kill_switch = kill_switch
        self.query_one("#mcp-perm-kill-switch", Button).label = _kill_switch_label(
            kill_switch
        )

        self._apply_filter()

        self.query_one("#mcp-perm-preview", Static).update(
            f"{echo}{preview}" if echo else preview
        )
        legend_text = _LEGEND_TEXT
        for extra_line in (gate_breadcrumb, discovery_hint):
            if extra_line:
                legend_text = f"{legend_text}\n{extra_line}"
        self.query_one("#mcp-perm-legend", Static).update(legend_text)
        if not self._initial_scroll_reset_done:
            self._initial_scroll_reset_done = True
            self.scroll_home(animate=False)
            self.call_after_refresh(self.scroll_home, animate=False)

    def set_profile_hint(self, text: str | None) -> None:
        """Wave C (F8): render (or clear) the non-default-profile hint line
        under the profile selector.

        Args:
            text: The hint sentence. `None` or an empty string HIDES the
                Static entirely (the default profile renders no caveat);
                any non-empty string updates and displays it.
        """
        hint = self.query_one("#mcp-perm-profile-hint", Static)
        if text:
            hint.update(text)
            hint.display = True
        else:
            hint.display = False

    def update_tool_policy_profiles(
        self,
        profiles: list[ToolPolicyProfileOption],
        *,
        selected_id: str,
    ) -> None:
        """Render local policy profiles without interpreting untrusted labels."""
        selector = self.query_one("#mcp-perm-tool-profile", Select)
        options = [
            (
                Text(
                    f"{item.profile_id} · {item.origin}"
                    + (" · unavailable" if not item.available else "")
                ),
                item.profile_id,
            )
            for item in profiles
        ]
        if not options:
            options = [(Text("Tool policy profiles unavailable"), "__unavailable__")]
            selected_id = "__unavailable__"
        self._profile_select_sync = True
        try:
            with selector.prevent(Select.Changed):
                selector.set_options(options)
                selector.value = selected_id
            selector.disabled = not profiles
        finally:
            self._profile_select_sync = False

    def _apply_filter(self) -> None:
        """Re-render the matrix table from `self._all_rows` under the
        current text filter (Task 4, MCP Hub Phase 6) -- mirrors
        `MCPToolsMode._apply_filter()`'s own client-side, cached-full-list
        approach: narrowing the matrix never round-trips through the
        workbench, it just re-derives the visible subset from the SAME
        `PermRow` batch `update_matrix()` last cached.

        Filters TOOL rows only, by `tool_name`/`server_label` (a plain
        case-insensitive substring test, mirroring
        `hub_tool_catalog.filter_tools()`'s own text-filter shape). Pinned
        rows: the global row is ALWAYS shown; a server-default row is
        shown iff its server has >=1 visible tool row under the current
        filter, OR the filter is blank (a blank filter shows every row,
        including a server with zero tools of its own). Order is always
        `self._all_rows`'s own order (global -> per-server default ->
        that server's tools), just with non-matching rows dropped -- no
        re-sorting here, mirrors the widget's render-only contract.
        """
        needle = self._filter_text.strip().lower()
        if not needle:
            visible = list(self._all_rows)
        else:
            visible_tool_keys: set[str] = set()
            matched_server_keys: set[str] = set()
            for row in self._all_rows:
                if row.kind != "tool":
                    continue
                name = (row.tool_name or "").lower()
                label = row.server_label.lower()
                if needle in name or needle in label:
                    visible_tool_keys.add(_row_key(row))
                    matched_server_keys.add(row.server_key)
            visible = []
            for row in self._all_rows:
                if row.kind == "global":
                    visible.append(row)
                elif row.kind == "server":
                    if row.server_key in matched_server_keys:
                        visible.append(row)
                elif _row_key(row) in visible_tool_keys:
                    visible.append(row)

        self._visible_rows = visible
        self._render_rows(visible)

    def _render_rows(self, rows: list[PermRow]) -> None:
        """Rebuild `#mcp-perm-table` from an already-resolved (possibly
        filtered) `PermRow` list -- the single place the table itself is
        ever cleared/repopulated, shared by `update_matrix()` (via
        `_apply_filter()`) and every later `_apply_filter()` re-render a
        filter keystroke triggers.

        Preserves the cursor's ROW KEY (not its numeric position) across
        the rebuild below -- `DataTable.clear()` unconditionally resets
        `cursor_coordinate` to (0, 0), and this canvas resyncs after EVERY
        Space press AND every filter keystroke, so an unguarded rebuild
        would silently redirect the NEXT press onto row 0 (Global default)
        even though the user is still looking at their tool row. Mirrors
        `mcp_servers_mode.py`'s `_restore_overview_cursor()` -- same bug
        class, same fix shape: a key lookup survives a row reorder/
        insertion/removal (here, a filter narrowing or widening the set);
        a bare saved index would not.
        """
        table = self.query_one("#mcp-perm-table", DataTable)

        cursor_key: str | None = None
        if table.row_count > 0 and table.cursor_row >= 0:
            try:
                row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
            except Exception:
                # Defensive, same rationale as `action_cycle_state()`: a
                # cursor position that doesn't resolve to a live cell is
                # simply not restored, not a crash.
                row_key = None
            if row_key is not None and row_key.value is not None:
                cursor_key = str(row_key.value)

        # UX batch item 11: the Tags column is omitted entirely when no row
        # in the FULL (unfiltered) matrix carries a real tag -- see
        # `self._has_tags`'s own docstring; never recomputed against the
        # filtered `rows` passed in here, so the column doesn't flicker
        # in/out as a filter narrows the visible rows to an all-tagless
        # subset. Columns are still rebuilt from scratch every call
        # (`clear(columns=True)`), mirroring `mcp_servers_mode.py`'s own
        # per-source Scope-column precedent (Task 11 there).
        show_tags = self._has_tags
        # Rebuilding moves the cursor to row 0 before the key-based restore
        # below puts it back; declaring the rebuild keeps that transient from
        # being read as a selection (DataTableClickSelectMixin).
        with self.repopulating_table(table):
            table.clear(columns=True)
            self._tool_column_width = self._measured_tool_width(table)
            table.add_column("Tool", width=self._tool_column_width)
            table.add_columns(
                *(_TABLE_COLUMNS[1:] if show_tags else _TABLE_COLUMNS_NO_TAGS[1:])
            )
            for row in rows:
                # Task 1 (MCP Hub Phase 6): the State cell's word is now colored
                # by the resolved verdict it names (`state_text()`) -- the
                # marker glyph baked into `state_label` (·/⚠/⚑) is rendered as
                # part of that SAME string, unchanged, so it still reads even
                # without color (the colorblind-safe channel `state_text()`'s
                # own docstring describes).
                row_cells: list[Any] = [
                    Text(_tool_column_text(row)),
                    state_text(row.state_label, _perm_row_kind(row.state_label)),
                ]
                if show_tags:
                    row_cells.append(Text(row.tags_label))
                table.add_row(*row_cells, key=_row_key(row), height=None)

            if cursor_key is not None:
                for index, row in enumerate(rows):
                    if _row_key(row) == cursor_key:
                        table.move_cursor(row=index)
                        break
                # A key that no longer has a row (e.g. its tool/server vanished
                # from this resync, or a filter now hides it) leaves the
                # cursor at `clear()`'s own default -- row 0 -- the same
                # graceful fallback `_restore_overview_cursor()` uses.

    async def update_server_profiles(
        self, profiles: list[Mapping[str, Any]] | None
    ) -> None:
        """Rebuild the read-only server-source governance listing.

        `profiles` is the raw `permission_profiles` list from the
        workbench's `get_governance()` fetch (T8) when the active source is
        a tldw_server target AND that fetch succeeded -- `None` means
        either a local/builtin source or a failed/guarded fetch, and the
        whole section (not just its rows) is absent. An empty list is a
        distinct, legitimate case (server source, fetch succeeded, zero
        profiles configured) -- still renders the section with its pointer
        text and no profile rows.

        Removes and remounts the section every call -- same discipline as
        `MCPToolsMode._rebuild_server_select()` (a dedicated slot container,
        awaited remove_children before remount) -- simpler to reason about
        than incrementally diffing a rarely-changing read-only list.
        """
        slot = self.query_one("#mcp-perm-server-profiles-slot", Vertical)
        await slot.remove_children()
        if profiles is None:
            return
        section = Vertical(id="mcp-perm-server-profiles")
        await slot.mount(section)
        await section.mount(
            Static(
                _SERVER_PROFILES_POINTER,
                id="mcp-perm-server-profiles-pointer",
                classes="ds-info-callout",
                markup=False,
            )
        )
        for profile in profiles:
            if not isinstance(profile, Mapping):
                # Defensive, mirrors `server_tools_from_inventory()`'s own
                # "skip non-dict entries entirely" style for a raw,
                # wire-derived list.
                continue
            await section.mount(
                Static(
                    _profile_display_text(profile),
                    classes="mcp-perm-server-profile-row",
                    markup=False,
                )
            )

    # -- events -----------------------------------------------------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "mcp-perm-recovery-review":
            event.stop()
            self.post_message(self.RecoveryReviewRequested())
            return
        if event.button.id != "mcp-perm-kill-switch":
            return
        event.stop()
        self.post_message(self.KillSwitchToggled(not self._kill_switch))

    def on_input_changed(self, event: Input.Changed) -> None:
        """Task 4 (MCP Hub Phase 6): re-filter the matrix client-side on
        every keystroke -- mirrors `MCPToolsMode.on_input_changed()`'s own
        bare re-filter shape. No mount-echo guard needed here (unlike the
        filter Select in `mcp_tools_mode.py`'s `on_select_changed()`):
        this Input's `compose()` constructor carries no `value=`, and
        Textual only fires a `Changed` echo for a freshly mounted
        control's own constructor value -- the same discipline
        `MCPToolsMode`'s and `MCPAuditMode`'s own unguarded filter Inputs
        already rely on (see `mcp_tools_mode.py`'s `_ECHO_CONSUMED`
        docstring for why that guard is Select-specific)."""
        if event.input.id != "mcp-perm-filter-text":
            return
        event.stop()
        self._filter_text = event.value
        self._apply_filter()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "mcp-perm-tool-profile" or self._profile_select_sync:
            return
        event.stop()
        # task-35151: one-shot per-instance mount-echo guard -- see
        # `_ECHO_CONSUMED` at module top and MCPRail's identical pattern.
        # The first Changed a Select instance ever posts is its constructor
        # echo (a user can't interact before mount); consuming at most one
        # matching event per instance drops exactly the echo, so a late
        # delivery can no longer revert a deep-linked profile to "default",
        # while a genuine default -> X -> default round trip still
        # dispatches.
        echo_value = getattr(event.select, "_mcp_mount_echo_value", _ECHO_CONSUMED)
        if echo_value is not _ECHO_CONSUMED:
            event.select._mcp_mount_echo_value = _ECHO_CONSUMED
            if event.value == echo_value:
                return
        if event.value is Select.BLANK:
            return
        self.post_message(self.ToolPolicyProfileSelected(str(event.value)))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """T7: resolve the selected row back to the `PermRow` it renders
        (via the row-key map `update_matrix()` last built) and post
        `RowSelected` with its identity -- mirrors
        `MCPToolsMode.on_data_table_row_selected()`'s own bare-forward
        shape."""
        event.stop()
        if event.row_key is None or event.row_key.value is None:
            return
        row = self._rows_by_key.get(str(event.row_key.value))
        if row is None:
            return
        self.post_message(
            self.RowSelected(
                row.kind, row.server_key, row.tool_name, self._profile_context
            )
        )

    def select_tool_row(self, server_key: str, tool_name: str) -> bool:
        """Move the matrix cursor to the given tool's row for an external
        drill (T7, MCP Hub Phase 5: `MCPWorkbench`'s Audit-mode "Adjust
        permission" routing) -- does NOT post `RowSelected` itself (the
        caller already knows the resolved `HubTool` and calls
        `MCPInspector.show_permission()` directly).

        Returns whether the tool has a row in the CURRENT matrix at all
        (`self._rows_by_key`, from the last `update_matrix()` call) --
        `False` means the caller should fall back to a "tool no longer
        available" toast rather than assume the cursor moved.

        Task 4 (MCP Hub Phase 6): an active text filter can now hide the
        drilled-to tool's row (and/or its pinned server-default row) --
        mirrors `MCPToolsMode.select_tool_row()`'s own "an external drill's
        target row must never be silently swallowed by an active filter"
        discipline: clear the filter (re-rendering the full, unfiltered
        table) before resolving the cursor's row index, whenever the
        target isn't part of the currently VISIBLE (post-filter) rows.
        """
        key = f"{server_key}::{tool_name}"
        row = self._rows_by_key.get(key)
        if row is None:
            return False
        table = self.query_one("#mcp-perm-table", DataTable)
        if self._filter_text and not any(
            _row_key(candidate) == key for candidate in self._visible_rows
        ):
            self._filter_text = ""
            filter_input = self.query_one("#mcp-perm-filter-text", Input)
            with filter_input.prevent(Input.Changed):
                filter_input.value = ""
            self._apply_filter()
        for index, candidate in enumerate(self._visible_rows):
            if _row_key(candidate) == key:
                with self.repopulating_table(table):
                    table.move_cursor(row=index)
                return True
        return False

    # -- suggestion review (TASK-18928) --------------------------------------

    def populate_suggestions(
        self,
        recommendations: list[object],
        dismissals: dict[str, str],
        *,
        profile_context: PermissionProfileContext | None = None,
    ) -> None:
        """Rebuild the suggestion-review section from one service snapshot.

        Args:
            recommendations: Current (already dismissal-filtered)
                ``PermissionPromptRecommendation`` entries.
            dismissals: The dismissed-suggestion map (tool id -> ISO ts).
            profile_context: Profile authority captured for these recommendations.

        The whole section hides while both inputs are empty -- an honest
        empty state, no dead chrome and no phantom key targets.
        """
        table = self.query_one("#mcp-perm-suggestions-table", DataTable)
        self._suggestion_rows_by_key = {}
        self._suggestion_profile_context = profile_context
        table.clear()
        rows: list[tuple[str, tuple[str, str, str], tuple[str, str, bool, str]]] = []
        for recommendation in recommendations:
            label = (
                f"{recommendation.server_label or recommendation.server_key}"
                f" / {recommendation.tool_name}"
            )
            key = f"sugg:{recommendation.server_key}::{recommendation.tool_name}"
            rows.append(
                (
                    key,
                    (
                        label,
                        str(recommendation.approved_count),
                        f"last approved {recommendation.last_seen}".rstrip(),
                    ),
                    (
                        recommendation.server_key,
                        recommendation.tool_name,
                        False,
                        recommendation.definition_hash,
                    ),
                )
            )
        for tool_id, dismissed_at in sorted(dismissals.items()):
            server_key, _, tool_name = tool_id.partition("::")
            rows.append(
                (
                    f"dismissed:{tool_id}",
                    (f"{server_key} / {tool_name}", "-", f"dismissed {dismissed_at}"),
                    (server_key, tool_name, True, ""),
                )
            )
        for key, cells, identity in rows:
            table.add_row(*cells, key=key)
            self._suggestion_rows_by_key[key] = identity
        visible = bool(rows)
        table.display = visible
        label = self.query_one("#mcp-perm-suggestions-label", Static)
        hint = self.query_one("#mcp-perm-suggestions-hint", Static)
        label.display = visible
        hint.display = visible
        if visible:
            label.update("Suggested \"Always allow\" (from your approval history)")
            hint.update(
                "a: accept (writes a real Always-allow) · d: dismiss · "
                "r: restore dismissed · c: clear dismissals"
            )

    def _focused_suggestion_row(self) -> tuple[str, str, bool, str] | None:
        """The cursor row identity, dismissal flag, and reviewed definition hash.

        None unless the suggestions table itself holds focus -- every
        suggestion action is a no-op from any other focus (including the
        permission matrix), and `space` on the matrix is a no-op while the
        suggestions table holds focus, so the two key surfaces cannot
        cross-fire.
        """
        try:
            table = self.query_one("#mcp-perm-suggestions-table", DataTable)
        except Exception:
            return None
        focused = getattr(self.screen, "focused", None)
        if focused is not table:
            return None
        cursor_row = table.cursor_row
        if cursor_row < 0:
            return None
        try:
            row_key, _ = table.coordinate_to_cell_key((cursor_row, 0))
        except Exception:
            return None
        key_value = row_key.value
        if key_value is None:
            return None
        return self._suggestion_rows_by_key.get(str(key_value))

    def action_accept_suggestion(self) -> None:
        row = self._focused_suggestion_row()
        if row is None or row[2]:
            return
        self.post_message(
            self.SuggestionAcceptRequested(
                server_key=row[0],
                tool_name=row[1],
                definition_hash=row[3],
                profile_context=self._suggestion_profile_context,
            )
        )

    def action_dismiss_suggestion(self) -> None:
        row = self._focused_suggestion_row()
        if row is None or row[2]:
            return
        self.post_message(
            self.SuggestionDismissRequested(server_key=row[0], tool_name=row[1])
        )

    def action_restore_suggestion(self) -> None:
        row = self._focused_suggestion_row()
        if row is None or not row[2]:
            return
        self.post_message(
            self.SuggestionRestoreRequested(server_key=row[0], tool_name=row[1])
        )

    def action_clear_suggestion_dismissals(self) -> None:
        if self._focused_suggestion_row() is None:
            return
        self.post_message(self.SuggestionDismissalsClearRequested())

    def action_cycle_state(self) -> None:
        """Cycle the matrix's CURSOR row one Space-press (T2's cycle rules).

        Reads `table.cursor_row`, resolves it back to the `PermRow` it
        renders (via the row-key map `update_matrix()` last built), and
        posts `StateCycleRequested` with the next state already computed --
        the workbench applies it, it never re-derives it.
        """
        suggestions_table = self.query_one("#mcp-perm-suggestions-table", DataTable)
        if getattr(self.screen, "focused", None) is suggestions_table:
            return
        table = self.query_one("#mcp-perm-table", DataTable)
        if table.row_count == 0:
            return
        cursor_row = table.cursor_row
        if cursor_row < 0:
            return
        try:
            row_key, _ = table.coordinate_to_cell_key((cursor_row, 0))
        except Exception:
            # Defensive: a cursor position that doesn't resolve to a live
            # cell (e.g. a table mid-rebuild) is a no-op, not a crash.
            return
        key_value = row_key.value
        if key_value is None:
            return
        row = self._rows_by_key.get(str(key_value))
        if row is None:
            return
        if row.kind == "global":
            # T2's cycle_global has no Inherit rung -- it never returns
            # None. `cycle_current` is always a concrete state for the
            # global row (the workbench always resolves SOME
            # global_default), but the `or DEFAULT_GLOBAL` fallback keeps
            # this safe even against a malformed row.
            new_state: str | None = cycle_global(row.cycle_current or DEFAULT_GLOBAL)
        else:
            new_state = cycle_ui_state(row.cycle_current)
        self.post_message(
            self.StateCycleRequested(
                row_kind=row.kind,
                server_key=row.server_key,
                tool_name=row.tool_name,
                new_state=new_state,
                profile_context=self._profile_context,
            )
        )
