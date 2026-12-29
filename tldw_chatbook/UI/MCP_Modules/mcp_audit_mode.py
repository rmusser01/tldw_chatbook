# tldw_chatbook/UI/MCP_Modules/mcp_audit_mode.py
"""Audit mode canvas: the JSONL execution-log workbench view, with
decision/initiator/text filters and drill-through row selection.

`MCPAuditMode` renders whatever raw record dicts the workbench hands it
(`MCPExecutionLog.read_recent()`, execution_log.py -- newest first) -- it
never touches the log itself. Filtering by decision, initiator, and free
text is client-side, against a cached copy of the last full list
`update_entries()` was given, mirroring `mcp_tools_mode.py`'s own "render
whatever the workbench hands you" contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import DescendantFocus, Resize
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Button, DataTable, Input, Select, Static

from tldw_chatbook.MCP.execution_log import (
    APPROVED_SESSION_DECISION,
    KILL_SWITCH_DENIED_DECISION,
    POLICY_DENIED_DECISION,
    UNRESOLVED_DENIED_DECISION,
)
from tldw_chatbook.MCP.readiness import HubAction
from tldw_chatbook.UI.MCP_Modules.mcp_inspector import format_duration_ms
from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import state_text
from tldw_chatbook.UI.Widgets.table_click_select import DataTableClickSelectMixin
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect, is_retired

_TABLE_COLUMNS = ("When", "Tool", "Initiator", "Decision", "Duration", "Outcome")

_EMPTY_MESSAGE = "No tool executions recorded yet."

# T8 (MCP Hub Phase 5): the Findings sub-view's own table shape and
# empty-state copy. Findings are a SERVER-SOURCE-ONLY concept (governance
# audit findings live on the tldw_server side; local/builtin profiles have
# no such thing) -- three distinct empty states cover the three reasons
# the table can be absent, each with its own copy so the user can tell
# "not applicable" from "something went wrong":
#   - not server source (or nothing fetched yet -- the same copy a fresh
#     mount shows before the first `_sync_children()` pass, mirroring
#     `MCPWorkbench._source`'s own "local" default)
#   - server source, but the fetch itself failed (fail-soft -- a retry
#     hint, not a crash)
#   - server source, fetch succeeded, zero findings (a legitimately clean
#     connection, not a failure)
_FINDINGS_TABLE_COLUMNS = ("Severity", "Type", "Message")

# Spec-verbatim (task-8-brief.md) -- tests assert this exact copy.
_FINDINGS_LOCAL_EMPTY_MESSAGE = "Findings come from a tldw_server target."
_FINDINGS_FETCH_FAILED_MESSAGE = (
    "Findings could not be loaded. Try refreshing this server's connection."
)
_FINDINGS_NONE_FOUND_MESSAGE = "No governance findings for this connection."


def _unique_entry_key(
    entry: dict[str, Any],
    previous: dict[str, tuple[int, dict[str, Any]]],
    current: dict[str, tuple[int, dict[str, Any]]],
) -> str | None:
    """Find an execution only when both snapshots identify it uniquely.

    Args:
        entry: Metadata of the execution to retain.
        previous: Visible row keys and records before the refresh.
        current: Visible row keys and records after the refresh.

    Returns:
        The current row key, or None if the execution is absent or ambiguous.
    """
    matches = [key for key, (_, record) in current.items() if record == entry]
    old_matches = sum(record == entry for _, record in previous.values())
    return matches[0] if len(matches) == old_matches == 1 else None


def _finding_field(finding: Mapping[str, Any], key: str) -> str:
    """Defensive raw-dict read for one Findings-table cell.

    Mirrors `hub_tool_catalog.server_tools_from_inventory()`'s own
    tolerant-of-missing-keys style: a finding comes straight off the wire
    (a server-side product, versioned independently), so every field is
    optional -- a missing/blank value renders the same em dash the
    Initiator/Decision columns already use for "not present" rather than
    the literal string "None".
    """
    value = finding.get(key)
    if value in (None, ""):
        return "—"
    return str(value)


# Decision vocabulary (spec-verbatim, task-7-brief.md): the permission
# decision under which one execution-log entry ran or stopped.
# "allowed"/"approved"/"approved-session" reached the tool (`execute_hub_tool()`/
# `test_hub_tool()`, unified_control_plane_service.py); "denied"/
# "denied-timeout" never did (`record_tool_decision()`, the Phase 5 agent
# bridge's approval flow -- mcp_tool_provider.py); "downgraded" is a system
# audit note for a rug-pull-invalidated tool-level allow
# (`_audit_downgrade_if_fresh()`), not a call outcome at all -- see
# `_outcome_text()` below.
#
# task-32280: "denied" and "denied-policy" are two different facts wearing
# one word in the old vocabulary. "Denied by you" is a person pressing Deny
# on the approval card; "Blocked (Off)" is the permissions refusing a call
# nobody was ever shown. Audit exists to answer "what did I refuse?", which
# one shared bucket cannot.
#
# Fix round: once "denied" MEANS "you", every producer writing it for a
# refusal the user did not make became a lie in the log, so each refuser got
# its own token -- the kill switch ("Blocked (kill switch)": neither a
# person nor a per-tool setting, so the row points at the switch) and
# "nobody decided" ("Denied (no decision)": a cancelled approval, a gate
# that raised, a stale Hub-test admission, a moved workspace root).
_DECISION_OPTIONS: list[tuple[str, str]] = [
    ("Allowed", "allowed"),
    ("Approved", "approved"),
    ("Approved (session)", APPROVED_SESSION_DECISION),
    ("Denied by you", "denied"),
    ("Blocked (Off)", POLICY_DENIED_DECISION),
    ("Blocked (kill switch)", KILL_SWITCH_DENIED_DECISION),
    ("Denied (timeout)", "denied-timeout"),
    ("Denied (no decision)", UNRESOLVED_DENIED_DECISION),
    ("Downgraded", "downgraded"),
]

#: The Decision column renders these same labels, so the word in the table
#: and the word in the filter are one vocabulary (an unrecognized raw value
#: falls back to itself, as the "—" empty case already did).
_DECISION_LABELS: dict[str, str] = {value: label for label, value in _DECISION_OPTIONS}

_INITIATOR_OPTIONS: list[tuple[str, str]] = [
    ("Test", "test"),
    ("Agent", "agent"),
    ("System", "system"),
]

_BLOCKED_DECISIONS = {
    "denied",
    POLICY_DENIED_DECISION,
    KILL_SWITCH_DENIED_DECISION,
    "denied-timeout",
    UNRESOLVED_DENIED_DECISION,
}

# Task 1 (MCP Hub Phase 6): `state_text()` kind buckets for the Decision and
# Outcome columns -- "allowed"/"approved" reached the tool (ready);
# "denied"/"denied-timeout" never did (error); "downgraded" is a rug-pull
# audit note, not a call outcome (warning, same tier a config_changed
# permission downgrade gets elsewhere in this Hub). A missing/unrecognized
# raw decision value (rendered "—" by `_apply_filter()` below) falls back to
# `muted` via `.get()`'s default, same "no verdict to color" treatment
# `mcp_tools_mode.py`'s own State-column absent case uses.
_DECISION_KIND: dict[str, str] = {
    "allowed": "ready",
    "approved": "ready",
    APPROVED_SESSION_DECISION: "ready",
    "denied": "error",
    POLICY_DENIED_DECISION: "error",
    KILL_SWITCH_DENIED_DECISION: "error",
    "denied-timeout": "error",
    # task-32280 fix round: "denied-unresolved" was in `_BLOCKED_DECISIONS`
    # but had no kind, so it painted `muted` -- an unremarkable grey row for
    # a call that never ran. The fix round gave it four more producers
    # (cancelled mid-approval, a gate that raised, a stale Hub-test
    # admission, a moved workspace root), which made the gap load-bearing.
    UNRESOLVED_DENIED_DECISION: "error",
    "downgraded": "warning",
}


def _decision_kind(decision: str) -> str:
    return _DECISION_KIND.get(decision, "muted")


# Outcome is `_outcome_text()`'s own OUTPUT vocabulary ("OK"/"Failed"/
# "Blocked"/"Downgraded"), not the raw `decision` field -- a separate table
# keyed on that text, mirroring `_decision_kind()`'s shape one level down
# the rendering pipeline.
_OUTCOME_KIND: dict[str, str] = {
    "OK": "ready",
    "Failed": "error",
    "Blocked": "error",
    "Downgraded": "warning",
}


def _outcome_kind(outcome: str) -> str:
    return _OUTCOME_KIND.get(outcome, "muted")


# Findings Severity column (T8, MCP Hub Phase 5's server-source-only Findings
# sub-view): case-insensitive since the wire-derived `severity` field's
# casing isn't pinned down by any schema in this codebase yet (mirrors
# `_finding_field()`'s own defensive-read discipline for the same raw dict).
_SEVERITY_KIND: dict[str, str] = {
    "critical": "error",
    "high": "error",
    "medium": "warning",
    "low": "info",
    "info": "info",
}


def _severity_kind(severity: str) -> str:
    return _SEVERITY_KIND.get(severity.strip().lower(), "muted")


# Task 2 (MCP Hub Phase 6): findings carry NO machine-actionable remediation
# code -- only the free-text `finding_type`/`message` fields every Findings-
# table row already renders (see `_finding_field()` above). `remediation_
# actions()` below is a pure, defensive heuristic over that text (spec-
# verbatim keyword table, task-2-brief.md) that `MCPInspector.show_finding()`
# uses to decide which `HubAction` buttons to render for one finding's
# detail view. First matching bucket (in the order below) wins; an
# unrecognized finding still gets ONE usable action (`VIEW_DETAILS`) rather
# than none at all -- mirrors `_severity_kind()`'s own "always resolve to
# something, never raise" contract for the same raw, wire-derived dict.
_REMEDIATION_KEYWORDS: tuple[tuple[tuple[str, ...], tuple[HubAction, ...]], ...] = (
    (
        ("discovery", "stale", "catalog"),
        (HubAction.REFRESH_DISCOVERY, HubAction.VIEW_DETAILS),
    ),
    (
        ("auth", "credential", "token"),
        (HubAction.OPEN_CREDENTIALS, HubAction.VIEW_DETAILS),
    ),
    (
        ("permission", "policy"),
        (HubAction.VIEW_DETAILS, HubAction.OPEN_AUDIT),
    ),
)
_REMEDIATION_DEFAULT: tuple[HubAction, ...] = (HubAction.VIEW_DETAILS,)


def finding_remediation(finding: Mapping[str, Any]) -> str | None:
    """The finding's suggested-remediation text, or `None` when absent.

    Unlike `mcp_inspector._finding_text()`'s columns (always rendered, `"—"` fallback),
    remediation is shown only "when present" per the spec (task-8-brief.md)
    -- an absent remediation is not an error, most findings simply won't
    carry one. Two key aliases are checked defensively (`"remediation"`
    and `"suggested_remediation"`) since the real wire field name isn't
    pinned down by any client/schema in this codebase yet.
    """
    for key in ("remediation", "suggested_remediation"):
        value = finding.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def remediation_actions(finding: Mapping[str, Any]) -> tuple[HubAction, ...]:
    """Heuristic `HubAction` mapping for one Findings-table row.

    Scans `finding_type` + `message` (lowercased, concatenated) for the
    keyword buckets in `_REMEDIATION_KEYWORDS`, in order -- the FIRST bucket
    with a matching keyword wins, so a finding whose text happens to match
    more than one bucket (e.g. both "stale" and "policy") always resolves to
    the earlier one's action set, not some combination of both. A finding
    matching none of them falls back to `_REMEDIATION_DEFAULT`
    (`(VIEW_DETAILS,)`).

    Defensive like every other raw-dict Findings reader in this module
    (`_finding_field()`, `_severity_kind()`): a missing/non-string
    `finding_type` or `message` degrades to an empty contribution rather
    than raising -- `finding` is a server-side product versioned
    independently of this client, so every field is optional.

    Args:
        finding: One raw Findings-table row (a server-provided dict);
            only `finding_type`/`type` and `message` are read.

    Returns:
        The matched bucket's `HubAction` tuple from
        `_REMEDIATION_KEYWORDS`, or `_REMEDIATION_DEFAULT`
        (`(VIEW_DETAILS,)`) when nothing matches.
    """
    finding_type = finding.get("finding_type") or finding.get("type") or ""
    message = finding.get("message") or ""
    haystack = f"{finding_type} {message}".lower()
    for keywords, actions in _REMEDIATION_KEYWORDS:
        if any(keyword in haystack for keyword in keywords):
            return actions
    return _REMEDIATION_DEFAULT


def _format_when(ts: Any) -> str:
    """Render an `ExecutionRecord.ts` ISO-8601 string for the When column.

    Defensive against a missing/unparsable value (a torn JSONL line that
    happened to still decode as JSON, or a future record shape) -- falls
    back to the raw value's string form rather than raising out of a
    DataTable rebuild.
    """
    if not ts:
        return "—"
    try:
        parsed = datetime.fromisoformat(str(ts))
    except ValueError:
        return str(ts)
    if parsed.tzinfo is not None:
        # TASK-294: records carry aware UTC timestamps; rendering them
        # unconverted showed UTC wall-clock with no marker -- wrong by the
        # viewer's whole UTC offset, silently. Naive values stay as-is:
        # inventing a zone for them would be a different lie.
        parsed = parsed.astimezone()
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def _outcome_text(entry: dict[str, Any]) -> str:
    """Render the Outcome column for one execution-log entry.

    "denied"/"denied-timeout" never reached the tool at all (`ok`/
    `duration_ms` are always `False`/`0` for these -- `record_tool_
    decision()`) -- "Blocked" reads more honestly than routing them through
    the ok/duration failure template, which would misleadingly imply an
    attempted, timed run (mirrors `MCPInspector.show_tool_result()`'s own
    `blocked` status-line branch). "downgraded" is a system audit note, not
    a call outcome -- distinct copy so it doesn't read as a failed
    execution. Everything else (allowed/approved/approved-session) reflects the real `ok`
    outcome of an attempted call.
    """
    decision = str(entry.get("decision") or "")
    if decision in _BLOCKED_DECISIONS:
        return "Blocked"
    if decision == "downgraded":
        return "Downgraded"
    return "OK" if entry.get("ok") else "Failed"


class MCPAuditMode(DataTableClickSelectMixin, Vertical):
    """Canvas for the Audit mode: execution-log table, filters, empty state."""

    BUNDLED_CSS = """
    MCPAuditMode {
        width: 1fr;
        height: 100%;
        min-height: 0;
    }
    /* Each filter has its own row: even the medium triad leaves too little
       canvas width for three readable controls side by side. */
    #mcp-audit-filter-bar {
        layout: vertical;
        height: auto;
        min-height: $ds-size-0;
    }
    #mcp-audit-filter-selects {
        layout: horizontal;
        width: $ds-width-full;
        height: auto;
        min-height: $ds-size-0;
    }
    #mcp-audit-filter-selects.mcp-audit-filters-stacked {
        layout: vertical;
    }
    #mcp-audit-filter-text {
        width: $ds-width-full;
    }
    #mcp-audit-filter-decision-slot {
        width: 3fr;
        height: auto;
    }
    #mcp-audit-filter-initiator-slot {
        width: 2fr;
        height: auto;
    }
    #mcp-audit-filter-selects.mcp-audit-filters-stacked #mcp-audit-filter-decision-slot,
    #mcp-audit-filter-selects.mcp-audit-filters-stacked #mcp-audit-filter-initiator-slot {
        width: $ds-width-full;
    }
    #mcp-audit-filter-decision,
    #mcp-audit-filter-initiator {
        width: $ds-width-full;
    }
    #mcp-audit-executions-view {
        overflow-y: auto;
        overflow-x: hidden;
    }
    #mcp-audit-table {
        height: auto;
        max-height: 70%;
        min-height: 4;
    }
    #mcp-audit-empty {
        height: auto;
        min-height: 0;
    }
    /* T8 (MCP Hub Phase 5): the sub-view strip -- two plain Buttons
    ("Executions"/"Findings"), the same "no RadioSet/TabbedContent, a
    Button per option plus an `is-active` marker" house idiom
    `library_skills_canvas.py`'s toggle Buttons and `mcp_rail.py`'s row
    Buttons both already use (`set_class(condition, "is-active")` --
    picked up by the bundle's already-global `.is-active` rule, so no
    bundle edit is needed here at all). Sized to content, not `1fr` --
    unlike the filter bar's Select slots above, a bare Button auto-sizes
    to its label and never collapses to 0 the way a `width: 100%` child
    of an auto-height parent does. */
    #mcp-audit-subview-strip {
        height: auto;
        min-height: 0;
    }
    /* The two sub-view panes below split the canvas by CLIENT-SIDE Python
    state (`self._sub_view`), not CSS `display: none` -- mirrors this
    widget's own `_apply_filter()` precedent for `#mcp-audit-table`/
    `#mcp-audit-empty` (no CSS-only hidden default there either): a single
    source of truth, toggled explicitly by `_apply_subview_display()` at
    `on_mount()` and on every sub-view Button press, rather than splitting
    the "what's visible" answer across both a stylesheet rule and Python
    code. `height: 1fr` (not `auto`) so `#mcp-audit-findings-table`'s own
    `max-height: 70%` below resolves against a definite height, same
    percentage-inside-a-definite-not-auto-parent discipline the Select
    slot comment above documents for the filter bar. */
    #mcp-audit-executions-view,
    #mcp-audit-findings-view {
        width: 1fr;
        height: 1fr;
        min-height: 0;
    }
    #mcp-audit-findings-table {
        height: auto;
        max-height: 70%;
        min-height: 4;
    }
    #mcp-audit-findings-empty {
        height: auto;
        min-height: 0;
    }
    """

    class EntrySelected(Message, namespace="mcp_audit_mode"):
        """Carry the rendered execution, never resolve a queued index anew.

        Args:
            index: Position in the full snapshot at publication, or None when
                clearing a selection removed by filtering or log rotation.
            entry: Rendered execution metadata, or None to clear selection.
        """

        def __init__(self, index: int | None, entry: dict[str, Any] | None) -> None:
            super().__init__()
            self.index = index
            self.entry = entry

    class FindingSelected(Message, namespace="mcp_audit_mode"):
        """Posted when a Findings-table row is selected (T8, MCP Hub
        Phase 5). `index` is the finding's position in the full list
        `update_findings()` was last given. Findings has no client-side
        filtering and retains its index-based routing contract."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    class SubViewChanged(Message, namespace="mcp_audit_mode"):
        """Posted when the sub-view toggle switches between Executions and
        Findings (Critical fix, MCP Hub Phase 5 T8 review). Flipping
        `self._sub_view` and re-rendering via `_apply_subview_display()`
        alone never told the workbench anything changed -- a still-mounted
        `#mcp-inspector-audit` detail (WITH its own live "Open tool"/
        "Adjust permission" drill buttons, from a prior Executions-row
        selection) survived a toggle to Findings, and selecting a finding
        there then left BOTH `#mcp-inspector-audit` and `#mcp-inspector-
        finding` visible at once (and the same in reverse). `sub_view` is
        the NEW value ("executions" or "findings") -- the one now visible
        -- so the workbench's handler knows which of the two inspector
        panels is now stale and must be cleared."""

        def __init__(self, sub_view: str) -> None:
            super().__init__()
            self.sub_view = sub_view

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._entries: list[dict[str, Any]] = []
        # TASK-34394: debounce timer for the free-text filter Input, and a
        # per-entry row-cell cache so re-filtering never re-formats the
        # same records per keystroke. Cleared on every `update_entries()`
        # (the cache's invalidation point).
        self._filter_text_timer: Timer | None = None
        self._row_cell_cache: dict[int, tuple[str, str, str, str, str, str, str]] = {}
        self._entry_keys: list[str] = []
        self._next_entry_key = 0
        self._visible_entries: dict[str, tuple[int, dict[str, Any]]] = {}
        self.selected_entry: dict[str, Any] | None = None
        self._selected_entry_key: str | None = None
        self._filter_text: str = ""
        self._filter_decision: str | None = None
        self._filter_initiator: str | None = None
        # T8 (MCP Hub Phase 5): Findings sub-view state. `_sub_view`
        # defaults to "executions" per spec. `_findings_source` defaults to
        # "local" -- mirrors `MCPWorkbench._source`'s own default -- so a
        # fresh mount, before the workbench's first `_sync_children()` pass
        # ever calls `update_findings()`, already renders the correct
        # server-only empty copy rather than a blank Findings pane.
        self._sub_view: str = "executions"
        self._findings: list[dict[str, Any]] | None = None
        self._findings_source: str = "local"

    def compose(self) -> ComposeResult:
        with Horizontal(id="mcp-audit-subview-strip", classes="ds-toolbar"):
            yield Button(
                "Executions",
                id="mcp-audit-subview-executions",
                classes="mcp-audit-subview-btn",
                compact=True,
                tooltip="Show the tool execution log.",
            )
            yield Button(
                "Findings",
                id="mcp-audit-subview-findings",
                classes="mcp-audit-subview-btn",
                compact=True,
                tooltip="Show governance findings for the active tldw_server target.",
            )
        with Vertical(id="mcp-audit-executions-view"):
            with Horizontal(id="mcp-audit-filter-bar", classes="ds-toolbar"):
                yield Input(
                    placeholder="Filter tool or server…",
                    id="mcp-audit-filter-text",
                    compact=True,
                )
                with Horizontal(id="mcp-audit-filter-selects"):
                    with Vertical(id="mcp-audit-filter-decision-slot"):
                        yield PruneSafeSelect(
                            _DECISION_OPTIONS,
                            id="mcp-audit-filter-decision",
                            prompt="All decisions",
                            value=Select.NULL,
                            compact=True,
                        )
                    with Vertical(id="mcp-audit-filter-initiator-slot"):
                        yield PruneSafeSelect(
                            _INITIATOR_OPTIONS,
                            id="mcp-audit-filter-initiator",
                            prompt="All initiators",
                            value=Select.NULL,
                            compact=True,
                        )
            table = DataTable(id="mcp-audit-table")
            table.cursor_type = "row"
            yield table
            with Vertical(id="mcp-audit-empty", classes="ds-recovery-callout"):
                yield Static(_EMPTY_MESSAGE, id="mcp-audit-empty-message", markup=False)
        with Vertical(id="mcp-audit-findings-view"):
            findings_table = DataTable(id="mcp-audit-findings-table")
            findings_table.cursor_type = "row"
            yield findings_table
            with Vertical(id="mcp-audit-findings-empty", classes="ds-recovery-callout"):
                yield Static("", id="mcp-audit-findings-empty-message", markup=False)

    async def on_mount(self) -> None:
        if is_retired(self):
            return
        table = self.query_one("#mcp-audit-table", DataTable)
        table.add_columns(*_TABLE_COLUMNS)
        self._apply_filter()
        findings_table = self.query_one("#mcp-audit-findings-table", DataTable)
        findings_table.add_columns(*_FINDINGS_TABLE_COLUMNS)
        self._render_findings()
        self._apply_subview_display()
        self._sync_filter_selects_layout()

    def _sync_filter_selects_layout(self) -> None:
        """Place decision/initiator Selects side-by-side when wide enough."""
        if not self.is_attached:
            return
        width = self.content_size.width
        stacked = 0 < width < 52
        for row in self.query("#mcp-audit-filter-selects"):
            row.set_class(stacked, "mcp-audit-filters-stacked")

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Reveal the current control after focus scrolling and layout settle.

        Args:
            event: Textual notification that a descendant received focus.
        """
        self.call_after_refresh(self._reveal_focused_control)

    def on_resize(self, event: Resize) -> None:
        """Keep retained keyboard focus reachable in the resized pane.

        Args:
            event: Textual notification that this pane's size changed.
        """
        self._sync_filter_selects_layout()
        self.call_after_refresh(self._reveal_focused_control)

    def _reveal_focused_control(self) -> None:
        if (
            not self.is_attached
            or not self.display
            or self.app.screen is not self.screen
        ):
            return
        focused = self.app.focused
        if focused is not None and self in focused.ancestors:
            focused.scroll_visible(animate=False, immediate=True)
            if isinstance(focused, DataTable) and focused.row_count:
                focused._scroll_cursor_into_view(animate=False)

    # -- data ---------------------------------------------------------------

    async def update_entries(self, entries: list[dict[str, Any]]) -> None:
        """Rebuild the table from a fresh execution-log record list.

        Args:
            entries: The full (unfiltered) `read_recent()` result, newest
                first. Cached on the widget so subsequent filter Input/
                Select changes can re-filter client-side without another
                call here. Rendered in the exact order given -- this widget
                never re-sorts (the log is already newest-first).
        """
        self._entries = list(entries)
        # TASK-34394: the cached row cells describe THIS record list --
        # a fresh list invalidates them.
        self._row_cell_cache.clear()
        self._renew_entry_keys()
        self._apply_filter()

    def _renew_entry_keys(self) -> None:
        # Keys belong to one log snapshot. An old queued table activation
        # must not resolve to a new event at the same index.
        self._entry_keys = [
            str(self._next_entry_key + index) for index in range(len(self._entries))
        ]
        self._next_entry_key += len(self._entries)

    def retire_selection(self) -> None:
        """Retire queued execution gestures when leaving their owning view."""
        self.selected_entry = None
        self._selected_entry_key = None
        self._renew_entry_keys()
        self._apply_filter()

    def _matches(self, entry: dict[str, Any]) -> bool:
        if (
            self._filter_decision
            and str(entry.get("decision") or "") != self._filter_decision
        ):
            return False
        if (
            self._filter_initiator
            and str(entry.get("initiator") or "") != self._filter_initiator
        ):
            return False
        if self._filter_text:
            needle = self._filter_text.strip().lower()
            if needle:
                haystack = f"{entry.get('tool_name', '')} {entry.get('server_key', '')}".lower()
                if needle not in haystack:
                    return False
        return True

    def _apply_filter(self) -> None:
        """Re-render the DataTable from `self._entries` under the current
        decision/initiator/text filters, and toggle the table/empty-state
        visibility.

        The empty state is driven by whether the log has ANY entries at all
        (`self._entries`), not by whether the current filter happens to
        match zero rows -- mirrors `mcp_tools_mode.py`'s own diagnostic-
        empty-state rationale: a filter narrowing to zero rows is just an
        empty table, not "nothing has ever been recorded".

        Preserve the cursor by execution content across newest-first refreshes,
        and by row key within one filtered snapshot. The metadata-only log has
        no event ID; ambiguous duplicate records clear selection on refresh.
        """
        table = self.query_one("#mcp-audit-table", DataTable)

        cursor_key: str | None = None
        if table.row_count > 0 and table.cursor_row >= 0:
            try:
                row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
            except Exception:
                # Defensive: a cursor position that doesn't resolve to a
                # live cell is simply not restored, not a crash.
                row_key = None
            if row_key is not None and row_key.value is not None:
                cursor_key = str(row_key.value)

        cursor_entry = self._visible_entries.get(cursor_key, (None, None))[1]
        visible_entries = {
            key: (index, entry)
            for index, (key, entry) in enumerate(zip(self._entry_keys, self._entries))
            if self._matches(entry)
        }
        if cursor_key not in visible_entries and cursor_entry is not None:
            cursor_key = _unique_entry_key(
                cursor_entry, self._visible_entries, visible_entries
            )
        if (
            self.selected_entry is not None
            and self._selected_entry_key not in visible_entries
        ):
            self._selected_entry_key = _unique_entry_key(
                self.selected_entry, self._visible_entries, visible_entries
            )
            if self._selected_entry_key is None:
                self.selected_entry = None
                self.post_message(self.EntrySelected(None, None))
        self._visible_entries = visible_entries

        # Rebuilding moves the cursor to row 0 before the key-based restore
        # below puts it back; declaring the rebuild keeps that transient from
        # being read as a selection (DataTableClickSelectMixin).
        with self.repopulating_table(table):
            table.clear(columns=True)
            table.add_columns(*_TABLE_COLUMNS)
            restored_index: int | None = None
            for key, (_, entry) in visible_entries.items():
                # Task 1 (MCP Hub Phase 6): Decision and Outcome are colored by
                # their own semantic bucket -- separately, since a rug-pull
                # "downgraded" decision (warning) and a hard "denied" one
                # (error) both fall back to `_outcome_text()`'s own "Downgraded"/
                # "Blocked" copy, which needs the identical color to stay
                # visually consistent between the two columns for the same row.
                # TASK-34394: the row's formatted cells are pure functions of
                # the record, which cannot change while the record list is
                # cached -- memoize the string forms so re-filtering never
                # re-formats per keystroke.
                cells = self._row_cell_cache.get(id(entry))
                if cells is None:
                    decision_raw = str(entry.get("decision") or "—")
                    decision_value = _DECISION_LABELS.get(decision_raw, decision_raw)
                    outcome_value = _outcome_text(entry)
                    cells = (
                        _format_when(entry.get("ts")),
                        f"{entry.get('server_key', '')}::{entry.get('tool_name', '')}",
                        str(entry.get("initiator") or "—"),
                        decision_value,
                        format_duration_ms(int(entry.get("duration_ms") or 0)),
                        outcome_value,
                        decision_raw,
                    )
                    self._row_cell_cache[id(entry)] = cells
                (when_cell, server_tool_cell, initiator_cell, decision_value,
                 duration_cell, outcome_value, decision_raw) = cells
                table.add_row(
                    Text(when_cell),
                    Text(server_tool_cell),
                    Text(initiator_cell),
                    state_text(decision_value, _decision_kind(decision_raw)),
                    Text(duration_cell),
                    state_text(outcome_value, _outcome_kind(outcome_value)),
                    key=key,
                )
                if cursor_key is not None and key == cursor_key:
                    restored_index = table.row_count - 1

            if restored_index is not None:
                table.move_cursor(row=restored_index)

        has_any = bool(self._entries)
        table.display = has_any
        self.query_one("#mcp-audit-empty", Vertical).display = not has_any

    # -- T8 (MCP Hub Phase 5): Findings sub-view -----------------------------

    async def update_findings(
        self, findings: list[dict[str, Any]] | None, *, source: str
    ) -> None:
        """Rebuild the Findings sub-view from the workbench's latest fetch.

        Args:
            findings: The raw `governance_audit_findings.items` list from
                the workbench's `(source, target)`-cached "advanced"
                section fetch (mirrors `_load_server_governance_profiles()`'s
                own T11 cache/fetch contract in mcp_workbench.py). `None`
                means either `source` isn't `"server"` (findings are a
                server-only concept) or the fetch itself failed --
                `_render_findings()` below tells those two apart via
                `source` itself, not by inspecting `findings`. An empty
                list is a distinct, legitimate third case: a successful
                fetch that genuinely found zero findings.
            source: The workbench's current `_source` for THIS call, read
                fresh every call rather than cached on first mount -- a
                source switch is reflected the same pass its
                `_sync_children()` resync runs.
        """
        self._findings = findings
        self._findings_source = source
        self._render_findings()

    def _render_findings(self) -> None:
        """Re-render `#mcp-audit-findings-table` from `self._findings`/
        `self._findings_source`, and toggle the table/empty-state
        visibility -- mirrors `_apply_filter()`'s own table/empty-state
        toggle shape, but with three empty-state branches instead of one
        (see `update_findings()`'s docstring for what each means).

        Preserves the cursor's ROW KEY across the rebuild -- same
        `DataTable.clear()`-resets-cursor-to-(0,0) rationale as
        `_apply_filter()`'s own cursor-key restore: `update_findings()` can
        be called again with an unchanged list on a later
        `_sync_children()` pass that didn't touch this table's rows at
        all, and an unguarded rebuild would still silently redirect the
        cursor back to row 0.
        """
        table = self.query_one("#mcp-audit-findings-table", DataTable)
        empty = self.query_one("#mcp-audit-findings-empty", Vertical)
        message = self.query_one("#mcp-audit-findings-empty-message", Static)

        cursor_key: str | None = None
        if table.row_count > 0 and table.cursor_row >= 0:
            try:
                row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
            except Exception:
                # Defensive, same rationale as `_apply_filter()`'s own
                # cursor-key read: a cursor position that doesn't resolve
                # to a live cell is simply not restored, not a crash.
                row_key = None
            if row_key is not None and row_key.value is not None:
                cursor_key = str(row_key.value)

        with self.repopulating_table(table):
            table.clear(columns=True)
            table.add_columns(*_FINDINGS_TABLE_COLUMNS)

            if self._findings_source != "server":
                table.display = False
                empty.display = True
                message.update(_FINDINGS_LOCAL_EMPTY_MESSAGE)
                return
            if self._findings is None:
                table.display = False
                empty.display = True
                message.update(_FINDINGS_FETCH_FAILED_MESSAGE)
                return
            if not self._findings:
                table.display = False
                empty.display = True
                message.update(_FINDINGS_NONE_FOUND_MESSAGE)
                return

            restored_index: int | None = None
            for index, finding in enumerate(self._findings):
                if not isinstance(finding, Mapping):
                    # Defensive, mirrors `server_tools_from_inventory()`'s own
                    # "skip non-dict entries entirely" style for a raw,
                    # wire-derived list.
                    continue
                key = str(index)
                severity_value = _finding_field(finding, "severity")
                table.add_row(
                    state_text(severity_value, _severity_kind(severity_value)),
                    Text(_finding_field(finding, "finding_type")),
                    Text(_finding_field(finding, "message")),
                    key=key,
                )
                if cursor_key is not None and key == cursor_key:
                    restored_index = table.row_count - 1

            if restored_index is not None:
                table.move_cursor(row=restored_index)

        table.display = True
        empty.display = False

    def _apply_subview_display(self) -> None:
        """Toggle the Executions/Findings pane visibility and the sub-view
        Buttons' `is-active` marker from `self._sub_view` -- the single
        source of truth (see the BUNDLED_CSS comment above
        `#mcp-audit-executions-view`/`#mcp-audit-findings-view` for why
        this isn't split across a CSS default too)."""
        executions_active = self._sub_view == "executions"
        self.query_one(
            "#mcp-audit-executions-view", Vertical
        ).display = executions_active
        self.query_one(
            "#mcp-audit-findings-view", Vertical
        ).display = not executions_active
        self.query_one("#mcp-audit-subview-executions", Button).set_class(
            executions_active, "is-active"
        )
        self.query_one("#mcp-audit-subview-findings", Button).set_class(
            not executions_active, "is-active"
        )

    # -- events ---------------------------------------------------------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "mcp-audit-subview-executions":
            event.stop()
            self._sub_view = "executions"
            self._apply_subview_display()
            self.post_message(self.SubViewChanged(self._sub_view))
        elif event.button.id == "mcp-audit-subview-findings":
            event.stop()
            self.retire_selection()
            self._sub_view = "findings"
            self._apply_subview_display()
            self.post_message(self.SubViewChanged(self._sub_view))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "mcp-audit-filter-text":
            return
        event.stop()
        self._filter_text = event.value
        # TASK-34394: debounce keystrokes instead of re-running the full
        # table rebuild per character.
        if self._filter_text_timer is not None:
            self._filter_text_timer.stop()
        self._filter_text_timer = self.set_timer(
            0.2, self._run_debounced_filter, name="mcp-audit-filter-debounce"
        )

    def _run_debounced_filter(self) -> None:
        self._filter_text_timer = None
        self._apply_filter()

    def on_unmount(self) -> None:
        if self._filter_text_timer is not None:
            self._filter_text_timer.stop()
            self._filter_text_timer = None

    def on_select_changed(self, event: Select.Changed) -> None:
        # No mount-echo guard needed here (unlike mcp_tools_mode.py's
        # per-catalog server Select): both filter Selects are constructed
        # once, in compose(), with `value=Select.NULL` -- the SAME value as
        # the reactive `value` var's own default, so Textual never fires a
        # `Changed` echo for their own mount (`Select.value` only echoes
        # when the constructor value differs from that default). They are
        # also never remounted (their option lists are a fixed vocabulary,
        # not derived from data), so there is no later remount that could
        # echo either.
        if event.select.id == "mcp-audit-filter-decision":
            event.stop()
            self._filter_decision = (
                None if event.value is Select.NULL else str(event.value)
            )
            self._apply_filter()
        elif event.select.id == "mcp-audit-filter-initiator":
            event.stop()
            self._filter_initiator = (
                None if event.value is Select.NULL else str(event.value)
            )
            self._apply_filter()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Route a row selection from EITHER table (both post the same
        `DataTable.RowSelected` message type, distinguished here by
        `event.data_table.id`) to its own message class -- `EntrySelected`
        for the Executions table, `FindingSelected` (T8) for the Findings
        table."""
        event.stop()
        if event.row_key is None or event.row_key.value is None:
            return
        if event.data_table.id == "mcp-audit-findings-table":
            try:
                index = int(str(event.row_key.value))
            except ValueError:
                return
            self.post_message(self.FindingSelected(index))
        elif event.data_table.id == "mcp-audit-table" and self._sub_view == "executions":
            selected = self._visible_entries.get(str(event.row_key.value))
            if selected is not None:
                index, entry = selected
                self.selected_entry = entry
                self._selected_entry_key = str(event.row_key.value)
                self.post_message(self.EntrySelected(index, entry))
