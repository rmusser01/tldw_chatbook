"""Pinned projection of the next Console send's authority."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.css.query import NoMatches, QueryError
from textual.events import Resize
from textual.widgets import Static

from tldw_chatbook.Chat.console_display_state import ConsoleInspectorState
from tldw_chatbook.Widgets.Console.console_inspector_ownership import (
    InspectorOwnershipPolicy,
    classify_inspector_content,
)


CONSOLE_AUTHORITY_SUMMARY_ID = "console-send-authority-summary"

#: TASK-33621.4: the Run fact (and the status strip's run chip) once the chat
#: is over its Ask trigger; whole in the block's 29 columns after "Run: ".
COMPACTION_PAUSE_RUN_COPY = "Pauses for compaction"

_FACTS = (
    ("Where", "where", "console-send-authority-where"),
    ("Scope", "scope", "console-send-authority-scope"),
    ("Run", "run", "console-send-authority-run"),
    ("Sources", "sources", "console-send-authority-sources"),
    ("Approvals", "approvals", "console-send-authority-approvals"),
)

_OPTIONAL_POSTURE_FACTS = (
    ("Hooks", "hooks_summary", "console-send-authority-hooks"),
    ("Library", "library_summary", "console-send-authority-library"),
    ("Capture", "capture_summary", "console-send-authority-capture"),
)

#: Rows of the pinned block at its normal density: the heading plus all five
#: facts.
CONSOLE_AUTHORITY_SUMMARY_HEIGHT = 6

#: Rows at constrained heights (TASK-31663 AC#5). Measured at 80x24 before
#: this change: the rail's pinned stack was EIGHT lines -- header 1, project
#: instruction 1, this block 6 -- over a THREE-line scroll body, so the
#: Environment section (seven lines at rest) could never show its four rows.
#: Two lines here turns that 3-line body into a 7-line one.
CONSOLE_AUTHORITY_SUMMARY_COMPACT_HEIGHT = 2

#: The one fact that keeps its own line when compact. `run` is deliberate: it
#: is not one fact among five but the severity-ordered ROLLUP of all of them
#: (incomplete data > recovery required > waiting for approval > blocked
#: provider/retrieval > running > failed > ready), so the line that survives
#: is the one that already answers the block's question. The other four stay
#: reachable, unchanged, through the block's tooltip and through F1 while it
#: has focus -- `ChatScreen.action_show_workbench_help` renders
#: `contextual_help_rows()` under this block's own heading, and that method
#: reads the PROJECTION, not the mounted rows, so hiding rows costs it
#: nothing.
_COMPACT_FACT_ATTRIBUTES = frozenset({"run"})

#: Class flipped on the block while compact. `console-`-prefixed so
#: `build_css`'s owner classifier files the matching rule with the Console
#: screen's sheet instead of the always-loaded boot bundle.
CONSOLE_AUTHORITY_SUMMARY_COMPACT_CLASS = "console-authority-compact"

#: The block's heading at each density. Compact needs its own copy, not just
#: a suffix (TASK-31663 review M7): without a marker the compression is
#: SILENT -- four facts vanish and the two remaining rows still read like a
#: complete answer. The width is the constraint that shapes the wording: the
#: block gets 29 content columns at 80x24 (31 wide, `padding: 0 1`) and the
#: full heading already spends 27 of them, so "<heading> +4" (30) would
#: ellipsize the marker straight back off. The compact heading keeps the
#: question, names the count that is missing, and fits with room to spare;
#: the facts themselves stay in the block's tooltip and in F1 while it has
#: focus.
CONSOLE_AUTHORITY_SUMMARY_HEADING = "What happens if I send now?"
CONSOLE_AUTHORITY_SUMMARY_COMPACT_HEADING = "If I send now? · +4 more"

#: DOM id of the heading row, which is the one row whose COPY changes with
#: density (the five fact rows only change display).
CONSOLE_AUTHORITY_SUMMARY_HEADING_ID = "console-send-authority-heading"


@dataclass(frozen=True, slots=True)
class ConsoleSendAuthorityProjection:
    """Complete facts shown by the pinned summary."""

    where: str
    scope: str
    run: str
    sources: str
    approvals: str
    hooks_summary: str = ""
    library_summary: str = ""
    capture_summary: str = ""


#: Compatibility alias for posture-summary callers.
ConsoleSendAuthorityState = ConsoleSendAuthorityProjection


def _resolve_posture_summary(
    state: ConsoleInspectorState, attr: str, override: str | None
) -> str:
    raw = getattr(state, attr, "") if override is None else override
    return str(raw or "").strip()


def project_console_send_authority(
    state: ConsoleInspectorState,
    *,
    ownership_policy: InspectorOwnershipPolicy = InspectorOwnershipPolicy.RESILIENT,
    hooks_summary: str | None = None,
    library_summary: str | None = None,
    capture_summary: str | None = None,
) -> ConsoleSendAuthorityProjection:
    """Project the complete next-send facts from one Inspector snapshot.

    Args:
        state: The atomic Inspector state to summarize.
        ownership_policy: The ownership policy used to classify Inspector rows.
        hooks_summary: Optional run-hooks posture summary for the next send.
        library_summary: Optional Library access posture summary for the next send.
        capture_summary: Optional capture/persistence posture summary for the next send.

    Returns:
        The user-facing authority facts, plus any optional posture summaries.
    """

    resolved_hooks = _resolve_posture_summary(state, "hooks_summary", hooks_summary)
    resolved_library = _resolve_posture_summary(
        state, "library_summary", library_summary
    )
    resolved_capture = _resolve_posture_summary(
        state, "capture_summary", capture_summary
    )

    owned = classify_inspector_content(state, ownership_policy)
    rows = {entry.row.label: entry.row for entry in owned.rows}

    if owned.pending_only:
        live = rows.get("Live work")
        return ConsoleSendAuthorityProjection(
            where="Refreshing…",
            scope="Refreshing…",
            run="Inspector data incomplete"
            if owned.incomplete
            else "Recovery required"
            if state.tool_overrides_corrupt
            else str(live.value)
            if live
            else "Refreshing…",
            sources="Refreshing…",
            approvals=f"{state.pending_approval_count} pending"
            + (" · action required" if state.pending_approval_count > 0 else ""),
            hooks_summary=resolved_hooks,
            library_summary=resolved_library,
            capture_summary=resolved_capture,
        )

    workspace_row = rows.get("Workspace")
    workspace = str(workspace_row.value).strip() if workspace_row else "Default"
    workspace = workspace or "Default"
    conversation_row = rows.get("Selected conversation")
    conversation = str(conversation_row.value).strip() if conversation_row else ""
    if conversation in {"", "No active conversation"}:
        conversation = (
            "Temporary conversation" if state.ephemeral else "No active conversation"
        )

    scope_parts: list[str] = []
    if rows.get("Prefill (next send only)") is not None:
        scope_parts.append("One-shot prefill")
    elif rows.get("Prefill (pinned)") is not None:
        scope_parts.append("Pinned prefill")
    if state.scope_item_count == 0:
        scope_parts.append("No sources")
    elif state.scope_item_count is not None:
        scope_parts.append(f"narrowed to {state.scope_item_count} items")

    provider = rows.get("Provider")
    # TASK-24610: the run inspector's retrieval row is "Retrieval" now.
    # "Sources" is kept as a fallback because this projection also runs over
    # snapshots produced before the rename (persisted/replayed state), and
    # losing the lookup would leave Run reading "Ready" while retrieval is
    # blocked -- silently, and in the one line pinned above the fold.
    source = rows.get("Retrieval") or rows.get("Sources") or rows.get("RAG/source")
    recovery_required = bool(state.tool_overrides_corrupt) or any(
        rows.get(label) is not None for label in ("Recovery action", "Next action")
    )
    if owned.incomplete:
        run = "Inspector data incomplete"
    elif recovery_required:
        run = "Recovery required"
    elif state.pending_approval_count > 0:
        run = "Waiting for approval"
    elif (provider is not None and provider.status == "blocked") or (
        source is not None and source.status == "blocked"
    ):
        run = "Blocked"
    elif state.run_active:
        run = "Running"
    elif state.run_blocked_reason:
        # TASK-33621.2: an accepted turn paused before the provider was
        # contacted is not "Ready"; the transcript callout holds its actions.
        run = f"Blocked — {state.run_blocked_reason}"
    elif state.compaction_pause_expected:
        # TASK-33621.4: about the NEXT send, so above a past failure; whole
        # in the 29-column block (the card and the chip tooltip say more).
        run = COMPACTION_PAUSE_RUN_COPY
    elif state.run_failed:
        # TASK-24602. Ordered BELOW everything above it deliberately: a run in
        # flight, a pending approval and a blocked provider all describe what
        # the NEXT send will do, and that is the question this line asks. A
        # past failure only describes the last one, so it must not mask them.
        # It sits ABOVE "Ready" because "Ready" after a failure is the single
        # most misleading thing this line can say.
        reason = str(state.run_failure_reason or "").strip()
        run = f"Failed — {reason}" if reason else "Failed"
    elif state.compaction_forecast_note:
        # Owner decision 2026-11-20: an inexact forecast over its displayed
        # trigger may pause; a send with no room won't fit. Else Ready.
        run = state.compaction_forecast_note
    else:
        run = "Ready"

    where = f"{workspace} › {conversation}"
    if state.ephemeral:
        where += " · Temporary"
    return ConsoleSendAuthorityProjection(
        where=where,
        scope=" · ".join(scope_parts) or "Everything available",
        run=run,
        sources=(
            f"{state.staged_source_count} staged"
            if state.staged_source_count
            else "None staged"
        ),
        approvals=(
            f"{state.pending_approval_count} pending · action required"
            if state.pending_approval_count
            else "None pending"
        ),
        hooks_summary=resolved_hooks,
        library_summary=resolved_library,
        capture_summary=resolved_capture,
    )


class ConsoleSendAuthoritySummary(Static):
    """One focus stop containing six fixed, single-line physical rows.

    At constrained rail heights (TASK-31663 AC#5) it drops to two: the
    heading and the ``Run`` rollup. All six core Statics stay MOUNTED either
    way -- ``sync_state`` patches them by id, and consumers query them by id --
    so the compact form costs display, never structure. Optional posture rows
    (Hooks, Library, Capture) mount when populated and fold into the summary
    tooltip and contextual help.
    """

    def __init__(
        self,
        state: ConsoleInspectorState,
        *,
        hooks_summary: str | None = None,
        library_summary: str | None = None,
        capture_summary: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(id=CONSOLE_AUTHORITY_SUMMARY_ID, **kwargs)
        self.can_focus = True
        self.last_state = state
        self._hooks_summary = hooks_summary
        self._library_summary = library_summary
        self._capture_summary = capture_summary
        self._projection = project_console_send_authority(
            state,
            hooks_summary=hooks_summary,
            library_summary=library_summary,
            capture_summary=capture_summary,
        )
        self.recompose_count = 0
        self.compact = False
        self._apply_density()

    def _active_optional_facts(
        self, projection: ConsoleSendAuthorityProjection | None = None
    ) -> tuple[tuple[str, str, str], ...]:
        """Return populated optional posture rows in canonical display order."""

        current = self._projection if projection is None else projection
        return tuple(
            fact
            for fact in _OPTIONAL_POSTURE_FACTS
            if getattr(current, fact[1])
        )

    def compose(self) -> ComposeResult:
        """Compose the heading, five fixed fact rows, and populated posture rows.

        Returns:
            The child widgets for the summary.
        """

        yield self._row(
            self._heading_copy(),
            CONSOLE_AUTHORITY_SUMMARY_HEADING_ID,
        )
        for label, attribute, widget_id in _FACTS:
            value = getattr(self._projection, attribute)
            # The other half of `_apply_density`'s display pass: a block
            # built ALREADY compact (the rail sizes it before mount at
            # 80x24) has to mount with the right rows hidden, or its first
            # painted frame is six lines tall inside a two-line box.
            yield self._row(
                f"{label}: {value}", widget_id, hidden=self._fact_is_hidden(attribute)
            )
        for label, attribute, widget_id in self._active_optional_facts():
            value = getattr(self._projection, attribute)
            yield self._row(
                f"{label}: {value}", widget_id, hidden=self.compact
            )

    @staticmethod
    def _row(copy: str, widget_id: str, *, hidden: bool = False) -> Static:
        row = Static(Text(copy), id=widget_id, classes="console-send-authority-row")
        row.remove_class(*(name for name in row.classes if name.startswith("h-")))
        row.set_styles(height=None)
        row.add_class("h-1")
        row.styles.min_height = 1
        row.styles.max_height = 1
        row.styles.text_wrap = "nowrap"
        row.styles.text_overflow = "ellipsis"
        if hidden:
            row.styles.display = "none"
        return row

    def _fact_is_hidden(self, attribute: str) -> bool:
        """Whether one fact gives up its line at the current density."""

        return self.compact and attribute not in _COMPACT_FACT_ATTRIBUTES

    def _heading_copy(self) -> str:
        """Return the heading for the current density.

        The compact form is what ANNOUNCES the compression; see the constant's
        note for why it is separate copy rather than a suffix.
        """

        if not self.compact:
            return CONSOLE_AUTHORITY_SUMMARY_HEADING
        hidden_count = 4 + len(self._active_optional_facts())
        if hidden_count == 4:
            return CONSOLE_AUTHORITY_SUMMARY_COMPACT_HEADING
        return f"If I send now? · +{hidden_count} more"

    def set_compact(self, compact: bool) -> None:
        """Switch the block between its expanded and two-line densities.

        Args:
            compact: Whether the rail is too short to spend expanded rows here.
        """

        if compact == self.compact:
            return
        self.compact = compact
        self._apply_density()

    def _apply_density(self) -> None:
        """Pin the block's height and row visibility to ``self.compact``."""

        expanded_height = CONSOLE_AUTHORITY_SUMMARY_HEIGHT + len(
            self._active_optional_facts()
        )
        height = (
            CONSOLE_AUTHORITY_SUMMARY_COMPACT_HEIGHT
            if self.compact
            else expanded_height
        )
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class(f"h-{height}")
        self.styles.min_height = height
        self.styles.max_height = height
        self.set_class(self.compact, CONSOLE_AUTHORITY_SUMMARY_COMPACT_CLASS)
        if not self.is_mounted:
            return
        try:
            heading = self.query_one(f"#{CONSOLE_AUTHORITY_SUMMARY_HEADING_ID}", Static)
        except (NoMatches, QueryError):
            pass
        else:
            heading.update(Text(self._heading_copy()))
        for _label, attribute, widget_id in _FACTS:
            try:
                row = self.query_one(f"#{widget_id}", Static)
            except (NoMatches, QueryError):
                continue
            row.styles.display = "none" if self._fact_is_hidden(attribute) else "block"
        for _label, _attribute, widget_id in _OPTIONAL_POSTURE_FACTS:
            try:
                row = self.query_one(f"#{widget_id}", Static)
            except (NoMatches, QueryError):
                continue
            row.styles.display = "none" if self.compact else "block"
        self._sync_compact_tooltip()
        self.recompute_tooltips()

    def _sync_compact_tooltip(self) -> None:
        """Carry hidden facts (and unified posture when populated) on the block."""

        if not self.compact and not self._active_optional_facts():
            self.tooltip = None
            return
        self.tooltip = Text(
            "\n".join(
                f"{label}: {value}" for label, value in self.contextual_help_rows()
            )
        )

    def _sync_optional_rows(
        self,
        previous: ConsoleSendAuthorityProjection,
        projection: ConsoleSendAuthorityProjection,
    ) -> bool:
        """Patch or reconcile optional posture rows; return True if height changed."""

        active = self._active_optional_facts(projection)
        desired_ids = tuple(widget_id for _label, _attr, widget_id in active)
        mounted_rows: dict[str, Static] = {}
        for _label, _attr, widget_id in _OPTIONAL_POSTURE_FACTS:
            try:
                mounted_rows[widget_id] = self.query_one(f"#{widget_id}", Static)
            except (NoMatches, QueryError):
                continue
        mounted_ids = tuple(
            widget_id
            for _label, _attr, widget_id in _OPTIONAL_POSTURE_FACTS
            if widget_id in mounted_rows
        )
        if mounted_ids == desired_ids:
            for label, attribute, widget_id in active:
                value = getattr(projection, attribute)
                if value != getattr(previous, attribute):
                    mounted_rows[widget_id].update(
                        Text(f"{label}: {value}"), layout=False
                    )
            return False
        for widget_id, row in mounted_rows.items():
            if widget_id not in desired_ids:
                row.remove()
        for label, attribute, widget_id in active:
            value = getattr(projection, attribute)
            existing = mounted_rows.get(widget_id)
            if existing is not None:
                if value != getattr(previous, attribute):
                    existing.update(Text(f"{label}: {value}"), layout=False)
                continue
            self.mount(
                self._row(f"{label}: {value}", widget_id, hidden=self.compact)
            )
        return True

    def sync_state(
        self,
        state: ConsoleInspectorState,
        *,
        hooks_summary: str | None = None,
        library_summary: str | None = None,
        capture_summary: str | None = None,
    ) -> None:
        """Patch authority facts from one new snapshot without recomposing.

        Args:
            state: The replacement atomic Inspector snapshot.
            hooks_summary: Optional run-hooks posture summary override.
            library_summary: Optional Library access posture summary override.
            capture_summary: Optional capture/persistence posture summary override.
        """

        next_hooks = self._hooks_summary if hooks_summary is None else hooks_summary
        next_library = (
            self._library_summary if library_summary is None else library_summary
        )
        next_capture = (
            self._capture_summary if capture_summary is None else capture_summary
        )
        if (
            state == self.last_state
            and next_hooks == self._hooks_summary
            and next_library == self._library_summary
            and next_capture == self._capture_summary
        ):
            return
        projection = project_console_send_authority(
            state,
            hooks_summary=next_hooks,
            library_summary=next_library,
            capture_summary=next_capture,
        )
        if not self.is_mounted:
            self.last_state = state
            self._hooks_summary = next_hooks
            self._library_summary = next_library
            self._capture_summary = next_capture
            self._projection = projection
            self._apply_density()
            return
        try:
            rows = tuple(
                (label, attribute, self.query_one(f"#{widget_id}", Static))
                for label, attribute, widget_id in _FACTS
            )
        except (NoMatches, QueryError):
            return
        self.last_state = state
        self._hooks_summary = next_hooks
        self._library_summary = next_library
        self._capture_summary = next_capture
        previous = self._projection
        if projection == previous:
            return
        self._projection = projection
        for label, attribute, row in rows:
            value = getattr(projection, attribute)
            if value != getattr(previous, attribute):
                row.update(Text(f"{label}: {value}"), layout=False)
        optional_changed = self._sync_optional_rows(previous, projection)
        if optional_changed:
            self._apply_density()
        else:
            self._sync_compact_tooltip()
            self.recompute_tooltips()
        self.refresh()

    def recompute_tooltips(self) -> None:
        """Expose only complete values whose own physical row is clipped."""

        if not self.is_mounted:
            return
        try:
            rows = [
                (label, attribute, self.query_one(f"#{widget_id}", Static))
                for label, attribute, widget_id in _FACTS
            ]
        except (NoMatches, QueryError):
            return
        for label, attribute, widget_id in self._active_optional_facts():
            try:
                rows.append((label, attribute, self.query_one(f"#{widget_id}", Static)))
            except (NoMatches, QueryError):
                continue
        for label, attribute, row in rows:
            value = getattr(self._projection, attribute)
            copy = f"{label}: {value}"
            width = max(0, row.content_region.width)
            row.tooltip = Text(value) if width and cell_len(copy) > width else None

    def on_resize(self, _event: Resize) -> None:
        """Recompute clipped-value help after a width change.

        Args:
            _event: The Textual resize event.
        """

        self.recompute_tooltips()

    def contextual_help_rows(self) -> tuple[tuple[str, str], ...]:
        """Return all complete fact values for focused contextual help.

        Returns:
            Ordered label/value pairs for the authority facts and any
            populated posture summaries.
        """

        core = tuple(
            (label, getattr(self._projection, attribute))
            for label, attribute, _widget_id in _FACTS
        )
        optional = tuple(
            (label, getattr(self._projection, attribute))
            for label, attribute, _widget_id in self._active_optional_facts()
        )
        return core + optional
