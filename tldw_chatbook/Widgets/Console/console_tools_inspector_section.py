"""Collapsible Console Inspector Tools section with roving single-Tab rows."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any, Self

from textual import events, on
from textual.app import ComposeResult
from textual.containers import HorizontalGroup, Vertical, VerticalGroup
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Input, Label, Static

from tldw_chatbook.Chat.console_tool_inventory import (
    CORRUPT_OVERRIDES_WARNING,
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
)
from tldw_chatbook.Chat.console_tool_overrides import ToolOverrideReadStatus
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.destination_rail import GLYPH_COLLAPSED, GLYPH_EXPANDED
from tldw_chatbook.Widgets.glyph_fallback import resolve_glyph
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard

from .console_bounded_section import ConsoleBoundedSection
from .console_inspector_section import (
    hidden_by_console_rail,
    set_display_under_console_rail,
)


TOOL_LIST_FILTER_THRESHOLD = 12
TOOLS_WIDE_DETAILS_COL_THRESHOLD = 46
TOOLS_BOUNDED_MAX_CONTENT_LINES = 14
_DEFAULT_ROW_WIDTH_COLS = 34
_UNSET: Any = object()

_ROW_AVAILABILITY_CLASSES: dict[str, str] = {
    "enabled": "console-tools-row-enabled",
    "disabled_by_session": "console-tools-row-disabled",
    "locked": "console-tools-row-locked",
    "plumbing": "console-tools-row-plumbing",
}


def tool_row_glyph(item: ConsoleToolItem) -> str:
    """Return the 3-column availability indicator with ASCII fallback."""
    dot = resolve_glyph("●")
    ascii_mode = dot != "●"
    availability = item.availability
    if ascii_mode:
        if availability == "disabled_by_session":
            return "[ ]"
        if availability == "locked":
            return "[L]"
        return dot
    if availability == "disabled_by_session":
        return "[○]"
    if availability == "locked":
        return "[×]"
    return f"[{dot}]"


def _details_cue_text(width: int) -> str:
    if width >= TOOLS_WIDE_DETAILS_COL_THRESHOLD:
        return "details"
    return f"[{resolve_glyph('…')}]"


def _group_counts(items: Sequence[ConsoleToolItem]) -> tuple[int, int]:
    total = len(items)
    active = sum(
        1 for item in items if item.availability in ("enabled", "plumbing")
    )
    return active, total


def _group_unlocked_ids(group: ConsoleToolGroup) -> tuple[str, ...]:
    return tuple(
        item.canonical_id
        for item in group.items
        if not item.is_plumbing and item.lock_reason is None
    )


def _group_bulk_target_disabled(group: ConsoleToolGroup) -> bool:
    unlocked = [
        item
        for item in group.items
        if not item.is_plumbing and item.lock_reason is None
    ]
    return any(not item.session_disabled for item in unlocked)


def _snapshot_header_summary(
    snapshot: ConsoleToolInventorySnapshot,
    summary_override: str | None,
) -> str:
    if summary_override is not None:
        return summary_override
    if snapshot.override_read_status == ToolOverrideReadStatus.CORRUPT:
        return "Recovery required"
    if snapshot.status == "pending":
        return f"{snapshot.override_count} disabled" if snapshot.override_count > 0 else ""
    if snapshot.status == "unavailable":
        if snapshot.override_count > 0:
            return f"{snapshot.override_count} disabled"
        return "Unavailable"
    summary = f"{snapshot.active_count}/{snapshot.toggleable_count} active"
    locked_count = sum(
        1
        for group in snapshot.groups
        for item in group.items
        if not item.is_plumbing and item.lock_reason is not None
    )
    if locked_count > 0:
        summary = f"{summary} · {locked_count} locked"
    if snapshot.override_count > 0:
        summary = f"{summary} · {snapshot.override_count} off"
    return summary


class _ConsoleToolRovingTarget(HorizontalGroup):
    """Base HorizontalGroup supporting single-Tab-stop roving keyboard navigation."""

    focus_identity: str = ""

    def _owning_section(self) -> ConsoleToolsInspectorSection | None:
        for ancestor in self.ancestors:
            if isinstance(ancestor, ConsoleToolsInspectorSection):
                return ancestor
        return None

    def focus(self, scroll_visible: bool = True) -> Self:
        section = self._owning_section()
        if section is not None:
            section._activate_roving_target(self)
        else:
            self.can_focus = True
        return super().focus(scroll_visible=scroll_visible)

    def on_focus(self, _event: events.Focus) -> None:
        section = self._owning_section()
        if section is not None:
            section._activate_roving_target(self)

    def on_key(self, event: events.Key) -> None:
        section = self._owning_section()
        if section is None:
            return
        if event.key == "up":
            event.stop()
            event.prevent_default()
            section._move_roving_focus(-1, current=self)
        elif event.key == "down":
            event.stop()
            event.prevent_default()
            section._move_roving_focus(1, current=self)
        elif event.key == "shift+space":
            event.stop()
            event.prevent_default()
            section._handle_roving_shift_space(self)
        elif event.key == "space":
            event.stop()
            event.prevent_default()
            section._handle_roving_space(self)
        elif event.key == "enter":
            event.stop()
            event.prevent_default()
            section._handle_roving_enter(self)
        elif event.key == "d":
            if section._handle_roving_d(self):
                event.stop()
                event.prevent_default()


class _ConsoleToolGroupHeader(_ConsoleToolRovingTarget):
    """Collapsible group header with group counts and bulk unlocked toggle."""

    def __init__(
        self,
        group: ConsoleToolGroup,
        *,
        visible_items: Sequence[ConsoleToolItem],
        collapsed: bool,
        can_focus: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            classes="console-tools-group-header console-tools-roving-target w-full h-1",
            **kwargs,
        )
        self.group_id = group.group_id
        self.focus_identity = f"tools-group:{group.group_id}"
        self.group = group
        self.collapsed = collapsed
        self.can_focus = can_focus
        self.styles.min_height = 1
        self._title_static = Label(
            "",
            classes="console-tools-group-title w-fill h-1",
        )
        self._title_static.styles.min_width = 0
        self._bulk_static = Label(
            "",
            classes="console-tools-group-bulk w-auto h-1 p-left-1",
            markup=False,
        )
        self._bulk_static.styles.min_width = 0
        self.sync_group(group, visible_items=visible_items, collapsed=collapsed)

    def compose(self) -> ComposeResult:
        yield self._title_static
        yield self._bulk_static

    def sync_group(
        self,
        group: ConsoleToolGroup,
        *,
        visible_items: Sequence[ConsoleToolItem],
        collapsed: bool,
        layout: bool = True,
    ) -> None:
        """Update chevron, group title/count, and bulk toggle cue in place."""
        self.group = group
        self.collapsed = collapsed
        chevron = resolve_glyph(GLYPH_COLLAPSED if collapsed else GLYPH_EXPANDED)
        active, total = _group_counts(visible_items)
        title_markup = f"{chevron} {escape_markup(group.title)} ({active}/{total})"
        self._title_static.update(title_markup, layout=layout)

        unlocked_ids = _group_unlocked_ids(group)
        if unlocked_ids:
            bulk_disabled = _group_bulk_target_disabled(group)
            self._bulk_static.update("[all off]" if bulk_disabled else "[all on]", layout=layout)
            self._bulk_static.display = True
            self._bulk_static.tooltip = escape_markup(
                f"{'Disable' if bulk_disabled else 'Enable'} {len(unlocked_ids)} "
                f"unlocked tool(s) in {group.title} (Shift+Space)"
            )
        else:
            self._bulk_static.update("", layout=layout)
            self._bulk_static.display = False
            self._bulk_static.tooltip = None

        self.tooltip = escape_markup(
            f"{group.title}: {active}/{total} active — click to "
            f"{'expand' if collapsed else 'collapse'}"
        )

    def on_click(self, event: events.Click) -> None:
        if event.button != 1:
            return
        event.stop()
        self.focus()
        section = self._owning_section()
        if section is None:
            return
        hit_bulk = self._bulk_static.display and (
            event.widget is self._bulk_static
            or (
                event.screen_x is not None
                and event.screen_y is not None
                and self._bulk_static.region.contains(event.screen_x, event.screen_y)
            )
        )
        if hit_bulk:
            section._request_group_bulk_toggle(self.group_id)
        else:
            section._toggle_group_collapsed(self.group_id)


class _ConsoleToolRow(_ConsoleToolRovingTarget):
    """Single-line tool row sized cleanly for a 34-column Console rail."""

    def __init__(
        self,
        item: ConsoleToolItem,
        *,
        details_width: int = _DEFAULT_ROW_WIDTH_COLS,
        can_focus: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            classes="console-tools-row console-tools-roving-target w-full h-1",
            **kwargs,
        )
        self.item = item
        self.canonical_id = item.canonical_id
        self.group_id = item.group_id
        self.focus_identity = f"tools-row:{item.canonical_id}"
        self.can_focus = can_focus
        self.styles.min_height = 1
        self._details_width = details_width
        self._glyph_static = Label(
            "",
            classes="console-tools-row-glyph w-auto h-1",
            markup=False,
        )
        self._glyph_static.styles.min_width = 0
        self._name_static = Label(
            "",
            classes="console-tools-row-name w-fill h-1",
        )
        self._name_static.styles.min_width = 0
        self._details_static = Label(
            "",
            classes="console-tools-row-details w-auto h-1 p-left-1",
            markup=False,
        )
        self._details_static.styles.min_width = 0
        self.sync_item(item, details_width=details_width, layout=False)

    def compose(self) -> ComposeResult:
        yield self._glyph_static
        yield self._name_static
        yield self._details_static

    def on_mount(self) -> None:
        width = self.content_region.width or self.size.width
        if width > 0:
            self.update_details_width(width)

    def on_resize(self, event: events.Resize) -> None:
        if event.size.width > 0:
            self.update_details_width(event.size.width)

    def update_details_width(self, width: int, *, layout: bool = True) -> None:
        """Update the trailing details cue (``[…]`` vs ``details``) for ``width``."""
        self._details_width = width
        cue = _details_cue_text(width)
        if str(self._details_static.content) != cue:
            self._details_static.update(cue, layout=layout)

    def sync_item(
        self,
        item: ConsoleToolItem,
        *,
        details_width: int | None = None,
        layout: bool = True,
    ) -> None:
        """Patch glyph, label, availability class, and tooltip in place."""
        self.item = item
        self.canonical_id = item.canonical_id
        self.group_id = item.group_id
        self.focus_identity = f"tools-row:{item.canonical_id}"

        new_avail = item.availability
        target_cls = _ROW_AVAILABILITY_CLASSES.get(new_avail)
        self.update_classes(
            {
                cls_name: (cls_name == target_cls)
                for cls_name in _ROW_AVAILABILITY_CLASSES.values()
            }
        )

        self._glyph_static.update(tool_row_glyph(item), layout=layout)
        self._name_static.update(escape_markup(item.display_name), layout=layout)
        effective_width = details_width if details_width is not None else self._details_width
        self.update_details_width(effective_width, layout=layout)

        if item.lock_reason is not None and item.lock_detail:
            state_desc = f"Locked: {item.lock_detail}"
        elif item.is_plumbing:
            state_desc = "Internal runtime plumbing (always active)"
        elif item.session_disabled:
            state_desc = "Disabled for this chat"
        else:
            state_desc = "Enabled"
        self.tooltip = escape_markup(
            f"{item.display_name} ({item.canonical_id})\n{state_desc}"
        )

    def on_click(self, event: events.Click) -> None:
        if event.button != 1:
            return
        event.stop()
        self.focus()
        section = self._owning_section()
        if section is None:
            return
        hit_details = event.widget is self._details_static or (
            event.screen_x is not None
            and event.screen_y is not None
            and self._details_static.region.contains(event.screen_x, event.screen_y)
        )
        if hit_details:
            section.post_message(section.ToolDetailsRequested(self.canonical_id))
        else:
            section._request_row_primary_action(self.item)


class ConsoleToolsInspectorSection(RecomposeCaptureGuard, Vertical):
    """Collapsible Inspector Tools section wrapped in ``ConsoleBoundedSection``."""

    class SectionToggled(Message):
        """Posted when the user collapses or expands the Tools section."""

        def __init__(self, open: bool) -> None:
            self.open = open
            super().__init__()

    class ToolToggleRequested(Message):
        """Posted when an unlocked tool's session override should toggle."""

        def __init__(self, canonical_id: str) -> None:
            self.canonical_id = canonical_id
            super().__init__()

    class GroupToggleRequested(Message):
        """Posted when a group's unlocked tools should bulk-toggle."""

        def __init__(
            self,
            group_id: str,
            canonical_ids: tuple[str, ...],
            disabled: bool,
        ) -> None:
            self.group_id = group_id
            self.canonical_ids = canonical_ids
            self.disabled = disabled
            super().__init__()

    class ToolDetailsRequested(Message):
        """Posted when the user requests details for a specific tool."""

        def __init__(self, canonical_id: str) -> None:
            self.canonical_id = canonical_id
            super().__init__()

    class ResetOverridesRequested(Message):
        """Posted when the user requests clearing all stored session overrides."""

    class RetrySaveRequested(Message):
        """Posted when the user requests retrying a failed off-loop save."""

    class RefreshRequested(Message):
        """Posted when the user clicks Refresh in the Tools section."""

    def __init__(
        self,
        snapshot: ConsoleToolInventorySnapshot | None = None,
        *,
        open: bool = False,
        summary: str | None = None,
        active_subagents_warning: str | None = None,
        on_reconcile: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.snapshot = (
            snapshot
            if snapshot is not None
            else ConsoleToolInventorySnapshot(status="pending", surface_banner="")
        )
        self.open = bool(open)
        self._summary_override = summary
        self._active_subagents_warning = (
            active_subagents_warning.strip()
            if isinstance(active_subagents_warning, str)
            and active_subagents_warning.strip()
            else None
        )
        self._on_reconcile = on_reconcile
        self._hide_locked = False
        self._filter_query = ""
        self._collapsed_groups: set[str] = set()
        self._active_roving_identity: str | None = None
        self._rail_rebuild_deferred = False
        self._pending_list_rebuild = False
        self._rebuild_lock = asyncio.Lock()
        self.recompose_count = 0
        self._mounted_structural_key: tuple[Any, ...] | None = self._compute_structural_key(
            self.snapshot
        )

        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        self.add_class("console-tools-section")

    @staticmethod
    def _total_tool_count(snapshot: ConsoleToolInventorySnapshot) -> int:
        return sum(len(group.items) for group in snapshot.groups)

    def _projected_groups(
        self,
        snapshot: ConsoleToolInventorySnapshot,
        *,
        filter_query: str | None = None,
        hide_locked: bool | None = None,
    ) -> list[tuple[ConsoleToolGroup, tuple[ConsoleToolItem, ...]]]:
        raw_query = self._filter_query if filter_query is None else filter_query
        query = raw_query.strip().lower()
        effective_hide_locked = self._hide_locked if hide_locked is None else hide_locked
        projected: list[tuple[ConsoleToolGroup, tuple[ConsoleToolItem, ...]]] = []
        for group in snapshot.groups:
            group_matches = bool(query) and query in group.title.lower()
            items: list[ConsoleToolItem] = []
            for item in group.items:
                if effective_hide_locked and item.lock_reason is not None:
                    continue
                if query and not (
                    group_matches
                    or query in item.display_name.lower()
                    or query in item.canonical_id.lower()
                    or query in item.source_label.lower()
                ):
                    continue
                items.append(item)
            if items or (
                not query and (group.empty_notice is not None or group.degraded_notice is not None)
            ):
                projected.append((group, tuple(items)))
        return projected

    def _compute_structural_key(
        self,
        snapshot: ConsoleToolInventorySnapshot,
        *,
        filter_query: str | None = None,
        hide_locked: bool | None = None,
    ) -> tuple[Any, ...]:
        raw_query = self._filter_query if filter_query is None else filter_query
        normalized_query = raw_query.strip().lower()
        effective_hide_locked = self._hide_locked if hide_locked is None else hide_locked
        projected = self._projected_groups(
            snapshot,
            filter_query=raw_query,
            hide_locked=effective_hide_locked,
        )
        return (
            tuple(
                (
                    group.group_id,
                    group.degraded_notice,
                    group.empty_notice if not items else None,
                    tuple(item.canonical_id for item in items),
                )
                for group, items in projected
            ),
            effective_hide_locked,
            normalized_query,
            snapshot.status if not projected else "nonempty",
        )

    def _toggle_label(self) -> str:
        return resolve_glyph(GLYPH_EXPANDED if self.open else GLYPH_COLLAPSED)

    def _toggle_tooltip(self) -> str:
        return "Collapse Tools" if self.open else "Expand Tools"

    def _effective_row_width(self) -> int:
        for candidate in (
            self.content_region.width,
            self.size.width,
        ):
            if candidate > 0:
                return candidate
        return _DEFAULT_ROW_WIDTH_COLS

    def _reset_tooltip(self, snapshot: ConsoleToolInventorySnapshot) -> str:
        if snapshot.stale_override_count > 0:
            noun = "override" if snapshot.stale_override_count == 1 else "overrides"
            return (
                f"Reset all {snapshot.override_count} chat tool override(s) "
                f"(includes {snapshot.stale_override_count} inactive {noun})"
            )
        return f"Reset all {snapshot.override_count} chat tool override(s)"

    def _banner_text(self, snapshot: ConsoleToolInventorySnapshot) -> str:
        base = snapshot.surface_banner.strip()
        if not base:
            if snapshot.status in ("pending", "unavailable"):
                base = ""
            else:
                base = "Tools"
        if snapshot.stale_override_count > 0:
            noun = "override" if snapshot.stale_override_count == 1 else "overrides"
            return (
                f"{base} · {snapshot.stale_override_count} inactive {noun}"
                if base
                else f"{snapshot.stale_override_count} inactive {noun}"
            )
        return base

    def _warning_text(self, snapshot: ConsoleToolInventorySnapshot) -> str:
        lines: list[str] = []
        seen: set[str] = set()
        if snapshot.override_read_status == ToolOverrideReadStatus.CORRUPT:
            corrupt_msg = CORRUPT_OVERRIDES_WARNING
            lines.append(corrupt_msg)
            seen.add(corrupt_msg)
        if snapshot.save_error:
            lines.append(f"Save failed — {snapshot.save_error}")
        if self._active_subagents_warning:
            lines.append(self._active_subagents_warning)
            seen.add(self._active_subagents_warning)
        for warning in snapshot.warnings:
            cleaned = warning.strip()
            if cleaned and cleaned not in seen:
                lines.append(cleaned)
                seen.add(cleaned)
        return "\n".join(lines)

    def _build_list_widgets(
        self,
        snapshot: ConsoleToolInventorySnapshot,
        *,
        filter_query: str | None = None,
        hide_locked: bool | None = None,
        collapsed_groups: frozenset[str] | None = None,
    ) -> list[Widget]:
        raw_query = self._filter_query if filter_query is None else filter_query
        effective_hide_locked = self._hide_locked if hide_locked is None else hide_locked
        effective_collapsed = (
            self._collapsed_groups if collapsed_groups is None else collapsed_groups
        )
        projected = self._projected_groups(
            snapshot,
            filter_query=raw_query,
            hide_locked=effective_hide_locked,
        )
        if not projected:
            if raw_query.strip():
                empty_msg = "No matching tools."
            elif effective_hide_locked and self._total_tool_count(snapshot) > 0:
                empty_msg = "All tools are locked."
            elif snapshot.status == "pending":
                empty_msg = "Loading tool inventory…"
            elif snapshot.status == "unavailable":
                empty_msg = "Tool inventory unavailable."
            else:
                empty_msg = "No tools available."
            notice = Static(
                empty_msg,
                id="console-tools-empty",
                classes="console-tools-empty-notice w-full h-auto p-inline-1",
                markup=False,
            )
            return [notice]

        row_width = self._effective_row_width()
        widgets: list[Widget] = []
        for group, visible_items in projected:
            collapsed = group.group_id in effective_collapsed
            header = _ConsoleToolGroupHeader(
                group,
                visible_items=visible_items,
                collapsed=collapsed,
            )
            widgets.append(header)
            if visible_items:
                for item in visible_items:
                    row = _ConsoleToolRow(item, details_width=row_width)
                    if collapsed:
                        row.display = False
                    widgets.append(row)
            else:
                notice_text = group.degraded_notice or group.empty_notice
                if notice_text:
                    notice = Static(
                        notice_text,
                        classes="console-tools-group-notice w-full h-auto p-inline-1",
                        markup=False,
                    )
                    notice._tools_group_id = group.group_id  # type: ignore[attr-defined]
                    if collapsed:
                        notice.display = False
                    widgets.append(notice)
        self._apply_initial_roving_state(widgets)
        return widgets

    def _apply_initial_roving_state(self, widgets: Sequence[Widget]) -> None:
        roving = [
            w for w in widgets if isinstance(w, _ConsoleToolRovingTarget) and w.display
        ]
        if not roving:
            for w in widgets:
                if isinstance(w, _ConsoleToolRovingTarget):
                    w.can_focus = False
            return
        selected: _ConsoleToolRovingTarget | None = None
        if self._active_roving_identity:
            for w in roving:
                if w.focus_identity == self._active_roving_identity:
                    selected = w
                    break
        if selected is None:
            selected = roving[0]
            self._active_roving_identity = selected.focus_identity
        for w in widgets:
            if isinstance(w, _ConsoleToolRovingTarget):
                w.can_focus = w is selected

    def compose(self) -> ComposeResult:
        header = HorizontalGroup(
            id="console-tools-section-header",
            classes="console-tools-section-header h-1",
        )
        header.styles.min_height = 1
        with header:
            title = Label(
                "Tools",
                id="console-tools-section-title",
                classes="console-tools-section-title w-fill",
                markup=False,
            )
            title.styles.min_width = 0
            yield title
            summary_text = _snapshot_header_summary(
                self.snapshot, self._summary_override
            )
            summary = Label(
                summary_text,
                id="console-tools-section-summary",
                classes="console-tools-section-summary w-auto h-1",
                markup=False,
            )
            summary.styles.min_width = 0
            if not summary_text:
                summary.styles.display = "none"
            yield summary
            toggle = Button(
                self._toggle_label(),
                id="console-tools-section-toggle",
                classes="console-tools-section-toggle console-rail-focus-carrier w-3 h-1",
                compact=True,
            )
            toggle.tooltip = self._toggle_tooltip()
            toggle.styles.min_width = 3
            toggle.styles.max_width = 3
            yield toggle

        body = VerticalGroup(
            id="console-tools-section-body",
            classes="console-tools-section-body h-auto p-left-1",
        )
        body.styles.min_height = 0
        if not self.open:
            body.styles.display = "none"
        with body:
            controls = VerticalGroup(
                id="console-tools-controls",
                classes="console-tools-controls h-auto p-0",
            )
            controls.styles.min_height = 0
            with controls:
                banner_text = self._banner_text(self.snapshot)
                banner = Static(
                    banner_text,
                    id="console-tools-banner",
                    classes="console-tools-banner w-full h-1",
                    markup=False,
                )
                banner.tooltip = escape_markup(banner_text) if banner_text else None
                if not banner_text:
                    banner.styles.display = "none"
                yield banner

                with HorizontalGroup(
                    id="console-tools-toolbar",
                    classes="console-tools-toolbar w-full h-auto",
                ):
                    hide_btn = Button(
                        "Show locked" if self._hide_locked else "Hide locked",
                        id="console-tools-hide-locked",
                        classes="console-tools-util-btn console-rail-focus-carrier",
                        compact=True,
                    )
                    if self._hide_locked:
                        hide_btn.add_class("console-tools-util-active")
                    hide_btn.tooltip = "Hide or show locked tools"
                    yield hide_btn

                    refresh_btn = Button(
                        "Refresh",
                        id="console-tools-refresh",
                        classes="console-tools-util-btn console-rail-focus-carrier",
                        compact=True,
                    )
                    refresh_btn.tooltip = "Refresh — Tools"
                    yield refresh_btn

                    show_reset = self.snapshot.override_count > 0
                    reset_btn = Button(
                        "Reset",
                        id="console-tools-reset",
                        classes="console-tools-util-btn console-rail-focus-carrier",
                        compact=True,
                    )
                    reset_btn.display = show_reset
                    reset_btn.can_focus = show_reset
                    reset_btn.tooltip = escape_markup(self._reset_tooltip(self.snapshot))
                    yield reset_btn

                show_filter = self._total_tool_count(self.snapshot) > TOOL_LIST_FILTER_THRESHOLD
                filter_input = Input(
                    placeholder="Filter tools…",
                    id="console-tools-filter",
                    classes="console-tools-filter w-full h-1 m-0",
                )
                filter_input.display = show_filter
                filter_input.can_focus = show_filter
                yield filter_input

                is_corrupt = (
                    self.snapshot.override_read_status == ToolOverrideReadStatus.CORRUPT
                )
                has_save_error = bool(self.snapshot.save_error)
                warning_text = self._warning_text(self.snapshot)
                show_warnings = bool(warning_text or is_corrupt or has_save_error)
                strip = VerticalGroup(
                    id="console-tools-warning-strip",
                    classes="ds-recovery-callout console-tools-warning-strip w-full h-auto",
                )
                strip.display = show_warnings
                with strip:
                    warn_static = Static(
                        warning_text,
                        id="console-tools-warning-text",
                        classes="w-full h-auto ds-text-error",
                        markup=False,
                    )
                    if not warning_text:
                        warn_static.display = False
                    yield warn_static
                    with HorizontalGroup(
                        id="console-tools-warning-actions",
                        classes="console-tools-warning-actions w-full h-auto",
                    ):
                        recover_btn = Button(
                            "Reset overrides",
                            id="console-tools-recover-reset",
                            classes=(
                                "console-tools-util-btn ds-text-error "
                                "console-rail-focus-carrier"
                            ),
                            compact=True,
                        )
                        recover_btn.display = is_corrupt
                        recover_btn.can_focus = is_corrupt
                        yield recover_btn

                        retry_btn = Button(
                            "Retry save",
                            id="console-tools-retry-save",
                            classes=(
                                "console-tools-util-btn ds-text-error "
                                "console-rail-focus-carrier"
                            ),
                            compact=True,
                        )
                        retry_btn.display = has_save_error
                        retry_btn.can_focus = has_save_error
                        yield retry_btn

            yield ConsoleBoundedSection(
                *self._build_list_widgets(self.snapshot),
                section_id="tools",
                max_content_lines=TOOLS_BOUNDED_MAX_CONTENT_LINES,
                on_focus_recovery=self._recover_list_focus,
            )

    def on_mount(self) -> None:
        self._mounted_structural_key = self._compute_structural_key(self.snapshot)
        self._sync_roving_focus_targets()

    def on_unmount(self) -> None:
        self._pending_list_rebuild = False
        parent_unmount = getattr(super(), "on_unmount", None)
        if callable(parent_unmount):
            parent_unmount()

    def on_resize(self, event: events.Resize) -> None:
        width = event.size.width
        if width <= 0:
            return
        for row in self.query(_ConsoleToolRow):
            row.update_details_width(width)

    def _bounded(self) -> ConsoleBoundedSection | None:
        try:
            return self.query_one("#console-bounded-section-tools", ConsoleBoundedSection)
        except (NoMatches, QueryError):
            return None

    def _visible_roving_targets(self) -> list[_ConsoleToolRovingTarget]:
        return [
            target
            for target in self.query(_ConsoleToolRovingTarget)
            if target.display and target.is_mounted
        ]

    def _sync_roving_focus_targets(self) -> None:
        all_targets = list(self.query(_ConsoleToolRovingTarget))
        visible = [t for t in all_targets if t.display]
        if not visible:
            for t in all_targets:
                t.can_focus = False
            return
        selected: _ConsoleToolRovingTarget | None = None
        if self._active_roving_identity:
            for t in visible:
                if t.focus_identity == self._active_roving_identity:
                    selected = t
                    break
        if selected is None:
            selected = visible[0]
            self._active_roving_identity = selected.focus_identity
        for t in all_targets:
            t.can_focus = t is selected

    def _activate_roving_target(self, target: _ConsoleToolRovingTarget) -> None:
        self._active_roving_identity = target.focus_identity
        for node in self.query(_ConsoleToolRovingTarget):
            should_focus = node is target and node.display
            if node.can_focus is not should_focus:
                node.can_focus = should_focus

    def _move_roving_focus(
        self, delta: int, *, current: _ConsoleToolRovingTarget
    ) -> None:
        visible = self._visible_roving_targets()
        if not visible:
            return
        try:
            index = visible.index(current)
        except ValueError:
            visible[0].focus()
            return
        next_index = max(0, min(len(visible) - 1, index + delta))
        visible[next_index].focus()

    def _handle_roving_space(self, target: _ConsoleToolRovingTarget) -> None:
        if isinstance(target, _ConsoleToolGroupHeader):
            self._toggle_group_collapsed(target.group_id)
        elif isinstance(target, _ConsoleToolRow):
            self._request_row_primary_action(target.item)

    def _handle_roving_enter(self, target: _ConsoleToolRovingTarget) -> None:
        if isinstance(target, _ConsoleToolGroupHeader):
            self._toggle_group_collapsed(target.group_id)
        elif isinstance(target, _ConsoleToolRow):
            self.post_message(self.ToolDetailsRequested(target.canonical_id))

    def _handle_roving_d(self, target: _ConsoleToolRovingTarget) -> bool:
        if isinstance(target, _ConsoleToolRow):
            self.post_message(self.ToolDetailsRequested(target.canonical_id))
            return True
        return False

    def _handle_roving_shift_space(self, target: _ConsoleToolRovingTarget) -> None:
        group_id = getattr(target, "group_id", None)
        if group_id:
            self._request_group_bulk_toggle(str(group_id))

    def _request_row_primary_action(self, item: ConsoleToolItem) -> None:
        if item.is_plumbing or item.lock_reason is not None:
            self.post_message(self.ToolDetailsRequested(item.canonical_id))
        else:
            self.post_message(self.ToolToggleRequested(item.canonical_id))

    def _request_group_bulk_toggle(self, group_id: str) -> None:
        for group in self.snapshot.groups:
            if group.group_id != group_id:
                continue
            unlocked = _group_unlocked_ids(group)
            if not unlocked:
                return
            disabled = _group_bulk_target_disabled(group)
            self.post_message(self.GroupToggleRequested(group_id, unlocked, disabled))
            return

    def _toggle_group_collapsed(self, group_id: str) -> None:
        if group_id in self._collapsed_groups:
            self._collapsed_groups.remove(group_id)
            collapsed = False
        else:
            self._collapsed_groups.add(group_id)
            collapsed = True

        bounded = self._bounded()
        viewport = bounded.viewport if bounded is not None else None
        if viewport is not None:
            header_for_group: _ConsoleToolGroupHeader | None = None
            visible_items: tuple[ConsoleToolItem, ...] = ()
            for group, items in self._projected_groups(self.snapshot):
                if group.group_id == group_id:
                    visible_items = items
                    break
            for child in viewport.children:
                if isinstance(child, _ConsoleToolGroupHeader) and child.group_id == group_id:
                    header_for_group = child
                    child.sync_group(
                        child.group,
                        visible_items=visible_items,
                        collapsed=collapsed,
                    )
                elif isinstance(child, _ConsoleToolRow) and child.group_id == group_id:
                    child.display = not collapsed
                elif getattr(child, "_tools_group_id", None) == group_id:
                    child.display = not collapsed

            if collapsed and header_for_group is not None and self.is_attached:
                focused = self.app.focused
                if isinstance(focused, _ConsoleToolRow) and focused.group_id == group_id:
                    header_for_group.focus()
            self._sync_roving_focus_targets()
            bounded.request_reconcile()
            if self._on_reconcile is not None:
                self.call_after_refresh(self._on_reconcile)

    def _recover_list_focus(self) -> None:
        if not self.is_attached or not self.open:
            return
        visible = self._visible_roving_targets()
        if visible:
            visible[0].focus()
            return
        try:
            self.query_one("#console-tools-section-toggle", Button).focus()
        except (NoMatches, QueryError):
            pass

    def _reveal_expanded_section(self) -> None:
        if self.is_mounted and self.open:
            self.scroll_visible(animate=False)

    def set_open(self, open: bool, *, post_message: bool = True) -> None:
        """Expand or collapse the Tools section without destroying state."""
        target = bool(open)
        if target == self.open:
            return
        self.open = target
        if self.is_mounted:
            try:
                body = self.query_one("#console-tools-section-body", Widget)
                set_display_under_console_rail(body, target)
            except (NoMatches, QueryError):
                pass
            try:
                toggle = self.query_one("#console-tools-section-toggle", Button)
                toggle.label = self._toggle_label()
                toggle.tooltip = self._toggle_tooltip()
            except (NoMatches, QueryError):
                pass
            bounded = self._bounded()
            if target and bounded is not None:
                bounded.request_reconcile()
            if self._on_reconcile is not None:
                self.call_after_refresh(self._on_reconcile)
        if post_message:
            self.post_message(self.SectionToggled(target))
            if target and self.is_mounted:
                self.call_after_refresh(self._reveal_expanded_section)

    def _sync_chrome(self, *, layout: bool = True) -> None:
        snapshot = self.snapshot
        try:
            summary_text = _snapshot_header_summary(snapshot, self._summary_override)
            summary = self.query_one("#console-tools-section-summary", Static)
            summary.update(summary_text, layout=layout)
            set_display_under_console_rail(summary, bool(summary_text))
        except (NoMatches, QueryError):
            pass

        try:
            toggle = self.query_one("#console-tools-section-toggle", Button)
            toggle.label = self._toggle_label()
            toggle.tooltip = self._toggle_tooltip()
        except (NoMatches, QueryError):
            pass

        try:
            banner_text = self._banner_text(snapshot)
            banner = self.query_one("#console-tools-banner", Static)
            banner.update(banner_text, layout=layout)
            banner.tooltip = escape_markup(banner_text) if banner_text else None
            set_display_under_console_rail(banner, bool(banner_text))
        except (NoMatches, QueryError):
            pass

        try:
            hide_btn = self.query_one("#console-tools-hide-locked", Button)
            hide_btn.label = "Show locked" if self._hide_locked else "Hide locked"
            if self._hide_locked:
                hide_btn.add_class("console-tools-util-active")
            else:
                hide_btn.remove_class("console-tools-util-active")
        except (NoMatches, QueryError):
            pass

        try:
            show_reset = snapshot.override_count > 0
            reset_btn = self.query_one("#console-tools-reset", Button)
            set_display_under_console_rail(reset_btn, show_reset)
            reset_btn.can_focus = show_reset
            reset_btn.tooltip = escape_markup(self._reset_tooltip(snapshot))
        except (NoMatches, QueryError):
            pass

        try:
            show_filter = self._total_tool_count(snapshot) > TOOL_LIST_FILTER_THRESHOLD
            filter_input = self.query_one("#console-tools-filter", Input)
            set_display_under_console_rail(filter_input, show_filter)
            filter_input.can_focus = show_filter
            if not show_filter and (filter_input.value or self._filter_query):
                self._filter_query = ""
                with filter_input.prevent(Input.Changed):
                    filter_input.value = ""
        except (NoMatches, QueryError):
            pass

        is_corrupt = snapshot.override_read_status == ToolOverrideReadStatus.CORRUPT
        has_save_error = bool(snapshot.save_error)
        warning_text = self._warning_text(snapshot)
        show_warnings = bool(warning_text or is_corrupt or has_save_error)
        try:
            strip = self.query_one("#console-tools-warning-strip", Widget)
            set_display_under_console_rail(strip, show_warnings)
            warn_static = self.query_one("#console-tools-warning-text", Static)
            warn_static.update(warning_text, layout=layout)
            set_display_under_console_rail(warn_static, bool(warning_text))
            recover_btn = self.query_one("#console-tools-recover-reset", Button)
            set_display_under_console_rail(recover_btn, is_corrupt)
            recover_btn.can_focus = is_corrupt
            retry_btn = self.query_one("#console-tools-retry-save", Button)
            set_display_under_console_rail(retry_btn, has_save_error)
            retry_btn.can_focus = has_save_error
        except (NoMatches, QueryError):
            pass

    def _patch_in_place(
        self,
        snapshot: ConsoleToolInventorySnapshot,
        *,
        layout: bool = True,
    ) -> bool:
        bounded = self._bounded()
        if bounded is None:
            return False
        viewport = bounded.viewport
        row_width = self._effective_row_width()
        projected = self._projected_groups(snapshot)
        headers_by_id = {
            h.group_id: h for h in viewport.children if isinstance(h, _ConsoleToolGroupHeader)
        }
        rows_by_id = {
            r.canonical_id: r for r in viewport.children if isinstance(r, _ConsoleToolRow)
        }
        for group, items in projected:
            header = headers_by_id.get(group.group_id)
            if header is None:
                return False
            header.sync_group(
                group,
                visible_items=items,
                collapsed=group.group_id in self._collapsed_groups,
                layout=layout,
            )
            for item in items:
                row = rows_by_id.get(item.canonical_id)
                if row is None:
                    return False
                row.sync_item(item, details_width=row_width, layout=layout)
        self._sync_chrome(layout=layout)
        return True

    def _schedule_list_rebuild(self) -> None:
        if self._pending_list_rebuild or not self.is_mounted:
            return
        self._pending_list_rebuild = True
        self.call_next(self._run_scheduled_list_rebuild)

    async def _run_scheduled_list_rebuild(self) -> None:
        self._pending_list_rebuild = False
        if self.is_mounted and self.is_attached:
            await self._rebuild_list_now()

    async def _rebuild_list_now(self) -> None:
        async with self._rebuild_lock:
            if not self.is_mounted:
                return
            bounded = self._bounded()
            if bounded is None:
                return
            viewport = bounded.viewport
            had_viewport_focus = False
            if self.is_attached:
                focused = self.app.focused
                if isinstance(focused, Widget) and (
                    focused is viewport or viewport in focused.ancestors
                ):
                    had_viewport_focus = True
                    if isinstance(focused, _ConsoleToolRovingTarget):
                        self._active_roving_identity = focused.focus_identity
                captured = self.screen.app.mouse_captured
                if isinstance(captured, Widget) and (
                    captured is viewport or viewport in captured.ancestors
                ):
                    self.screen.app.capture_mouse(None)

            self._mounted_structural_key = None
            await viewport.remove_children()
            if not self.is_mounted or not bounded.is_mounted:
                return

            target_snapshot = self.snapshot
            target_filter = self._filter_query
            target_hide_locked = self._hide_locked
            target_collapsed = frozenset(self._collapsed_groups)
            target_key = self._compute_structural_key(
                target_snapshot,
                filter_query=target_filter,
                hide_locked=target_hide_locked,
            )
            new_widgets = self._build_list_widgets(
                target_snapshot,
                filter_query=target_filter,
                hide_locked=target_hide_locked,
                collapsed_groups=target_collapsed,
            )
            if new_widgets:
                await viewport.mount_all(new_widgets)
            if not self.is_mounted or not bounded.is_mounted:
                return
            self._mounted_structural_key = target_key
            self._sync_roving_focus_targets()

            if had_viewport_focus and self.is_attached:
                visible = self._visible_roving_targets()
                target = next(
                    (w for w in visible if w.can_focus),
                    visible[0] if visible else None,
                )
                if target is not None:
                    target.focus()

            bounded.request_reconcile()
            if self._on_reconcile is not None:
                self.call_after_refresh(self._on_reconcile)

            if (
                self.snapshot != target_snapshot
                or self._filter_query != target_filter
                or self._hide_locked != target_hide_locked
            ):
                if self._compute_structural_key(self.snapshot) != target_key:
                    self._schedule_list_rebuild()
                else:
                    self._patch_in_place(
                        self.snapshot,
                        layout=not hidden_by_console_rail(self),
                    )

    def sync_state(
        self,
        snapshot: ConsoleToolInventorySnapshot,
        *,
        summary: str | None = None,
        active_subagents_warning: str | None = _UNSET,
    ) -> None:
        """Synchronize the section from a new ``ConsoleToolInventorySnapshot``.

        Patches rows, group headers, banner, toolbar, and warnings in-place
        when structure is unchanged (preserving scroll offset and focus);
        rebuilds only the bounded viewport subtree when groups/rows/filter/
        hide-locked structure changes, deferring DOM work while hidden inside
        a collapsed Console rail.
        """
        if summary is not None or self._summary_override is not None:
            self._summary_override = summary
        if active_subagents_warning is not _UNSET:
            cleaned = (
                active_subagents_warning.strip()
                if isinstance(active_subagents_warning, str)
                else ""
            )
            self._active_subagents_warning = cleaned if cleaned else None

        self.snapshot = snapshot
        if (
            self._total_tool_count(snapshot) <= TOOL_LIST_FILTER_THRESHOLD
            and self._filter_query
        ):
            self._filter_query = ""
            if self.is_mounted:
                try:
                    filter_input = self.query_one("#console-tools-filter", Input)
                except (NoMatches, QueryError):
                    pass
                else:
                    with filter_input.prevent(Input.Changed):
                        filter_input.value = ""

        new_key = self._compute_structural_key(snapshot)
        same_structure = new_key == self._mounted_structural_key

        if not self.is_mounted:
            self._mounted_structural_key = new_key
            return

        hidden = hidden_by_console_rail(self)
        if same_structure and not self._rail_rebuild_deferred:
            if self._patch_in_place(snapshot, layout=not hidden):
                return

        if hidden:
            self._rail_rebuild_deferred = True
            return

        self._rail_rebuild_deferred = False
        self.recompose_count += 1
        self._sync_chrome(layout=True)
        self._schedule_list_rebuild()

    def rebuild_if_deferred(self) -> bool:
        """Execute a deferred list rebuild once the owning Console rail opens."""
        if not self._rail_rebuild_deferred:
            return False
        self._rail_rebuild_deferred = False
        if not self.is_mounted:
            return False
        self.recompose_count += 1
        self._sync_chrome(layout=True)
        self._schedule_list_rebuild()
        return True

    @on(Input.Changed, "#console-tools-filter")
    async def _on_filter_changed(self, event: Input.Changed) -> None:
        event.stop()
        if event.value == self._filter_query:
            return
        self._filter_query = event.value
        await self._rebuild_list_now()

    @on(Button.Pressed)
    async def _on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if btn_id == "console-tools-section-toggle":
            event.stop()
            self.set_open(not self.open)
        elif btn_id == "console-tools-hide-locked":
            event.stop()
            self._hide_locked = not self._hide_locked
            self._sync_chrome(layout=True)
            await self._rebuild_list_now()
        elif btn_id == "console-tools-refresh":
            event.stop()
            self.post_message(self.RefreshRequested())
        elif btn_id in ("console-tools-reset", "console-tools-recover-reset"):
            event.stop()
            self.post_message(self.ResetOverridesRequested())
        elif btn_id == "console-tools-retry-save":
            event.stop()
            self.post_message(self.RetrySaveRequested())


__all__ = [
    "ConsoleToolsInspectorSection",
    "TOOL_LIST_FILTER_THRESHOLD",
    "TOOLS_BOUNDED_MAX_CONTENT_LINES",
    "TOOLS_WIDE_DETAILS_COL_THRESHOLD",
    "tool_row_glyph",
]
