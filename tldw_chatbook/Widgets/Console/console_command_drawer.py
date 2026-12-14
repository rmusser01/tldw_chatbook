"""Anchored, grouped, filterable Console command drawer (ADR-376 Task 9)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from rich.markup import escape as escape_markup
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.events import Click, Key
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input, Static

from ..glyph_fallback import resolve_chrome_glyphs

if TYPE_CHECKING:
    from ...UI.Console_Modules.composer_menu_entries import ComposerMenuEntry

_MAX_DRAWER_HEIGHT = 18
_MIN_DRAWER_HEIGHT = 5
_MAX_DRAWER_WIDTH = 54
_MIN_DRAWER_WIDTH = 28
_DRAWER_CHROME_ROWS = 4  # 2 border rows + 1 filter row + 1 footer row


class _DrawerFilterInput(Input):
    """Single-row filter input keeping DOM focus while routing navigation keys."""

    def __init__(self, drawer: ConsoleCommandDrawer, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._drawer = drawer

    def on_key(self, event: Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self._drawer.dismiss(restore_focus=True)
            return
        if event.key in {"alt+full_stop", "alt+."}:
            event.stop()
            event.prevent_default()
            self._drawer.dismiss(restore_focus=True)
            return
        if event.key == "down":
            event.stop()
            event.prevent_default()
            self._drawer.move_highlight(1)
            return
        if event.key == "up":
            event.stop()
            event.prevent_default()
            self._drawer.move_highlight(-1)
            return
        if event.key == "home":
            event.stop()
            event.prevent_default()
            self._drawer.jump_highlight(first=True)
            return
        if event.key == "end":
            event.stop()
            event.prevent_default()
            self._drawer.jump_highlight(first=False)


class _DrawerScroll(VerticalScroll):
    """Scroll container that keeps the drawer's overflow cue synced on scroll."""

    def __init__(self, drawer: ConsoleCommandDrawer, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._drawer = drawer

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self._drawer.is_open:
            self._drawer._sync_scroll_cue()


class _DrawerActionRow(Horizontal):
    """One compact, non-focusable command row inside `ConsoleCommandDrawer`."""

    can_focus = False

    def __init__(self, entry: ComposerMenuEntry, owner: ConsoleCommandDrawer) -> None:
        super().__init__(
            id=f"console-command-drawer-row-{entry.action_id}",
            classes="console-command-drawer-row",
        )
        self._owner = owner
        self.entry = entry
        self.action_id = entry.action_id
        self.tooltip = escape_markup(entry.description)
        if not entry.enabled:
            self.add_class("--disabled")

    @property
    def label(self) -> str:
        """Return the row's current action label."""
        return self.entry.label

    def compose(self) -> ComposeResult:
        label_widget = Static(
            resolve_chrome_glyphs(self.entry.label),
            classes="console-command-drawer-label",
            markup=False,
        )
        label_widget.can_focus = False
        yield label_widget
        badge_widget = Static(
            self._badge_text(self.entry),
            classes="console-command-drawer-shortcut",
            markup=False,
        )
        badge_widget.can_focus = False
        badge_widget.display = bool(self._badge_text(self.entry))
        yield badge_widget

    @staticmethod
    def _badge_text(entry: ComposerMenuEntry) -> str:
        return resolve_chrome_glyphs(entry.shortcut) if entry.shortcut else ""

    def update_entry(self, entry: ComposerMenuEntry) -> None:
        """Update row widgets in place without destroying/remounting nodes."""
        self.entry = entry
        self.action_id = entry.action_id
        self.tooltip = escape_markup(entry.description)
        self.set_class(not entry.enabled, "--disabled")
        try:
            label_widget = self.query_one(".console-command-drawer-label", Static)
            badge_widget = self.query_one(".console-command-drawer-shortcut", Static)
        except NoMatches:
            return
        label_widget.update(resolve_chrome_glyphs(entry.label))
        badge = self._badge_text(entry)
        badge_widget.update(badge)
        badge_widget.display = bool(badge)

    def set_highlighted(self, highlighted: bool) -> None:
        """Toggle highlight styling on this row."""
        self.set_class(highlighted, "--highlighted")

    def on_click(self, event: Click) -> None:
        event.stop()
        self._owner.activate_action(self.action_id)

    def press(self) -> None:
        """Invoke or inspect this row programmatically (matching Button.press)."""
        self._owner.activate_action(self.action_id)


def _group_dom_id(group_name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in group_name).strip("-")
    return f"console-command-drawer-group-{slug or 'group'}"


def _entry_matches(entry: ComposerMenuEntry, query: str) -> bool:
    needle = query.strip().lower()
    if not needle:
        return True
    tokens = needle.split()
    haystack = " ".join(
        (
            entry.group,
            entry.label,
            entry.description,
            entry.shortcut,
            entry.action_id,
            *entry.search_aliases,
        )
    ).lower()
    return all(token in haystack for token in tokens)


class ConsoleCommandDrawer(Widget):
    """Anchored, grouped, filterable action drawer replacing ConsoleComposerMenuModal."""

    can_focus = False

    class ActionSelected(Message):
        """User activated an enabled drawer action."""

        def __init__(self, action_id: str, *, open_context: Any = None) -> None:
            super().__init__()
            self.action_id = action_id
            self.open_context = open_context

    class Dismissed(Message):
        """Drawer closed without selecting an action."""

        def __init__(self, *, restore_focus: bool = True) -> None:
            super().__init__()
            self.restore_focus = restore_focus

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "console-command-drawer")
        super().__init__(**kwargs)
        self.add_class("console-command-drawer")
        self._entries: tuple[ComposerMenuEntry, ...] = ()
        self._filtered_entries: list[ComposerMenuEntry] = []
        self._query: str = ""
        self._highlighted_action_id: str | None = None
        self._anchor_widget: Widget | None = None
        self._restore_target: Widget | None = None
        self._suppress_filter_change = False
        self._layout_settled = False
        self._reposition_scheduled = False
        self._scroll_cue_scheduled = False
        self._group_widgets: dict[str, Static] = {}
        self._row_widgets: dict[str, _DrawerActionRow] = {}
        self.display = False
        self.styles.position = "absolute"
        self.styles.overlay = "screen"

    @property
    def is_open(self) -> bool:
        """Return whether the drawer is currently displayed."""
        return self.display

    @property
    def highlighted_action_id(self) -> str | None:
        """Return the currently highlighted action id, or None if empty."""
        return self._highlighted_action_id

    @property
    def filter_query(self) -> str:
        """Return the current live filter string."""
        return self._query

    def visible_action_ids(self) -> list[str]:
        """Return action ids currently visible under the active filter."""
        return [entry.action_id for entry in self._filtered_entries]

    def compose(self) -> ComposeResult:
        yield _DrawerFilterInput(
            self,
            id="console-command-drawer-filter",
            placeholder=resolve_chrome_glyphs("Filter actions…"),
            compact=True,
            classes="console-command-drawer-filter",
        )
        with _DrawerScroll(
            self,
            id="console-command-drawer-list",
            can_focus=False,
            classes="console-command-drawer-list",
        ):
            empty = Static(
                "No matching actions",
                id="console-command-drawer-empty",
                markup=False,
            )
            empty.can_focus = False
            empty.display = False
            yield empty
        reason = Static(
            "",
            id="console-command-drawer-reason",
            classes="console-command-drawer-reason",
            markup=False,
        )
        reason.can_focus = False
        yield reason
        more = Static(
            resolve_chrome_glyphs("Esc close"),
            id="console-command-drawer-more",
            markup=False,
        )
        more.can_focus = False
        yield more

    def open_with_entries(
        self,
        entries: Sequence[ComposerMenuEntry],
        *,
        trigger: Widget | None = None,
        restore_target: Widget | None = None,
        open_context: Any = None,
    ) -> None:
        """Populate entries, reset filter, focus filter input, and anchor above deck."""
        self._entries = tuple(entries)
        self._open_context = open_context
        self._anchor_widget = trigger
        self._restore_target = restore_target
        self._query = ""
        self._layout_settled = False
        self._sync_rows_from_entries()
        try:
            filter_input = self.query_one("#console-command-drawer-filter", Input)
            filter_input.placeholder = resolve_chrome_glyphs("Filter actions…")
            if filter_input.value != "":
                self._suppress_filter_change = True
                try:
                    filter_input.value = ""
                finally:
                    self._suppress_filter_change = False
        except NoMatches:
            filter_input = None
        self._apply_filter(reset_highlight=True)
        self.display = True
        self.reposition()
        self._focus_filter(filter_input)
        self._schedule_after_open_refresh()

    def dismiss(self, *, restore_focus: bool = True) -> bool:
        """Hide the drawer and optionally return focus to `#console-native-composer`."""
        if not self.display:
            return False
        self.display = False
        self._reposition_scheduled = False
        self._scroll_cue_scheduled = False
        self._open_context = None
        target = self._restore_target
        self._anchor_widget = None
        self._restore_target = None
        if restore_focus:
            self._restore_focus(target)
        self.post_message(self.Dismissed(restore_focus=restore_focus))
        return True

    def _restore_focus(self, target: Widget | None) -> None:
        if target is None or not target.is_mounted:
            try:
                target = self.screen.query_one("#console-native-composer")
            except Exception:
                return
        try:
            self.screen.set_focus(target, scroll_visible=False)
        except Exception:
            if getattr(target, "can_focus", False):
                target.focus()

    def _focus_filter(self, filter_input: Input | None = None) -> None:
        if not self.display or not self.is_mounted:
            return
        if filter_input is None:
            try:
                filter_input = self.query_one("#console-command-drawer-filter", Input)
            except NoMatches:
                return
        try:
            self.screen.set_focus(filter_input, scroll_visible=False)
        except Exception:
            filter_input.focus()

    def _schedule_after_open_refresh(self) -> None:
        if self._reposition_scheduled or not self.is_mounted:
            return
        self._reposition_scheduled = True
        self.call_after_refresh(self._run_after_open_refresh)

    def _run_after_open_refresh(self) -> None:
        self._reposition_scheduled = False
        if not self.display:
            return
        self._layout_settled = True
        self.reposition()
        self._sync_scroll_cue()
        self._focus_filter()

    def _schedule_scroll_cue_settle(self) -> None:
        if self._scroll_cue_scheduled or not self.is_mounted:
            return
        self._scroll_cue_scheduled = True
        self.call_after_refresh(self._run_scroll_cue_settle)

    def _run_scroll_cue_settle(self) -> None:
        self._scroll_cue_scheduled = False
        if not self.display:
            return
        self._layout_settled = True
        self.reposition()
        self._sync_scroll_cue()

    def _sync_rows_from_entries(self) -> None:
        try:
            scroll = self.query_one("#console-command-drawer-list", _DrawerScroll)
            empty = self.query_one("#console-command-drawer-empty", Static)
        except NoMatches:
            return
        seen_groups: list[str] = []
        grouped: dict[str, list[ComposerMenuEntry]] = {}
        for entry in self._entries:
            if entry.group not in grouped:
                grouped[entry.group] = []
                seen_groups.append(entry.group)
            grouped[entry.group].append(entry)

        active_ids = {entry.action_id for entry in self._entries}
        active_groups = set(seen_groups)

        for action_id, row in self._row_widgets.items():
            if action_id not in active_ids:
                row.display = False
                row.set_highlighted(False)
        for group_name, header in self._group_widgets.items():
            if group_name not in active_groups:
                header.display = False

        to_mount: list[Widget] = []
        ordered_widgets: list[Widget] = []
        for group_name in seen_groups:
            header = self._group_widgets.get(group_name)
            if header is None:
                header = Static(
                    resolve_chrome_glyphs(group_name.upper()),
                    id=_group_dom_id(group_name),
                    classes="console-command-drawer-group",
                    markup=False,
                )
                header.can_focus = False
                self._group_widgets[group_name] = header
                to_mount.append(header)
            else:
                header.update(resolve_chrome_glyphs(group_name.upper()))
            ordered_widgets.append(header)
            for entry in grouped[group_name]:
                row = self._row_widgets.get(entry.action_id)
                if row is None:
                    row = _DrawerActionRow(entry, self)
                    self._row_widgets[entry.action_id] = row
                    to_mount.append(row)
                else:
                    row.update_entry(entry)
                ordered_widgets.append(row)

        if to_mount:
            scroll.mount_all(to_mount)

        # Ensure group headers and rows sit in exact IA order before `#console-command-drawer-empty`.
        for widget in ordered_widgets:
            scroll.move_child(widget, before=empty)

    def _apply_filter(self, *, reset_highlight: bool = False) -> None:
        self._filtered_entries = [
            entry for entry in self._entries if _entry_matches(entry, self._query)
        ]
        visible_ids = {entry.action_id for entry in self._filtered_entries}
        visible_groups = {entry.group for entry in self._filtered_entries}

        for group_name, header in self._group_widgets.items():
            header.display = group_name in visible_groups
        for action_id, row in self._row_widgets.items():
            row.display = action_id in visible_ids

        try:
            empty = self.query_one("#console-command-drawer-empty", Static)
            empty.display = len(self._filtered_entries) == 0
        except NoMatches:
            pass

        if not self._filtered_entries:
            self._set_highlighted_action(None)
        elif reset_highlight or self._highlighted_action_id not in visible_ids:
            first_enabled = next(
                (entry.action_id for entry in self._filtered_entries if entry.enabled),
                self._filtered_entries[0].action_id,
            )
            self._set_highlighted_action(first_enabled)
        else:
            self._set_highlighted_action(self._highlighted_action_id)

        try:
            scroll = self.query_one("#console-command-drawer-list", _DrawerScroll)
            scroll.scroll_home(animate=False)
        except NoMatches:
            pass
        if self.display:
            self._layout_settled = False
            self.reposition()
            self._sync_scroll_cue()
            self._schedule_scroll_cue_settle()

    def _drawer_width(self) -> int:
        try:
            screen_w = int(getattr(self.screen.size, "width", 80) or 80)
        except Exception:
            screen_w = 80
        return min(_MAX_DRAWER_WIDTH, max(_MIN_DRAWER_WIDTH, screen_w - 2))

    def _set_highlighted_action(self, action_id: str | None) -> None:
        drawer_w = self._drawer_width()
        prev_reason_rows = self._reason_rows(drawer_w)
        previous = self._highlighted_action_id
        self._highlighted_action_id = action_id
        if previous is not None and previous in self._row_widgets:
            self._row_widgets[previous].set_highlighted(False)
        if action_id is not None and action_id in self._row_widgets:
            row = self._row_widgets[action_id]
            row.set_highlighted(True)
            self._sync_reason_preview(row.entry)
            if self._filtered_entries and action_id == self._filtered_entries[0].action_id:
                try:
                    scroll = self.query_one("#console-command-drawer-list", _DrawerScroll)
                    scroll.scroll_home(animate=False)
                except NoMatches:
                    pass
            else:
                try:
                    row.scroll_visible(animate=False)
                except Exception:
                    pass
        else:
            self._sync_reason_preview(None)
        next_reason_rows = self._reason_rows(drawer_w)
        if self.display and next_reason_rows != prev_reason_rows:
            self.reposition()
        else:
            self._sync_scroll_cue()

    def _sync_reason_preview(self, entry: ComposerMenuEntry | None) -> None:
        try:
            reason = self.query_one("#console-command-drawer-reason", Static)
        except NoMatches:
            return
        if entry is None:
            reason.update("No matching actions.")
            reason.set_class(False, "--disabled")
            return
        text = resolve_chrome_glyphs(entry.description)
        reason.update(text)
        reason.set_class(not entry.enabled, "--disabled")

    def move_highlight(self, delta: int) -> None:
        """Move highlight across visible entries (including disabled rows)."""
        if not self._filtered_entries:
            return
        ids = [entry.action_id for entry in self._filtered_entries]
        if self._highlighted_action_id in ids:
            idx = (ids.index(self._highlighted_action_id) + delta) % len(ids)
        else:
            idx = 0 if delta >= 0 else len(ids) - 1
        self._set_highlighted_action(ids[idx])

    def jump_highlight(self, *, first: bool) -> None:
        """Jump highlight to the first or last visible entry."""
        if not self._filtered_entries:
            return
        target = (
            self._filtered_entries[0].action_id
            if first
            else self._filtered_entries[-1].action_id
        )
        self._set_highlighted_action(target)

    def activate_highlighted(self) -> None:
        """Invoke the currently highlighted entry if enabled; keep open if disabled."""
        if self._highlighted_action_id is None:
            return
        self.activate_action(self._highlighted_action_id)

    def activate_action(self, action_id: str) -> None:
        """Invoke ``action_id`` if enabled, or highlight + surface reason if disabled."""
        entry = next(
            (item for item in self._filtered_entries if item.action_id == action_id),
            None,
        )
        if entry is None:
            entry = next(
                (item for item in self._entries if item.action_id == action_id),
                None,
            )
        if entry is None:
            return
        self._set_highlighted_action(entry.action_id)
        if not entry.enabled:
            self._sync_reason_preview(entry)
            self._focus_filter()
            return
        open_context = getattr(self, "_open_context", None)
        self.dismiss(restore_focus=True)
        self.post_message(self.ActionSelected(entry.action_id, open_context=open_context))

    @on(Input.Changed, "#console-command-drawer-filter")
    def _on_filter_changed(self, event: Input.Changed) -> None:
        event.stop()
        if self._suppress_filter_change:
            return
        self._query = event.value
        self._apply_filter(reset_highlight=True)

    @on(Input.Submitted, "#console-command-drawer-filter")
    def _on_filter_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.activate_highlighted()

    def on_key(self, event: Key) -> None:
        """Fallback navigation/dismissal when focus sits on the drawer container."""
        if not self.is_open:
            return
        if event.key in {"escape", "alt+full_stop", "alt+."}:
            event.stop()
            event.prevent_default()
            self.dismiss(restore_focus=True)
            return
        if event.key == "down":
            event.stop()
            event.prevent_default()
            self.move_highlight(1)
            return
        if event.key == "up":
            event.stop()
            event.prevent_default()
            self.move_highlight(-1)
            return
        if event.key == "home":
            event.stop()
            event.prevent_default()
            self.jump_highlight(first=True)
            return
        if event.key == "end":
            event.stop()
            event.prevent_default()
            self.jump_highlight(first=False)
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.activate_highlighted()

    def _deck_top_y(self) -> int:
        try:
            composer = self.screen.query_one("#console-native-composer")
        except NoMatches:
            composer = self._anchor_widget
        if composer is None:
            return int(getattr(self.screen.size, "height", 24) or 24) - 2
        bottom_y = int(composer.region.y)
        for strip_id in (
            "#console-deck-tray",
            "#console-status-chips",
            "#console-staged-evidence-strip",
            "#console-dispatch-recovery",
            "#console-prompt-queue",
            "#console-attachment-block",
            "#console-workflow-line",
        ):
            try:
                strip = self.screen.query_one(strip_id)
            except NoMatches:
                continue
            if strip.display and strip.region.height > 0:
                bottom_y = min(bottom_y, int(strip.region.y))
        return bottom_y

    def _content_row_count(self) -> int:
        if not self._filtered_entries:
            return 1
        groups = len({entry.group for entry in self._filtered_entries})
        return groups + len(self._filtered_entries)

    def _reason_rows(self, drawer_w: int) -> int:
        if self._highlighted_action_id is None:
            return 1
        row = self._row_widgets.get(self._highlighted_action_id)
        if row is None:
            return 1
        inner_w = max(16, drawer_w - 6)
        text = resolve_chrome_glyphs(row.entry.description)
        return 2 if len(text) > inner_w else 1

    def _computed_dimensions(self) -> tuple[int, int, int]:
        screen_w = int(getattr(self.screen.size, "width", 80) or 80)
        drawer_w = min(_MAX_DRAWER_WIDTH, max(_MIN_DRAWER_WIDTH, screen_w - 2))
        bottom_y = self._deck_top_y()
        reason_rows = self._reason_rows(drawer_w)
        chrome_rows = _DRAWER_CHROME_ROWS + reason_rows
        natural_h = chrome_rows + max(1, self._content_row_count())
        max_h = min(_MAX_DRAWER_HEIGHT, max(_MIN_DRAWER_HEIGHT, bottom_y - 2))
        if bottom_y >= 2:
            max_h = min(max_h, max(3, bottom_y - 1))
        drawer_h = min(natural_h, max_h)
        return drawer_w, drawer_h, chrome_rows

    def _sync_scroll_cue(self) -> None:
        try:
            more = self.query_one("#console-command-drawer-more", Static)
            scroll = self.query_one("#console-command-drawer-list", _DrawerScroll)
        except NoMatches:
            return
        drawer_w, drawer_h, chrome_rows = self._computed_dimensions()
        _ = drawer_w
        body_h = max(1, drawer_h - chrome_rows)
        analytical_overflow = self._content_row_count() > body_h
        max_scroll_y = int(getattr(scroll, "max_scroll_y", 0) or 0)
        scroll_y = int(getattr(scroll, "scroll_y", 0) or 0)
        if max_scroll_y > 0:
            show_more = scroll_y < max_scroll_y
        else:
            show_more = (not self._layout_settled) and analytical_overflow
        cue = "▼ more · Esc close" if show_more else "Esc close"
        more.update(resolve_chrome_glyphs(cue))

    def reposition(self) -> None:
        """Anchor directly above `#console-composer-menu` and clear all visible deck rows."""
        if not self.display or self.parent is None:
            return
        screen_w = int(getattr(self.screen.size, "width", 80) or 80)
        drawer_w, drawer_h, _chrome = self._computed_dimensions()
        bottom_y = self._deck_top_y()
        target_y = max(1, bottom_y - drawer_h)

        trigger = self._anchor_widget
        if trigger is None:
            try:
                trigger = self.screen.query_one("#console-composer-menu")
            except NoMatches:
                try:
                    trigger = self.screen.query_one("#console-native-composer")
                except NoMatches:
                    trigger = None

        origin = self.parent.content_region
        trigger_x = int(trigger.region.x) if trigger is not None else int(origin.x) + 1
        max_x = max(1, screen_w - drawer_w - 1)
        target_x = min(max(trigger_x, 1), max_x)
        offset_x = target_x - int(origin.x)
        offset_y = target_y - int(origin.y)

        # ds-runtime: Viewport size, filtered entry count, and anchor bounds determine drawer geometry.
        self.styles.width = drawer_w
        # ds-runtime: Viewport size, filtered entry count, and anchor bounds determine drawer geometry.
        self.styles.height = drawer_h
        self.styles.offset = (offset_x, offset_y)
        self._sync_scroll_cue()

    def on_resize(self) -> None:
        if self.is_open:
            self.reposition()
            self._sync_scroll_cue()
