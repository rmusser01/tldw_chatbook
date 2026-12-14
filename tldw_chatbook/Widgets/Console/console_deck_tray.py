"""Priority-multiplexed Command Deck tray widget (ADR-376 Task 6)."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import inspect
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches, QueryError
from textual.events import Resize
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
    RAW_CLI_NARROW_PROMOTE_COLS,
    is_console_compact_viewport,
)
from tldw_chatbook.UI.Console_Modules.deck_tray import (
    AttachmentUndoSlot,
    ConsoleDeckTrayState,
    DeckItemKind,
    DeckTrayAction,
    DeckTrayItem,
    RawCliBannerPresentation,
    derive_deck_tray_state,
    derive_raw_cli_banner_presentation,
)
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.Console.console_composer_bar import (
    ComposerControlButton,
    ConsoleComposerBar,
)
from tldw_chatbook.Widgets.glyph_fallback import (
    resolve_chrome_glyphs,
    resolve_glyph,
    resolve_glyph_text,
)
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard

WIDE_DECK_PILL_WIDTH = 120
MAX_WIDE_PILLS = 2
MAX_PILL_LABEL_CHARS = 18


class DeckTrayButton(ComposerControlButton):
    """Compact deck button preserving draft focus on mouse click and Space activation."""

    def _owning_deck_tray(self) -> ConsoleDeckTray | None:
        for node in getattr(self, "ancestors", ()):
            if isinstance(node, ConsoleDeckTray):
                return node
        return None

    def _owning_composer(self) -> ConsoleComposerBar | None:
        tray = self._owning_deck_tray()
        if tray is not None and getattr(tray, "_suppress_hide_draft_focus", False):
            return None
        try:
            return self.screen.query_one("#console-native-composer", ConsoleComposerBar)
        except Exception:
            return None


def _render_segments(item: DeckTrayItem, *, compact: bool) -> str:
    """Resolve UI chrome glyphs via ``resolve_chrome_glyphs`` while keeping user text verbatim."""
    segments = (
        item.summary_segments_compact if compact else item.summary_segments_full
    )
    if segments:
        return "".join(
            resolve_chrome_glyphs(part) if is_chrome else part
            for part, is_chrome in segments
        )
    return item.summary_compact if compact else item.summary_full


def _format_pill_text(slot_number: int, item: DeckTrayItem) -> str:
    """Build a compact clickable pill string, resolving only chrome prefix glyphs."""
    raw = str(item.pill_label or item.summary_compact)
    if len(raw) > MAX_PILL_LABEL_CHARS:
        raw = raw[: MAX_PILL_LABEL_CHARS - 1].rstrip() + resolve_chrome_glyphs("…")
    # Only map leading chrome prefixes (`📎 `, `📋 `, `📄 `) via resolve_chrome_glyphs;
    # keep arbitrary user filenames verbatim inside the body.
    prefix = ""
    rest = raw
    if rest.startswith(("📎 ", "📋 ", "📄 ")):
        prefix = resolve_chrome_glyphs(rest[:2])
        rest = rest[2:]
    return f"[{slot_number}: {prefix}{rest}]"


class ConsoleDeckTray(RecomposeCaptureGuard, Widget):
    """Bounded, priority-multiplexed Layer 1 deck tray directly above the status/composer deck."""

    can_focus = False

    class DeckActionRequested(Message):
        """Posted when an item's action button is pressed."""

        def __init__(
            self,
            item_id: str,
            kind: DeckItemKind,
            action_id: str,
            button_id: str | None = None,
            metadata: Any = None,
        ) -> None:
            super().__init__()
            self.item_id = item_id
            self.kind = kind
            self.action_id = action_id
            self.button_id = button_id
            self.metadata = metadata or {}

    class DeckChipRemoveRequested(Message):
        """Posted when a dismissible attachment or paste chip ``[✕]`` is pressed."""

        def __init__(
            self,
            item_id: str,
            kind: DeckItemKind,
            undo_token: str | None = None,
        ) -> None:
            super().__init__()
            self.item_id = item_id
            self.kind = kind
            self.undo_token = undo_token

    class DeckExpandToggled(Message):
        """Posted when expanded tray state toggles."""

        def __init__(self, expanded: bool, *, seq: int | None = None) -> None:
            super().__init__()
            self.expanded = expanded
            self.seq = seq

    class DeckActiveItemChanged(Message):
        """Posted when the active collapsed slot advances or jumps."""

        def __init__(self, item_id: str, *, seq: int | None = None) -> None:
            super().__init__()
            self.item_id = item_id
            self.seq = seq

    def __init__(
        self,
        state: ConsoleDeckTrayState | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.state = state or ConsoleDeckTrayState()
        self._wide_pills_shown = self._should_show_wide_pills()
        self._compact_tier = False
        self._pending_recovery_intent: object | None = None
        self._recovery_in_flight: bool = False
        self._recovery_snapshot_key: object = None
        self._suppress_hide_draft_focus: bool = False
        self._pending_active_item_id: str | None = None
        self._pending_expanded: bool | None = None
        self._state_seq: int = 0
        self._sync_classes_from_state()

    def _mirror_screen_deck_state(
        self,
        *,
        active_item_id: str | None = None,
        expanded: bool | None = None,
    ) -> int:
        """Mirror user tray interaction onto ``self.screen`` before pump drain."""
        self._state_seq += 1
        if active_item_id is not None:
            self._pending_active_item_id = active_item_id
        if expanded is not None:
            self._pending_expanded = expanded
        with contextlib.suppress(Exception):
            screen = self.screen
            if active_item_id is not None:
                screen._console_deck_tray_active_item_id = active_item_id
            if expanded is not None:
                screen._console_deck_tray_expanded = expanded
        return self._state_seq

    def _effective_width(self) -> int:
        width = int(getattr(getattr(self, "size", None), "width", 0) or 0)
        if width <= 0:
            with contextlib.suppress(Exception):
                width = int(getattr(getattr(self, "screen", None), "size", None).width or 0)
        return width

    def _should_show_wide_pills(self) -> bool:
        return self._effective_width() >= WIDE_DECK_PILL_WIDTH

    def _sync_classes_from_state(self) -> None:
        self.display = self.state.visible
        self.disabled = not self.state.visible
        self.set_class(self.state.visible, "-visible")
        self.set_class(self.state.expanded and self.state.visible, "-expanded")
        active = self.state.active_item or (self.state.items[0] if self.state.items else None)
        has_recovery_reason = bool(
            self.state.visible
            and not self.state.expanded
            and len(self.state.items) == 1
            and active is not None
            and active.kind is DeckItemKind.DISPATCH_RECOVERY
            and active.metadata.get("reason")
        )
        self.set_class(has_recovery_reason, "-has-recovery-reason")
        if self.is_mounted:
            self._compact_tier = is_console_compact_viewport(self)
        self.set_class(self._compact_tier, "-compact")

    def on_mount(self) -> None:
        self._compact_tier = is_console_compact_viewport(self)
        wide = self._should_show_wide_pills()
        self._sync_classes_from_state()
        if wide != self._wide_pills_shown and self.state.visible and not self.state.expanded and len(self.state.items) >= 2:
            self._wide_pills_shown = wide
            self.refresh(recompose=True, layout=True)

    def on_resize(self, _event: Resize) -> None:
        self.sync_compact_cap()
        wide = self._should_show_wide_pills()
        if wide != self._wide_pills_shown:
            if not wide and self.is_mounted:
                focused = getattr(getattr(self, "screen", None), "focused", None)
                if focused is None:
                    focused = getattr(getattr(self, "app", None), "focused", None)
                if (
                    focused is not None
                    and self in getattr(focused, "ancestors", ())
                    and getattr(focused, "_deck_role", None) == "pill"
                ):
                    focused.disabled = True
                    self._hand_focus_to_composer(focused)
            self._wide_pills_shown = wide
            if self.state.visible and not self.state.expanded and len(self.state.items) >= 2:
                self.refresh(recompose=True, layout=True)

    def sync_compact_cap(self) -> None:
        """Apply `< 35`-row compact expanded max-height class cleanly."""
        compact = is_console_compact_viewport(self)
        if compact != self._compact_tier:
            self._compact_tier = compact
            self.set_class(compact, "-compact")

    def _build_action_button(
        self,
        item: DeckTrayItem,
        action: DeckTrayAction,
        *,
        button_id: str | None = None,
    ) -> DeckTrayButton:
        label = resolve_glyph_text(action.label) if action.label in {"✕"} else resolve_chrome_glyphs(action.label)
        tooltip_text = escape_markup(action.tooltip_text or action.disabled_reason or action.label)
        btn = DeckTrayButton(
            Content(label),
            id=button_id if button_id is not None else action.button_id,
            classes=f"destination-action-button console-deck-tray-action severity-{item.severity}",
            variant=action.variant,
            disabled=(
                True
                if (
                    item.kind is DeckItemKind.DISPATCH_RECOVERY
                    and (self._pending_recovery_intent is not None or self._recovery_in_flight)
                )
                else not action.enabled
            ),
            tooltip=tooltip_text,
            compact=True,
        )
        btn._deck_item = item
        btn._deck_action = action
        return btn

    @staticmethod
    def _build_summary_widget(
        item: DeckTrayItem,
        *,
        compact: bool,
        widget_id: str,
    ) -> Static:
        summary = Static(
            Content(_render_segments(item, compact=compact)),
            id=widget_id,
            classes=f"console-deck-tray-summary severity-{item.severity}",
            markup=False,
        )
        reason = item.metadata.get("reason")
        if reason:
            summary.tooltip = escape_markup(str(reason))
        return summary

    def compose(self) -> ComposeResult:
        if not self.state.visible or not self.state.items:
            return

        items = self.state.items
        if self.state.expanded:
            header = Horizontal(id="console-deck-tray-header", classes="console-deck-tray-header")
            with header:
                yield Static(
                    resolve_chrome_glyphs(f"▲ Deck ({len(items)})"),
                    id="console-deck-tray-header-label",
                    classes="console-deck-tray-prefix",
                    markup=False,
                )
                collapse_btn = DeckTrayButton(
                    resolve_chrome_glyphs("Collapse ▴"),
                    id="console-deck-tray-collapse",
                    classes="destination-action-button console-deck-tray-toggle",
                    tooltip="Collapse deck tray (Alt+D / Esc)",
                    compact=True,
                )
                collapse_btn._deck_role = "collapse"
                yield collapse_btn

            scroll = VerticalScroll(id="console-deck-tray-scroll", classes="console-deck-tray-scroll")
            scroll.can_focus = False
            with scroll:
                seen_button_ids: set[str] = set()
                for idx, item in enumerate(items):
                    with Horizontal(
                        id=f"console-deck-tray-row-{idx}",
                        classes=f"console-deck-tray-item-row severity-{item.severity}",
                    ):
                        yield self._build_summary_widget(
                            item,
                            compact=False,
                            widget_id=item.summary_id or f"console-deck-tray-item-summary-{idx}",
                        )
                        for action_idx, action in enumerate(item.actions):
                            bid = action.button_id
                            if bid in seen_button_ids:
                                bid = f"console-deck-action-{idx}-{action_idx}"
                            if bid:
                                seen_button_ids.add(bid)
                            yield self._build_action_button(item, action, button_id=bid)
            return

        # Collapsed default: 1 item direct render (no mux chrome), or >= 2 items compact mux
        active = self.state.active_item or items[0]
        if len(items) == 1:
            recovery_reason = (
                str(active.metadata.get("reason") or "")
                if active.kind is DeckItemKind.DISPATCH_RECOVERY
                else ""
            )
            if recovery_reason:
                yield Static(
                    recovery_reason,
                    id="console-dispatch-recovery-reason",
                    classes="console-deck-tray-reason",
                    markup=False,
                )
            with Horizontal(
                id="console-deck-tray-single-row",
                classes=f"console-deck-tray-row severity-{active.severity}",
            ):
                yield self._build_summary_widget(
                    active,
                    compact=False,
                    widget_id=active.summary_id or "console-deck-tray-active-summary",
                )
                for action in active.actions:
                    yield self._build_action_button(active, action)
            return

        self._wide_pills_shown = self._should_show_wide_pills()
        with Horizontal(
            id="console-deck-tray-collapsed-row",
            classes=f"console-deck-tray-row severity-{active.severity}",
        ):
            yield Static(
                resolve_chrome_glyphs(f"▲ Deck ({len(items)}):"),
                id="console-deck-tray-prefix",
                classes="console-deck-tray-prefix",
                markup=False,
            )
            yield self._build_summary_widget(
                active,
                compact=True,
                widget_id=active.summary_id or "console-deck-tray-active-summary",
            )
            if self._wide_pills_shown:
                pills_added = 0
                for idx, item in enumerate(items):
                    if item.item_id == active.item_id:
                        continue
                    pill_btn = DeckTrayButton(
                        Content(_format_pill_text(idx + 1, item)),
                        id=f"console-deck-tray-pill-{idx}",
                        classes="destination-action-button console-deck-tray-pill",
                        tooltip=escape_markup(f"Show: {item.summary_compact}"),
                        compact=True,
                    )
                    pill_btn._deck_role = "pill"
                    pill_btn._deck_pill_item_id = item.item_id
                    yield pill_btn
                    pills_added += 1
                    if pills_added >= MAX_WIDE_PILLS:
                        break
            for action in active.actions:
                yield self._build_action_button(active, action)
            next_btn = DeckTrayButton(
                resolve_chrome_glyphs("Next ▸"),
                id="console-deck-tray-next",
                classes="destination-action-button console-deck-tray-toggle",
                tooltip="Cycle next deck item",
                compact=True,
            )
            next_btn._deck_role = "next"
            yield next_btn
            expand_btn = DeckTrayButton(
                resolve_chrome_glyphs("Expand ▾"),
                id="console-deck-tray-expand",
                classes="destination-action-button console-deck-tray-toggle",
                tooltip="Expand deck tray (Alt+D)",
                compact=True,
            )
            expand_btn._deck_role = "expand"
            yield expand_btn

    def _surviving_enabled_button_ids(self, state: ConsoleDeckTrayState) -> set[str]:
        """Return button IDs that will be rendered enabled for ``state``."""
        if not state.visible or not state.items:
            return set()
        if state.expanded:
            ids: set[str] = {"console-deck-tray-collapse"}
            seen: set[str] = set()
            for idx, item in enumerate(state.items):
                for action_idx, action in enumerate(item.actions):
                    bid = action.button_id
                    if bid in seen:
                        bid = f"console-deck-action-{idx}-{action_idx}"
                    if bid:
                        seen.add(bid)
                        if action.enabled:
                            ids.add(bid)
            return ids
        active = state.active_item or state.items[0]
        ids = {action.button_id for action in active.actions if action.button_id and action.enabled}
        if len(state.items) >= 2:
            ids.update({"console-deck-tray-next", "console-deck-tray-expand"})
            if self._should_show_wide_pills():
                pills_added = 0
                for idx, item in enumerate(state.items):
                    if item.item_id == active.item_id:
                        continue
                    ids.add(f"console-deck-tray-pill-{idx}")
                    pills_added += 1
                    if pills_added >= MAX_WIDE_PILLS:
                        break
        return ids

    def _hand_focus_to_composer(self, focused: Widget) -> None:
        """Synchronously return focus to the draft before tearing down a focused tray control."""
        with contextlib.suppress(NoMatches, QueryError, Exception):
            composer = self.screen.query_one("#console-native-composer", ConsoleComposerBar)
            composer.focus_draft_from(focused)

    def sync_state(
        self,
        state: ConsoleDeckTrayState,
        *,
        preserve_tray_focus: bool = False,
    ) -> bool:
        """Update mounted tray only when derived state actually changed."""
        self.sync_compact_cap()
        if state == self.state:
            return False
        focused = getattr(getattr(self, "screen", None), "focused", None)
        if focused is None:
            focused = getattr(getattr(self, "app", None), "focused", None)
        focused_in_tray = (
            self.is_mounted
            and focused is not None
            and self in getattr(focused, "ancestors", ())
        )
        surviving = self._surviving_enabled_button_ids(state)
        restore_focus_id: str | None = None
        if focused_in_tray and not preserve_tray_focus and focused is not None:
            focused_id = getattr(focused, "id", None)
            if focused_id and focused_id in surviving:
                preserve_tray_focus = True
                restore_focus_id = focused_id
            else:
                self._hand_focus_to_composer(focused)

        if self.is_mounted:
            # Disable disappearing controls synchronously before Textual's async
            # recompose removes them, so any queued deferred focus() (such as
            # modal dismissal restore) sees focusable=False and stays on draft.
            with contextlib.suppress(NoMatches, QueryError):
                for btn in self.query(Button):
                    bid = getattr(btn, "id", None)
                    if not state.visible or not bid or bid not in surviving:
                        btn.disabled = True

        self.state = state
        self._wide_pills_shown = self._should_show_wide_pills()
        self._sync_classes_from_state()
        if self.is_mounted:
            self._suppress_hide_draft_focus = preserve_tray_focus
            try:
                self.refresh(recompose=True, layout=True)
            finally:
                if preserve_tray_focus:
                    self.call_after_refresh(
                        lambda: setattr(self, "_suppress_hide_draft_focus", False)
                    )
            if restore_focus_id is not None:
                self._schedule_focus_target(restore_focus_id)
        return True

    def _schedule_focus_target(self, target_id: str) -> None:
        if not self.is_mounted:
            return

        def _focus() -> None:
            with contextlib.suppress(NoMatches, QueryError):
                widget = self.query_one(f"#{target_id}")
                if widget.display and not getattr(widget, "disabled", False):
                    widget.focus()

        self.call_after_refresh(_focus)

    def _cycle_next_item(self) -> None:
        items = self.state.items
        if len(items) < 2:
            return
        active = self.state.active_item or items[0]
        try:
            idx = next(i for i, item in enumerate(items) if item.item_id == active.item_id)
        except StopIteration:
            idx = 0
        next_item = items[(idx + 1) % len(items)]
        next_state = ConsoleDeckTrayState(
            items=items,
            active_item_id=next_item.item_id,
            top_priority=self.state.top_priority,
            expanded=self.state.expanded,
            visible=self.state.visible,
        )
        was_focused = self.app.focused is not None and self in self.app.focused.ancestors
        seq = self._mirror_screen_deck_state(active_item_id=next_item.item_id)
        self.sync_state(next_state, preserve_tray_focus=was_focused)
        self.post_message(self.DeckActiveItemChanged(next_item.item_id, seq=seq))
        if was_focused:
            self._schedule_focus_target("console-deck-tray-next")

    def toggle_expanded(self, *, keep_focus_in_tray: bool = False) -> bool:
        """Toggle expanded mode when items are present; returns new expanded state."""
        if not self.state.visible or not self.state.items:
            return False
        new_expanded = not self.state.expanded
        new_state = ConsoleDeckTrayState(
            items=self.state.items,
            active_item_id=self.state.active_item_id,
            top_priority=self.state.top_priority,
            expanded=new_expanded,
            visible=self.state.visible,
        )
        was_focused_in_tray = (
            keep_focus_in_tray
            or (self.app.focused is not None and self in self.app.focused.ancestors)
        )
        seq = self._mirror_screen_deck_state(expanded=new_expanded)
        self.sync_state(new_state, preserve_tray_focus=was_focused_in_tray)
        self.post_message(self.DeckExpandToggled(new_expanded, seq=seq))
        if was_focused_in_tray:
            if new_expanded:
                self._schedule_focus_target("console-deck-tray-collapse")
            elif len(self.state.items) >= 2:
                self._schedule_focus_target("console-deck-tray-expand")
            else:
                self._focus_first_leaf_or_composer()
        return new_expanded

    def _focus_first_leaf_or_composer(self) -> None:
        if not self.is_mounted:
            return

        def _restore() -> None:
            for btn in self.query(Button):
                if btn.display and not btn.disabled:
                    btn.focus()
                    return
            with contextlib.suppress(Exception):
                self.screen.query_one("#console-native-composer").focus()

        self.call_after_refresh(_restore)

    def show_recovery_pending(self, action_id: str | None) -> None:
        """Reflect in-flight recovery immediately on recovery buttons & copy."""
        with contextlib.suppress(NoMatches, QueryError):
            for btn in self.query(Button):
                deck_item = getattr(btn, "_deck_item", None)
                deck_action = getattr(btn, "_deck_action", None)
                if deck_item is not None and deck_item.kind is DeckItemKind.DISPATCH_RECOVERY and deck_action is not None:
                    btn.disabled = action_id is not None or not deck_action.enabled
            copy_widget = self.query_one("#console-dispatch-recovery-copy", Static)
            rec_item = next(
                (it for it in self.state.items if it.kind is DeckItemKind.DISPATCH_RECOVERY),
                None,
            )
            if action_id is None:
                if rec_item is not None:
                    copy_widget.update(
                        Content(_render_segments(rec_item, compact=not self.state.expanded))
                    )
            elif action_id == "discard":
                copy_widget.update(Content("Discarding…"))
            else:
                copy_widget.update(
                    Content("Retrying… actions are disabled until it finishes.")
                )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button
        role = getattr(btn, "_deck_role", None)
        if role == "next":
            event.stop()
            self._cycle_next_item()
            return
        if role in {"expand", "collapse"}:
            event.stop()
            was_focused = self.app.focused is btn
            self.toggle_expanded(keep_focus_in_tray=was_focused)
            return
        if role == "pill":
            event.stop()
            target_id = getattr(btn, "_deck_pill_item_id", None)
            if target_id and target_id != self.state.active_item_id:
                next_state = ConsoleDeckTrayState(
                    items=self.state.items,
                    active_item_id=target_id,
                    top_priority=self.state.top_priority,
                    expanded=self.state.expanded,
                    visible=self.state.visible,
                )
                seq = self._mirror_screen_deck_state(active_item_id=target_id)
                self.sync_state(next_state)
                self.post_message(self.DeckActiveItemChanged(target_id, seq=seq))
            return

        deck_item: DeckTrayItem | None = getattr(btn, "_deck_item", None)
        deck_action: DeckTrayAction | None = getattr(btn, "_deck_action", None)
        if deck_item is None or deck_action is None:
            return
        event.stop()
        if deck_item.kind is DeckItemKind.ATTACHMENT_CHIP and deck_action.action_id == "remove_attachment":
            self.post_message(
                self.DeckChipRemoveRequested(
                    item_id=deck_item.item_id,
                    kind=deck_item.kind,
                    undo_token=deck_item.undo_token,
                )
            )
            return
        if deck_item.kind is DeckItemKind.PASTE_CHIP and deck_action.action_id == "remove_paste":
            self.post_message(
                self.DeckChipRemoveRequested(
                    item_id=deck_item.item_id,
                    kind=deck_item.kind,
                    undo_token=deck_item.undo_token,
                )
            )
            return
        self.post_message(
            self.DeckActionRequested(
                item_id=deck_item.item_id,
                kind=deck_item.kind,
                action_id=deck_action.action_id,
                button_id=deck_action.button_id,
                metadata=deck_item.metadata,
            )
        )


# ---------------------------------------------------------------------------
# ChatScreen orchestration & reversible undo helpers
# ---------------------------------------------------------------------------


def _ensure_undo_slot(screen: Any) -> AttachmentUndoSlot:
    slot = getattr(screen, "_console_deck_undo_slot", None)
    if isinstance(slot, AttachmentUndoSlot):
        return slot
    slot = AttachmentUndoSlot()
    screen._console_deck_undo_slot = slot
    return slot


def focused_in_console_deck_tray(screen: Any, focused: Any) -> bool:
    """Return True when ``focused`` sits inside the mounted ``#console-deck-tray``."""
    if focused is None:
        return False
    try:
        tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
    except (QueryError, NoMatches):
        return False
    return tray in getattr(focused, "ancestors_with_self", ())


def collapse_expanded_deck_tray_on_escape(screen: Any) -> bool:
    """Esc collapse-first ladder: collapse expanded tray if focused inside it."""
    try:
        tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
    except (QueryError, NoMatches):
        return False
    if not (tray.display and tray.state.expanded):
        return False
    focused = getattr(getattr(screen, "app", None), "focused", None)
    if focused is None or tray not in getattr(focused, "ancestors_with_self", ()):
        return False
    screen._console_deck_tray_expanded = False
    tray.toggle_expanded(keep_focus_in_tray=True)
    return True


def _clear_staged_evidence_action(screen: Any) -> None:
    if getattr(screen, "_pending_console_launch_context", None) is None:
        if not screen._sync_console_pending_launch_surfaces():
            screen.refresh(recompose=True)
        return
    screen._pending_console_launch_context = None
    screen._pending_console_launch_auto_open_inspector = False
    screen._console_evidence_sent_notice = None
    if not screen._sync_console_pending_launch_surfaces():
        screen.refresh(recompose=True)
    screen.notify("Staged evidence cleared")


def clear_deck_attachment_undo(screen: Any, session_id: str | None = None) -> None:
    """Invalidate any pending attachment removal undo record.

    Called when attachments are cleared in bulk, the draft is sent or cleared,
    or the active session changes so stale removals cannot be restored later.
    """
    slot = getattr(screen, "_console_deck_undo_slot", None)
    if not isinstance(slot, AttachmentUndoSlot):
        return
    if session_id is None:
        slot.clear()
        return
    record = slot._record
    if record is not None and record.session_id == session_id:
        slot.clear()


def _clear_all_attachments_action(screen: Any) -> None:
    store = screen._ensure_console_chat_store()
    had_pending_attachment = False
    if store.active_session_id is not None:
        try:
            had_pending_attachment = bool(store.pending_attachments(store.active_session_id))
            store.clear_pending_attachments(store.active_session_id)
        except KeyError:
            had_pending_attachment = False
        clear_deck_attachment_undo(screen, session_id=store.active_session_id)
    else:
        clear_deck_attachment_undo(screen)
    composer = screen._console_composer_or_none()
    if composer is not None:
        composer.set_pending_attachment_label(None)
    if had_pending_attachment:
        screen.app_instance.notify("Attachment cleared")
    screen._sync_console_control_bar()


def undo_deck_attachment_if_fresh(screen: Any, *, now: float | None = None) -> bool:
    """Restore an attachment removal on Ctrl+Z when no newer draft edit superseded it."""
    slot = getattr(screen, "_console_deck_undo_slot", None)
    if not isinstance(slot, AttachmentUndoSlot):
        return False
    store = getattr(screen, "_console_chat_store", None)
    session_id = getattr(store, "active_session_id", None) if store is not None else None
    if not session_id:
        return False
    rec = slot.peek(session_id, now=now)
    if rec is None:
        return False
    composer = screen._console_composer_or_none()
    if composer is not None and rec.draft_signature is not None:
        current_sig = (composer.draft_text(), len(getattr(composer, "_undo_stack", ())))
        if current_sig != rec.draft_signature:
            return False
    return undo_last_deck_attachment(screen, now=now)


def undo_last_deck_attachment(screen: Any, *, now: float | None = None) -> bool:
    """Restore the most recently removed attachment if within its 5-second undo window."""
    slot = getattr(screen, "_console_deck_undo_slot", None)
    if not isinstance(slot, AttachmentUndoSlot):
        return False
    store = getattr(screen, "_console_chat_store", None)
    if store is None or store.active_session_id is None:
        return False
    session_id = store.active_session_id
    record = slot.take(session_id, now=now)
    if record is None:
        return False
    get_session = getattr(store, "get_session", None)
    session = get_session(session_id) if callable(get_session) else None
    if (
        record.attachment_revision is not None
        and session is not None
        and getattr(session, "attachment_revision", None) != record.attachment_revision
    ):
        return False
    try:
        current_pendings = store.pending_attachments(session_id)
    except KeyError:
        return False
    target_id = getattr(record.attachment, "attachment_id", None)
    if target_id and any(
        getattr(att, "attachment_id", None) == target_id for att in current_pendings
    ):
        return False
    try:
        restored = store.add_pending_attachment(session_id, record.attachment)
    except KeyError:
        return False
    if not restored:
        screen.app_instance.notify(
            "Attachment limit reached (5 per message).", severity="warning"
        )
        return False
    screen.app_instance.notify(
        f"Restored {escape_markup(record.attachment.display_name)}"
    )
    screen._sync_console_control_bar()
    return True


def toggle_console_deck_tray(screen: Any) -> bool:
    """Toggle expanded mode on the mounted deck tray (`Alt+D` & palette route)."""
    if screen._console_setup_modal_blocking():
        return False
    try:
        tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
    except (QueryError, NoMatches):
        return False
    if not tray.display or not tray.state.items:
        screen.app_instance.notify("No active deck items.", severity="information")
        return False
    focused = getattr(getattr(screen, "app", None), "focused", None)
    keep_focus = focused is not None and tray in getattr(focused, "ancestors_with_self", ())
    expanded = tray.toggle_expanded(keep_focus_in_tray=keep_focus)
    screen._console_deck_tray_expanded = expanded
    return True


def raw_cli_banner_for_composer(composer: Any) -> RawCliBannerPresentation | None:
    """Derive narrow Raw CLI banner presentation from ``composer`` if ``! `` is active."""
    if composer is None:
        return None
    authority = composer.raw_cli_draft_authority()
    if authority is None:
        return None
    row_width = composer._expanded_row_width()
    promoted = bool(
        getattr(composer, "_raw_cli_inline_collapsed", False)
        or (0 < row_width < RAW_CLI_NARROW_PROMOTE_COLS)
    )
    banner = derive_raw_cli_banner_presentation(authority, promoted=promoted)
    return banner if banner.visible else None


def initial_deck_tray_state_for_compose(
    screen: Any,
    pending_launch: Any,
) -> ConsoleDeckTrayState:
    """Build initial tray snapshot inside ``ChatScreen.compose_content``."""
    store = getattr(screen, "_console_chat_store", None)
    recovery = None
    sid = None
    pendings: Sequence[Any] = ()
    if store is not None and getattr(store, "active_session_id", None) is not None:
        sid = store.active_session_id
        recovery = store.dispatch_recovery_for_presentation(sid)
        with contextlib.suppress(KeyError):
            pendings = store.pending_attachments(sid)
    recovery_presentation = None
    if recovery is not None:
        from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
            derive_dispatch_recovery_presentation,
        )

        recovery_presentation = derive_dispatch_recovery_presentation(recovery)
    return derive_deck_tray_state(
        dispatch_recovery=recovery_presentation,
        dispatch_recovery_session_id=sid,
        dispatch_recovery_assistant_id=getattr(recovery, "assistant_message_id", None),
        staged_evidence=screen._build_console_staged_evidence_strip_state(pending_launch),
        attachments=pendings,
    )


def sync_console_deck_tray_if_raw_cli_changed(screen: Any) -> None:
    """Refresh `#console-deck-tray` only when Raw CLI narrow promotion state changed."""
    composer = screen._console_composer_or_none()
    banner = raw_cli_banner_for_composer(composer)
    prev = getattr(screen, "_last_deck_raw_cli_banner", None)
    if banner == prev:
        return
    screen._last_deck_raw_cli_banner = banner
    sync_console_deck_tray(screen)


def sync_console_deck_tray(
    screen: Any,
    *,
    queue_presentation: Any = None,
    attachment_block: Any = None,
) -> ConsoleDeckTrayState | None:
    """Synchronize `#console-deck-tray` cleanly from current screen/store/composer state."""
    try:
        tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
    except (QueryError, NoMatches):
        return None

    store = getattr(screen, "_console_chat_store", None)
    controller = getattr(screen, "_console_chat_controller", None)
    session_id = getattr(store, "active_session_id", None) if store is not None else None
    composer = screen._console_composer_or_none()

    recovery_snapshot = None
    recovery_presentation = None
    if store is not None and session_id:
        recovery_snapshot = store.dispatch_recovery_for_presentation(session_id)
        if recovery_snapshot is not None:
            from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
                derive_dispatch_recovery_presentation,
            )

            recovery_presentation = derive_dispatch_recovery_presentation(
                recovery_snapshot
            )
    recovery_key = (
        (
            session_id,
            getattr(recovery_snapshot, "kind", None),
            getattr(recovery_snapshot, "assistant_message_id", None),
            bool(getattr(recovery_snapshot, "in_flight", False)),
            getattr(recovery_snapshot, "visible_copy", ""),
        )
        if recovery_snapshot is not None
        else (session_id, None, None, False, "")
    )
    if recovery_key != tray._recovery_snapshot_key:
        if tray._pending_recovery_intent is not None:
            tray._pending_recovery_intent = None
        tray._recovery_snapshot_key = recovery_key
    tray._recovery_in_flight = bool(getattr(recovery_snapshot, "in_flight", False))

    if attachment_block is None:
        reason = screen._console_attachment_blocked_reason()
        if reason:
            from tldw_chatbook.Chat.attachment_core import vision_block_notice
            from tldw_chatbook.Chat.console_display_state import ConsoleAttachmentBlock

            settings, _readiness = screen._active_console_settings_readiness()
            if getattr(settings, "model", None):
                attachment_block = ConsoleAttachmentBlock(
                    vision_block_notice(settings.model), reason
                )
    else:
        settings, _readiness = screen._active_console_settings_readiness()
        if not getattr(settings, "model", None):
            attachment_block = None

    raw_cli_banner = raw_cli_banner_for_composer(composer)
    screen._last_deck_raw_cli_banner = raw_cli_banner

    if queue_presentation is None and controller is not None and session_id:
        prompt_queue_ctrl = getattr(screen, "_prompt_queue", None)
        if prompt_queue_ctrl is not None:
            queue_presentation = prompt_queue_ctrl.presentation_for(
                session_id,
                composer_collapsed=bool(getattr(composer, "collapsed", False)),
            )

    staged_state = screen._build_console_staged_evidence_strip_state(
        getattr(screen, "_pending_console_launch_context", None)
    )

    pendings: Sequence[Any] = ()
    if store is not None and session_id:
        with contextlib.suppress(KeyError):
            pendings = store.pending_attachments(session_id)

    paste_chips = getattr(composer, "paste_chips", ()) if composer is not None else ()

    pending_active = getattr(tray, "_pending_active_item_id", None)
    pending_expanded = getattr(tray, "_pending_expanded", None)
    active_item_id = (
        pending_active
        if pending_active is not None
        else getattr(screen, "_console_deck_tray_active_item_id", None)
    )
    prev_top_priority = getattr(screen, "_console_deck_tray_top_priority", None)
    expanded = (
        bool(pending_expanded)
        if pending_expanded is not None
        else bool(getattr(screen, "_console_deck_tray_expanded", False))
    )

    state = derive_deck_tray_state(
        dispatch_recovery=recovery_presentation,
        dispatch_recovery_session_id=session_id,
        dispatch_recovery_assistant_id=getattr(recovery_snapshot, "assistant_message_id", None),
        attachment_block=attachment_block,
        raw_cli_banner=raw_cli_banner,
        prompt_queue=queue_presentation,
        staged_evidence=staged_state,
        attachments=pendings,
        paste_chips=paste_chips,
        active_item_id=active_item_id,
        previous_top_priority=prev_top_priority,
        expanded=expanded,
    )
    tray._pending_active_item_id = None
    tray._pending_expanded = None
    tray._state_seq += 1
    screen._console_deck_tray_active_item_id = state.active_item_id
    screen._console_deck_tray_top_priority = state.top_priority
    screen._console_deck_tray_expanded = state.expanded
    was_displayed = bool(tray.display)
    tray.sync_state(state)
    if bool(tray.display) != was_displayed:
        reg = getattr(screen, "_register_console_footer_shortcuts", None)
        if callable(reg):
            reg()
    return state


async def handle_console_deck_tray_event(screen: Any, event: Message) -> None:
    """Route typed ``ConsoleDeckTray`` events to existing screen/controller owners."""
    if isinstance(event, ConsoleDeckTray.DeckActiveItemChanged):
        try:
            tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
        except (QueryError, NoMatches):
            tray = None
        if tray is None or event.seq is None or event.seq >= tray._state_seq:
            screen._console_deck_tray_active_item_id = event.item_id
            if tray is not None:
                tray._pending_active_item_id = None
        return
    if isinstance(event, ConsoleDeckTray.DeckExpandToggled):
        try:
            tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
        except (QueryError, NoMatches):
            tray = None
        if tray is None or event.seq is None or event.seq >= tray._state_seq:
            screen._console_deck_tray_expanded = event.expanded
            if tray is not None:
                tray._pending_expanded = None
        return
    if isinstance(event, ConsoleDeckTray.DeckChipRemoveRequested):
        if event.kind is DeckItemKind.ATTACHMENT_CHIP and event.undo_token:
            store = screen._ensure_console_chat_store()
            session_id = store.active_session_id
            if not session_id:
                return
            try:
                pendings = store.pending_attachments(session_id)
            except KeyError:
                return
            target = next(
                (att for att in pendings if att.attachment_id == event.undo_token),
                None,
            )
            if target is None:
                sync_console_deck_tray(screen)
                return
            if store.consume_pending_attachment(session_id, event.undo_token):
                composer = screen._console_composer_or_none()
                sig = (
                    (composer.draft_text(), len(getattr(composer, "_undo_stack", ())))
                    if composer is not None
                    else None
                )
                get_session = getattr(store, "get_session", None)
                session = get_session(session_id) if callable(get_session) else None
                att_rev = (
                    getattr(session, "attachment_revision", None)
                    if session is not None
                    else None
                )
                _ensure_undo_slot(screen).record(
                    session_id,
                    target,
                    draft_signature=sig,
                    attachment_revision=att_rev,
                )
                dash = resolve_glyph("—")
                screen.app_instance.notify(
                    f"Removed {target.display_name} {dash} Undo",
                    markup=False,
                )
            screen._sync_console_control_bar()
        elif event.kind is DeckItemKind.PASTE_CHIP and event.undo_token:
            composer = screen._console_composer_or_none()
            remover = (
                getattr(composer, "remove_paste_chip", None)
                or getattr(composer, "remove_paste_segment", None)
                if composer is not None
                else None
            )
            if callable(remover):
                remover(event.undo_token)
                screen._sync_console_control_bar()
        return

    if not isinstance(event, ConsoleDeckTray.DeckActionRequested):
        return

    if event.kind is DeckItemKind.DISPATCH_RECOVERY:
        try:
            tray = screen.query_one("#console-deck-tray", ConsoleDeckTray)
        except (QueryError, NoMatches):
            return
        if tray._recovery_in_flight or tray._pending_recovery_intent is not None:
            return
        meta = event.metadata or {}
        session_id = str(meta.get("session_id") or "")
        assistant_id = str(meta.get("assistant_message_id") or "")
        if not session_id or not assistant_id:
            store = screen._ensure_console_chat_store()
            session_id = session_id or (store.active_session_id or "")
            recovery = store.dispatch_recovery_for_session(session_id) if session_id else None
            assistant_id = assistant_id or (recovery.assistant_message_id if recovery is not None else "")
        token = tray._pending_recovery_intent = object()
        tray.show_recovery_pending(event.action_id)

        def _complete() -> None:
            if tray._pending_recovery_intent is token:
                tray._pending_recovery_intent = None
                tray.show_recovery_pending(None)

        try:
            screen._dispatch_console_recovery_action(
                session_id, assistant_id, event.action_id, _complete
            )
        except Exception:
            _complete()
            raise
        return

    if event.kind is DeckItemKind.ATTACHMENT_BLOCK:
        if event.action_id == "remove_all_images":
            _clear_all_attachments_action(screen)
        elif event.action_id == "switch_model":
            maybe_coro = screen.action_open_console_model_popover()
            if inspect.isawaitable(maybe_coro):
                await maybe_coro
        return

    if event.kind is DeckItemKind.RAW_CLI_BANNER:
        if event.action_id == "raw_cli_arm":
            raw_cli = getattr(screen, "_raw_cli", None)
            if raw_cli is not None:
                raw_cli.request_arm()
        elif event.action_id == "raw_cli_settings":
            screen._open_terminal_privacy_settings()
        return

    if event.kind is DeckItemKind.PROMPT_QUEUE:
        controller = getattr(screen, "_console_chat_controller", None)
        store = getattr(controller, "store", None) if controller is not None else getattr(screen, "_console_chat_store", None)
        session_id = getattr(store, "active_session_id", None) if store is not None else None
        if not session_id:
            return
        presentation = screen._prompt_queue.presentation_for(session_id)
        if event.action_id in {"manage", "review"}:
            screen._open_console_prompt_queue(session_id, presentation.revision)
        else:
            screen.app.run_worker(
                screen._prompt_queue.handle_primary_intent(
                    session_id,
                    action=event.action_id,
                    expected_revision=presentation.revision,
                ),
                group="console-prompt-queue-shelf",
            )
        return

    if event.kind is DeckItemKind.STAGED_EVIDENCE:
        if event.action_id == "clear_staged_evidence":
            _clear_staged_evidence_action(screen)
        return

    if event.kind is DeckItemKind.PASTE_CHIP:
        if event.action_id == "expand_paste":
            chip_id = str((event.metadata or {}).get("chip_id") or "")
            if not chip_id and event.item_id.startswith("paste:"):
                chip_id = event.item_id[len("paste:") :]
            composer = screen._console_composer_or_none()
            expander = (
                getattr(composer, "expand_paste_chip", None)
                or getattr(composer, "expand_paste_segment", None)
                if composer is not None
                else None
            )
            if chip_id and callable(expander):
                expander(chip_id)
                screen._sync_console_control_bar()
        return
