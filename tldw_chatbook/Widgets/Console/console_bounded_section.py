"""Presentation-only bounded content body for direct Console rail sections."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import DescendantBlur, DescendantFocus
from textual.scroll_view import ScrollView
from textual.widget import Widget
from textual.widgets import Static

if TYPE_CHECKING:
    from textual.app import App
    from textual.messages import InvokeLater
    from textual.screen import Screen
    from textual.signal import Signal


MAX_SECTION_CONTENT_LINES = 20
LOCAL_SCROLL_HINT = "▼ more — scroll"


def _updates_held(app: App) -> bool:
    """Return whether ``app`` is inside ``App.batch_update`` (or ``delay_update``).

    While updates are held, Textual's ``Screen._on_idle`` still runs
    ``call_after_refresh`` callbacks but performs no layout, so geometry read in
    such a callback cannot change until the hold ends. Textual 8.2.8 exposes the
    hold only as the private counter ``App._batch_count``; this module reads it
    here alone, directly, so a rename fails loudly rather than bringing the busy
    loop back, and ``test_updates_held_reads_textuals_batch_count`` names the
    cause first (TASK-47241).

    Args:
        app: The running application.

    Returns:
        ``True`` while at least one batch is open.
    """

    return app._batch_count > 0


def layout_follows_refresh(widget: Widget) -> bool:
    """Return whether the next refresh lays out ``widget``'s screen.

    A covered screen gets no layout from the top one (TASK-40728), and while
    updates are held Textual runs after-refresh callbacks at idle without any
    layout (TASK-47241). Code that measures, changes something and measures
    again after the next refresh repeats without end there, because the second
    measurement reads the old geometry. It must wait for the screen's
    ``screen_layout_refresh_signal`` instead.

    Args:
        widget: An attached widget.

    Returns:
        ``True`` when its screen is on top and no batch is open.
    """

    # Textual's is_current also includes background screens with stale geometry.
    return widget.screen is widget.app.screen and not _updates_held(widget.app)


def set_height_class(node: Widget, name: str) -> None:
    """Make ``name`` the node's only ``h-*`` class, restyling the node alone.

    A class change restyles the node's whole subtree. The ``h-*`` rules set
    only the node's own height (pinned by
    ``Tests/UI/test_console_projection_restyles.py``), so only the node
    restyles, and only when its classes change (TASK-36511.1).

    Args:
        node: The widget whose ``h-*`` class is swapped.
        name: The ``h-*`` class to leave as the node's only height class.
    """
    before = node.classes
    swap = {c: False for c in before if c.startswith("h-")}
    node.update_classes({**swap, name: True}, update=False)
    if node.classes != before and node.is_attached:
        node.app.stylesheet.update_nodes([node], animate=True)


class OwnScreenRefresh:
    """Keep a widget's ``call_after_refresh`` work on the widget's own screen.

    Textual queues that work on the screen on top. Asked for under another
    screen, it is lost when that screen closes before its next idle, and a
    "scheduled" flag only the lost callback clears then stops every later
    request (TASK-54573). List this before the Textual base class.
    """

    def _on_invoke_later(self, message: InvokeLater) -> None:
        """Queue the callback as Textual does, on this widget's screen."""
        message.prevent_default()  # Textual's own handler would queue it again.
        if self.is_attached:
            self.screen._invoke_later(message.callback, message._sender or self)


class BoundedSectionViewport(VerticalScroll):
    """Native Textual viewport with a scroll-position observation seam."""

    def __init__(
        self,
        *children: Widget,
        on_scroll_changed: Callable[[], None],
        id: str,
    ) -> None:
        super().__init__(
            *children,
            id=id,
            classes="console-bounded-section-viewport",
            can_focus=False,
        )
        self._on_scroll_changed = on_scroll_changed

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Retain native scroll behavior and refresh only the fold copy."""

        super().watch_scroll_y(old_value, new_value)
        if old_value != new_value:
            self._on_scroll_changed()


class ConsoleBoundedSection(OwnScreenRefresh, Vertical):
    """Lay out owner-supplied content within a bounded local viewport.

    The widget owns only transient presentation state. Owners retain domain data,
    headers, mutation timing, allocation coordination, and focus recovery policy.

    Args:
        *content: Already-built widgets to mount inside the content viewport.
        section_id: Stable suffix used to derive the root, viewport, and hint IDs.
        allocation: Optional owner allocation below the instance ceiling. ``None``
            uses the full ceiling.
        max_content_lines: Positive rendered-content row ceiling. Defaults to the
            Inspector contract of 20.
        on_focus_recovery: Called when the last focused content descendant is
            removed before reconciliation.
        classes: Additional classes for the root widget.
    """

    def __init__(
        self,
        *content: Widget,
        section_id: str,
        allocation: int | None = None,
        max_content_lines: int = MAX_SECTION_CONTENT_LINES,
        on_focus_recovery: Callable[[], None] | None = None,
        native_scroll_owner: ScrollView | None = None,
        classes: str | None = None,
    ) -> None:
        if isinstance(max_content_lines, bool) or not isinstance(
            max_content_lines, int
        ):
            raise TypeError("max_content_lines must be an integer")
        if max_content_lines <= 0:
            raise ValueError("max_content_lines must be positive")
        if native_scroll_owner is not None and native_scroll_owner in content:
            raise ValueError("native_scroll_owner must not also appear in content")
        self.section_id = section_id
        self.root_id = f"console-bounded-section-{section_id}"
        self.viewport_id = f"{self.root_id}-viewport"
        self.hint_id = f"{self.root_id}-hint"
        root_classes = "console-bounded-section"
        if classes:
            root_classes = f"{root_classes} {classes}"
        super().__init__(id=self.root_id, classes=root_classes)

        self.max_content_lines = max_content_lines
        self._allocation = self._normalize_allocation(allocation)
        self._on_focus_recovery = on_focus_recovery
        self._desired_content_lines = 0
        self._has_overflow = False
        self._hint_text = ""
        self._reconcile_scheduled = False
        self._reconcile_layout_signal: Signal[Screen] | None = None
        # TASK-22203: True only while the single scheduled pass was requested
        # exclusively through ``request_scoped_reconcile``.
        self._reconcile_scoped = False
        self._focused_descendant: Widget | None = None
        self._focus_recovery_notified = False
        self._retained_scroll_y: float | None = None
        self._native_scroll_owner = native_scroll_owner
        self._native_content = tuple(content)
        if native_scroll_owner is not None:
            # Prevent ScrollView's class-level ``1fr`` from inflating an
            # auto-height section before the first native geometry pass.
            native_scroll_owner.remove_class(*(name for name in native_scroll_owner.classes if name.startswith("h-")))
            native_scroll_owner.set_styles(height=None)
            native_scroll_owner.add_class("h-0")
            native_scroll_owner.styles.min_height = 0

        self._viewport: ScrollView
        if native_scroll_owner is None:
            self._viewport = BoundedSectionViewport(
                *content,
                on_scroll_changed=self._update_hint,
                id=self.viewport_id,
            )
        else:
            self._viewport = native_scroll_owner
        self._hint = Static(
            "",
            id=self.hint_id,
            classes="console-bounded-section-hint",
            markup=False,
        )
        self._hint.can_focus = False
        self._hint.display = False

    def _normalize_allocation(self, allocation: int | None) -> int | None:
        if allocation is None:
            return None
        if isinstance(allocation, bool) or not isinstance(allocation, int):
            raise TypeError("allocation must be an integer or None")
        if allocation < 0:
            raise ValueError("allocation must be non-negative")
        return min(allocation, self.max_content_lines)

    @property
    def allocation(self) -> int | None:
        """Current owner-supplied content-row allocation."""

        return self._allocation

    @allocation.setter
    def allocation(self, value: int | None) -> None:
        normalized = self._normalize_allocation(value)
        if normalized == self._allocation:
            return
        self._allocation = normalized
        self.request_reconcile()

    def set_allocation(self, allocation: int | None) -> None:
        """Apply an owner allocation and schedule one post-refresh reconcile.

        Args:
            allocation: Content rows granted by the owner, or ``None`` to use the
                instance ceiling.
        """

        self.allocation = allocation

    def set_presented(self, visible: bool) -> None:
        """Show or hide the section without losing its local scroll offset."""

        if visible:
            if self.display:
                return
            self.styles.display = "block"
            self.request_reconcile()
            return
        if not self.display:
            return
        self._retained_scroll_y = float(self._viewport.scroll_y)
        self.styles.display = "none"

    @property
    def desired_content_lines(self) -> int:
        """Uncapped physical content demand from the latest laid-out snapshot."""

        return self._desired_content_lines

    @property
    def viewport(self) -> ScrollView:
        """The local native Textual scroll viewport."""

        return self._viewport

    @property
    def reconcile_waits_for_layout(self) -> bool:
        """Whether the scheduled pass runs only after this screen's next layout.

        An owner that follows this section must then wait for that layout too:
        asking again after every refresh would repeat without end (TASK-55037).
        """

        return self._reconcile_layout_signal is not None

    @property
    def native_scroll_owner(self) -> ScrollView | None:
        """The direct native scroll owner, or ``None`` in legacy wrapper mode."""

        return self._native_scroll_owner

    @property
    def hint(self) -> Static:
        """The always-mounted, non-focusable local fold hint."""

        return self._hint

    def compose(self) -> ComposeResult:
        if self._native_scroll_owner is None:
            yield self._viewport
        else:
            yield from self._native_content
            yield self._viewport
        yield self._hint

    async def recompose(self) -> None:
        """Reconcile the stable owner-supplied subtree without pruning it.

        Textual's default recompose removes direct children before invoking
        ``compose`` again. Here those children contain widgets built and owned by
        the caller, so pruning would destroy the only content instances available
        to compose. The scaffold has no reactive composition branches; retaining it
        and scheduling the normal post-refresh geometry pass is the safe equivalent.
        """

        if self.is_mounted:
            # Queue the request itself after refresh so a same-tick content update
            # has completed layout before the ordinary reconciler snapshots it.
            self.call_after_refresh(self.request_reconcile)

    def on_mount(self) -> None:
        self._focus_recovery_notified = False
        if self._native_scroll_owner is not None:
            self.watch(self._viewport, "scroll_y", self._update_hint)
        self.request_reconcile()

    def on_show(self) -> None:
        self.request_reconcile()

    def on_unmount(self) -> None:
        """Release the pending layout wake without retaining a removed section."""
        if self._reconcile_layout_signal is not None:
            self._reconcile_layout_signal.unsubscribe(self)
            self._reconcile_layout_signal = None
        self._reconcile_scheduled = False
        self._reconcile_scoped = False

    def on_resize(self) -> None:
        self.request_reconcile()

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Remember content focus and fully reveal it in the local viewport."""

        target = event.widget
        if target is self._viewport and self._native_scroll_owner is None:
            return
        if target is self._viewport or self._viewport in target.ancestors:
            self._focus_recovery_notified = False
            self._focused_descendant = target
            if target is not self._viewport:
                self._viewport.scroll_to_widget(
                    target,
                    animate=False,
                    immediate=True,
                )
            self._update_hint()

    def on_descendant_blur(self, event: DescendantBlur) -> None:
        """Close a recovery incident once focus reaches a valid outside owner."""

        if self._is_valid_outside_focus(self.app.focused):
            self._focus_recovery_notified = False

    def request_reconcile(self) -> None:
        """Coalesce geometry reconciliation into one post-refresh callback."""

        # A full request always demotes a pending scoped pass (TASK-22203),
        # so coalescing can only widen a pass's ownership, never narrow it.
        self._reconcile_scoped = False
        if not self.is_mounted or self._reconcile_scheduled:
            return
        self._reconcile_scheduled = True
        self.call_after_refresh(self._run_scheduled_reconcile)

    def request_scoped_reconcile(self) -> None:
        """Coalesce a reconcile that owns only this section's local geometry.

        TASK-22203: identical to ``request_reconcile`` except that subclasses
        which escalate demand changes to an outer allocator (see
        ``_ContextBoundedSection`` in ``UI/Console_Modules/left_rail.py``)
        treat the resulting pass as scoped and skip that escalation — the
        caller asserts the demand delta is its own local, self-absorbed
        geometry (the workspace action row's one-row display flip). A plain
        ``request_reconcile`` arriving before the pass runs demotes it back
        to escalating, so genuine content changes keep full allocation
        correctness even when the two coalesce.
        """

        if not self.is_mounted or self._reconcile_scheduled:
            return
        self._reconcile_scoped = True
        self._reconcile_scheduled = True
        self.call_after_refresh(self._run_scheduled_reconcile)

    def _run_scheduled_reconcile(self) -> None:
        if self._reconcile_layout_signal is not None:
            return
        self._reconcile_scheduled = False
        self._reconcile_scoped = False
        # A closing app cannot deliver the layout needed to settle this pass.
        if self.is_attached:
            self._reconcile()

    def _wait_for_reconcile_layout(self) -> None:
        """Retry after the next layout of this section's screen.

        When the next refresh lays out, the retry is queued at once as before.
        Otherwise (``layout_follows_refresh``) an immediate retry would repeat
        the same unequal pass without end, so it waits for the screen's layout
        signal instead. Textual lays nothing out when a hold ends by itself;
        the wait ends at whatever next refreshes the screen (``delay_update``
        and the ADR-385 spike's host refresh it when they release).
        """
        if layout_follows_refresh(self):
            self.request_reconcile()
            return
        # Keep the original full-retry semantics, including demotion of a scoped
        # request. A callback already queued by a focus/owner notification must
        # also wait; no refresh before that layout can give it new geometry.
        self._reconcile_scoped = False
        self._reconcile_scheduled = True
        if self._reconcile_layout_signal is None:
            signal = self.screen.screen_layout_refresh_signal
            signal.subscribe(self, self._reconcile_after_layout, immediate=True)
            self._reconcile_layout_signal = signal

    def _reconcile_after_layout(self, _screen: Screen) -> None:
        """Queue the existing virtual reconcile once fresh geometry is available."""
        signal = self._reconcile_layout_signal
        if signal is None:
            return
        signal.unsubscribe(self)
        self._reconcile_layout_signal = None
        self.call_after_refresh(self._run_scheduled_reconcile)

    def _reconcile(self) -> None:
        """Apply one equality-guarded snapshot of laid-out content geometry."""

        if not self.display or any(
            isinstance(ancestor, Widget) and not ancestor.display
            for ancestor in self.ancestors
        ):
            # A hidden same-instance section has no honest geometry to measure.
            # Preserve its transient offset; ``Show`` schedules the real snapshot.
            return

        if self._native_scroll_owner is not None:
            self._reconcile_native()
            return

        try:
            viewport = self.query_one(f"#{self.viewport_id}", VerticalScroll)
            hint = self.query_one(f"#{self.hint_id}", Static)
        except NoMatches:
            # During a recompose there may be a refresh where one part is absent.
            # Disable the retained parts without inventing geometry; the next owner,
            # mount, show, or resize request retries from a complete layout.
            self._fail_closed()
            return

        desired = self._measure_content_lines(viewport)
        limit = self.max_content_lines
        if self._allocation is not None:
            limit = min(limit, self._allocation)
        target_height = min(desired, limit)

        if self._desired_content_lines != desired:
            self._desired_content_lines = desired

        current_height = viewport.content_region.height
        if current_height != target_height:
            will_overflow = desired > target_height > 0
            viewport.remove_class(*(name for name in viewport.classes if name.startswith("h-")))
            # ds-runtime: Measured available viewport and rendered content rows determine the bounded section height.
            viewport.set_styles(height=target_height)
            viewport.scroll_y = min(
                viewport.scroll_y,
                max(0, desired - target_height),
            )
            self._set_viewport_focusable(
                viewport,
                focusable=will_overflow,
                recover_owned_focus=not will_overflow,
            )
            self._has_overflow = False
            self._set_hint_layout(hint, visible=False)
            self._wait_for_reconcile_layout()
            return

        max_scroll_y = max(0, viewport.max_scroll_y)
        if viewport.scroll_y > max_scroll_y:
            viewport.scroll_y = max_scroll_y

        has_overflow = desired > current_height > 0 and max_scroll_y > 0
        self._set_viewport_focusable(
            viewport,
            focusable=has_overflow,
            recover_owned_focus=not has_overflow,
        )
        self._has_overflow = has_overflow
        self._set_hint_layout(hint, visible=has_overflow)
        if self._retained_scroll_y is not None:
            viewport.scroll_to(
                y=min(self._retained_scroll_y, float(max_scroll_y)),
                animate=False,
                immediate=True,
            )
            self._retained_scroll_y = None
        self._recover_removed_focus_target()
        self._update_hint()

    def _reconcile_native(self) -> None:
        """Size fixed chrome plus one direct native ScrollView without wrapping it."""

        viewport = self._native_scroll_owner
        if viewport is None or not viewport.is_mounted or not self._hint.is_mounted:
            self._fail_closed()
            return

        fixed_lines = sum(
            child.virtual_region_with_margin.height
            for child in self._native_content
            if child.is_mounted and child.display
        )
        virtual_lines = max(0, viewport.virtual_size.height)
        desired = fixed_lines + virtual_lines
        limit = self.max_content_lines
        if self._allocation is not None:
            limit = min(limit, self._allocation)
        tree_available = max(0, limit - fixed_lines)
        target_height = min(virtual_lines, tree_available)

        self._desired_content_lines = desired
        if viewport.content_region.height != target_height:
            viewport.remove_class(*(name for name in viewport.classes if name.startswith("h-")))
            # ds-runtime: Measured available viewport and rendered content rows determine the bounded section height.
            viewport.set_styles(height=target_height)
            self.remove_class(*(name for name in self.classes if name.startswith("h-")))
            # ds-runtime: Measured available viewport and rendered content rows determine the bounded section height.
            self.set_styles(height=fixed_lines + target_height)
            viewport.scroll_y = min(
                viewport.scroll_y,
                max(0, virtual_lines - target_height),
            )
            self._has_overflow = False
            self._set_hint_layout(self._hint, visible=False)
            self._wait_for_reconcile_layout()
            return

        max_scroll_y = max(0, viewport.max_scroll_y)
        if viewport.scroll_y > max_scroll_y:
            viewport.scroll_y = max_scroll_y
        has_overflow = virtual_lines > target_height > 0 and max_scroll_y > 0
        self._has_overflow = has_overflow
        self._set_hint_layout(self._hint, visible=has_overflow)
        if self._retained_scroll_y is not None:
            viewport.scroll_to(
                y=min(self._retained_scroll_y, float(max_scroll_y)),
                animate=False,
                immediate=True,
            )
            self._retained_scroll_y = None
        native_height = fixed_lines + target_height + int(has_overflow)
        if self.region.height != native_height:
            self.remove_class(*(name for name in self.classes if name.startswith("h-")))
            # ds-runtime: Measured available viewport and rendered content rows determine the bounded section height.
            self.set_styles(height=native_height)
            self._wait_for_reconcile_layout()
        self._recover_removed_focus_target()
        self._update_hint()

    @staticmethod
    def _measure_content_lines(viewport: VerticalScroll) -> int:
        """Return the uncapped bottom edge of laid-out visible children."""

        return max(
            (
                child.virtual_region_with_margin.bottom
                for child in viewport.children
                if child.display
            ),
            default=0,
        )

    def _recover_removed_focus_target(self) -> None:
        target = self._focused_descendant
        if target is None:
            return
        if target.is_mounted and self._viewport in target.ancestors:
            focused = self.app.focused
            if focused is not target and (
                focused is None or self._viewport not in focused.ancestors
            ):
                self._focused_descendant = None
            return

        self._focused_descendant = None
        focused = self.app.focused
        if self._is_valid_outside_focus(focused):
            self._focus_recovery_notified = False
            return
        self._notify_focus_recovery()

    def _set_viewport_focusable(
        self,
        viewport: VerticalScroll,
        *,
        focusable: bool,
        recover_owned_focus: bool,
    ) -> None:
        was_focusable = viewport.can_focus
        if was_focusable is not focusable:
            viewport.can_focus = focusable
        if focusable and not was_focusable:
            # Becoming a scroll owner again starts a fresh focus lifecycle.
            self._focus_recovery_notified = False
        if (
            recover_owned_focus
            and was_focusable
            and not focusable
            and self.app.focused is viewport
        ):
            # One owner callback covers the whole invalidated focus incident.
            # Textual may move a removed descendant to this viewport before the
            # geometry pass; clearing the stale target prevents a second callback.
            self._focused_descendant = None
            self._notify_focus_recovery()

    def _owns_widget(self, widget: Widget) -> bool:
        return widget is self._viewport or self._viewport in widget.ancestors

    def _is_valid_outside_focus(self, widget: Widget | None) -> bool:
        return bool(
            widget is not None
            and not self._owns_widget(widget)
            and widget.is_mounted
            and widget.focusable
            and widget.display
            and all(
                not isinstance(ancestor, Widget) or ancestor.display
                for ancestor in widget.ancestors
            )
        )

    def _notify_focus_recovery(self) -> None:
        callback = self._on_focus_recovery
        if callback is None or self._focus_recovery_notified:
            return
        self._focus_recovery_notified = True
        callback()

    def _acknowledge_focus_recovery(self, target: Widget | None) -> None:
        """Acknowledge owner recovery so this observer cannot signal it again."""

        self._focused_descendant = (
            target
            if target is not None
            and (target is self._viewport or self._viewport in target.ancestors)
            else None
        )
        self._focus_recovery_notified = True

    def _fail_closed(self) -> None:
        self._has_overflow = False
        if self._native_scroll_owner is None:
            self._viewport.can_focus = False
        self._set_hint_layout(self._hint, visible=False)

    def _set_hint_layout(self, hint: Static, *, visible: bool) -> None:
        if hint.display is not visible:
            hint.display = visible
        if not visible:
            self._set_hint_text("")

    def _update_hint(self) -> None:
        if not self._has_overflow or not self._hint.display:
            self._set_hint_text("")
            return
        has_more_below = (
            self._viewport.max_scroll_y > 0
            and self._viewport.scroll_y < self._viewport.max_scroll_y
        )
        self._set_hint_text(LOCAL_SCROLL_HINT if has_more_below else "")

    def _set_hint_text(self, text: str) -> None:
        if text == self._hint_text:
            return
        self._hint_text = text
        self._hint.update(text)


__all__ = [
    "BoundedSectionViewport",
    "ConsoleBoundedSection",
    "LOCAL_SCROLL_HINT",
    "MAX_SECTION_CONTENT_LINES",
    "OwnScreenRefresh",
    "layout_follows_refresh",
]
