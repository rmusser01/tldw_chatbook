"""Shared Textual Workbench widgets."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from typing import Any

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.message import Message
from textual.message_pump import NoActiveAppError
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.UI.Workbench.workbench_state import (
    RecoveryState,
    WorkbenchAction,
    WorkbenchHeaderState,
    WorkbenchMode,
    WorkbenchPaneState,
    WorkbenchState,
    WorkbenchStatus,
    normalize_workbench_id,
)


#: Marker for "no state has been pushed into this widget yet" (task-15452).
#: A dedicated sentinel rather than ``None`` because ``RecoveryCallout``
#: legitimately syncs ``None``, and rather than comparing against
#: ``self.state`` because every ``on_mount`` self-syncs the constructor
#: state and must still apply the status/density classes ``compose`` never
#: sets.
_UNSYNCED: Any = object()


def _safe_id(value: str) -> str:
    """Return a Textual-safe ID segment for state-owned identifiers."""
    return normalize_workbench_id(value)


def _status_label(status: WorkbenchStatus) -> str:
    """Return readable status copy."""
    return status.replace("_", " ").title()


def _record_mount_churn(
    widget: Widget,
    scope: str,
    *,
    mounted: int = 0,
    removed: int = 0,
) -> None:
    """Best-effort mount churn hook used by responsiveness instrumentation."""
    try:
        monitor = getattr(widget.app, "ui_responsiveness_monitor", None)
        if monitor is not None:
            monitor.record_mounts(scope, mounted=mounted, removed=removed)
    except Exception:
        return


_STATUS_NAMES = ("ready", "running", "blocked", "error", "paused", "empty", "loading")


def _sync_status_classes(widget: Widget, status: WorkbenchStatus) -> None:
    """Apply one status class while clearing the rest, restyling ``widget`` once.

    TASK-36571 (measured live 2026-10-30): a Console run start flips the
    Workbench header from ``ready`` to ``running``. Removing one class and
    adding the other restyled the header's whole subtree twice, speech
    controls included: 4.4 ms of the send window's first projection. No rule
    styles a descendant from a status class (every rule keys the node that
    carries it), and the status rules set only ``border-title-color``, which
    the node paints itself, never a colour, background or text style its
    children read from it (``Tests/UI/test_console_projection_restyles.py``
    scans every loaded and built sheet for both), so the flip restyles that
    node alone, once.
    """
    wanted = {f"status-{name}": name == status for name in _STATUS_NAMES}
    if all(widget.has_class(name) == on for name, on in wanted.items()):
        return
    widget.update_classes(wanted, update=False)
    try:
        widget.app.stylesheet.update_nodes([widget], animate=True)
    except NoActiveAppError:
        pass


def _sync_density_classes(widget: Widget, density: str) -> None:
    """Apply one density class while clearing the rest, in one restyle.

    Rules key descendants on these classes, so the restyle keeps the subtree.
    """
    widget.update_classes(
        {"density-normal": density == "normal", "density-compact": density == "compact"}
    )


def _state_children_in_desired_order(
    widget: Widget,
    desired_order: dict[str, int],
    attribute_name: str,
) -> bool:
    """Return True when the children already sit in the desired order.

    ``sort_children`` is never free, even when it reorders nothing
    (task-15452): ``NodeList._sort`` calls ``NodeList.updated``, which bumps
    the update counter on this widget *and* on every ancestor up to the
    screen -- and the screen's counter is part of the ``query_one`` LRU
    cache key, so one no-op sort invalidates every cached ``#id`` lookup on
    the largest tree in the app. It then calls ``refresh(layout=True)`` on
    top of that.

    Python's sort is stable, so the sort changes nothing exactly when the
    child key sequence is already non-decreasing. Children queued for
    removal are still in ``children`` at schedule time and key to
    ``len(desired_order)``; dropping elements from a sequence can never
    CREATE an inversion, so an "already ordered" verdict taken while they
    are still present stays correct once they are pruned.

    Args:
        widget: Container whose children are state-owned.
        desired_order: Map of state ID to its index in the new state.
        attribute_name: Child attribute carrying the state ID.

    Returns:
        True when sorting would leave the child order unchanged.
    """
    missing = len(desired_order)
    previous = -1
    for child in widget.children:
        index = desired_order.get(getattr(child, attribute_name, ""), missing)
        if index < previous:
            return False
        previous = index
    return True


def _sort_state_children(
    widget: Widget,
    desired_order: dict[str, int],
    attribute_name: str,
) -> None:
    """Sort state-owned children to match the latest Workbench state order."""
    if _state_children_in_desired_order(widget, desired_order, attribute_name):
        return
    widget.sort_children(
        key=lambda child: desired_order.get(
            getattr(child, attribute_name, ""),
            len(desired_order),
        )
    )


def _cannot_mount_new_children(
    container: Widget, desired_ids: Iterable[str], id_attr: str
) -> bool:
    """Return True when a sync would have to mount into a detached container.

    TASK-48180: once the app starts exiting, Textual's ``is_attached`` is
    False for every node, and ``mount`` raises MountError for a node that is
    not attached and not being pruned; a container that was never mounted
    raises too. That error ended a Console sync worker still running at
    shutdown. A sync that would mount must then change nothing and must not
    record its state as pushed, so a later sync on a live strip still does
    the work.

    Args:
        container: The widget whose children the sync would mount.
        desired_ids: The ids of the children the sync wants present.
        id_attr: The child attribute that carries each child's id.

    Returns:
        True when at least one desired id has no child yet and the container
        is not attached. Attachment is read only then, so a test double
        without ``is_attached`` works whenever nothing new would mount.
    """
    existing = {getattr(child, id_attr, "") for child in container.children}
    return (
        any(item not in existing for item in desired_ids) and not container.is_attached
    )


def _schedule_sort_state_children(
    widget: Widget,
    desired_order: dict[str, int],
    attribute_name: str,
) -> None:
    """Sort after queued mount/remove operations settle for this message.

    Skipped outright when the order already matches: the deferred callback
    would find nothing to do, and even scheduling it costs a message per
    sync. Re-checked inside ``_sort_state_children`` because mounts and
    removals queued by other code can still land in the gap.
    """
    if _state_children_in_desired_order(widget, desired_order, attribute_name):
        return
    widget.call_next(_sort_state_children, widget, desired_order, attribute_name)


class WorkbenchActionRequested(Message):
    """Posted when a Workbench command button is pressed."""

    def __init__(self, action_id: str) -> None:
        super().__init__()
        self.action_id = action_id


class DestinationHeader(Vertical):
    """Stable destination title, subtitle, and status header."""

    # Height guard for harness apps that do not load the app CSS bundle: the
    # design-system `.workbench-header` rules (height auto, border, padding)
    # always win over this when the bundle is present.
    BUNDLED_CSS = """
    DestinationHeader {
        height: auto;
    }
    """

    #: Last header state actually pushed into the child widgets. A CLASS
    #: attribute default so `__new__`-built doubles never miss it.
    _synced_state: Any = _UNSYNCED

    def __init__(
        self,
        state: WorkbenchHeaderState,
        *,
        before_status: Widget | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize a destination header.

        Args:
            state: Header title, subtitle, and status state.
            before_status: Optional fixed widget rendered immediately before status.
            **kwargs: Additional Textual widget arguments.
        """
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=f"workbench-header ds-destination-header {classes}".strip(),
            **kwargs,
        )
        self.state = state
        self.before_status = before_status

    def compose(self) -> ComposeResult:
        yield Static(
            self.state.title,
            id="workbench-header-title",
            classes="workbench-header-title",
        )
        yield Static(
            self.state.subtitle,
            id="workbench-header-subtitle",
            classes="workbench-header-subtitle",
        )
        if self.before_status is not None:
            yield self.before_status
        yield Static(
            self._chip_text(),
            id="workbench-header-status",
            classes="workbench-header-status ds-status-badge",
        )

    def _chip_text(self) -> str:
        """Return the status chip text: verbatim label when provided."""
        return self.state.status_label or _status_label(self.state.status)

    def on_mount(self) -> None:
        self.sync_state(self.state)

    def sync_state(self, state: WorkbenchHeaderState) -> None:
        """Refresh header copy and state classes without remounting.

        A no-op once the same state has already been pushed (task-15452):
        `Static.update` has no equality check of its own, so an ungated
        re-push invalidates layout for three Statics per call -- and the
        Console runs this on every printable keystroke.

        Safe before the ``compose()`` children exist (TASK-1214): the state is
        held, ``compose()`` builds the Statics from it, and ``on_mount`` syncs
        again. Textual registers the header before its own ``Compose`` runs,
        and a header pruned (or an app closing) in that gap gets no children
        at all yet still runs ``on_mount``.
        """
        self.state = state
        synced = self._synced_state
        if state == synced:
            return
        # TASK-36012: and per Static -- a Console send changes the status and
        # subtitle, never the title, so the title keeps its layout.
        updates: list[tuple[str, str]] = []
        for widget_id, read in (
            ("#workbench-header-title", lambda s: s.title),
            ("#workbench-header-subtitle", lambda s: s.subtitle),
            (
                "#workbench-header-status",
                lambda s: s.status_label or _status_label(s.status),
            ),
        ):
            copy = read(state)
            if synced is _UNSYNCED or copy != read(synced):
                updates.append((widget_id, copy))
        try:
            targets = [(self.query_one(i, Static), copy) for i, copy in updates]
        except NoMatches:
            # Not composed (yet, or ever): leave _synced_state as it is so
            # the on_mount sync applies the copy and the classes.
            return
        for widget, copy in targets:
            widget.update(copy)
        self.set_class(not state.subtitle, "has-empty-subtitle")
        _sync_status_classes(self, state.status)
        _sync_density_classes(self, state.density)
        self._synced_state = state


def _whole_text(value: Hashable, width: int) -> str:
    """``FittedText``'s default fit: the value's text, whatever the width."""
    return str(value)


class FittedText(Widget):
    """One line of literal text, refitted to the widget's own width on every render.

    For a slot whose text must shorten in a controlled way as space changes:
    ``fit(value, width)`` decides what survives in ``width`` cells, so the
    caller keeps what matters and ends a cut with its own resolved ellipsis.
    CSS ``text-overflow: ellipsis`` cannot do either (it always paints a
    literal ``…``, even in ASCII glyph mode). The text is never parsed as
    markup, so an untrusted name renders literally, and ``set_value``
    repaints only on a change (task-15452: ``Static.update`` has no
    equality check of its own). Declares no CSS: every rule belongs to the
    owning destination's sheet.
    """

    def __init__(
        self,
        value: Hashable = "",
        fit: Callable[[Any, int], str] | None = None,
        *,
        hide_when_empty: bool = False,
        **kwargs: Any,
    ) -> None:
        """Build the label.

        Args:
            value: What to show; handed to ``fit`` with the current width.
            fit: ``(value, width) -> text``. Defaults to the whole value.
            hide_when_empty: Hide the widget while ``value`` is falsy (a chip
                that should take no space when it has nothing to say).
            **kwargs: Forwarded to ``Widget`` (``id``, ``classes``, ...).
        """
        super().__init__(**kwargs)
        self._value: Hashable = value
        self._fit: Callable[[Any, int], str] = fit or _whole_text
        self._hide_when_empty = hide_when_empty
        if hide_when_empty:
            self.display = bool(value)

    @property
    def value(self) -> Hashable:
        """The value currently shown."""
        return self._value

    @property
    def fitted_text(self) -> str:
        """The text exactly as it paints at the current content width."""
        return self._fit(self._value, self.content_size.width)

    def set_value(self, value: Hashable) -> None:
        """Show ``value``; does nothing when it is already shown.

        Args:
            value: The new value.
        """
        if value == self._value:
            return
        self._value = value
        if self._hide_when_empty:
            self.display = bool(value)
        self.refresh(layout=True)

    def render(self) -> Content:
        """Fit the value to the current content width, as literal text.

        Returns:
            Content: The fitted text with no markup parsing.
        """
        return Content(self.fitted_text)


class CommandStrip(Horizontal):
    """Stable strip for visible Workbench actions."""

    #: Last action tuple actually pushed into the buttons (task-15452).
    _synced_actions: Any = _UNSYNCED

    def __init__(
        self,
        actions: Iterable[WorkbenchAction] = (),
        **kwargs: Any,
    ) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=f"workbench-command-strip ds-toolbar {classes}".strip(),
            **kwargs,
        )
        self.actions = tuple(actions)
        self._button_ids_by_action_id: dict[str, str] = {}

    @staticmethod
    def _button_id(action: WorkbenchAction) -> str:
        return f"workbench-action-{_safe_id(action.id)}"

    def _build_button(self, action: WorkbenchAction) -> Button:
        button = Button(
            action.label,
            id=self._button_id(action),
            classes=action.css_classes,
            disabled=action.disabled,
            compact=True,
        )
        button.tooltip = action.tooltip
        setattr(button, "_workbench_action_id", action.id)
        self._button_ids_by_action_id[action.id] = button.id or ""
        return button

    def _sync_button(self, button: Button, action: WorkbenchAction) -> None:
        button.label = action.label
        button.disabled = action.disabled
        button.tooltip = action.tooltip
        setattr(button, "_workbench_action_id", action.id)
        # TASK-36571: one restyle for the three classes, not one per change.
        button.update_classes(
            {
                "is-primary": action.primary,
                "is-disabled": action.disabled,
                "workbench-action": True,
            }
        )

    def compose(self) -> ComposeResult:
        for action in self.actions:
            yield self._build_button(action)

    def sync_actions(self, actions: Iterable[WorkbenchAction]) -> None:
        """Refresh action buttons while preserving the strip widget.

        A no-op once the same actions have already been pushed (task-15452).
        `WorkbenchAction` is a frozen dataclass, so tuple equality covers
        every attribute the button sync writes -- label, disabled, tooltip,
        primary -- and the button IDs are derived from the same IDs, so the
        `_button_ids_by_action_id` map is already correct too. Also a no-op,
        with nothing recorded as pushed, when a new button would have to
        mount into a detached strip (TASK-48180).
        """
        actions = tuple(actions)
        self.actions = actions
        if actions == self._synced_actions:
            return
        if _cannot_mount_new_children(
            self, (action.id for action in actions), "_workbench_action_id"
        ):
            return
        actions_by_id = {action.id: action for action in actions}
        desired_button_ids = {action.id: self._button_id(action) for action in actions}
        mounted = 0
        removed = 0

        for child in list(self.children):
            action_id = getattr(child, "_workbench_action_id", "")
            if not action_id or action_id not in actions_by_id:
                child.remove()
                removed += 1
                continue
            if isinstance(child, Button):
                self._sync_button(child, actions_by_id[action_id])

        existing_action_ids = {
            getattr(child, "_workbench_action_id", "") for child in self.children
        }
        new_buttons = tuple(
            self._build_button(action)
            for action in actions
            if action.id not in existing_action_ids
        )
        if new_buttons:
            self.mount(*new_buttons)
            mounted += len(new_buttons)
        desired_order = {action.id: index for index, action in enumerate(actions)}
        _schedule_sort_state_children(
            self,
            desired_order,
            "_workbench_action_id",
        )

        self._button_ids_by_action_id = {
            action_id: button_id for action_id, button_id in desired_button_ids.items()
        }
        self._synced_actions = actions
        if mounted or removed:
            _record_mount_churn(
                self,
                "workbench-actions",
                mounted=mounted,
                removed=removed,
            )

    @on(Button.Pressed, ".workbench-action")
    def on_workbench_button_pressed(self, event: Button.Pressed) -> None:
        """Route action button presses as stable typed Workbench messages."""
        action_id = getattr(event.button, "_workbench_action_id", "")
        if not action_id:
            return
        event.stop()
        self.post_message(WorkbenchActionRequested(action_id))


class ModeStrip(Horizontal):
    """Stable strip for Workbench mode chips."""

    #: Last mode tuple actually pushed into the chips (task-15452).
    _synced_modes: Any = _UNSYNCED

    def __init__(
        self,
        modes: Iterable[WorkbenchMode] = (),
        **kwargs: Any,
    ) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=f"workbench-mode-strip {classes}".strip(),
            **kwargs,
        )
        self.modes = tuple(modes)

    @staticmethod
    def _mode_id(mode: WorkbenchMode) -> str:
        return f"workbench-mode-{_safe_id(mode.id)}"

    def _build_mode(self, mode: WorkbenchMode) -> Static:
        # TASK-33002.19: labels carry user text (a provider id, an endpoint's
        # name), so markup is off; `update` in `_sync_mode_label` follows it.
        label = Static(
            mode.label,
            id=self._mode_id(mode),
            classes=mode.css_classes,
            markup=False,
        )
        setattr(label, "_workbench_mode_id", mode.id)
        return label

    def _sync_mode_label(self, label: Static, mode: WorkbenchMode) -> None:
        # TASK-40608 (measured 2026-11-23): a run changes one mode's status or
        # active flag, and every chip was then handed the label it already
        # showed. ``Static.update`` asks for a whole-screen layout each time:
        # 28-42 requests a Console turn. Only new copy is written.
        if type(label.content) is not str or label.content != mode.label:
            label.update(mode.label)
        setattr(label, "_workbench_mode_id", mode.id)
        label.set_class(True, "workbench-mode")
        label.set_class(mode.active, "is-active")
        _sync_status_classes(label, mode.status)

    def compose(self) -> ComposeResult:
        for mode in self.modes:
            yield self._build_mode(mode)

    def sync_modes(self, modes: Iterable[WorkbenchMode]) -> None:
        """Refresh mode labels without remounting unchanged mode IDs.

        A no-op once the same modes have already been pushed (task-15452):
        `WorkbenchMode` is frozen, so tuple equality covers label, active
        and status -- everything `_sync_mode_label` writes. Also a no-op,
        with nothing recorded as pushed, when a new chip would have to mount
        into a detached strip (TASK-48180).
        """
        modes = tuple(modes)
        self.modes = modes
        if modes == self._synced_modes:
            return
        if _cannot_mount_new_children(
            self, (mode.id for mode in modes), "_workbench_mode_id"
        ):
            return
        modes_by_id = {mode.id: mode for mode in modes}
        mounted = 0
        removed = 0

        for child in list(self.children):
            mode_id = getattr(child, "_workbench_mode_id", "")
            if not mode_id or mode_id not in modes_by_id:
                child.remove()
                removed += 1
                continue
            if isinstance(child, Static):
                self._sync_mode_label(child, modes_by_id[mode_id])

        existing_mode_ids = {
            getattr(child, "_workbench_mode_id", "") for child in self.children
        }
        new_modes = tuple(
            self._build_mode(mode) for mode in modes if mode.id not in existing_mode_ids
        )
        if new_modes:
            self.mount(*new_modes)
            mounted += len(new_modes)
        _schedule_sort_state_children(
            self,
            {mode.id: index for index, mode in enumerate(modes)},
            "_workbench_mode_id",
        )
        self._synced_modes = modes

        if mounted or removed:
            _record_mount_churn(
                self,
                "workbench-modes",
                mounted=mounted,
                removed=removed,
            )


class RecoveryCallout(Vertical):
    """Visible recovery copy with an optional action."""

    #: Last recovery state actually pushed into the children (task-15452).
    #: `None` is a real state here, hence the sentinel default.
    _synced_state: Any = _UNSYNCED

    def __init__(
        self,
        state: RecoveryState | None = None,
        **kwargs: Any,
    ) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=(
                f"workbench-recovery workbench-recovery-callout "
                f"ds-recovery-callout {classes}"
            ).strip(),
            **kwargs,
        )
        self.state = state
        self._plain_text = ""

    @property
    def renderable(self) -> Text:
        """Plain recovery text for tests and accessibility-oriented checks."""
        return Text(self._plain_text)

    def compose(self) -> ComposeResult:
        yield Static(
            "", id="workbench-recovery-title", classes="workbench-recovery-title"
        )
        yield Static(
            "", id="workbench-recovery-body", classes="workbench-recovery-body"
        )
        yield Button(
            "",
            id="workbench-recovery-action",
            classes="workbench-recovery-action workbench-action",
            compact=True,
        )

    def on_mount(self) -> None:
        self.sync_state(self.state)

    def sync_state(self, state: RecoveryState | None) -> None:
        """Refresh recovery copy, visibility, and action state.

        A no-op once the same state has already been pushed (task-15452).
        Safe before the ``compose()`` children exist, like
        ``DestinationHeader.sync_state`` (TASK-1214): the state is held and
        the ``on_mount`` sync applies it.
        """
        self.state = state
        if state == self._synced_state:
            return
        try:
            title_static = self.query_one("#workbench-recovery-title", Static)
            body_static = self.query_one("#workbench-recovery-body", Static)
            action_button = self.query_one("#workbench-recovery-action", Button)
        except NoMatches:
            # Not composed (yet, or ever): leave _synced_state as it is.
            return
        visible = bool(state and state.visible)
        self.set_class(not visible, "is-hidden")
        self.display = visible
        title = state.title if state else ""
        body = state.body if state else ""
        self._plain_text = "\n".join(part for part in (title, body) if part)
        title_static.update(title)
        body_static.update(body)

        action = state.action if state else None
        action_button.display = bool(action)
        action_button.disabled = bool(action.disabled) if action else True
        action_button.label = action.label if action else ""
        action_button.tooltip = action.tooltip if action else ""
        setattr(action_button, "_workbench_action_id", action.id if action else "")
        action_button.set_class(bool(action and action.primary), "is-primary")
        action_button.set_class(bool(action and action.disabled), "is-disabled")
        action_button.set_class(True, "workbench-action")
        self._synced_state = state

    @on(Button.Pressed, "#workbench-recovery-action")
    def on_recovery_action_pressed(self, event: Button.Pressed) -> None:
        """Emit the recovery action ID when the visible action is pressed."""
        action_id = getattr(event.button, "_workbench_action_id", "")
        if not action_id:
            return
        event.stop()
        self.post_message(WorkbenchActionRequested(action_id))


class WorkbenchPane(Vertical):
    """Stable titled pane frame for Workbench destinations."""

    def __init__(
        self,
        state: WorkbenchPaneState,
        content: Widget | Iterable[Widget] | None = None,
        **kwargs: Any,
    ) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=f"workbench-pane ds-panel {classes}".strip(),
            **kwargs,
        )
        self.state = state
        self.content = content
        setattr(self, "_workbench_pane_id", state.id)

    def compose(self) -> ComposeResult:
        yield Static(
            "",
            id=f"{self.id}-title" if self.id else None,
            classes="workbench-pane-title",
        )
        yield Static(
            "",
            id=f"{self.id}-status" if self.id else None,
            classes="workbench-pane-status ds-status-badge",
        )
        content = self.content
        if isinstance(content, Widget):
            yield content
        elif content is not None:
            yield from content

    def on_mount(self) -> None:
        self.sync_state(self.state)

    def sync_state(self, state: WorkbenchPaneState) -> None:
        """Refresh pane copy and collapsed/status classes."""
        self.state = state
        setattr(self, "_workbench_pane_id", state.id)
        title = self.query_one(".workbench-pane-title", Static)
        status = self.query_one(".workbench-pane-status", Static)
        title.update(state.title)
        status.update(_status_label(state.status))
        self.set_class(state.collapsed, "is-collapsed")
        _sync_status_classes(self, state.status)


class StateBlock(Vertical):
    """Small stable block for route, density, and status instrumentation copy."""

    def __init__(
        self,
        state: WorkbenchState,
        **kwargs: Any,
    ) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=f"workbench-state-block {classes}".strip(),
            **kwargs,
        )
        self.state = state

    def compose(self) -> ComposeResult:
        yield Static("", id="workbench-state-route", classes="workbench-state-route")
        yield Static(
            "", id="workbench-state-density", classes="workbench-state-density"
        )

    def on_mount(self) -> None:
        self.sync_state(self.state)

    def sync_state(self, state: WorkbenchState) -> None:
        """Refresh state-block copy and classes."""
        self.state = state
        self.query_one("#workbench-state-route", Static).update(state.route_id)
        self.query_one("#workbench-state-density", Static).update(state.density)
        _sync_density_classes(self, state.density)


class WorkbenchFrame(Vertical):
    """Shared stable frame for Workbench destinations."""

    def __init__(
        self,
        state: WorkbenchState,
        **kwargs: Any,
    ) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(
            classes=f"workbench-frame {classes}".strip(),
            **kwargs,
        )
        self.state = state
        self._route_class: str | None = None

    def compose(self) -> ComposeResult:
        yield DestinationHeader(self.state.header, id="workbench-header")
        yield ModeStrip(self.state.modes, id="workbench-mode-strip")
        yield CommandStrip(self.state.actions, id="workbench-command-strip")
        yield RecoveryCallout(self.state.recovery, id="workbench-recovery")
        yield Vertical(id="workbench-pane-region", classes="workbench-pane-region")
        yield StateBlock(self.state, id="workbench-state-block")

    def on_mount(self) -> None:
        self.sync_state(self.state)

    def _sync_panes(self, panes: tuple[WorkbenchPaneState, ...]) -> None:
        region = self.query_one("#workbench-pane-region", Vertical)
        if _cannot_mount_new_children(
            region, (pane.id for pane in panes), "_workbench_pane_id"
        ):
            return
        panes_by_id = {pane.id: pane for pane in panes}
        mounted = 0
        removed = 0

        for child in list(region.children):
            pane_id = getattr(child, "_workbench_pane_id", "")
            if not pane_id or pane_id not in panes_by_id:
                child.remove()
                removed += 1
                continue
            if isinstance(child, WorkbenchPane):
                child.sync_state(panes_by_id[pane_id])

        existing_pane_ids = {
            getattr(child, "_workbench_pane_id", "") for child in region.children
        }
        new_panes = tuple(
            WorkbenchPane(
                pane,
                id=f"workbench-pane-{_safe_id(pane.id)}",
            )
            for pane in panes
            if pane.id not in existing_pane_ids
        )
        if new_panes:
            region.mount(*new_panes)
            mounted += len(new_panes)
        _schedule_sort_state_children(
            region,
            {pane.id: index for index, pane in enumerate(panes)},
            "_workbench_pane_id",
        )

        if mounted or removed:
            _record_mount_churn(
                self,
                "workbench-panes",
                mounted=mounted,
                removed=removed,
            )

    def sync_state(self, state: WorkbenchState) -> None:
        """Refresh the Workbench frame from a new immutable state snapshot."""
        self.state = state
        self.query_one("#workbench-header", DestinationHeader).sync_state(state.header)
        self.query_one("#workbench-mode-strip", ModeStrip).sync_modes(state.modes)
        self.query_one("#workbench-command-strip", CommandStrip).sync_actions(
            state.actions
        )
        self.query_one("#workbench-recovery", RecoveryCallout).sync_state(
            state.recovery
        )
        self._sync_panes(state.panes)
        self.query_one("#workbench-state-block", StateBlock).sync_state(state)
        _sync_density_classes(self, state.density)
        next_route_class = (
            f"route-{_safe_id(state.route_id)}" if state.route_id else None
        )
        if self._route_class and self._route_class != next_route_class:
            self.remove_class(self._route_class)
        if next_route_class:
            self.add_class(next_route_class)
        self._route_class = next_route_class
        _sync_status_classes(self, state.header.status)

    def get_direct_child_ids(self) -> tuple[str | None, ...]:
        """Return direct child IDs for stability tests and diagnostics."""
        return tuple(child.id for child in self.children)
