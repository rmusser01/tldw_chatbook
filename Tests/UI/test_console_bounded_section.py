"""Geometry and interaction contracts for the shared Console bounded body."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.Widgets.Console.console_bounded_section import (
    BoundedSectionViewport,
    ConsoleBoundedSection,
    _updates_held,
)
from tldw_chatbook.Widgets.Console.console_workspace_tree import ConsoleWorkspaceTree

from .test_console_workspace_tree import _workspace


LOCAL_HINT = "▼ more — scroll"


async def _settle(pilot: Pilot[None]) -> None:
    """Allow post-refresh reconciliation and its guarded layout pass to finish."""

    for _ in range(3):
        await pilot.pause()


def _lines(count: int) -> str:
    return "\n".join(f"line {index}" for index in range(count))


class _Harness(App[None]):
    CSS = """
    Screen {
        layout: vertical;
    }

    ConsoleBoundedSection {
        height: auto;
        min-height: 0;
    }

    .console-bounded-section-viewport {
        height: auto;
        min-height: 0;
        overflow-x: hidden;
        overflow-y: auto;
        scrollbar-size: 1 1;
    }

    .console-bounded-section-hint {
        display: none;
        height: 1;
        min-height: 1;
    }
    """

    def __init__(self, section: ConsoleBoundedSection) -> None:
        super().__init__()
        self.section = section

    def compose(self) -> ComposeResult:
        yield self.section


class _OuterScrollHarness(_Harness):
    CSS = (
        _Harness.CSS
        + """
        #outer {
            height: 6;
            overflow-y: auto;
        }
        .outer-filler {
            height: 12;
        }
        """
    )

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="outer"):
            yield self.section
            yield Static("after", classes="outer-filler")


class _FocusHarness(_Harness):
    def compose(self) -> ComposeResult:
        yield self.section
        yield Button("Outside", id="outside")


def _section(
    count: int,
    *,
    allocation: int | None = None,
    max_content_lines: int = 20,
    on_focus_recovery: Callable[[], None] | None = None,
) -> tuple[ConsoleBoundedSection, Static]:
    content = Static(_lines(count), id="content")
    content.display = count > 0
    return (
        ConsoleBoundedSection(
            content,
            section_id="run",
            allocation=allocation,
            max_content_lines=max_content_lines,
            on_focus_recovery=on_focus_recovery,
        ),
        content,
    )


def _native_section(
    node_count: int,
    *,
    fixed_lines: int = 2,
    allocation: int | None = None,
) -> tuple[ConsoleBoundedSection, ConsoleWorkspaceTree, Static]:
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace(
                "w",
                "Workspace",
                *(
                    (f"c{index}", f"Conversation {index}")
                    for index in range(node_count - 1)
                ),
            ),
        )
        if node_count
        else (),
        expanded_workspace_ids={"w"} if node_count > 1 else set(),
    )
    fixed = Static(_lines(fixed_lines), id="fixed-chrome")
    return (
        ConsoleBoundedSection(
            fixed,
            section_id="native",
            allocation=allocation,
            native_scroll_owner=tree,
        ),
        tree,
        fixed,
    )


def test_native_owner_cannot_also_be_wrapped_content() -> None:
    tree = ConsoleWorkspaceTree()
    with pytest.raises(ValueError, match="native_scroll_owner"):
        ConsoleBoundedSection(
            tree,
            section_id="invalid-native",
            native_scroll_owner=tree,
        )


@pytest.mark.asyncio
async def test_native_mode_mounts_tree_directly_without_nested_viewport() -> None:
    section, tree, fixed = _native_section(3)
    app = _Harness(section)
    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        assert tuple(section.children) == (fixed, tree, section.hint)
        assert tree.parent is section
        assert section.viewport is tree
        assert not tuple(section.query(BoundedSectionViewport))
        assert not tuple(tree.ancestors).count(BoundedSectionViewport)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("nodes", "expected_tree_height", "overflow"),
    [(1, 1, False), (8, 8, False), (25, 18, True)],
)
async def test_native_tree_gets_natural_then_capped_height_with_hint_outside(
    nodes: int,
    expected_tree_height: int,
    overflow: bool,
) -> None:
    section, tree, _fixed = _native_section(nodes)
    app = _Harness(section)
    async with app.run_test(size=(60, 40)) as pilot:
        await _settle(pilot)
        assert section.desired_content_lines == 2 + nodes
        assert tree.content_region.height == expected_tree_height
        assert section.hint.display is overflow
        assert section.hint.parent is section
        assert tree.can_focus is True
        assert section.region.height == 2 + expected_tree_height + int(overflow)


@pytest.mark.asyncio
async def test_native_tree_stays_focusable_when_nonoverflowing_and_recovers_as_owner() -> (
    None
):
    recovered: list[None] = []
    section, tree, _fixed = _native_section(1)
    section._on_focus_recovery = lambda: recovered.append(None)
    app = _FocusHarness(section)
    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        tree.focus()
        await pilot.pause()
        assert app.focused is tree
        assert tree.can_focus is True
        assert section._owns_widget(tree)

        tree.can_focus = False
        section._notify_focus_recovery()
        assert recovered == [None]


@pytest.mark.asyncio
async def test_default_mode_remains_one_bounded_viewport() -> None:
    section, _content = _section(3)
    app = _Harness(section)
    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        assert isinstance(section.viewport, BoundedSectionViewport)
        assert tuple(section.viewport.children)
        assert section.native_scroll_owner is None


@pytest.mark.asyncio
async def test_transparently_covered_section_waits_for_its_own_layout(
    monkeypatch,
) -> None:
    section, _content = _section(3)
    app = _Harness(section)
    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        owner_screen = section.screen
        cover = Screen()
        cover.styles.background = "transparent"
        await app.push_screen(cover)
        await pilot.pause()
        assert owner_screen.is_current
        assert app.screen is not owner_screen
        calls = []
        original = section._run_scheduled_reconcile

        def reconcile():
            calls.append(None)
            original()

        monkeypatch.setattr(section, "_run_scheduled_reconcile", reconcile)
        # A background screen may remain "current" without receiving new geometry.
        with monkeypatch.context() as covered:
            covered.setattr(
                owner_screen, "_refresh_layout", lambda *args, **kwargs: None
            )
            section.set_allocation(2)
            await asyncio.sleep(0.1)
            assert len(calls) <= 2
        app.pop_screen()
        await _settle(pilot)
        assert section.viewport.content_region.height == 2
        assert section._reconcile_layout_signal is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line_count", "viewport_height", "section_height", "has_overflow"),
    [
        (0, 0, 0, False),
        (1, 1, 1, False),
        (20, 20, 20, False),
        (21, 20, 21, True),
    ],
)
async def test_physical_content_line_boundaries(
    line_count: int,
    viewport_height: int,
    section_height: int,
    has_overflow: bool,
) -> None:
    section, _content = _section(line_count)
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        viewport = app.query_one(
            "#console-bounded-section-run-viewport", VerticalScroll
        )
        hint = app.query_one("#console-bounded-section-run-hint", Static)

        assert section.id == "console-bounded-section-run"
        assert section.desired_content_lines == line_count
        assert viewport.content_region.height == viewport_height
        assert section.region.height == section_height
        assert (viewport.max_scroll_y > 0) is has_overflow
        assert viewport.can_focus is has_overflow
        assert hint.can_focus is False
        assert hint.display is has_overflow
        assert hint.region.height == int(has_overflow)
        assert str(hint.render()) == (LOCAL_HINT if has_overflow else "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ceiling", "demand", "viewport_height", "hint_required"),
    [
        (15, 14, 14, False),
        (15, 15, 15, False),
        (15, 16, 15, True),
        (20, 19, 19, False),
        (20, 20, 20, False),
        (20, 21, 20, True),
        (35, 34, 34, False),
        (35, 35, 35, False),
        (35, 36, 35, True),
    ],
)
async def test_instance_ceiling_controls_physical_content_and_hint_boundary(
    ceiling: int,
    demand: int,
    viewport_height: int,
    hint_required: bool,
) -> None:
    section, _content = _section(demand, max_content_lines=ceiling)
    app = _Harness(section)

    async with app.run_test(size=(60, 50)) as pilot:
        await _settle(pilot)

        assert section.max_content_lines == ceiling
        assert section.desired_content_lines == demand
        assert section.viewport.content_region.height == viewport_height
        assert section.viewport.max_scroll_y == int(hint_required)
        assert section.hint.display is hint_required
        assert section.hint.region.height == int(hint_required)
        assert str(section.hint.render()) == (LOCAL_HINT if hint_required else "")


@pytest.mark.parametrize("invalid", [True, False, 0, -1, 1.5, "15", None])
def test_max_content_lines_rejects_non_positive_and_non_integer_values(
    invalid: object,
) -> None:
    expected_error = (
        TypeError
        if isinstance(invalid, bool) or not isinstance(invalid, int)
        else ValueError
    )
    with pytest.raises(expected_error):
        ConsoleBoundedSection(
            Static("row"),
            section_id="invalid-ceiling",
            max_content_lines=invalid,  # type: ignore[arg-type]
        )


def test_allocation_normalizes_against_the_instance_ceiling() -> None:
    section, _content = _section(40, allocation=35, max_content_lines=15)

    assert section.allocation == 15
    section.set_allocation(20)
    assert section.allocation == 15


@pytest.mark.asyncio
async def test_overflow_hint_slot_stays_mounted_and_stable_at_scroll_end() -> None:
    section, _content = _section(21)
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        viewport = section.viewport
        hint = section.hint
        assert hint in tuple(section.children)
        slot_region = hint.region
        assert str(hint.render()) == LOCAL_HINT

        viewport.scroll_end(animate=False)
        await pilot.pause()
        assert viewport.scroll_y == viewport.max_scroll_y
        assert hint.display is True
        assert hint.region == slot_region
        assert str(hint.render()) == ""

        viewport.scroll_up(animate=False)
        await pilot.pause()
        assert viewport.scroll_y < viewport.max_scroll_y
        assert hint.region == slot_region
        assert str(hint.render()) == LOCAL_HINT


@pytest.mark.asyncio
async def test_no_overflow_removes_hint_layout_and_viewport_focus_stop() -> None:
    section, _content = _section(20)
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        assert section.hint in tuple(section.children)
        assert section.hint.display is False
        assert section.hint.region.height == 0
        assert section.viewport.can_focus is False

        focusable = [
            widget
            for widget in section.query(Widget)
            if widget.can_focus and widget.display
        ]
        assert section.viewport not in focusable


@pytest.mark.asyncio
async def test_zero_allocation_hides_non_empty_body_and_hint() -> None:
    section, _content = _section(21, allocation=0)
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        assert section.desired_content_lines == 21
        assert section.viewport.content_region.height == 0
        assert section.region.height == 0
        assert section.viewport.can_focus is False
        assert section.hint.display is False
        assert section.hint.region.height == 0


@pytest.mark.asyncio
async def test_focused_descendant_is_fully_revealed() -> None:
    buttons = [Button(f"Row {index}", id=f"row-{index}") for index in range(12)]
    section = ConsoleBoundedSection(*buttons, section_id="tools", allocation=5)
    app = _Harness(section)

    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        target = app.query_one("#row-11", Button)
        target.focus()
        await pilot.pause()

        assert section.viewport.scroll_y > 0
        assert section.viewport.content_region.contains_region(target.region)


async def _press_to(
    pilot: Pilot[None], viewport: VerticalScroll, key: str, expected: float
) -> None:
    """Press a scroll key and wait for the animated scroll to rest at ``expected``.

    Textual starts a key's scroll after the next refresh. On a busy machine that
    is later than ``press`` checks for running animations, and ``pause`` never
    waits for them, so a single read can land before or during the movement.
    """

    await pilot.press(key)
    deadline = time.monotonic() + 10
    while viewport.scroll_y != expected and time.monotonic() < deadline:
        await pilot.pause(0.02)
    assert viewport.scroll_y == expected, key


@pytest.mark.asyncio
async def test_native_keyboard_scroll_actions_cover_lines_pages_and_ends() -> None:
    section, _content = _section(40, allocation=5)
    app = _Harness(section)

    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        viewport = section.viewport
        viewport.focus()
        page = viewport.scrollable_content_region.height
        end = viewport.max_scroll_y
        assert (page, end) == (5, 35)

        await _press_to(pilot, viewport, "down", 1)
        await _press_to(pilot, viewport, "pagedown", 1 + page)
        await _press_to(pilot, viewport, "end", end)
        assert str(section.hint.render()) == ""
        await _press_to(pilot, viewport, "up", end - 1)
        await _press_to(pilot, viewport, "pageup", end - 1 - page)
        await _press_to(pilot, viewport, "home", 0)


@pytest.mark.asyncio
async def test_content_and_allocation_changes_clamp_and_reconcile_state() -> None:
    recovered: list[None] = []
    button = Button("focused", id="focused")
    tail = Static(_lines(29), id="tail")
    section = ConsoleBoundedSection(
        button,
        tail,
        section_id="source-readiness",
        allocation=10,
        on_focus_recovery=lambda: recovered.append(None),
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        button.focus()
        await pilot.pause()
        section.viewport.scroll_end(animate=False)
        await pilot.pause()
        assert section.viewport.scroll_y > 0

        section.set_allocation(5)
        await pilot.pause()
        assert section.viewport.content_region.height == 5
        assert section.viewport.scroll_y <= section.viewport.max_scroll_y
        assert section.viewport.can_focus is True
        assert section.hint.display is True

        await button.remove()
        await section.recompose()
        await _settle(pilot)
        assert recovered == [None]
        assert app.focused is section.viewport

        tail.update(_lines(3))
        await section.recompose()
        await _settle(pilot)
        assert recovered == [None]
        assert section.desired_content_lines == 3
        assert section.viewport.scroll_y == 0
        assert section.viewport.can_focus is False
        assert section.hint.display is False
        outside = app.query_one("#outside", Button)
        outside.focus()
        await pilot.pause()
        assert app.focused is outside

        section.set_allocation(2)
        await pilot.pause()
        assert section.viewport.content_region.height == 2
        assert section.viewport.can_focus is True
        assert section.hint.display is True

        section.set_allocation(8)
        await pilot.pause()
        assert section.viewport.content_region.height == 3
        assert section.viewport.scroll_y == 0
        assert section.viewport.can_focus is False
        assert section.hint.display is False


@pytest.mark.asyncio
async def test_overflowing_viewport_keeps_focus_across_allocation_resize(
    monkeypatch,
) -> None:
    recovered: list[None] = []
    section, _content = _section(
        30,
        allocation=10,
        on_focus_recovery=lambda: recovered.append(None),
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        section.viewport.focus()
        await pilot.pause()
        assert app.focused is section.viewport
        assert section.viewport.can_focus is True

        focusable_states: list[bool] = []
        original_set_focusable = section._set_viewport_focusable

        def observe_focusable(viewport, *, focusable, recover_owned_focus):
            focusable_states.append(focusable)
            original_set_focusable(
                viewport,
                focusable=focusable,
                recover_owned_focus=recover_owned_focus,
            )

        monkeypatch.setattr(section, "_set_viewport_focusable", observe_focusable)
        section.set_allocation(5)
        await _settle(pilot)

        assert section.viewport.content_region.height == 5
        assert section.viewport.can_focus is True
        assert app.focused is section.viewport
        assert recovered == []
        assert focusable_states
        assert False not in focusable_states


def test_missing_callback_does_not_consume_focus_recovery_incident() -> None:
    recovered: list[None] = []
    section, _content = _section(1)

    section._notify_focus_recovery()
    section._on_focus_recovery = lambda: recovered.append(None)
    section._notify_focus_recovery()
    section._notify_focus_recovery()

    assert recovered == [None]


@pytest.mark.asyncio
async def test_focus_recovery_acknowledgement_suppresses_the_observer_second_signal() -> (
    None
):
    recovered: list[None] = []
    removed = Button("Removed", id="ack-removed")
    replacement = Button("Replacement", id="ack-replacement")
    section = ConsoleBoundedSection(
        removed,
        replacement,
        section_id="acknowledgement",
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        removed.focus()
        await pilot.pause()
        await removed.remove()
        section._on_focus_recovery = lambda: recovered.append(None)

        app.screen.set_focus(replacement)
        section._acknowledge_focus_recovery(replacement)
        section._recover_removed_focus_target()
        assert section._focused_descendant is replacement
        assert section._focus_recovery_notified is True
        assert recovered == []

        section._acknowledge_focus_recovery(None)
        section._recover_removed_focus_target()
        assert section._focused_descendant is None
        assert section._focus_recovery_notified is True
        assert recovered == []


@pytest.mark.asyncio
async def test_viewport_focus_recovers_once_when_overflow_disappears() -> None:
    recovered: list[None] = []
    content = Static(_lines(21), id="shrinking-content")
    app: _FocusHarness

    def recover_focus() -> None:
        recovered.append(None)
        app.query_one("#outside", Button).focus()

    section = ConsoleBoundedSection(
        content,
        section_id="focus-shrink",
        on_focus_recovery=recover_focus,
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        section.viewport.focus()
        await pilot.pause()
        assert app.focused is section.viewport
        assert section.viewport.can_focus is True

        content.update(_lines(3))
        section.request_reconcile()
        await _settle(pilot)
        assert recovered == [None]
        assert section.viewport.can_focus is False
        assert app.focused is app.query_one("#outside", Button)

        section.request_reconcile()
        await _settle(pilot)
        assert recovered == [None]


@pytest.mark.asyncio
async def test_viewport_loss_then_removed_descendant_notifies_once() -> None:
    recovered: list[None] = []
    focused_row = Button("Inside", id="viewport-first")
    section = ConsoleBoundedSection(
        focused_row,
        Static(_lines(20), id="viewport-first-tail"),
        section_id="viewport-first",
        allocation=5,
        on_focus_recovery=lambda: recovered.append(None),
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        focused_row.focus()
        await pilot.pause()
        await focused_row.remove()

        section._focused_descendant = focused_row
        section.viewport.can_focus = True
        app.screen.set_focus(section.viewport)
        section._set_viewport_focusable(
            section.viewport,
            focusable=False,
            recover_owned_focus=True,
        )
        section._recover_removed_focus_target()
        assert recovered == [None]


@pytest.mark.asyncio
async def test_separate_viewport_focus_loss_incidents_each_notify_once() -> None:
    recovered: list[None] = []
    section, _content = _section(
        3,
        allocation=2,
        on_focus_recovery=lambda: recovered.append(None),
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        app.screen.set_focus(section.viewport)
        section.set_allocation(3)
        await section.recompose()
        await _settle(pilot)
        assert recovered == [None]

        section.set_allocation(2)
        await section.recompose()
        await _settle(pilot)
        assert section.viewport.can_focus is True
        app.screen.set_focus(section.viewport)
        section.set_allocation(3)
        await section.recompose()
        await _settle(pilot)
        assert recovered == [None, None]


@pytest.mark.asyncio
async def test_removed_former_descendant_does_not_steal_valid_outside_focus() -> None:
    recovered: list[None] = []
    focused_row = Button("Inside", id="inside")
    section = ConsoleBoundedSection(
        focused_row,
        Static(_lines(20), id="inside-tail"),
        section_id="outside-focus",
        allocation=5,
        on_focus_recovery=lambda: recovered.append(None),
    )
    app = _FocusHarness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        focused_row.focus()
        await pilot.pause()
        assert app.focused is focused_row

        outside = app.query_one("#outside", Button)
        outside.focus()
        await pilot.pause()
        assert app.focused is outside

        await focused_row.remove()
        await section.recompose()
        await _settle(pilot)
        assert recovered == []
        assert app.focused is outside


def _wheel_down(widget: Widget) -> events.MouseScrollDown:
    return events.MouseScrollDown(widget, 0, 0, 0, 1, 0, False, False, False)


@pytest.mark.asyncio
async def test_pointer_scroll_bubbles_to_outer_owner_at_local_boundaries() -> None:
    section, _content = _section(12, allocation=3)
    app = _OuterScrollHarness(section)

    async with app.run_test(size=(60, 12)) as pilot:
        await _settle(pilot)
        outer = app.query_one("#outer", VerticalScroll)
        viewport = section.viewport

        viewport.scroll_end(animate=False)
        await pilot.pause()
        assert viewport.scroll_y == viewport.max_scroll_y
        assert outer.scroll_y == 0

        viewport.post_message(_wheel_down(viewport))
        await pilot.pause()
        assert viewport.scroll_y == viewport.max_scroll_y
        assert outer.scroll_y > 0


@pytest.mark.asyncio
async def test_non_scrollable_body_does_not_consume_pointer_scroll() -> None:
    section, _content = _section(1)
    app = _OuterScrollHarness(section)

    async with app.run_test(size=(60, 12)) as pilot:
        await _settle(pilot)
        outer = app.query_one("#outer", VerticalScroll)
        section.viewport.post_message(_wheel_down(section.viewport))
        await pilot.pause()
        assert section.viewport.scroll_y == 0
        assert outer.scroll_y > 0


@pytest.mark.asyncio
async def test_in_place_sync_and_same_instance_hide_show_preserve_offset() -> None:
    section, content = _section(30, allocation=5)
    app = _Harness(section)

    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        section.viewport.scroll_to(y=8, animate=False)
        await pilot.pause()
        assert section.viewport.scroll_y == 8

        content.update(_lines(30))
        section.request_reconcile()
        await pilot.pause()
        assert section.viewport.scroll_y == 8

        section.display = False
        section.request_reconcile()
        await _settle(pilot)
        assert section.viewport.scroll_y == 8

        section.display = True
        section.request_reconcile()
        await _settle(pilot)
        assert section.viewport.scroll_y == 8


@pytest.mark.asyncio
async def test_width_shrink_and_growth_remeasure_wrapped_physical_rows() -> None:
    content = Static("word " * 100, id="wrapped")
    section = ConsoleBoundedSection(content, section_id="wrapped")
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        wide_demand = section.desired_content_lines
        assert 0 < wide_demand <= 20
        assert section.viewport.can_focus is False

        await pilot.resize_terminal(20, 30)
        section.request_reconcile()
        await _settle(pilot)
        assert section.desired_content_lines > 20
        assert section.viewport.content_region.height == 20
        assert section.viewport.can_focus is True
        assert section.hint.display is True

        section.viewport.scroll_end(animate=False)
        await pilot.pause()
        assert section.viewport.scroll_y > 0

        await pilot.resize_terminal(60, 30)
        section.request_reconcile()
        await _settle(pilot)
        assert section.desired_content_lines == wide_demand
        assert section.viewport.scroll_y == 0
        assert section.viewport.can_focus is False
        assert section.hint.display is False


@pytest.mark.asyncio
async def test_same_instance_recompose_retains_content_and_preserves_offset() -> None:
    section, content = _section(30, allocation=5)
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        section.viewport.scroll_to(y=8, animate=False)
        await pilot.pause()
        assert section.viewport.scroll_y == 8

        root_id = section.id
        viewport_id = section.viewport.id
        hint_id = section.hint.id
        await section.recompose()
        await _settle(pilot)

        assert section.id == root_id
        assert section.viewport.id == viewport_id
        assert section.hint.id == hint_id
        assert app.query_one("#content", Static) is content
        assert len(app.query("#content")) == 1
        assert section.desired_content_lines == 30
        assert section.viewport.content_region.height == 5
        assert section.viewport.scroll_y == 8
        assert section.viewport.can_focus is True
        assert section.hint.display is True
        assert str(section.hint.render()) == LOCAL_HINT

        content.update(_lines(3))
        await section.recompose()
        await _settle(pilot)
        assert app.query_one("#content", Static) is content
        assert len(app.query("#content")) == 1
        assert section.desired_content_lines == 3
        assert section.viewport.content_region.height == 3
        assert section.viewport.scroll_y == 0
        assert section.viewport.can_focus is False
        assert section.hint.display is False

        section.set_allocation(2)
        await section.recompose()
        await _settle(pilot)
        assert section.desired_content_lines == 3
        assert section.viewport.content_region.height == 2
        assert section.viewport.scroll_y == 0
        assert section.viewport.can_focus is True
        assert section.hint.display is True

        section.set_allocation(8)
        await section.recompose()
        await _settle(pilot)
        assert section.viewport.content_region.height == 3
        assert section.viewport.can_focus is False
        assert section.hint.display is False


class _CountingSection(ConsoleBoundedSection):
    reconcile_passes = 0

    def _reconcile(self) -> None:
        self.reconcile_passes += 1
        super()._reconcile()


@pytest.mark.asyncio
async def test_reconcile_requests_coalesce_and_equality_guards_do_not_loop() -> None:
    section = _CountingSection(Static(_lines(21)), section_id="approvals")
    app = _Harness(section)

    async with app.run_test(size=(60, 30)) as pilot:
        await _settle(pilot)
        section.reconcile_passes = 0

        section.request_reconcile()
        section.request_reconcile()
        section.request_reconcile()
        await pilot.pause()
        assert section.reconcile_passes == 1

        await pilot.pause()
        await pilot.pause()
        assert section.reconcile_passes == 1


def _record_reconcile_passes(monkeypatch, section: ConsoleBoundedSection) -> list[int]:
    """Record the viewport's laid-out height at the start of every pass."""

    passes: list[int] = []
    original = section._reconcile

    def counted() -> None:
        passes.append(section.viewport.content_region.height)
        original()

    monkeypatch.setattr(section, "_reconcile", counted)
    return passes


async def _idle_turns_without_layout(turns: int = 10) -> None:
    """Let queued work run without ``pilot.pause``, which forces a screen layout.

    Each turn sleeps 20 ms: Windows' event loop clock has 15.6 ms resolution
    and runs a shorter timer at once, which would make every turn one loop
    iteration.
    """

    for _ in range(turns):
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["wrapped", "native"])
async def test_held_updates_wait_for_a_layout_instead_of_requeuing(
    monkeypatch,
    mode: str,
) -> None:
    """An unequal pass under ``App.batch_update`` waits for the next layout.

    TASK-47241: while updates are held, Textual still runs after-refresh
    callbacks at screen idle but lays nothing out, so an immediate re-queue
    repeated the same unequal pass without end (one core, 10 to 16 thousand
    passes a second in the ADR-385 spike's hidden host, 2026-12-13).
    """

    if mode == "wrapped":
        section, _content = _section(3)
        laid_out, allocation, settled = 3, 2, 2
    else:
        section, _tree, _fixed = _native_section(6)
        laid_out, allocation, settled = 6, 5, 3
    app = _Harness(section)
    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        assert section.viewport.content_region.height == laid_out
        passes = _record_reconcile_passes(monkeypatch, section)

        with app.batch_update():
            section.set_allocation(allocation)
            await _idle_turns_without_layout()
            # One pass asks for the new height; none repeats it until a layout.
            assert len(passes) == 1, f"{len(passes)} passes while updates were held"
            assert passes == [laid_out]
            assert section.viewport.content_region.height == laid_out
            assert section._reconcile_layout_signal is not None

        # Textual lays nothing out when the hold ends; the holder's refresh, or
        # here the pilot's forced screen update, is the next real layout.
        await _settle(pilot)
        assert section.viewport.content_region.height == settled
        assert section._reconcile_layout_signal is None
        assert section._reconcile_scheduled is False
        assert passes[1] == settled
        assert len(passes) <= 3


class _ScopeRecordingSection(ConsoleBoundedSection):
    """Record whether each scheduled pass that runs is scoped."""

    def __init__(self, *content: Widget, **kwargs) -> None:
        super().__init__(*content, **kwargs)
        self.scopes: list[bool] = []

    def _run_scheduled_reconcile(self) -> None:
        if self._reconcile_layout_signal is None:
            self.scopes.append(self._reconcile_scoped)
        super()._run_scheduled_reconcile()


@pytest.mark.asyncio
async def test_held_update_retry_is_full_and_absorbs_requests_until_the_layout(
    monkeypatch,
) -> None:
    """A held retry keeps the covered-screen wait's coalescing and demotion."""

    section = _ScopeRecordingSection(Static(_lines(3)), section_id="scoped")
    app = _Harness(section)
    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        passes = _record_reconcile_passes(monkeypatch, section)
        section.scopes.clear()

        with app.batch_update():
            # A scoped pass that finds its own height wrong (TASK-22203).
            section._allocation = 2
            section.request_scoped_reconcile()
            await _idle_turns_without_layout(3)
            assert passes == [3]
            assert section.scopes == [True]
            # While it waits, neither request queues a pass or narrows the retry.
            section.request_scoped_reconcile()
            section.request_reconcile()
            section.request_scoped_reconcile()
            await _idle_turns_without_layout(3)
            assert passes == [3]
            assert section._reconcile_scoped is False

        await _settle(pilot)
        assert section.viewport.content_region.height == 2
        # The retry after the layout is full, so an allocator owner escalates.
        assert section.scopes[:2] == [True, False]
        assert passes[1] == 2


@pytest.mark.asyncio
async def test_top_screen_retry_without_a_hold_is_still_queued_after_refresh(
    monkeypatch,
) -> None:
    """No hold, no change: the retry is queued at once, not on the layout signal."""

    section, _content = _section(3)
    app = _Harness(section)
    async with app.run_test(size=(60, 20)) as pilot:
        await _settle(pilot)
        waits: list[object] = []
        original = section._wait_for_reconcile_layout

        def recorded() -> None:
            original()
            waits.append(section._reconcile_layout_signal)

        monkeypatch.setattr(section, "_wait_for_reconcile_layout", recorded)
        section.set_allocation(2)
        await _settle(pilot)
        assert waits == [None]
        assert section.viewport.content_region.height == 2


def test_updates_held_reads_textuals_batch_count() -> None:
    """Fail on a Textual upgrade that renames the private hold counter.

    ``_updates_held`` reads ``App._batch_count`` directly, so after a rename
    every held-geometry retry would raise; this names the cause (TASK-47241).
    """

    app = App()
    assert isinstance(app._batch_count, int)
    assert _updates_held(app) is False
    with app.batch_update():
        assert _updates_held(app) is True
        with app.batch_update():
            assert _updates_held(app) is True
        assert _updates_held(app) is True
    assert _updates_held(app) is False
