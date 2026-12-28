"""Production compositor contract for Console's edge-owned workbench rails."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import pytest
from textual.events import Resize
from textual.geometry import Size
from textual.screen import ModalScreen, Screen
from textual.widget import Widget

from Tests.UI.test_console_shell_regions import (
    click_inspect_rail_open,
    make_console_pilot,
)
from tldw_chatbook import config
from tldw_chatbook.Chat.console_rail_state import console_rail_width_band

# The real ChatScreen goes through config-participant admission, which the
# per-test sandbox refuses (RecoveryRequired); keep the collection-time
# profile, as the other mounted Console tests do (TASK-42416).
pytestmark = pytest.mark.bootstrap_profile


_LEFT_OWNERS = ("#console-left-rail", "#console-context-rail-handle")
_RIGHT_OWNERS = ("#console-right-rail", "#console-inspector-rail-handle")


def _visible(screen, selectors: tuple[str, ...]) -> Widget:
    candidates = [screen.query_one(selector) for selector in selectors]
    visible = [candidate for candidate in candidates if candidate.display]
    assert len(visible) == 1
    return visible[0]


def _border_kinds(widget: Widget) -> tuple[str, str, str, str]:
    return tuple(
        kind or "none"
        for kind in (
            widget.styles.border_top[0],
            widget.styles.border_right[0],
            widget.styles.border_bottom[0],
            widget.styles.border_left[0],
        )
    )


def _hit_belongs_to(screen, x: int, y: int, owner: Widget) -> bool:
    hit = screen.get_widget_at(x, y)[0]
    return hit is owner or owner in hit.ancestors


def _geometry_snapshot(screen) -> dict[str, object]:
    selectors = (
        "#console-workspace-grid",
        "#console-left-rail",
        "#console-context-rail-handle",
        "#console-main-column",
        "#console-transcript-region",
        "#console-right-rail",
        "#console-inspector-rail-handle",
    )
    return {
        selector: (
            screen.query_one(selector).region,
            screen.query_one(selector).content_region,
            screen.query_one(selector).display,
        )
        for selector in selectors
    }


def _hit_snapshot(screen) -> tuple[Widget, ...]:
    grid = screen.query_one("#console-workspace-grid")
    transcript = screen.query_one("#console-transcript-region")
    sample_y = grid.content_region.y + (grid.content_region.height - 1) // 2
    return tuple(
        screen.get_widget_at(x, sample_y)[0]
        for x in (
            screen.region.x,
            transcript.region.x,
            transcript.region.right - 1,
            screen.region.right - 1,
        )
    )


def _assert_edge_owned_workbench(screen) -> tuple[int, int]:
    grid = screen.query_one("#console-workspace-grid")
    left = _visible(screen, _LEFT_OWNERS)
    main = screen.query_one("#console-main-column")
    transcript = screen.query_one("#console-transcript-region")
    right = _visible(screen, _RIGHT_OWNERS)

    assert grid.content_region.x == screen.region.x == 0
    assert grid.content_region.right == screen.region.right
    assert left.region.x == grid.content_region.x
    assert right.region.right == grid.content_region.right
    assert left.region.right == main.region.x
    assert main.region.right == right.region.x
    assert transcript.region.x == main.region.x
    assert transcript.region.right == main.region.right

    assert _border_kinds(grid) == ("solid", "none", "solid", "none")
    assert _border_kinds(left) == ("none", "solid", "none", "none")
    assert _border_kinds(transcript) == ("none", "none", "none", "none")
    assert _border_kinds(right) == ("none", "none", "none", "solid")

    sample_y = grid.content_region.y + (grid.content_region.height - 1) // 2
    assert _hit_belongs_to(screen, screen.region.x, sample_y, left)
    assert _hit_belongs_to(screen, screen.region.right - 1, sample_y, right)

    # Each boundary spends exactly one painted divider cell, owned by its rail.
    assert _hit_belongs_to(screen, left.region.right - 1, sample_y, left)
    assert _hit_belongs_to(screen, main.region.x, sample_y, transcript)
    assert _hit_belongs_to(screen, main.region.right - 1, sample_y, transcript)
    assert _hit_belongs_to(screen, right.region.x, sample_y, right)
    for x in (
        transcript.region.x,
        transcript.region.x + transcript.region.width // 2,
        transcript.region.right - 1,
    ):
        assert _hit_belongs_to(screen, x, sample_y, transcript)
    return screen.size.width, screen.size.height


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size",
    [
        pytest.param((100, 30), id="context-floor"),
        pytest.param((120, 30), id="inspector-priority"),
        pytest.param((150, 45), id="both-rails-eligible"),
        pytest.param((160, 24), id="short-height"),
    ],
)
async def test_production_workspace_regions_touch_application_edges(
    size: tuple[int, int],
) -> None:
    async with make_console_pilot(size=size) as pilot:
        _assert_edge_owned_workbench(pilot.app.screen)


@pytest.mark.asyncio
async def test_expanded_and_collapsed_rail_owners_keep_one_divider() -> None:
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await click_inspect_rail_open(pilot)
        _assert_edge_owned_workbench(screen)

    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        assert await pilot.click("#console-context-rail-collapse")
        await pilot.pause()
        _assert_edge_owned_workbench(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("focus_selector", "owner_selector", "divider_edge"),
    [
        ("#console-context-rail-collapse", "#console-left-rail", "right"),
        ("#console-inspector-rail-collapse", "#console-right-rail", "left"),
    ],
)
async def test_focus_repaints_only_owned_divider_without_moving_geometry(
    focus_selector: str,
    owner_selector: str,
    divider_edge: str,
) -> None:
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        await click_inspect_rail_open(pilot)
        before = _geometry_snapshot(screen)
        control = screen.query_one(focus_selector)
        control.focus()
        await pilot.pause()

        assert pilot.app.focused is control
        assert _geometry_snapshot(screen) == before
        _assert_edge_owned_workbench(screen)
        owner = screen.query_one(owner_selector)
        assert owner.has_class("console-edge-region-focused")
        assert getattr(owner.styles, f"border_{divider_edge}")[0] == "solid"
        assert control.styles.text_style.bold
        assert control.styles.text_style.underline


@pytest.mark.asyncio
async def test_f6_transcript_focus_marks_only_stable_title_without_geometry_change() -> (
    None
):
    """Transcript focus remains visible without relying on a color delta."""
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        title = screen.query_one("#console-transcript-title")
        region = screen.query_one("#console-transcript-region")
        transcript = screen.query_one("#console-native-transcript")
        collapse = screen.query_one("#console-context-rail-collapse")
        before = _geometry_snapshot(screen)
        title_region = title.region

        collapse.focus()
        await pilot.pause()
        await pilot.press("f6")
        await pilot.pause()

        assert pilot.app.focused is transcript
        assert "focus-within" in region.get_pseudo_classes()
        assert region in title.ancestors
        assert title.styles.text_style.bold
        assert title.styles.text_style.underline
        assert not transcript.styles.text_style.underline
        # Monochrome oracle: erase the focus palette delta; typography alone
        # must continue to identify the focused pane.
        title.styles.background = transcript.styles.background
        title.styles.color = transcript.styles.color
        assert title.styles.background == transcript.styles.background
        assert title.styles.color == transcript.styles.color
        assert title.styles.text_style.bold
        assert title.styles.text_style.underline
        assert title.region == title_region
        assert _geometry_snapshot(screen) == before
        _assert_edge_owned_workbench(screen)

        await pilot.press("f6")
        await pilot.pause()

        assert pilot.app.focused is not transcript
        assert not title.styles.text_style.bold
        assert not title.styles.text_style.underline
        assert title.region == title_region
        assert _geometry_snapshot(screen) == before
        _assert_edge_owned_workbench(screen)


@pytest.mark.asyncio
async def test_live_resize_reasserts_edge_ownership_and_preserves_rail_intent() -> None:
    """One mounted Console retains physical ownership through every band."""
    async with make_console_pilot(size=(150, 30)) as pilot:
        screen = pilot.app.screen
        await click_inspect_rail_open(pilot)
        initial_state = screen._last_console_rail_state
        assert initial_state is not None
        assert initial_state.preferred_left_open
        assert initial_state.preferred_right_open

        collapse = screen.query_one("#console-context-rail-collapse")
        # Start the resize with focus established. Widget.focus() queues
        # this on the app loop and can race the first band crossing.
        screen.set_focus(collapse)
        await pilot.pause()
        assert pilot.app.focused is collapse
        checks = [_assert_edge_owned_workbench(screen)]

        for width, height in ((120, 30), (100, 30), (100, 24)):
            await pilot.resize_terminal(width, height)
            await pilot.pause(0.2)
            await pilot.pause()
            checks.append(_assert_edge_owned_workbench(screen))

            state = screen._last_console_rail_state
            assert state is not None
            assert state.preferred_left_open
            assert state.preferred_right_open
            transcript = screen.query_one("#console-native-transcript")
            assert transcript.display
            assert transcript.region.width > 0
            assert transcript.can_focus

        reveal = screen.query_one("#console-context-rail-open")
        assert reveal.display
        # The real resize handler uses Widget.focus(). Let that queued
        # handoff finish without assigning focus on the test's behalf.
        deadline = time.monotonic() + 2.0
        while pilot.app.focused is None and time.monotonic() < deadline:
            await pilot.pause(0.01)
        assert pilot.app.focused is reveal
        assert checks == [(150, 30), (120, 30), (100, 30), (100, 24)]


@contextmanager
def _settings_save_in_progress():
    """Hold the config lock in another thread, as a settings save does."""
    held, release = threading.Event(), threading.Event()

    def save_settings() -> None:
        with config._config_file_lock():
            held.set()
            release.wait(60)

    saving = threading.Thread(target=save_settings, daemon=True)
    saving.start()
    try:
        assert held.wait(10)
        yield
    finally:
        release.set()
        saving.join(10)


def _resize_handler_waits(screen) -> bool:
    return "_adapt_console_workspace_to_width" in (
        getattr(screen, "_console_config_retries", None) or {}
    )


async def _until(pilot, condition, message: str) -> None:
    deadline = time.monotonic() + 15.0
    while not condition():
        assert time.monotonic() < deadline, message
        await pilot.pause(0.01)


async def _resize_and_leave_waiting(pilot, columns: int) -> None:
    screen = pilot.app.screen
    await pilot.resize_terminal(columns, 30)
    await _until(
        pilot,
        lambda: screen.size.width == columns and _resize_handler_waits(screen),
        "the resize handler never waited",
    )


def _sync_rails(screen) -> None:
    """What the control bar's sync and the Terminal's do to the rails."""
    screen._sync_console_rail_visibility_if_changed(
        screen._current_console_rail_state()
    )


def _toggle_section(screen) -> None:
    screen._set_console_rail_preference(section_updates={"details": True})


def _ask_for_inspector(screen) -> None:
    """Open Inspect by hand, which closes Context here; then reach its button."""
    screen._set_console_rail_preference(right_open=True)
    screen.query_one("#console-context-rail-open").focus()


async def _resizes_settled(pilot) -> None:
    await _until(
        pilot,
        lambda: not _resize_handler_waits(pilot.app.screen),
        "the resize handler never ran",
    )
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "steps", "rebuilt"),
    [
        (150, [(100, _sync_rails)], False),
        (100, [(150, _sync_rails)], False),
        (150, [(100, _toggle_section)], False),
        (150, [(100, _sync_rails)], True),
        (150, [(100, _sync_rails), (150, _sync_rails)], False),
        (150, [(100, _sync_rails), (150, None)], False),
        (150, [(100, _ask_for_inspector), (150, None)], False),
    ],
    ids=[
        "narrowing",
        "widening",
        "section-toggle",
        "after-rebuild",
        "out-and-back",
        "back-without-a-sync",
        "back-after-a-hand-swap",
    ],
)
async def test_resize_during_a_settings_save_keeps_focus_on_the_rail(
    start: int, steps: list, rebuilt: bool
) -> None:
    """Another sync may swap the rail before the held-off resize handler runs.

    TASK-55301: a settings save holds the config lock when the window changes,
    so the resize handler waits. Any other rail sync in that gap swapped the
    rail and hid the focused control. The handler then found focus already
    gone, left it at None, and saw nothing close, so it never named the
    collapse either.
    """
    async with make_console_pilot(size=(start, 30)) as pilot:
        screen = pilot.app.screen
        await click_inspect_rail_open(pilot)
        await _resizes_settled(pilot)
        rail = screen.query_one("#console-left-rail")
        shown_at_start = rail.display

        def rail_button():
            action = "collapse" if rail.display else "open"
            return screen.query_one(f"#console-context-rail-{action}")

        screen.set_focus(rail_button())
        await pilot.pause()
        assert pilot.app.focused is rail_button()
        if rebuilt:
            # What a screen rebuild leaves until the next resize is handled.
            screen._last_console_workspace_width_band = None

        # The Console's own refreshes would otherwise race this test's steps.
        screen._console_sync_maintenance_paused = True
        with _settings_save_in_progress():
            for width, other_sync in steps:
                shown = rail.display
                await _resize_and_leave_waiting(pilot, width)
                if other_sync is not None:
                    other_sync(screen)
                    assert rail.display is not shown
                # Let a hidden control lose focus while the handler waits.
                await pilot.pause()
            assert _resize_handler_waits(screen)

        await _resizes_settled(pilot)
        assert rail.display is (steps[-1][0] == 150)
        assert pilot.app.focused is rail_button()
        assert ("left" in screen._console_rail_collapse_notified) is (
            shown_at_start and steps[0][1] is not _ask_for_inspector
        )
        screen._console_sync_maintenance_paused = False
        # A later sync finds nothing left to swap or to hide.
        _sync_rails(screen)
        await pilot.pause()
        assert pilot.app.focused is rail_button()


@pytest.mark.asyncio
async def test_a_resize_event_older_than_the_screen_width_counts_for_itself() -> None:
    """In a quick drag the screen already has the next width when one is handled."""
    async with make_console_pilot(size=(150, 30)) as pilot:
        screen = pilot.app.screen
        await click_inspect_rail_open(pilot)
        await _resizes_settled(pilot)
        rail = screen.query_one("#console-left-rail")
        screen.set_focus(screen.query_one("#console-context-rail-collapse"))
        await pilot.pause()
        screen._console_sync_maintenance_paused = True
        handle = type(screen)._adapt_console_workspace_to_width.__wrapped__
        for width, shown, action in ((100, False, "open"), (150, True, "collapse")):
            handle(screen, Resize(Size(width, 30), Size(width, 30)))
            assert screen.size.width == 150
            assert screen._last_console_workspace_width_band == (
                console_rail_width_band(width)
            )
            assert rail.display is shown
            await pilot.pause()
            assert pilot.app.focused is screen.query_one(
                f"#console-context-rail-{action}"
            )
        screen._console_sync_maintenance_paused = False


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [False, True], ids=["settled", "resize-waiting"])
async def test_toggling_a_rail_by_hand_leaves_focus_to_the_draft(waiting: bool) -> None:
    """Only a resize hands focus over; after a toggle, typing reaches the draft."""
    async with make_console_pilot(size=(150, 30)) as pilot:
        screen = pilot.app.screen
        await _resizes_settled(pilot)
        rail = screen.query_one("#console-left-rail")
        with _settings_save_in_progress() if waiting else nullcontext():
            if waiting:
                # Another width band, but one that closes nothing.
                await _resize_and_leave_waiting(pilot, 140)
                assert rail.display
            for action, shown in (("collapse", False), ("open", True)):
                assert await pilot.click(f"#console-context-rail-{action}")
                await pilot.pause()
                assert rail.display is shown
                assert pilot.app.focused is None
            assert _resize_handler_waits(screen) is waiting
        await _resizes_settled(pilot)
        assert pilot.app.focused is None
        assert not screen._console_rail_collapse_notified


@pytest.mark.asyncio
async def test_returning_to_a_character_keeps_its_focus_while_a_resize_waits() -> None:
    """The return opens the rail and places focus itself; nothing may move it."""
    async with make_console_pilot(size=(150, 30)) as pilot:
        screen = pilot.app.screen
        await click_inspect_rail_open(pilot)
        await pilot.resize_terminal(100, 30)
        await _resizes_settled(pilot)
        rail = screen.query_one("#console-left-rail")
        assert not rail.display
        screen.set_focus(screen.query_one("#console-context-rail-open"))
        # Another band than the current width's: its resize is still on its way.
        screen._last_console_workspace_width_band = "standard"
        screen._pending_character_return_focus_id = "console-context-character"
        screen._workspace._character_return_placed = False
        screen._workspace.restore_character_navigation_focus()
        assert rail.display
        await pilot.pause()
        await pilot.pause()
        assert pilot.app.focused is screen.query_one("#console-character-search")


@pytest.mark.asyncio
@pytest.mark.parametrize("covered_by", [None, "dialog", "tab"])
@pytest.mark.parametrize("synced_first", [False, True])
async def test_a_collapse_is_announced_only_on_a_console_in_view(
    synced_first: bool, covered_by: str | None
) -> None:
    """Under a dialog it still is; over another tab the one notice is wasted."""
    async with make_console_pilot(size=(150, 30)) as pilot:
        screen = pilot.app.screen
        await _resizes_settled(pilot)
        rail = screen.query_one("#console-left-rail")
        screen.set_focus(screen.query_one("#console-context-rail-collapse"))
        # The Console's own refreshes would otherwise race this test's steps.
        screen._console_sync_maintenance_paused = True
        with _settings_save_in_progress():
            await _resize_and_leave_waiting(pilot, 95)
            assert rail.display
            if covered_by == "dialog":
                await pilot.app.push_screen(ModalScreen())
            elif covered_by == "tab":
                # As the app keeps the Console alive: installed, off the stack.
                pilot.app.install_screen(screen, "console-kept-alive")
                await pilot.app.switch_screen(Screen())
            if synced_first:
                _sync_rails(screen)
                assert not rail.display
        await _until(
            pilot,
            lambda: not _resize_handler_waits(screen),
            "the resize handler never ran",
        )
        assert not rail.display
        assert bool(screen._console_rail_collapse_notified) is (covered_by != "tab")
        if covered_by != "tab":
            # Under a dialog too: closing it gives the keyboard back to the Console.
            reveal = screen.query_one("#console-context-rail-open")
            await _until(
                pilot, lambda: screen.focused is reveal, "focus did not follow the rail"
            )
            # The old button's blur arrives after the new one's focus.
            await pilot.pause()
            await pilot.pause()
            handle = screen.query_one("#console-context-rail-handle")
            assert handle.has_class("console-edge-region-focused")
            assert reveal.styles.text_style.underline
        screen._console_sync_maintenance_paused = False
        if covered_by == "tab":
            # Its timers would find no screen at all while the app closes.
            await pilot.app.switch_screen(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handled_band", "taller", "wanted", "announced"),
    [
        ("narrow", False, True, True),
        ("narrow", False, False, False),
        (None, False, True, False),
        ("standard", True, True, False),
    ],
    ids=[
        "resize-on-its-way",
        "not-kept-open-by-the-user",
        "no-resize-since-a-rebuild",
        "only-the-height-changed",
    ],
)
async def test_only_a_width_change_announces_a_collapse(
    handled_band: str | None, taller: bool, wanted: bool, announced: bool
) -> None:
    """A rail may close for other reasons; the notice blames the width."""
    async with make_console_pilot(size=(150, 30)) as pilot:
        screen = pilot.app.screen
        await _resizes_settled(pilot)
        closed = screen._current_console_rail_state(available_columns=95)
        assert not closed.left_open
        if not wanted:
            # Context is closed by choice; Inspect was opened by the app, not the user.
            opened = replace(screen._last_console_rail_state, right_open=True)
            screen._sync_console_rail_visibility_if_changed(opened, asked_for=True)
            assert screen.query_one("#console-right-rail").display
            assert not (closed.right_open or closed.preferred_right_open)
            closed = replace(closed, preferred_left_open=False)
        screen._last_console_workspace_width_band = handled_band
        with _settings_save_in_progress() if taller else nullcontext():
            if taller:
                await pilot.resize_terminal(150, 36)
                await _until(
                    pilot,
                    lambda: _resize_handler_waits(screen),
                    "the resize handler never waited",
                )
            screen._sync_console_rail_visibility_if_changed(closed)
        assert not screen.query_one("#console-left-rail").display
        assert bool(screen._console_rail_collapse_notified) is announced


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("collapse_selector", "control_selector", "owner_selector", "divider_edge"),
    [
        (
            "#console-context-rail-collapse",
            "#console-context-rail-open",
            "#console-context-rail-handle",
            "right",
        ),
        (
            None,
            "#console-inspector-rail-open",
            "#console-inspector-rail-handle",
            "left",
        ),
    ],
)
async def test_collapsed_handle_focus_is_non_color_and_dimension_stable(
    collapse_selector: str | None,
    control_selector: str,
    owner_selector: str,
    divider_edge: str,
) -> None:
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        if collapse_selector is not None:
            assert await pilot.click(collapse_selector)
            await pilot.pause()
        control = screen.query_one(control_selector)
        owner = screen.query_one(owner_selector)
        transcript = screen.query_one("#console-native-transcript")
        before = _geometry_snapshot(screen)

        control.focus()
        await pilot.pause()

        assert pilot.app.focused is control
        assert owner.has_class("console-edge-region-focused")
        assert getattr(owner.styles, f"border_{divider_edge}")[0] == "solid"
        assert control.styles.text_style.bold
        assert control.styles.text_style.underline
        assert _geometry_snapshot(screen) == before
        _assert_edge_owned_workbench(screen)

        transcript.focus()
        await pilot.pause()

        assert pilot.app.focused is transcript
        assert not owner.has_class("console-edge-region-focused")
        assert not control.styles.text_style.bold
        assert not control.styles.text_style.underline
        assert _geometry_snapshot(screen) == before
        _assert_edge_owned_workbench(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("focus_selector", "owner_selector", "cue_selector", "focus_class", "edge"),
    [
        (
            "#console-native-transcript",
            "#console-transcript-region",
            "#console-transcript-title",
            "console-transcript-region-focused",
            None,
        ),
        (
            "#console-context-rail-collapse",
            "#console-left-rail",
            "#console-context-rail-collapse",
            "console-edge-region-focused",
            "right",
        ),
        (
            "#console-inspector-rail-open",
            "#console-inspector-rail-handle",
            "#console-inspector-rail-open",
            "console-edge-region-focused",
            "left",
        ),
    ],
)
async def test_focus_paint_clears_when_focus_becomes_none(
    focus_selector: str,
    owner_selector: str,
    cue_selector: str,
    focus_class: str,
    edge: str | None,
) -> None:
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        target = screen.query_one(focus_selector)
        owner = screen.query_one(owner_selector)
        cue = screen.query_one(cue_selector)
        geometry = _geometry_snapshot(screen)
        hits = _hit_snapshot(screen)
        rest_background = cue.styles.background
        rest_color = cue.styles.color
        rest_divider = (
            getattr(owner.styles, f"border_{edge}") if edge is not None else None
        )

        target.focus()
        await pilot.pause()

        assert pilot.app.focused is target
        assert owner.has_class(focus_class)
        assert cue.styles.text_style.bold
        assert cue.styles.text_style.underline

        screen.set_focus(None)
        await pilot.pause()

        assert pilot.app.focused is None
        assert not list(screen.query(".console-edge-region-focused"))
        assert not list(screen.query(".console-transcript-region-focused"))
        assert not cue.styles.text_style.bold
        assert not cue.styles.text_style.underline
        assert cue.styles.background == rest_background
        assert cue.styles.color == rest_color
        if edge is not None:
            assert getattr(owner.styles, f"border_{edge}") == rest_divider
        assert _geometry_snapshot(screen) == geometry
        assert _hit_snapshot(screen) == hits
        _assert_edge_owned_workbench(screen)


@pytest.mark.asyncio
async def test_native_widget_blur_repaints_the_actual_focus_successor() -> None:
    """Native blur repaints both successors from the Inspector to the transcript."""
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        reveal = screen.query_one("#console-inspector-rail-open")
        handle = screen.query_one("#console-inspector-rail-handle")
        transcript = screen.query_one("#console-native-transcript")
        transcript_region = screen.query_one("#console-transcript-region")
        title = screen.query_one("#console-transcript-title")
        geometry = _geometry_snapshot(screen)
        hits = _hit_snapshot(screen)

        screen._ensure_console_workbench_targets_focusable()
        assert handle.focusable
        reveal.focus()
        await pilot.pause()
        assert pilot.app.focused is reveal
        reveal.blur()
        await pilot.pause()

        # The collapsed Inspector is a native pane stop before its open button.
        assert pilot.app.focused is handle
        assert handle.has_class("console-edge-region-focused")
        assert reveal.styles.text_style.bold
        assert reveal.styles.text_style.underline
        assert not transcript_region.has_class("console-transcript-region-focused")

        handle.blur()
        await pilot.pause()

        assert pilot.app.focused is transcript
        assert not handle.has_class("console-edge-region-focused")
        assert not reveal.styles.text_style.bold
        assert not reveal.styles.text_style.underline
        assert transcript_region.has_class("console-transcript-region-focused")
        assert title.styles.text_style.bold
        assert title.styles.text_style.underline
        assert _geometry_snapshot(screen) == geometry
        assert _hit_snapshot(screen) == hits
        _assert_edge_owned_workbench(screen)


@pytest.mark.asyncio
async def test_rapid_focus_transfer_keeps_only_the_current_edge_painted() -> None:
    async with make_console_pilot(size=(160, 45)) as pilot:
        screen = pilot.app.screen
        context = screen.query_one("#console-context-rail-collapse")
        inspector = screen.query_one("#console-inspector-rail-open")
        left = screen.query_one("#console-left-rail")
        right_handle = screen.query_one("#console-inspector-rail-handle")
        left_rest = left.styles.border_right
        right_rest = right_handle.styles.border_left
        geometry = _geometry_snapshot(screen)
        hits = _hit_snapshot(screen)

        context.focus()
        inspector.focus()
        await pilot.pause()

        assert pilot.app.focused is inspector
        assert not left.has_class("console-edge-region-focused")
        assert right_handle.has_class("console-edge-region-focused")
        assert not context.styles.text_style.bold
        assert not context.styles.text_style.underline
        assert inspector.styles.text_style.bold
        assert inspector.styles.text_style.underline
        assert left.styles.border_right == left_rest
        assert right_handle.styles.border_left != right_rest
        assert _geometry_snapshot(screen) == geometry
        assert _hit_snapshot(screen) == hits
        _assert_edge_owned_workbench(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size",
    [
        pytest.param((100, 24), id="100x24"),
        pytest.param((160, 24), id="160x24"),
        pytest.param((100, 28), id="100x28"),
        pytest.param((100, 29), id="100x29"),
        pytest.param((100, 30), id="100x30"),
        pytest.param((100, 31), id="100x31"),
    ],
)
async def test_collapsed_context_handle_fits_the_workspace_grid(
    size: tuple[int, int],
) -> None:
    """The collapsed Context handle stays inside the grid's content rows.

    TASK-42461: below 30 rows the grid gives its content fewer than 20 rows
    (14 at 24), and the handle's old 20-row floor let the grid cut off its
    lower rows. At 30 rows and above the handle already filled the grid
    exactly, and still does. The stacked-label handle is already capped by
    its ``max-height: 100%``.
    """
    async with make_console_pilot(size=size) as pilot:
        screen = pilot.app.screen
        handle = screen.query_one("#console-context-rail-handle")
        assert await pilot.click("#console-context-rail-collapse")
        deadline = time.monotonic() + 15.0
        while not (handle.display and handle.region.area):
            assert time.monotonic() < deadline, (
                f"Context handle never displayed: region={handle.region}"
            )
            await pilot.pause(0.01)
        await pilot.pause()

        grid = screen.query_one("#console-workspace-grid")
        button = screen.query_one("#console-context-rail-open")
        assert grid.content_region.contains_region(handle.region), (
            f"console-context-rail-handle escapes workspace content: "
            f"child={handle.region}, grid={grid.content_region}"
        )
        assert handle.region.height == grid.content_region.height
        assert handle.region.contains_region(button.region)
        center = (
            button.region.x + button.region.width // 2,
            button.region.y + (button.region.height - 1) // 2,
        )
        assert screen.get_widget_at(*center)[0] is button
