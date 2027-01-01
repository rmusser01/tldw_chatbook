"""UI and guardrail tests for HomeCalendarUpcomingWidget and HomeScreen wiring (TASK-47972)."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual.screen import Screen
from textual.widgets import Button, Static

from tldw_chatbook.Constants import (
    CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
    CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
    CALENDAR_NAV_CONTEXT_ITEM_ID,
    CALENDAR_NAV_CONTEXT_SOURCE_MODE,
    CALENDAR_NAV_CONTEXT_VIEW_MODE,
    TAB_CALENDAR,
)
from tldw_chatbook.Home.calendar_upcoming import (
    EMPTY_CALENDAR_UPCOMING_MESSAGE,
    HomeCalendarUpcomingRow,
    HomeCalendarUpcomingState,
)
from tldw_chatbook.Home.home_rail_state import HOME_RAIL_SECTION_IDS
from tldw_chatbook.UI.Screens import home_screen as home_screen_module
from tldw_chatbook.Widgets.Home.home_calendar_upcoming import (
    HOME_CALENDAR_OPEN_BUTTON_ID,
    HOME_CALENDAR_ROW_PREFIX,
    HomeCalendarUpcomingWidget,
)
from Tests.private_profile import private_profile_test


REPO_ROOT = Path(__file__).resolve().parents[2]
WIDGET_MODULE_PATH = (
    REPO_ROOT / "tldw_chatbook" / "Widgets" / "Home" / "home_calendar_upcoming.py"
)
HOME_SCREEN_MODULE_PATH = (
    REPO_ROOT / "tldw_chatbook" / "UI" / "Screens" / "home_screen.py"
)


@pytest.fixture(autouse=True)
def _stub_home_rail_preferences_cli_fallback(monkeypatch):
    """Isolate HomeScreen construction from any real on-disk CLI config."""
    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )


def _sample_rows(count: int = 5) -> tuple[HomeCalendarUpcomingRow, ...]:
    rows: list[HomeCalendarUpcomingRow] = []
    for idx in range(count):
        title = "[red]Board [Sync][/red]" if idx == 0 else f"Standup #{idx + 1}"
        rows.append(
            HomeCalendarUpcomingRow(
                row_id=f"cal-row-{idx}",
                item_id=f"{100 + idx}:occ:0",
                calendar_item_id=100 + idx,
                title=title,
                when_label=f"Today 1{idx}:00",
                badge_label="Event" if idx % 2 == 0 else "Todo",
                anchor_date_iso=f"2026-12-{21 + idx:02d}",
                source_owner="tldw",
            )
        )
    return tuple(rows)


async def _wait_for_widget_state(
    pilot,
    widget: HomeCalendarUpcomingWidget,
    expected_status: str,
    *,
    attempts: int = 40,
) -> None:
    for _ in range(attempts):
        if widget.state.status == expected_status:
            return
        await pilot.pause(0.05)
    raise AssertionError(
        f"HomeCalendarUpcomingWidget never reached status={expected_status!r}; "
        f"last state={widget.state!r}"
    )


@private_profile_test
@pytest.mark.asyncio
async def test_home_screen_layout_preserves_triage_budget_and_rail_sections(
    request,
    monkeypatch,
) -> None:
    """#home-calendar-upcoming renders below #home-triage-grid without clipping triage at 24 & 40 rows."""
    import tldw_chatbook.Home.calendar_upcoming as loader_mod
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen

    populated = HomeCalendarUpcomingState(
        status="ready",
        source_mode="local",
        rows=_sample_rows(5),
        total_count=7,
        message="",
    )

    async def _fake_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
        return populated

    monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _fake_load)

    for size in ((120, 24), (120, 40)):
        app = _build_test_app()
        host = HomeHarness(app)
        async with host.run_test(size=size) as pilot:
            home = _active_home_screen(host)
            widget = home.query_one(
                "#home-calendar-upcoming", HomeCalendarUpcomingWidget
            )
            await _wait_for_widget_state(pilot, widget, "ready")
            await pilot.pause(0.05)

            triage_grid = home.query_one("#home-triage-grid")
            assert triage_grid.region.height >= 12, f"clipped at size={size}"
            assert widget.region.y >= triage_grid.region.y + triage_grid.region.height
            assert 0 < widget.region.height <= 8

            for section_id in HOME_RAIL_SECTION_IDS:
                assert home.query_one(f"#home-rail-section-header-{section_id}")


@private_profile_test
@pytest.mark.asyncio
async def test_populated_state_renders_literal_markup_and_navigates_on_row_click(
    request,
    monkeypatch,
) -> None:
    """Populated widget shows count, renders bracketed titles literally, and emits calendar nav."""
    import tldw_chatbook.Home.calendar_upcoming as loader_mod
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen

    populated = HomeCalendarUpcomingState(
        status="ready",
        source_mode="local",
        rows=_sample_rows(5),
        total_count=7,
        message="",
    )

    async def _fake_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
        return populated

    monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _fake_load)

    app = _build_test_app()
    seen_routes: list[str] = []
    host = HomeHarness(app, seen_routes)
    async with host.run_test(size=(120, 40)) as pilot:
        home = _active_home_screen(host)
        widget = home.query_one("#home-calendar-upcoming", HomeCalendarUpcomingWidget)
        await _wait_for_widget_state(pilot, widget, "ready")
        await pilot.pause(0.05)

        heading = widget.query_one("#home-calendar-heading", Static)
        assert str(heading.renderable) == "Upcoming Calendar · Local (5 of 7)"

        row_buttons = list(widget.query("Button.home-calendar-row"))
        assert len(row_buttons) == 5

        first_btn = widget.query_one(f"#{HOME_CALENDAR_ROW_PREFIX}0", Button)
        label = first_btn.label
        assert "[red]Board [Sync][/red]" in label.plain
        assert "[Event]" in label.plain
        assert label.spans == []

        await pilot.click(f"#{HOME_CALENDAR_ROW_PREFIX}0")
        await pilot.pause(0.05)

    assert seen_routes[-1] == TAB_CALENDAR
    assert host.seen_contexts[-1] == {
        CALENDAR_NAV_CONTEXT_ITEM_ID: "100:occ:0",
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: 100,
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "2026-12-21",
        CALENDAR_NAV_CONTEXT_VIEW_MODE: "agenda",
        CALENDAR_NAV_CONTEXT_SOURCE_MODE: "local",
    }


@private_profile_test
@pytest.mark.asyncio
async def test_empty_state_renders_quiet_copy_and_open_button_navigates(
    request,
    monkeypatch,
) -> None:
    """Empty state shows quiet copy + Open Calendar button emitting TAB_CALENDAR context."""
    import tldw_chatbook.Home.calendar_upcoming as loader_mod
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen

    empty_state = HomeCalendarUpcomingState(
        status="empty",
        source_mode="local",
        rows=(),
        total_count=0,
        message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
    )

    async def _fake_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
        return empty_state

    monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _fake_load)

    app = _build_test_app()
    seen_routes: list[str] = []
    host = HomeHarness(app, seen_routes)
    async with host.run_test(size=(120, 40)) as pilot:
        home = _active_home_screen(host)
        widget = home.query_one("#home-calendar-upcoming", HomeCalendarUpcomingWidget)
        await _wait_for_widget_state(pilot, widget, "empty")
        await pilot.pause(0.05)

        heading = widget.query_one("#home-calendar-heading", Static)
        assert str(heading.renderable) == "Upcoming Calendar · Local"
        status_label = widget.query_one("#home-calendar-status", Static)
        assert str(status_label.renderable) == EMPTY_CALENDAR_UPCOMING_MESSAGE
        assert list(widget.query("Button.home-calendar-row")) == []
        assert widget.query_one(f"#{HOME_CALENDAR_OPEN_BUTTON_ID}", Button)

        await pilot.click(f"#{HOME_CALENDAR_OPEN_BUTTON_ID}")
        await pilot.pause(0.05)

    assert seen_routes[-1] == TAB_CALENDAR
    assert host.seen_contexts[-1] == {
        CALENDAR_NAV_CONTEXT_SOURCE_MODE: "local",
    }


@private_profile_test
@pytest.mark.asyncio
async def test_unavailable_server_state_renders_redacted_message_without_modals_or_toasts(
    request,
    monkeypatch,
) -> None:
    """Server unavailable state renders redacted message + Open Calendar with no error modal/toast."""
    import tldw_chatbook.Home.calendar_upcoming as loader_mod
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen

    unavailable = HomeCalendarUpcomingState(
        status="unavailable",
        source_mode="server",
        rows=(),
        total_count=0,
        message="Calendar is not enabled on the server.",
    )

    async def _fake_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
        return unavailable

    monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _fake_load)

    app = _build_test_app()
    notifications: list[tuple[str, str]] = []

    def _record_notify(msg: Any, severity: str = "information", **_kw: Any) -> None:
        notifications.append((str(msg), str(severity)))

    monkeypatch.setattr(app, "notify", _record_notify)

    seen_routes: list[str] = []
    host = HomeHarness(app, seen_routes)
    monkeypatch.setattr(host, "notify", _record_notify)
    async with host.run_test(size=(120, 40)) as pilot:
        home = _active_home_screen(host)
        monkeypatch.setattr(home, "notify", _record_notify)
        widget = home.query_one("#home-calendar-upcoming", HomeCalendarUpcomingWidget)
        await _wait_for_widget_state(pilot, widget, "unavailable")
        await pilot.pause(0.05)

        heading = widget.query_one("#home-calendar-heading", Static)
        assert str(heading.renderable) == "Upcoming Calendar · Server"
        status_label = widget.query_one("#home-calendar-status", Static)
        assert str(status_label.renderable) == "Calendar is not enabled on the server."
        assert widget.query_one(f"#{HOME_CALENDAR_OPEN_BUTTON_ID}", Button)
        assert len(host.screen_stack) == 2
        assert notifications == []

        await pilot.click(f"#{HOME_CALENDAR_OPEN_BUTTON_ID}")
        await pilot.pause(0.05)

    assert seen_routes[-1] == TAB_CALENDAR
    assert host.seen_contexts[-1] == {
        CALENDAR_NAV_CONTEXT_SOURCE_MODE: "server",
    }


@private_profile_test
@pytest.mark.asyncio
async def test_runtime_source_change_refreshes_and_stale_or_hidden_completions_are_dropped(
    request,
    monkeypatch,
) -> None:
    """Source flips reload Calendar; superseded generations and hidden completions do not mutate DOM."""
    import tldw_chatbook.Home.calendar_upcoming as loader_mod
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen

    local_state = HomeCalendarUpcomingState(
        status="empty",
        source_mode="local",
        rows=(),
        total_count=0,
        message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
    )
    server_state = HomeCalendarUpcomingState(
        status="ready",
        source_mode="server",
        rows=_sample_rows(2),
        total_count=2,
        message="",
    )
    stale_state = HomeCalendarUpcomingState(
        status="unavailable",
        source_mode="local",
        rows=(),
        total_count=0,
        message="Stale result should never paint",
    )

    current_state = local_state
    load_calls = 0

    async def _fake_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
        nonlocal load_calls
        load_calls += 1
        return current_state

    monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _fake_load)

    app = _build_test_app()
    host = HomeHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        home = _active_home_screen(host)
        widget = home.query_one("#home-calendar-upcoming", HomeCalendarUpcomingWidget)
        await _wait_for_widget_state(pilot, widget, "empty")
        initial_calls = load_calls

        # Runtime backend flip triggers a fresh load.
        current_state = server_state
        await home.handle_runtime_backend_changed("server")
        await _wait_for_widget_state(pilot, widget, "ready")
        assert load_calls > initial_calls
        assert widget.state == server_state

        # on_runtime_source_changed also triggers a fresh load.
        calls_before_source_event = load_calls
        current_state = local_state
        home.on_runtime_source_changed()
        await _wait_for_widget_state(pilot, widget, "empty")
        assert load_calls > calls_before_source_event

        # Stale/superseded generation: slow call #1 starts, call #2 finishes first,
        # then call #1 completes and must be dropped.
        slow_entered = asyncio.Event()
        release_slow = asyncio.Event()
        call_index = 0

        async def _racy_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
            nonlocal call_index
            call_index += 1
            if call_index == 1:
                slow_entered.set()
                await release_slow.wait()
                return stale_state
            return server_state

        monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _racy_load)

        slow_task = asyncio.create_task(home._run_home_calendar_upcoming_refresh())
        await asyncio.wait_for(slow_entered.wait(), timeout=2.0)

        fast_task = asyncio.create_task(home._run_home_calendar_upcoming_refresh())
        await asyncio.wait_for(fast_task, timeout=2.0)
        assert widget.state == server_state
        assert home._home_calendar_state == server_state

        release_slow.set()
        await asyncio.wait_for(slow_task, timeout=2.0)
        assert widget.state == server_state
        assert home._home_calendar_state == server_state

        # Hidden-screen completion must be dropped without mutating DOM or stored state.
        hidden_entered = asyncio.Event()
        release_hidden = asyncio.Event()

        async def _hidden_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
            hidden_entered.set()
            await release_hidden.wait()
            return stale_state

        monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _hidden_load)

        hidden_task = asyncio.create_task(home._run_home_calendar_upcoming_refresh())
        await asyncio.wait_for(hidden_entered.wait(), timeout=2.0)

        await host.push_screen(Screen())
        await pilot.pause(0.05)
        assert host.screen is not home

        release_hidden.set()
        await asyncio.wait_for(hidden_task, timeout=2.0)
        assert widget.state == server_state
        assert home._home_calendar_state == server_state


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_widget_sync_state_drops_stale_aba_call_without_duplicate_mount() -> None:
    """Concurrent A->B->A->B sync_state calls must not duplicate mounted children."""
    from textual.containers import Vertical

    from Tests.UI.consolidated_css import ConsolidatedCSSApp

    state_a = HomeCalendarUpcomingState(
        status="empty",
        source_mode="local",
        rows=(),
        total_count=0,
        message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
    )
    state_b = HomeCalendarUpcomingState(
        status="ready",
        source_mode="local",
        rows=_sample_rows(2),
        total_count=2,
        message="",
    )

    class _WidgetApp(ConsolidatedCSSApp):
        def compose(self):
            yield HomeCalendarUpcomingWidget(state=state_a, id="home-calendar-upcoming")

    app = _WidgetApp()
    async with app.run_test(size=(120, 24)) as pilot:
        widget = app.query_one("#home-calendar-upcoming", HomeCalendarUpcomingWidget)
        body = widget.query_one("#home-calendar-body", Vertical)
        real_remove = body.remove_children

        first_remove_entered = asyncio.Event()
        release_first_remove = asyncio.Event()
        remove_calls = 0

        async def _gated_remove():
            nonlocal remove_calls
            remove_calls += 1
            call_num = remove_calls
            await real_remove()
            if call_num == 1:
                first_remove_entered.set()
                await release_first_remove.wait()

        body.remove_children = _gated_remove  # type: ignore[method-assign]

        task_1 = asyncio.create_task(widget.sync_state(state_b))
        await asyncio.wait_for(first_remove_entered.wait(), timeout=2.0)

        # Complete B -> A -> B while task_1 is paused after remove_children().
        await widget.sync_state(state_a)
        await widget.sync_state(state_b)
        assert len(list(widget.query("Button.home-calendar-row"))) == 2

        release_first_remove.set()
        await asyncio.wait_for(task_1, timeout=2.0)
        await pilot.pause()

        assert widget.state == state_b
        assert len(list(widget.query("Button.home-calendar-row"))) == 2


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_refresh_cancelled_while_it_removes_the_old_rows_still_paints() -> None:
    """Home resuming cancels the running refresh; Upcoming must not end up blank.

    The refresh is an exclusive worker. Cancelled inside ``remove_children()``,
    it also cancelled the message pumps of the rows being removed, which dropped
    callbacks they had accepted (Pilot then waited 30 s for them), and the next
    refresh, finding the state already current, never mounted the new rows.
    """
    from textual.containers import Vertical

    from Tests.UI.consolidated_css import ConsolidatedCSSApp

    ready = HomeCalendarUpcomingState(
        status="ready",
        source_mode="local",
        rows=_sample_rows(2),
        total_count=2,
        message="",
    )

    class _WidgetApp(ConsolidatedCSSApp):
        def compose(self):
            yield HomeCalendarUpcomingWidget(id="home-calendar-upcoming")

    app = _WidgetApp()
    async with app.run_test(size=(120, 24)) as pilot:
        widget = app.query_one("#home-calendar-upcoming", HomeCalendarUpcomingWidget)
        body = widget.query_one("#home-calendar-body", Vertical)
        old_row = widget.query_one("#home-calendar-status", Static)
        real_remove = body.remove_children
        answered: list[bool] = []

        def remove_as_home_resumes():
            assert old_row.call_later(answered.append, True)
            removal = real_remove()
            refresh.cancel()
            return removal

        body.remove_children = remove_as_home_resumes  # type: ignore[method-assign]
        refresh = asyncio.create_task(widget.sync_state(ready))
        with pytest.raises(asyncio.CancelledError):
            await refresh
        body.remove_children = real_remove  # type: ignore[method-assign]

        await widget.sync_state(ready)  # The resumed visit loads the same state.
        await pilot.pause()

        assert answered == [True]
        assert len(list(widget.query("Button.home-calendar-row"))) == 2


@private_profile_test
@pytest.mark.asyncio
async def test_home_screen_compose_content_preserves_cached_calendar_state(
    request,
    monkeypatch,
) -> None:
    """HomeScreen.compose_content passes cached _home_calendar_state to the widget."""
    import tldw_chatbook.Home.calendar_upcoming as loader_mod
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen

    cached = HomeCalendarUpcomingState(
        status="ready",
        source_mode="local",
        rows=_sample_rows(2),
        total_count=2,
        message="",
    )

    async def _slow_load(app: Any, **_kwargs: Any) -> HomeCalendarUpcomingState:
        await asyncio.sleep(5)
        return cached

    monkeypatch.setattr(loader_mod, "load_home_calendar_upcoming", _slow_load)

    app = _build_test_app()
    host = HomeHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        home = _active_home_screen(host)
        home._home_calendar_state = cached
        await home.recompose()
        await pilot.pause(0.05)
        cal_widget = home.query_one(
            "#home-calendar-upcoming", HomeCalendarUpcomingWidget
        )
        assert cal_widget.state == cached


def test_widget_and_home_screen_ast_guardrails() -> None:
    """Widget has zero set_interval/Calendar_Interop imports; Home timer/triage never refreshes Calendar."""
    widget_tree = ast.parse(WIDGET_MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(widget_tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                assert node.func.attr != "set_interval", (
                    "HomeCalendarUpcomingWidget must not call set_interval"
                )
            elif isinstance(node.func, ast.Name):
                assert node.func.id != "set_interval", (
                    "HomeCalendarUpcomingWidget must not call set_interval"
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "Calendar_Interop" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert "Calendar_Interop" not in module

    home_tree = ast.parse(HOME_SCREEN_MODULE_PATH.read_text(encoding="utf-8"))
    # Zero top-level imports of calendar upcoming or Calendar_Interop in home_screen.py
    for stmt in home_tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert "calendar_upcoming" not in alias.name
                assert "Calendar_Interop" not in alias.name
        elif isinstance(stmt, ast.ImportFrom):
            module = stmt.module or ""
            assert "calendar_upcoming" not in module
            assert "Calendar_Interop" not in module

    home_class = next(
        node
        for node in home_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "HomeScreen"
    )
    for forbidden_method_name in ("_home_auto_refresh_tick", "_sync_home_triage"):
        method = next(
            node
            for node in home_class.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == forbidden_method_name
        )
        for node in ast.walk(method):
            if isinstance(node, ast.Attribute):
                assert node.attr != "_refresh_home_calendar_upcoming", (
                    f"HomeScreen.{forbidden_method_name} must not call _refresh_home_calendar_upcoming"
                )
                assert node.attr != "_run_home_calendar_upcoming_refresh", (
                    f"HomeScreen.{forbidden_method_name} must not call _run_home_calendar_upcoming_refresh"
                )
