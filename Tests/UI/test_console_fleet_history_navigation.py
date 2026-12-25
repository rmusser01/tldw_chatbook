"""Fleet preview, full history paging, and selection through the real Console.

The app-building tests are ``private_profile_test`` cases (TASK-43600): they
persist a ready provider, and one saves a Settings value, so each needs a
profile of its own. Run on their own under the per-test redirect they were
refused with ``RecoveryRequired: raw_source_selection_changed``.
"""

import threading
from dataclasses import replace

import pytest
from textual.widgets import Button, DataTable, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_console_fleet_budget_history import _bridge, _painted_text
from Tests.UI.test_console_fleet_historical_detail import _StyledConsoleHarness
from Tests.UI.test_console_fleet_panel import _scroll_into_view, _setup_console
from Tests.UI.test_console_inspector_section import _rows, _SectionHarness
from Tests.UI.test_console_internals_decomposition import (
    _configure_native_ready_console,
)
from Tests.UI.test_console_parallel_runs import _assert_painted_at_own_region
from Tests.UI.test_destination_shells import _build_test_app
from tldw_chatbook.Chat.console_runtime import ensure_console_runtime
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
    ConsoleAgentHistoryModal,
)
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    ConsoleInspectorSection,
    ConsoleInspectorSectionRow,
    ConsoleInspectorSectionState,
)


@pytest.mark.asyncio
async def test_preview_bounds_mounts_and_hidden_changes_do_not_recompose():
    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        rows=_rows(12),
        summary="12 done",
        max_visible_rows=4,
        view_all_label="View all runs",
    )
    host = _SectionHarness(section)
    async with host.run_test(size=(70, 20)) as pilot:
        await pilot.pause()
        assert len(section.query(ConsoleInspectorSectionRow)) == 4
        assert len(section.rows) == 12
        updated = list(section.rows)
        updated[-1] = replace(updated[-1], secondary_text="hidden update")
        section.sync_state(
            ConsoleInspectorSectionState(rows=tuple(updated), summary="12 done")
        )
        await pilot.pause()
        assert section.recompose_count == 0
        assert len(section.query(ConsoleInspectorSectionRow)) == 4


async def _until_fleet_auto_opened(pilot, console) -> None:
    """Wait (bounded) for the fleet section's one-shot auto-open."""
    for _ in range(400):  # 20 s: the rows land on a worker, slow under load
        if console._console_fleet_section_auto_opened:
            return
        await pilot.pause(0.05)
    section = console.query_one("#console-agent-section-subagents")
    raise AssertionError(
        "the populated fleet section never auto-opened: "
        f"rows={len(section.rows)} open={section.open} "
        f"dismissed={console._console_fleet_inspector_dismissed} "
        f"read={console._agent._console_historical_read!r:.300}"
    )


async def _until_painted(pilot, host, console, selector: str, *, scroll=True) -> None:
    """Wait (10 s) until the compositor paints ``selector`` at its own region.

    With ``scroll`` it scrolls the widget into view each try; without, it only
    waits, so a test of the app's own reveal scroll still tests that scroll.
    """
    for _ in range(50):
        if scroll:
            await _scroll_into_view(pilot, console, selector)
        else:
            await pilot.pause(0.2)
        widget = console.query_one(selector)
        region = widget.region
        try:
            if host.get_widget_at(region.x + 1, region.y)[0] is widget:
                return
        except Exception:  # noqa: BLE001 - nothing painted there yet
            pass
    raise AssertionError(f"{selector} was never painted at its own region")


async def _loaded(pilot, modal):
    # The table starts enabled: only the state line tells "not begun" from "done".
    for _ in range(600):
        state = modal.query_one("#agent-history-state", Static)
        if not str(state.renderable).startswith("Loading"):
            return
        await pilot.pause(0.05)
    raise AssertionError("history page did not finish loading")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(180, 48), (120, 35)])
@private_profile_test
async def test_view_all_pages_to_old_child_and_drills_into_it(tmp_path, size, request):
    db = AgentRunsDB(tmp_path / "runs.db", client_id="history")
    try:
        parent = db.create_run(conversation_id="conv-A", agent_kind="primary")
        for index in range(55):
            child = db.create_run(
                conversation_id="conv-A",
                agent_kind="subagent",
                parent_run_id=parent,
                task=f"Child {index:02d}",
            )
            db.set_status(
                child, "done", result=f"Answer {index:02d}", budget_tokens=index
            )
        db.set_status(parent, "done")
        bridge = _bridge(db)
        app = _build_test_app()
        _configure_native_ready_console(app)
        ensure_console_runtime(app).set_agent_bridge(bridge)
        host = _StyledConsoleHarness(app)
        async with host.run_test(size=size) as pilot:
            console = await _setup_console(pilot, host, bridge)
            assert await console._ensure_console_chat_controller().fleet_wake.wait_for_recovery()
            section = console.query_one(
                "#console-agent-section-subagents", ConsoleInspectorSection
            )
            # Dev auto-opens populated fleets; close it before testing
            # expansion. Since 3e618d7119 the rows land asynchronously, so the
            # one-shot auto-open (and its reveal scroll) comes after setup:
            # wait for it first, or it reopens the section or scrolls the
            # toggle off screen after this close (TASK-39044).
            await _until_fleet_auto_opened(pilot, console)
            section.set_open(False)
            # Closing recomposes the section; its toggle is back once that lands.
            for _ in range(100):
                if console.query("#console-inspector-section-agent-fleet-toggle"):
                    break
                await pilot.pause(0.05)
            # The rail can still scroll after the auto-open's reveal; click
            # only once the toggle is painted where it says it is.
            await _until_painted(pilot, host, console, "#console-inspector-section-agent-fleet-toggle")
            # Expansion is a real click. Its own handler scrolls the new preview.
            assert await pilot.click("#console-inspector-section-agent-fleet-toggle")
            await pilot.pause()
            assert section.open
            assert len(section.query(ConsoleInspectorSectionRow)) == 4
            # The expansion's own reveal scroll lands over a few refreshes.
            try:
                await _until_painted(
                    pilot,
                    host,
                    console,
                    "#console-inspector-section-agent-fleet-view-all",
                    scroll=False,
                )
            except AssertionError:
                pass  # the assertion below names what is painted instead
            tail = console.query_one(
                "#console-inspector-section-agent-fleet-view-all", Button
            )
            _assert_painted_at_own_region(host, tail)
            await pilot.click(tail)
            await pilot.pause()
            from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
                ConsoleAgentHistoryModal,
            )

            modal = host.screen
            assert isinstance(modal, ConsoleAgentHistoryModal)
            await _loaded(pilot, modal)
            table = modal.query_one(DataTable)
            assert table.row_count == 50
            await pilot.click("#agent-history-next")
            await _loaded(pilot, modal)
            assert table.row_count == 5
            await pilot.click("#agent-history-previous")
            await _loaded(pilot, modal)
            assert table.row_count == 50
            await pilot.click("#agent-history-next")
            await _loaded(pilot, modal)
            assert table.row_count == 5
            target = str(table.ordered_rows[-1].key.value)
            table.focus()
            await pilot.press("pagedown")
            await pilot.pause()
            assert (
                str(table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value)
                == target
            )
            task = db.get_run(target)["task"]
            assert task in _painted_text(host, table)
            if size == (120, 35):
                # Hit-test the painted final row, then select it with a real click.
                cell = table._get_cell_region(table.cursor_coordinate)
                x = table.content_region.x + 1
                y = table.content_region.y + cell.y - int(table.scroll_y)
                assert host.screen.get_widget_at(x, y)[0] is table
                assert await pilot.click(offset=(x, y))
            else:
                await pilot.press("enter")
            await pilot.pause()
            assert host.screen is console
            assert console._console_agent_drilldown_run_id == target
            await _scroll_into_view(pilot, console, "#console-agent-section-steps")
            steps = console.query_one("#console-agent-section-steps")
            for _ in range(200):  # the drilled run's steps paint on a later sync
                if "This run:" in _painted_text(host, steps):
                    break
                await pilot.pause(0.05)
            assert "This run:" in _painted_text(host, steps)
    finally:
        db.close()


@pytest.mark.asyncio
async def test_history_error_is_recoverable_and_dismissed_load_is_safe():
    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
    from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
        ConsoleAgentHistoryModal,
    )

    attempts = 0
    entered = threading.Event()
    release = threading.Event()

    def loader(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("private DB details")
        entered.set()
        assert release.wait(5)
        return []

    host = ConsolidatedCSSApp(css_path=BUNDLED_STYLESHEET)
    async with host.run_test(size=(100, 30)) as pilot:
        modal = ConsoleAgentHistoryModal(load_page=loader)
        await host.push_screen(modal)
        await pilot.pause(0.2)
        assert "Refresh to retry" in str(
            modal.query_one("#agent-history-state", Static).renderable
        )
        assert "private DB" not in str(
            modal.query_one("#agent-history-state", Static).renderable
        )
        try:
            await pilot.click("#agent-history-refresh")
            for _ in range(50):
                if entered.is_set():
                    break
                await pilot.pause(0.02)
            assert entered.is_set()
            await pilot.press("escape")
            await pilot.pause()
            assert host.screen is not modal
        finally:
            release.set()
            await pilot.pause(0.1)


@pytest.mark.asyncio
@private_profile_test
async def test_history_remains_reachable_after_a_childless_primary_run(
    tmp_path, request
):
    db = AgentRunsDB(tmp_path / "runs.db", client_id="history")
    try:
        parent = db.create_run(conversation_id="conv-A", agent_kind="primary")
        child = db.create_run(
            conversation_id="conv-A",
            agent_kind="subagent",
            parent_run_id=parent,
            task="Earlier child",
        )
        db.set_status(child, "done", budget_tokens=10)
        db.set_status(parent, "done")
        newer = db.create_run(conversation_id="conv-A", agent_kind="primary")
        db.set_status(newer, "done")
        app = _build_test_app()
        _configure_native_ready_console(app)
        bridge = _bridge(db)
        ensure_console_runtime(app).set_agent_bridge(bridge)
        host = _StyledConsoleHarness(app)
        async with host.run_test(size=(120, 35)) as pilot:
            console = await _setup_console(pilot, host, bridge)
            section = console.query_one(
                "#console-agent-section-subagents", ConsoleInspectorSection
            )
            assert not section.rows
            assert section.styles.display == "block"
            assert await pilot.click("#console-inspector-section-agent-fleet-toggle")
            await pilot.pause()
            tail = section.query_one("#console-inspector-section-agent-fleet-view-all")
            _assert_painted_at_own_region(host, tail)
            assert await pilot.click(tail)
            for _ in range(600):
                if isinstance(host.screen, ConsoleAgentHistoryModal):
                    break
                await pilot.pause(0.05)
            await _loaded(pilot, host.screen)
            assert host.screen.query_one(DataTable).row_count == 1
            await pilot.press("enter")
            await pilot.pause()
            assert console._console_agent_drilldown_run_id == child
    finally:
        db.close()


@pytest.mark.asyncio
async def test_the_list_knows_which_runs_it_showed():
    """Closing it counts as a look at these, and at no other (TASK-48452)."""
    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
    from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
        ConsoleAgentHistoryModal,
    )

    runs = [
        {"id": f"run-{n:02}", "status": "done", "created_at": f"2026-12-24T{99 - n}"}
        for n in range(52)
    ]

    def load(*, before, limit):
        start = 0 if before is None else runs.index(
            next(run for run in runs if run["id"] == before[1])
        ) + 1
        return runs[start : start + limit]

    host = ConsolidatedCSSApp(css_path=BUNDLED_STYLESHEET)
    async with host.run_test(size=(100, 30)) as pilot:
        modal = ConsoleAgentHistoryModal(load_page=load)
        await host.push_screen(modal)
        await _loaded(pilot, modal)
        assert modal.shown == {run["id"]: "done" for run in runs[:50]}
        assert await pilot.click("#agent-history-next")
        for _ in range(80):
            if len(modal.shown) == len(runs):
                break
            await pilot.pause(0.05)
        assert modal.shown == {run["id"]: "done" for run in runs}


@pytest.mark.asyncio
async def test_held_results_warn_before_a_press_and_a_refusal_keeps_the_list_open():
    """TASK-48481: the risk is on screen first, and a refused send says why."""
    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
    from tldw_chatbook.Chat.console_held_results import HeldActions, HeldView
    from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
        ConsoleAgentHistoryModal,
    )

    presses = []

    async def read():
        return HeldView(frozenset({"run-1"}), ("run-1",), may_have_reached=True)

    async def send(run_ids):
        presses.append(run_ids)
        return "Blocked by [b]a hook[/b]."

    async def dismiss(run_ids):
        raise OSError("private path")

    rows = [
        {"id": f"run-{n}", "status": "cancelled", "task": "T", "created_at": "2026"}
        for n in (1, 2)
    ]
    host = ConsolidatedCSSApp(css_path=BUNDLED_STYLESHEET)
    async with host.run_test(size=(100, 30)) as pilot:
        modal = ConsoleAgentHistoryModal(
            load_page=lambda **kwargs: rows, held=HeldActions(read, send, dismiss)
        )
        await host.push_screen(modal)
        await _loaded(pilot, modal)
        held = modal.query_one("#agent-history-held", Static)
        for _ in range(80):
            if held.region.area:
                break
            await pilot.pause(0.05)
        assert "may already have reached Main" in _painted_text(host, held)
        assert str(modal.query_one("#agent-history-send", Button).label) == "Send again"
        table = modal.query_one(DataTable)
        assert "cancelled · held" in _painted_text(host, table)
        assert str(table.get_row("run-2")[0]) == "cancelled"
        assert modal.shown == {"run-1": "cancelled", "run-2": "cancelled"}

        for button, line in (
            ("send", "Blocked by [b]a hook[/b]."),
            ("dismiss", "That did not work. Refresh and try again."),
        ):
            assert await pilot.click(f"#agent-history-{button}")
            for _ in range(80):
                if line in str(held.renderable):
                    break
                await pilot.pause(0.05)
            assert line in _painted_text(host, held)
            assert host.screen is modal
            assert not modal.query_one("#agent-history-send", Button).disabled
        assert presses == [("run-1",)]


@pytest.mark.asyncio
async def test_empty_history_paints_recovery_controls():
    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
    from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
        ConsoleAgentHistoryModal,
    )

    host = ConsolidatedCSSApp(css_path=BUNDLED_STYLESHEET)
    async with host.run_test(size=(100, 30)) as pilot:
        modal = ConsoleAgentHistoryModal(load_page=lambda **kwargs: [])
        await host.push_screen(modal)
        await _loaded(pilot, modal)
        state = modal.query_one("#agent-history-state", Static)
        assert "No saved sub-agent runs" in _painted_text(host, state)
        assert not modal.query_one("#agent-history-held-actions").display
        assert modal.query_one("#agent-history-previous", Button).disabled
        assert modal.query_one("#agent-history-next", Button).disabled
        assert await pilot.click("#agent-history-close")
        await pilot.pause()
        assert host.screen is not modal


@pytest.mark.asyncio
@private_profile_test
async def test_history_selection_rechecks_conversation_and_agent_kind(
    tmp_path, monkeypatch, request
):
    db = AgentRunsDB(tmp_path / "runs.db", client_id="history")
    try:
        parent = db.create_run(conversation_id="conv-A", agent_kind="primary")
        child = db.create_run(
            conversation_id="conv-A", agent_kind="subagent", parent_run_id=parent
        )
        foreign = db.create_run(conversation_id="conv-B", agent_kind="subagent")
        bridge = _bridge(db)
        app = _build_test_app()
        _configure_native_ready_console(app)
        bridge = _bridge(db)
        ensure_console_runtime(app).set_agent_bridge(bridge)
        host = _StyledConsoleHarness(app)
        async with host.run_test(size=(180, 48)) as pilot:
            console = await _setup_console(pilot, host, bridge)
            callbacks = []
            monkeypatch.setattr(
                host, "push_screen", lambda modal, callback: callbacks.append(callback)
            )
            console._agent.open_fleet_history()
            callbacks[0](foreign)
            callbacks[0](parent)
            assert console._console_agent_drilldown_run_id is None
            console._character._current_console_rail_conversation_id = lambda: "conv-B"
            callbacks[0](child)
            assert console._console_agent_drilldown_run_id is None
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("superseded", [False, True], ids=["one-write", "superseded"])
@private_profile_test
async def test_a_config_write_keeps_a_collapsed_fleet_collapsed_with_its_rows(
    tmp_path, superseded, request
):
    """A config write re-keys the historical read; the rows stay (TASK-39044).

    The read's key holds the config identity. Before, a re-key served empty
    rows until the new read landed, which reset the fleet's auto-open and
    dismissed flags: the section the user collapsed opened again and the
    rail scrolled to it. Here the config write is a Settings save of the
    display cap the historical rows are cut to. ``superseded`` holds the
    re-keyed read and makes a second write before it returns, so that read
    lands under a stale key and must not drop the rows it carried.
    """
    import asyncio
    import threading

    from tldw_chatbook import config

    db = AgentRunsDB(tmp_path / "runs.db", client_id="history")
    try:
        parent = db.create_run(conversation_id="conv-A", agent_kind="primary")
        for index in range(6):
            child = db.create_run(
                conversation_id="conv-A",
                agent_kind="subagent",
                parent_run_id=parent,
                task=f"Child {index}",
            )
            db.set_status(child, "done", result="ok", budget_tokens=index)
        db.set_status(parent, "done")
        bridge = _bridge(db)
        app = _build_test_app()
        _configure_native_ready_console(app)
        ensure_console_runtime(app).set_agent_bridge(bridge)
        host = _StyledConsoleHarness(app)
        entered, release = threading.Event(), threading.Event()
        async with host.run_test(size=(180, 48)) as pilot:
            console = await _setup_console(pilot, host, bridge)
            section = console.query_one(
                "#console-agent-section-subagents", ConsoleInspectorSection
            )
            await _until_fleet_auto_opened(pilot, console)
            await _scroll_into_view(
                pilot, console, "#console-inspector-section-agent-fleet-toggle"
            )
            assert await pilot.click("#console-inspector-section-agent-fleet-toggle")
            await pilot.pause()
            assert not section.open and section.rows
            derive = bridge._derive_historical_snapshot

            def held_once(*args, **kwargs):
                if entered.is_set():
                    return derive(*args, **kwargs)
                entered.set()
                assert release.wait(5)
                value = derive(*args, **kwargs)
                # The second write lands as this re-read returns, so it
                # returns under a stale key with no sync in between.
                settings_save(2)
                return value

            if superseded:
                bridge._derive_historical_snapshot = held_once

            def settings_save(step: int) -> None:
                before = config.current_config_identity()
                assert config.save_setting_to_cli_config(
                    "console",
                    "tool_result_display_chars",
                    config.DEFAULT_CONSOLE_TOOL_RESULT_DISPLAY_CHARS + step,
                )
                assert config.current_config_identity() != before, (
                    "precondition: the save must be a real config write"
                )

            try:
                settings_save(1)
                console._sync_console_agent_section()
                if superseded:
                    assert await asyncio.to_thread(entered.wait, 5)
                    held = console._agent._console_historical_read
                    release.set()
                    await held["worker"].wait()
            finally:
                release.set()
            # No explicit sync from here: after a superseded read only the
            # coalesced fleet sync it requests can re-key and read again.
            await pilot.pause()
            assert section.rows, "the re-keyed read blanked the fleet rows"
            for _ in range(200):
                state = console._agent._console_historical_read
                if (
                    state is not None
                    and state["value"] is not None
                    and state["key"][3] == config.current_config_identity()
                ):
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError("the re-keyed historical read never landed")
            await pilot.pause(0.2)
            assert not section.open, (
                "a config write re-opened the fleet section the user collapsed"
            )
            assert section.rows
    finally:
        db.close()


@pytest.mark.asyncio
async def test_expansion_scrolls_once_and_in_place_refresh_preserves_reading_position():
    from Tests.UI.test_console_inspector_section import _ScrolledSectionHarness

    section = ConsoleInspectorSection(
        title="Agents",
        section_id="agents",
        rows=_rows(12),
        summary="12 done",
        max_visible_rows=4,
        view_all_label="View all runs",
        open=False,
        scroll_on_expand=True,
    )
    host = _ScrolledSectionHarness(section)
    async with host.run_test(size=(70, 20)) as pilot:
        section.set_open(True)

        def tail_painted() -> bool:
            # The expansion lays out and scrolls over several refreshes; a
            # loaded machine needs more than one fixed pause (TASK-39044).
            tails = section.query("#console-inspector-section-agents-view-all")
            if not tails:
                return False
            region = tails.first().region
            try:
                return host.get_widget_at(region.x + 1, region.y)[0] is tails.first()
            except Exception:  # noqa: BLE001 - nothing painted there yet
                return False

        for _ in range(200):
            await pilot.pause(0.05)
            if tail_painted():
                break
        tail = section.query_one("#console-inspector-section-agents-view-all")
        _assert_painted_at_own_region(host, tail)
        scroll = host.query_one("#scroll")
        assert scroll.scroll_y > 0
        scroll.scroll_to(y=0, animate=False)
        await pilot.pause()
        changed = list(section.rows)
        changed[0] = replace(changed[0], secondary_text="new detail")
        section.sync_state(
            ConsoleInspectorSectionState(rows=tuple(changed), summary="12 done")
        )
        await pilot.pause(0.2)
        assert scroll.scroll_y == 0
        assert section.recompose_count == 0


@pytest.mark.asyncio
async def test_a_page_arriving_while_history_closes_paints_nothing():
    """TASK-47106 survey: Close while a page loads. Closing drops the table
    before Textual unmounts the modal, and a page that arrived in between
    passed the ``is_mounted`` guard, queried the dropped table, and the
    worker's ``NoMatches`` ended the app."""
    import asyncio

    from textual.worker import WorkerState

    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.Console.console_agent_history_modal import (
        ConsoleAgentHistoryModal,
    )

    entered, release, hold = threading.Event(), threading.Event(), asyncio.Event()

    def loader(**kwargs):
        entered.set()
        release.wait(5)
        return []

    host = ConsolidatedCSSApp(css_path=BUNDLED_STYLESHEET)
    async with host.run_test(size=(100, 30)):
        modal = ConsoleAgentHistoryModal(load_page=loader)
        await host.push_screen(modal)
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            (worker,) = [w for w in host.workers if w.group == "agent-history-page"]
            hold_exit(modal.query_one(".console-modal-header"), hold)
            # Not pilot.press: it waits for the held modal to go idle.
            modal.query_one("#agent-history-close", Button).press()
            await until(lambda: not modal.query(DataTable))
            release.set()
            await until(lambda: worker.is_finished)
        finally:
            release.set()
            hold.set()
        await until(lambda: not modal.is_attached)
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert host.is_running
