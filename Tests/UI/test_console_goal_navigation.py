"""Goal palette and review routing bind selected conversations rather than foreground."""

import pytest

pytestmark = pytest.mark.bootstrap_profile

from Tests.Chat.test_goal_conversation_provisioning import stores as _stores_fixture
from Tests.UI.app_factory import _build_test_app
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
from Tests.UI.test_console_goal_command import wait_until
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

stores = _stores_fixture


@pytest.mark.asyncio
async def test_palette_discovers_and_opens_goal_history(stores):
    app = _build_test_app()
    app.chachanotes_db = stores[1].db
    app.workspace_registry_service = stores[2]
    app.local_chat_conversation_service = ChatConversationService(stores[1].db)
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=app.local_chat_conversation_service, server_service=None
    )
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        console = host.screen
        provider = ConsoleCommandProvider(console)
        commands = [hit async for hit in provider.discover()]
        hits = [hit for hit in commands if "Goal runs" in hit.text]
        assert hits, "Goal history is missing from the actual palette"
        hits[0].command()
        for _ in range(200):
            if host.screen.query("#goal-history"):
                break
            await pilot.pause(0.02)
        assert host.screen.query("#goal-history")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (160, 44)])
async def test_production_styles_keep_goal_actions_visible_and_keyboard_accessible(
    stores, monkeypatch, tmp_path, size
):
    import os
    from pathlib import Path

    from textual.widgets import Button

    from Tests.Agents.test_goal_progress import run_verifier
    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
    from tldw_chatbook.Widgets.Console.console_goal_setup_modal import (
        ConsoleGoalSetupModal,
    )
    from tldw_chatbook.Widgets.Console.console_goal_status import ConsoleGoalStatus

    co, goal, result, *_ = await run_verifier(stores, monkeypatch, tmp_path, human=True)
    co.service.checkpoint(result)
    app = _build_test_app()
    app.chachanotes_db = stores[1].db
    app.workspace_registry_service = stores[2]
    app.local_chat_conversation_service = ChatConversationService(stores[1].db)
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=app.local_chat_conversation_service, server_service=None
    )

    class StyledConsole(ConsoleHarness):
        CSS_PATH = str(BUNDLED_STYLESHEET)

    host = StyledConsole(app)
    async with host.run_test(size=size) as pilot:
        await pilot.pause()
        console = host.screen
        # Real rail opener; a collapsed fresh-profile rail is not geometry evidence.
        console._ensure_console_chat_controller().store.ensure_session(
            title="Goal review"
        )
        console._reveal_console_inspector_rail()
        await pilot.pause()
        assert console._current_console_rail_state().right_open
        rail = console.query_one("#console-right-rail")
        assert rail.display and rail.region.width > 0
        await pilot.pause()
        host.push_screen(ConsoleGoalStatus(co, goal.id))
        await pilot.pause()
        await wait_until(
            pilot,
            lambda: (
                host.screen.snapshot is not None
                and host.screen.query_one("#goal-review", Button).display
            ),
        )
        review = host.screen.query_one("#goal-review", Button)
        close = host.screen.query_one("#goal-close", Button)
        for button in (review, close):
            assert host.screen.region.contains_region(button.region)
            assert str(button.label) in host.export_screenshot()
        review.focus()
        await pilot.press("enter")
        await wait_until(
            pilot, lambda: host.screen.query_one("#goal-accept", Button).display
        )
        assert host.screen.query_one("#goal-accept", Button).display
        target = os.environ.get("TLDW_GOAL_SCREENSHOT_DIR")
        if target:
            Path(target).mkdir(parents=True, exist_ok=True)
            Path(target, f"goal-review-{size[0]}x{size[1]}.svg").write_text(
                host.export_screenshot()
            )
        await pilot.press("escape")

        async def no_start(request, launch_id):
            pytest.fail("Geometry inspection must not dispatch a provider")

        host.push_screen(
            ConsoleGoalSetupModal(
                goal.request,
                start=no_start,
                bindings=(goal.request.binding,),
                tool_ids=goal.request.tool_scope.catalog_tools,
                configure=lambda *args: None,
            )
        )
        await pilot.pause()
        start = host.screen.query_one("#goal-start", Button)
        assert host.screen.region.contains_region(start.region)
        start.focus()
        await pilot.pause()
        assert host.focused is start
        import html

        assert "Review launch" in html.unescape(host.export_screenshot()).replace(
            "\xa0", " "
        )
        if target:
            Path(target, f"goal-setup-{size[0]}x{size[1]}.svg").write_text(
                host.export_screenshot()
            )
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_changes_control_opens_exact_saved_iteration_and_conversation(
    stores, monkeypatch, tmp_path
):
    import asyncio

    from Tests.Agents.test_goal_progress import run_verifier
    from Tests.UI.test_console_goal_controls import GoalHarness, click_goal
    from tldw_chatbook.UI.Console_Modules.goals import ConsoleGoalsController

    co, goal, result, *_ = await run_verifier(stores, monkeypatch, tmp_path, human=True)
    saved = co.service.checkpoint(result)
    opened = []
    ui = ConsoleGoalsController(
        app_instance=None,
        get_controller=lambda: co.controller,
        get_coordinator=lambda: co,
        push_screen=lambda *args: None,
        run_worker=asyncio.create_task,
        open_changes=lambda run_id, **kw: opened.append((run_id, kw)),
    )
    app = GoalHarness(co, goal.id)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.screen.review_changes = ui.review_changes
        app.screen.load_goal()
        assert await click_goal(pilot, "#goal-changes")
        await wait_until(pilot, lambda: bool(opened))
        assert opened == [
            (
                result.native_run_id,
                {
                    "conversation_id": goal.conversation_id,
                    "review_workspace_roots": (goal.request.binding.locator,),
                },
            )
        ]
        assert hasattr(co.service, "checkpoint_run_id"), (
            "exact iteration lookup belongs to the service"
        )
        assert (
            co.service.checkpoint_run_id(goal.id, saved.checkpoints[-1].id)
            == result.native_run_id
        )
        with pytest.raises(ValueError):
            co.service.checkpoint_run_id(goal.id, "foreign")


@pytest.mark.asyncio
async def test_older_history_reaches_retained_goal_behind_newer_tombstones(
    stores, monkeypatch
):
    import asyncio
    from types import SimpleNamespace

    from textual.app import App
    from textual.widgets import DataTable

    from Tests.Chat.test_console_goal_dispatch import build_goal_rig
    from tldw_chatbook.UI.Console_Modules.goals import ConsoleGoalsController

    old, _, _, controller, co, gateway, calls = build_goal_rig(stores, monkeypatch)
    old = co.service.pause(old.id)
    for number in range(50):
        newer = co.service.create(old.request, launch_id=f"history-{number}")
        co.service.pause(newer.id)
        co.service.remove_payloads(newer.id)
    assert old.id not in {g.id for g in co.service.list_goals()}
    app = App(css_path=str(BUNDLED_STYLESHEET))
    ui = ConsoleGoalsController(
        app_instance=SimpleNamespace(
            notify=lambda *args, **kwargs: pytest.fail(str(args))
        ),
        get_controller=lambda: controller,
        get_coordinator=lambda: co,
        push_screen=app.push_screen,
        run_worker=asyncio.create_task,
        open_changes=lambda *args, **kw: None,
    )
    try:
        async with app.run_test() as pilot:
            ui.open_history()
            await wait_until(pilot, lambda: bool(app.screen.query("#goal-history")))
            await wait_until(
                pilot,
                lambda: hasattr(app.screen, "rows") and len(app.screen.rows) == 50,
            )
            await pilot.pause()
            assert len(app.screen.rows) == 50
            assert all(g.status == "removed" for g in app.screen.rows)
            assert await pilot.click("#goal-history-older")
            await wait_until(
                pilot, lambda: hasattr(app.screen, "rows") and len(app.screen.rows) == 1
            )
            await pilot.pause()
            assert len(app.screen.rows) == 1
            assert app.screen.rows[0].id == old.id
            assert await pilot.click("#goal-history-newer")
            await wait_until(
                pilot,
                lambda: hasattr(app.screen, "rows") and len(app.screen.rows) == 50,
            )
            await pilot.pause()
            assert len(app.screen.rows) == 50
            assert await pilot.click("#goal-history-older")
            await wait_until(
                pilot, lambda: hasattr(app.screen, "rows") and len(app.screen.rows) == 1
            )
            await pilot.pause()
            table = app.screen.query_one("#goal-history", DataTable)
            assert table.row_count == 1
            assert app.screen.selected_goal_id == old.id
            assert await pilot.click("#goal-history-open")
            await wait_until(
                pilot,
                lambda: (
                    getattr(app.screen, "goal_id", None) == old.id
                    and app.screen.snapshot is not None
                ),
            )
            await pilot.pause()
            assert app.screen.goal_id == old.id
            assert await pilot.click("#goal-remove")
            await wait_until(pilot, lambda: bool(app.screen.query("#confirm-button")))
            assert await pilot.click("#confirm-button")
            await wait_until(
                pilot, lambda: co.service.get(old.id).status == "removed"
            )
            removed = co.service.get(old.id)
            assert removed.status == "removed" and removed.request is None
            assert removed.accounting.used == old.accounting.used
            assert removed.accounting.reserved == old.accounting.reserved
            assert not calls
    finally:
        await co.shutdown()
        await gateway.aclose()


@pytest.mark.asyncio
async def test_goal_history_uses_datatable_and_status_humanizes_evidence(
    stores, monkeypatch, tmp_path
):
    """F-30: scannable DataTable history and human-readable goal evidence/status."""
    from textual.app import App
    from textual.widgets import DataTable, Static

    from Tests.Agents.test_goal_progress import run_verifier
    from tldw_chatbook.Widgets.Console.console_goal_status import (
        ConsoleGoalHistory,
        ConsoleGoalStatus,
    )

    co, goal, result, *_ = await run_verifier(stores, monkeypatch, tmp_path, human=True)
    co.service.checkpoint(result)
    rows = co.service.list_goals()
    opened: list[str] = []

    app = App(css_path=str(BUNDLED_STYLESHEET))
    async with app.run_test(size=(100, 32)) as pilot:
        history = ConsoleGoalHistory(
            rows,
            open_goal=opened.append,
            new_goal=lambda: None,
        )
        await app.push_screen(history)
        await pilot.pause()

        table = history.query_one("#goal-history", DataTable)
        assert table.row_count == len(rows)
        headings = [str(col.label) for col in table.columns.values()]
        assert headings == ["Status", "Updated", "Details", "Run"]
        await pilot.press("enter")
        await pilot.pause()
        assert opened == [rows[0].id]

        status = ConsoleGoalStatus(co, goal.id)
        await app.push_screen(status)
        await wait_until(
            pilot,
            lambda: (
                status.snapshot is not None
                and bool(str(status.query_one("#goal-evidence", Static).render()))
            ),
        )
        evidence_copy = str(status.query_one("#goal-evidence", Static).render())
        report_copy = str(status.query_one("#goal-report", Static).render())
        assert "passed=" not in evidence_copy
        assert "Passed" in evidence_copy
        assert "Artifact " not in report_copy
        assert "Checkpoint " not in report_copy
