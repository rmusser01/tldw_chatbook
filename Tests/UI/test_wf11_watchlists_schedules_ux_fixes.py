"""Regression tests for Tier 3 Workflow #11 Watchlists & Schedules UX fixes.

Covers F-11.1 through F-11.8:
- F-11.1: TaskDetail lifecycle buttons fit cleanly at 120x40 with zero clipping.
- F-11.2: AutomationDefinitionForm and ReminderForm open at top (scroll_y == 0)
  with the first required field focused/visible, and #automation-model fits.
- F-11.3: Pressing 's' in local-only mode agrees with the header status and
  never claims "Server configured but not reachable".
- F-11.4 & F-11.7: Watchlists '?' (question_mark) binding opens help, baseline
  footer hints render and restore after #sources-table blur, header bar is
  1 row tall, and every section tab (including Overview) fits at 80x24.
- F-11.5: SCHEDULES_SHORTCUTS leads with high-frequency verbs visible at 80x24.
- F-11.6: WorkbenchHostScreen / ResultsHostScreen replace raw Textual Footer()
  with a compact single-row shortcut bar without duplicating Palette hints.
- F-11.8: TaskInspector does not mid-word wrap 'version 0' at 120x40.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Button, Footer, Input, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.schedules_test_helpers import (
    MockSchedulingDB,
    MockSchedulingServiceMixin,
    MockServerClient,
    select_schedules_row,
    settle_schedules_workbench,
    wait_for_schedules_queue,
)
from Tests.Watchlists.waits import until
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.models import ReminderTask, ScheduleKind
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.UI.Screens.scheduling.forms.automation_definition_form import (
    AutomationDefinitionForm,
)
from tldw_chatbook.UI.Screens.scheduling.forms.reminder_form import ReminderForm
from tldw_chatbook.UI.Screens.scheduling.results_tab import ResultsHostScreen, ResultsTab
from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import SchedulesWorkbench
from tldw_chatbook.UI.Screens.scheduling.workbench_host_screen import (
    WorkbenchHostScreen,
)
from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
    WatchlistsCollectionsScreen,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = pytest.mark.bootstrap_profile

_CSS_DIR = Path(__file__).resolve().parents[2] / "tldw_chatbook" / "css"
_SCHEDULING_SHEETS = [
    *(str(p) for p in APP_STYLESHEETS),
    str(_CSS_DIR / "screen_feature_scheduling.tcss"),
]
_WATCHLISTS_SHEETS = [
    *(str(p) for p in APP_STYLESHEETS),
    str(_CSS_DIR / "screen_feature_watchlists.tcss"),
]


class _SchedulingApp(ConsolidatedCSSApp):
    scheduling_service = None
    runtime_policy = None


class _EmptyWatchlistsScopeService:
    """Minimal local scope service stub so Watchlists workers settle cleanly."""

    def list_watch_items(self, **_kwargs):
        return []

    def list_items(self, **_kwargs):
        return []

    def list_reader_items_page(self, **_kwargs):
        from tldw_chatbook.Subscriptions.watchlist_item_page import WatchlistItemPage

        return WatchlistItemPage(items=[], has_next=False)

    def count_reader_item_arrivals(self, **_kwargs):
        return 0

    def list_runs(self, **_kwargs):
        return []

    def list_alert_rules(self, **_kwargs):
        return []

    def list_notifications(self, **_kwargs):
        return []


class _WatchlistsStubApp(ConsolidatedCSSApp):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.watchlist_scope_service = _EmptyWatchlistsScopeService()
        self.watchlist_bundle_service = None
        self.notifications_inbox_controller = None


def _rendered_lines(screen) -> list[str]:
    strips = screen._compositor.render_strips()
    return ["".join(seg.text for seg in strip) for strip in strips]


# ---------------------------------------------------------------------------
# F-11.4 & F-11.7: Watchlists '?' binding, baseline footer, header bar, 80x24 tabs
# ---------------------------------------------------------------------------


def test_watchlists_bindings_use_question_mark_not_question() -> None:
    keys = [
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in WatchlistsCollectionsScreen.BINDINGS
    ]
    assert "question_mark" in keys
    assert "question" not in keys


@pytest.mark.asyncio
async def test_watchlists_question_mark_help_footer_and_80x24_tabs() -> None:
    app = _WatchlistsStubApp(css_path=_WATCHLISTS_SHEETS)
    async with app.run_test(size=(80, 24)) as pilot:
        screen = WatchlistsCollectionsScreen(app_instance=app)
        await app.push_screen(screen)
        await pilot.pause(0.2)

        # Baseline footer hints registered on mount
        footer = screen.query_one(AppFooterStatus)
        footer_text = str(footer.query_one("#footer-key-quit", Static).render())
        assert "1-7 sections" in footer_text, footer_text
        assert "n new" in footer_text, footer_text

        # Restored after sources-table blur
        screen.register_footer_shortcuts(
            source="sources-table", shortcuts=(("Space", "toggle source"),)
        )
        screen._clear_selection_hints()
        await pilot.pause()
        restored_text = str(footer.query_one("#footer-key-quit", Static).render())
        assert "1-7 sections" in restored_text, restored_text

        # Header bar collapsed to 1 row (no stray blank rows below backend Select)
        header_bar = screen.query_one("#watchlists-header-bar")
        assert header_bar.region.height == 1, header_bar.region

        # Every section tab fits inside 80 cols with Overview painted: the main
        # row, then the row Activity opens (ADR-402).
        def assert_tabs_fit(*sections: str) -> None:
            for section in sections:
                tab = screen.query_one(f"#wl-tab-{section}", Button)
                assert tab.region.width > 0, (section, tab.region)
                assert tab.region.right <= 80, (section, tab.region)

        assert_tabs_fit("items", "sources", "activity", "artifacts")
        await pilot.press("7")
        activity = screen.query_one("#wl-activity-tabs")
        await until(pilot, lambda: activity.region.width, "the Activity row")
        assert_tabs_fit("runs", "rules", "notifications", "overview")
        overview_tab = screen.query_one("#wl-tab-overview", Button)
        tab_row = _rendered_lines(screen)[overview_tab.region.y]
        assert "Overview" in tab_row, tab_row

        # Pressing ? (question_mark) triggers quick help notification
        overview_tab.focus()
        await pilot.pause()
        before = len(app._notifications)
        await pilot.press("question_mark")
        await pilot.pause(0.1)
        new_msgs = [n.message for n in list(app._notifications)[before:]]
        assert any("1=Read" in m or "n=new" in m for m in new_msgs), new_msgs


# ---------------------------------------------------------------------------
# F-11.1 & F-11.8: TaskDetail lifecycle buttons & TaskInspector wrap at 120x40
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedules_task_detail_buttons_and_inspector_at_120x40(tmp_path) -> None:
    db = ScheduledTasksDB(tmp_path / "sched.db")
    service = SchedulingService(db=db, runtime_source="local")
    db.create_reminder_task(
        owner_id="local",
        title="Morning radar check",
        body="Review overnight research updates.",
        schedule_kind="recurring",
        cron="0 9 * * *",
        timezone="UTC",
        enabled=True,
    )
    app = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    app.scheduling_service = service
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            workbench = SchedulesWorkbench(app_instance=app)
            await app.push_screen(workbench)
            await wait_for_schedules_queue(pilot, rows=1)
            await select_schedules_row(pilot)
            await settle_schedules_workbench(pilot, workbench)

            detail_pane = workbench.query_one("#scheduling-detail-pane")
            for button_id in (
                "scheduling-edit-task",
                "scheduling-run-now",
                "scheduling-enable-task",
                "scheduling-disable-task",
                "scheduling-delete-task",
            ):
                btn = workbench.query_one(f"#{button_id}", Button)
                assert btn.display, button_id
                assert btn.region.width > 0, (button_id, btn.region)
                assert btn.region.right <= detail_pane.content_region.right, (
                    f"{button_id} clips right edge: btn={btn.region}, "
                    f"pane_content={detail_pane.content_region}"
                )

            inspector_pane = workbench.query_one("#scheduling-inspector-pane")
            lines = _rendered_lines(workbench)
            inspector_text = "\n".join(
                line[inspector_pane.region.x : inspector_pane.region.right]
                for line in lines[inspector_pane.region.y : inspector_pane.region.bottom]
            )
            assert "version" in inspector_text, inspector_text
            assert "versio\n" not in inspector_text, inspector_text
    finally:
        db.close()


# ---------------------------------------------------------------------------
# F-11.2: AutomationDefinitionForm & ReminderForm top-of-form open & #automation-model fit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)], ids=["120x40", "80x24"])
async def test_scheduling_forms_open_at_top_and_model_fits(tmp_path, size) -> None:
    db = ScheduledTasksDB(tmp_path / "forms.db")
    service = SchedulingService(db=db, runtime_source="local")
    width, _height = size
    app = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    try:
        async with app.run_test(size=size) as pilot:
            auto_form = AutomationDefinitionForm(service=service)
            await app.push_screen(auto_form)
            await pilot.pause(0.2)

            box = auto_form.query_one("#automation-form-box", VerticalScroll)
            name_input = auto_form.query_one("#automation-name", Input)
            model_input = auto_form.query_one("#automation-model", Input)
            assert box.scroll_y == 0
            assert auto_form.focused is name_input
            assert box.content_region.y <= name_input.region.y < box.content_region.bottom
            assert model_input.region.width > 0
            assert model_input.region.right <= box.content_region.right
            assert model_input.region.right <= width

            await pilot.press("escape")
            await pilot.pause(0.1)

            rem_form = ReminderForm()
            await app.push_screen(rem_form)
            await pilot.pause(0.2)

            rbox = rem_form.query_one("#reminder-form-box", VerticalScroll)
            title_input = rem_form.query_one("#reminder-title", Input)
            assert rbox.scroll_y == 0
            assert rem_form.focused is title_input
            assert rbox.content_region.y <= title_input.region.y < rbox.content_region.bottom
    finally:
        db.close()


# ---------------------------------------------------------------------------
# F-11.3: Honest 's' sync feedback in local-only mode
# ---------------------------------------------------------------------------


class _LocalPolicyRefusedService(MockSchedulingServiceMixin):
    """Models a fresh local profile whose placeholder URL is refused by policy."""

    def __init__(self, *, notifications_service: object | None = None, reachable=None, permission_denied=True):
        self.db = MockSchedulingDB()
        self.server_client = MockServerClient(notifications_service=notifications_service)
        self._server_reachable = reachable
        self._server_permission_denied = permission_denied

    @property
    def server_reachable(self):
        return self._server_reachable

    @property
    def server_permission_denied(self):
        return self._server_permission_denied

    async def refresh_server_reachability(self) -> bool:
        return bool(self._server_reachable)

    async def list_tasks(self, owner_id=None, include_projections=True):
        return [
            ReminderTask(
                id="t-1",
                title="Local task",
                schedule_kind=ScheduleKind.ONE_TIME,
                run_at=datetime(2099, 1, 1, tzinfo=timezone.utc),
            )
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "notifications_service,reachable,permission_denied,expect_local_only",
    [
        # Placeholder active_server_id refused by local policy (header shows Local only)
        (object(), None, True, True),
        # No notifications_service configured despite truthy active_server_id
        (None, False, False, True),
        # Genuinely configured server whose probe failed
        (object(), False, False, False),
    ],
    ids=["policy-refused-local", "no-client-configured", "configured-unreachable"],
)
async def test_sync_now_matches_local_only_vs_configured_unreachable(
    notifications_service, reachable, permission_denied, expect_local_only
) -> None:
    app = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    app.scheduling_service = _LocalPolicyRefusedService(
        notifications_service=notifications_service,
        reachable=reachable,
        permission_denied=permission_denied,
    )
    app.runtime_policy = SimpleNamespace(
        state=SimpleNamespace(active_server_id="http://localhost:8000")
    )
    async with app.run_test(size=(120, 40)) as pilot:
        workbench = SchedulesWorkbench(app_instance=app)
        await app.push_screen(workbench)
        await pilot.pause(0.2)

        before = len(app._notifications)
        await workbench.action_sync_now()
        await pilot.pause(0.1)
        messages = [n.message for n in list(app._notifications)[before:]]
        assert messages
        if expect_local_only:
            assert any("Local only" in m for m in messages), messages
            assert not any("Server configured" in m for m in messages), messages
        else:
            assert any("Server configured but not reachable" in m for m in messages), messages


# ---------------------------------------------------------------------------
# F-11.5 & F-11.6: Schedules footer ordering at 80x24 & ResultsHostScreen footer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedules_footer_leads_with_create_at_80x24() -> None:
    assert [k for k, _ in SchedulesWorkbench.SCHEDULES_SHORTCUTS[:5]] == [
        "n",
        "/",
        "e",
        "space",
        "d",
    ]
    app = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    async with app.run_test(size=(80, 24)) as pilot:
        workbench = SchedulesWorkbench(app_instance=app)
        await app.push_screen(workbench)
        await pilot.pause(0.1)
        footer_text = str(
            workbench.query_one(AppFooterStatus)
            .query_one("#footer-key-quit", Static)
            .render()
        )
        assert "n create" in footer_text, footer_text


@pytest.mark.asyncio
async def test_results_host_screen_replaces_raw_footer_without_palette_duplication() -> None:
    app = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    async with app.run_test(size=(120, 40)) as pilot:
        host = ResultsHostScreen(
            lambda: ResultsTab(initial_results=[], initial_definitions_by_id={}),
            title="Automation results",
            service=None,
            query=lambda: ([], {}, 0),
            unread_ids=lambda: [],
        )
        await app.push_screen(host)
        await pilot.pause(0.1)

        assert len(host.query(Footer)) == 0
        bar = host.query_one("#workbench-host-footer-status", Static)
        bar_text = str(bar.render())
        assert "Esc back" in bar_text
        assert "r read" in bar_text
        rendered = "\n".join(_rendered_lines(host))
        assert rendered.count("Palette") <= 1

        # Generic WorkbenchHostScreen also omits raw Footer
        await pilot.press("escape")
        await pilot.pause(0.1)
        generic = WorkbenchHostScreen(lambda: Static("body"), title="Overlay")
        await app.push_screen(generic)
        await pilot.pause(0.1)
        assert len(generic.query(Footer)) == 0
        bar_generic = str(
            generic.query_one("#workbench-host-footer-status", Static).render()
        )
        assert "Esc back" in bar_generic
        assert "\n".join(_rendered_lines(generic)).count("Palette") <= 1


@pytest.mark.asyncio
async def test_schedules_header_and_sync_now_handle_pending_probe_and_policy_refusal() -> None:
    """_sync_header_status and action_sync_now agree when server_reachable is None."""
    from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader

    # Case 1: server_reachable is None & server_permission_denied=True -> Local only
    app_local = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    app_local.scheduling_service = _LocalPolicyRefusedService(
        notifications_service=object(),
        reachable=None,
        permission_denied=True,
    )
    app_local.runtime_policy = SimpleNamespace(
        state=SimpleNamespace(active_server_id="http://localhost:8000")
    )
    async with app_local.run_test(size=(120, 40)) as pilot:
        wb = SchedulesWorkbench(app_instance=app_local)
        await app_local.push_screen(wb)
        await pilot.pause(0.2)
        header = wb.query_one("#schedules-destination-header", DestinationHeader)
        assert header.state.status == "empty"
        assert "Local only" in header.state.status_label

    # Case 2: server_reachable is None & server_permission_denied=False -> Checking sync status
    app_pending = _SchedulingApp(css_path=_SCHEDULING_SHEETS)
    app_pending.scheduling_service = _LocalPolicyRefusedService(
        notifications_service=object(),
        reachable=None,
        permission_denied=False,
    )
    app_pending.runtime_policy = SimpleNamespace(
        state=SimpleNamespace(active_server_id="http://localhost:8000")
    )
    async with app_pending.run_test(size=(120, 40)) as pilot:
        wb = SchedulesWorkbench(app_instance=app_pending)
        await app_pending.push_screen(wb)
        await pilot.pause(0.2)
        header = wb.query_one("#schedules-destination-header", DestinationHeader)
        assert header.state.status == "loading"
        assert "Checking sync status" in header.state.status_label

        before = len(app_pending._notifications)
        await wb.action_sync_now()
        await pilot.pause(0.1)
        messages = [n.message for n in list(app_pending._notifications)[before:]]
        assert any("Checking sync status" in m for m in messages), messages


@pytest.mark.asyncio
async def test_watchlists_leaving_sources_clears_sources_table_hints_and_restores_baseline() -> None:
    """Switching away from sources clears sources-table hints and restores WATCHLISTS_SHORTCUTS."""
    app = _WatchlistsStubApp(css_path=_WATCHLISTS_SHEETS)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = WatchlistsCollectionsScreen(app_instance=app)
        await app.push_screen(screen)
        await pilot.pause(0.2)

        screen.active_section = "sources"
        await pilot.pause(0.1)
        screen.register_footer_shortcuts(
            source="sources-table", shortcuts=(("Space", "toggle source"),)
        )
        await pilot.pause()
        footer = screen.query_one(AppFooterStatus)
        assert any(a.key == "Space" for a in footer._context_actions)

        screen.active_section = "items"
        await pilot.pause(0.1)
        assert not any(a.key == "Space" for a in footer._context_actions)
        restored_text = str(footer.query_one("#footer-key-quit", Static).render())
        assert "1-7 sections" in restored_text, restored_text
        assert "n new" in restored_text, restored_text
