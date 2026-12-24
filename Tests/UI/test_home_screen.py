from pathlib import Path
from unittest.mock import Mock

import pytest
from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.Constants import (
    CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_INGEST,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    MEDIA_BROWSE_SUBVIEW_READ_IT_LATER,
    MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW,
    TAB_LIBRARY,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Home.active_work_adapter import (
    HomeConsoleLaunch,
    HomeControlAction,
    HomeControlResult,
    HomeControlResultStatus,
)
from tldw_chatbook.Home.dashboard_state import (
    HOME_FLASHCARDS_DUE_ROW_ID,
    HomeActiveWorkItem,
    HomeDashboardInput,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    HandoffChannel,
)
from tldw_chatbook.UI.Screens import home_screen as home_screen_module
from tldw_chatbook.UI.Screens.home_screen import HomeScreen
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app, set_runtime_source_state
from Tests.UI.consolidated_css import ConsolidatedCSSApp


HOME_TEST_SIZE = (160, 40)
HOME_MOUNT_PAUSE = 0.1
HOME_FOLLOWUP_ROW_MAX_HEIGHT = 6


@pytest.fixture(autouse=True)
def _stub_home_rail_preferences_cli_fallback(monkeypatch):
    """Isolate ``HomeScreen`` construction from the real on-disk CLI config.

    ``_home_rail_preferences`` (C4) falls back to ``get_cli_setting`` when
    ``app_config`` has no in-memory ``home.rail_state`` yet -- the same
    restart-persistence fix already applied to Library's rail preferences
    and search history. Tests share one real ``HOME``/``config.toml``
    across the whole pytest session, so without this stub a freshly
    constructed ``HomeScreen`` could non-deterministically inherit
    whatever ``[home.rail_state]`` a prior test (or prior session) happened
    to leave on disk (mirrors ``test_library_shell.py``'s
    ``_stub_library_search_history_cli_fallback`` fixture and its
    documented autouse-stub hazard). Tests that want to exercise the
    CLI-config fallback itself re-patch ``home_screen_module.get_cli_setting``
    after this fixture runs, which takes precedence for the rest of the
    test.
    """
    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )


class HomeHarness(ConsolidatedCSSApp):
    CSS_PATH = [
        str(
            Path(__file__).resolve().parents[2]
            / "tldw_chatbook"
            / "css"
            / "tldw_cli_modular.tcss"
        ),
        str(
            Path(__file__).resolve().parents[2]
            / "tldw_chatbook"
            / "css"
            / "screen_feature_home.tcss"
        ),
    ]

    def __init__(self, app_instance, seen_routes=None):
        super().__init__()
        self.app_instance = app_instance
        self.seen_routes = seen_routes if seen_routes is not None else []
        self.seen_contexts = []

    async def on_mount(self) -> None:
        await self.push_screen(HomeScreen(self.app_instance))

    def on_navigate_to_screen(self, message) -> None:
        self.seen_routes.append(message.screen_name)
        self.seen_contexts.append(dict(message.screen_context or {}))


def _active_home_screen(host: HomeHarness):
    return host.screen_stack[-1]


class RecordingHomeActiveWorkAdapter:
    def __init__(self, dashboard_input=None, responses=None):
        self.dashboard_calls = 0
        self.control_actions = []
        self.control_target_routes = []
        self.control_target_ids = []
        self.dashboard_input = dashboard_input
        self.responses = responses or {}

    def build_dashboard_input(self, *, providers_models, has_recent_work):
        self.dashboard_calls += 1
        if self.dashboard_input is not None:
            return self.dashboard_input
        return HomeDashboardInput(
            model_ready=True,
            pending_approval_count=1,
            running_run_count=1,
            active_run_count=1,
            has_library_content=True,
            has_recent_work=has_recent_work,
        )

    def handle_control(self, action, *, target_id=None, target_route=None):
        self.control_actions.append(action)
        self.control_target_routes.append(target_route)
        self.control_target_ids.append(target_id)
        if action in self.responses:
            return self.responses[action]
        return HomeControlResult(
            action=action,
            status=HomeControlResultStatus.HANDLED,
            message=f"{action.value} handled by adapter",
            severity="information",
            recovery_route="chat",
        )


@pytest.mark.asyncio
async def test_home_screen_shows_dashboard_sections():
    app = _build_test_app()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert home.query_one("#home-header-line").has_class("destination-status-row")
        for selector in [
            "#home-rail",
            "#home-canvas",
            "#home-rail-section-header-attention",
            "#home-rail-section-header-running",
            "#home-rail-section-header-recent",
            "#home-rail-section-header-details",
            "#home-details-body",
        ]:
            assert home.query_one(selector)


@pytest.mark.asyncio
async def test_home_rail_preferences_loads_from_cli_config_fallback(monkeypatch):
    """(C4) Same restart-persistence gap as Library's rail preferences /
    search history: ``app_config`` (from ``load_settings()``) can come
    back without a ``home`` section at all even when ``config.toml`` has
    persisted ``[home.rail_state]`` sections on disk -- so a freshly
    started app would otherwise always reopen every Home rail section at
    its hardcoded default instead of the user's last-chosen open/collapsed
    state. Mirrors Library's ``_library_rail_preferences`` fallback
    template exactly (1-arg dotted ``get_cli_setting`` call, ``sections``
    sub-key extracted from the returned ``rail_state`` dict).
    """
    app = _build_test_app()
    assert "home" not in app.app_config

    calls: list[tuple] = []

    def fake_get_cli_setting(section, key=None, default=None):
        calls.append((section, key, default))
        if section == "home.rail_state" and key is None:
            return {"sections": {"details_open": True, "attention_open": False}}
        return default

    monkeypatch.setattr(home_screen_module, "get_cli_setting", fake_get_cli_setting)

    host = HomeHarness(app)
    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        preferences = home._home_rail_preferences()
        assert preferences.details_open is True
        assert preferences.attention_open is False
        assert calls, "get_cli_setting fallback was never consulted"


@pytest.mark.asyncio
async def test_home_rail_preferences_prefers_app_config_over_cli_config(monkeypatch):
    """Precedence: when ``app_config`` already carries rail-state sections,
    the ``get_cli_setting`` fallback must never be consulted.
    """
    app = _build_test_app()
    # setitem, not a bare assignment: ``app_config`` is the process-wide
    # cached settings dict (see ``build_test_app_config``), so a bare write
    # leaks ``details_open: True`` into every later test's app under the
    # shared bootstrap profile (observed flipping
    # test_home_triage_rail.py's details-section assertions once that suite
    # was enrolled in ``keep_bootstrap_profile``). Teardown restores.
    monkeypatch.setitem(
        app.app_config, "home", {"rail_state": {"sections": {"details_open": True}}}
    )

    def raising_get_cli_setting(*args, **kwargs):
        raise AssertionError(
            "get_cli_setting should not be called when app_config already has rail state"
        )

    monkeypatch.setattr(home_screen_module, "get_cli_setting", raising_get_cli_setting)

    host = HomeHarness(app)
    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert home._home_rail_preferences().details_open is True


@pytest.mark.asyncio
async def test_home_screen_compacts_multi_module_readiness_summary():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        acp_ready=False,
        pending_approval_count=1,
        active_run_count=2,
        has_library_content=True,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        status_text = str(home.query_one("#home-details-body").renderable)
        assert "Model: Ready" in status_text
        assert "ACP: Blocked" in status_text
        assert "Active: 2" in status_text
        assert "Approvals: 1" in status_text
        # TASK-2761: the RAG and MCP segments were hard-coded constants with
        # no producer (RAG always "Missing sources", MCP always "Ready") --
        # removed rather than shown as a lie.
        assert "RAG:" not in status_text
        assert "MCP:" not in status_text


@pytest.mark.asyncio
async def test_home_screen_acp_readiness_uses_runtime_process_state():
    app = _build_test_app()
    app.home_active_work_adapter = RecordingHomeActiveWorkAdapter(
        HomeDashboardInput(
            model_ready=True,
            acp_ready=True,
        )
    )
    app.acp_runtime_process_manager = Mock()
    app.acp_runtime_process_manager.snapshot.return_value = {"status": "not_configured"}
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        status_text = str(home.query_one("#home-details-body").renderable)
        system_text = str(home.query_one("#home-details-body").renderable)

        assert "ACP: Blocked" in status_text
        assert "ACP blocked" in system_text


@pytest.mark.asyncio
async def test_home_system_status_groups_runtime_readiness_and_work_state():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        acp_ready=False,
        runtime_source="local",
        server_configured=False,
        active_run_count=2,
        pending_approval_count=1,
        has_library_content=True,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        system_text = str(home.query_one("#home-details-body").renderable)

        assert "Runtime: Local" in system_text
        assert "Server sync: Not configured (local mode)" in system_text
        assert "Local mode is active. Server sync is optional." in system_text
        # TASK-2761: RAG/MCP were constant no-producer fields -- the agent
        # readiness line reports only the fields with a real producer.
        assert "Agent readiness: Model ready, ACP blocked" in system_text
        assert "RAG" not in system_text
        assert "MCP" not in system_text
        assert "Work: 2 active, 1 approvals" in system_text


@pytest.mark.asyncio
async def test_home_screen_status_row_surfaces_server_auth_state():
    app = _build_test_app()
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id="primary",
            server_configured=True,
            server_reachability="reachable",
            server_auth_state="session_invalid",
            last_known_server_label="Primary Server",
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        status_text = str(home.query_one("#home-details-body").renderable)
        status_row_text = str(home.query_one("#home-header-line").renderable)
        assert "Mode: Server" in status_text
        assert "Server: Auth expired" in status_text
        assert "Primary Server" in status_row_text


@pytest.mark.asyncio
async def test_home_empty_state_inspector_explains_selected_primary_action():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=False,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        selected_title = str(home.query_one("#home-canvas-title").renderable)
        selected_text = str(home.query_one("#home-canvas-lines").renderable)
        assert "Import Library sources" in selected_title
        assert "Library content makes Console and RAG more useful." in selected_text
        assert "Ctrl+P" not in selected_text
        primary = home.query_one("#home-primary-action")
        assert "Import Library sources" in str(primary.label)


@pytest.mark.asyncio
async def test_home_import_sources_primary_action_opens_library_ingest_canvas():
    """TASK-2765: the fresh-install primary action promises an importer --
    the press must carry LIBRARY_NAV_CONTEXT_INGEST so Library opens its
    ingest surface (same contract as app.py's ingest deep link), not the
    default rail row."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=False,
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "library"
    assert host.seen_contexts[-1] == {LIBRARY_NAV_CONTEXT_INGEST: True}


@pytest.mark.asyncio
async def test_home_next_actions_offer_distinct_followup_choices():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=False,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        assert "Import Library sources" in canvas_title
        assert canvas_title.count("Import Library sources") == 1
        primary = home.query_one("#home-primary-action")
        assert "Import Library sources" in str(primary.label)


@pytest.mark.asyncio
async def test_home_next_actions_prioritize_recent_work_without_console_duplicate():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        has_recent_work=True,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        assert "Start in Console" in canvas_title
        assert canvas_title.count("Start in Console") == 1


@pytest.mark.asyncio
async def test_home_selected_action_uses_user_facing_route_labels():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(model_ready=False)
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        selected_title = str(home.query_one("#home-canvas-title").renderable)
        selected_text = str(home.query_one("#home-canvas-lines").renderable)
        assert "Set up Console model" in selected_title
        assert "tab_llm" not in selected_text
        assert "Destination: Llm" not in selected_text


@pytest.mark.asyncio
async def test_home_recent_work_empty_state_sets_expectation():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=False,
        has_recent_work=False,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        recent_text = str(home.query_one("#home-rail-empty-recent").renderable)
        assert (
            "Conversations, notes, media, runs, chatbooks, and imports will appear"
            in recent_text
        )


@pytest.mark.asyncio
async def test_home_recent_work_available_state_points_to_resume_paths():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        has_recent_work=True,
        recent_work_items=(
            HomeActiveWorkItem(
                item_id="recent:digest",
                title="Nightly digest run",
                source="Watchlists",
                status="completed",
                detail_route="subscriptions",
            ),
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        recent_row = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == "recent:digest"
        )
        assert "Nightly digest run" in str(recent_row.label)


@pytest.mark.asyncio
async def test_home_dashboard_uses_bordered_terminal_panes():
    app = _build_test_app()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert home.query_one("#home-triage-grid").has_class("destination-workbench")
        assert home.query_one("#home-triage-grid").has_class("ds-panel")
        for selector in ["#home-rail", "#home-canvas"]:
            assert home.query_one(selector).has_class("destination-workbench-pane")


@pytest.mark.asyncio
async def test_home_followup_row_stays_compact_below_dashboard_grid():
    app = _build_test_app()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        header = home.query_one("#home-header-line")
        dashboard_grid = home.query_one("#home-triage-grid")

        assert dashboard_grid.region.y <= header.region.y + header.region.height + 1
        assert dashboard_grid.region.height >= 12


@pytest.mark.asyncio
async def test_home_primary_action_opens_target_route():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(model_ready=False)
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "settings"
    assert host.seen_contexts[-1] == {
        "category": SettingsCategoryId.PROVIDERS_MODELS.value,
    }


@pytest.mark.asyncio
async def test_home_primary_action_routes_from_the_action_it_displays():
    """TASK-2760: the primary-action button must navigate to the route of
    the SAME HomeAction whose label it displays.

    With a failed item selected on the top suggestion's own route, the
    canvas's ``Next:`` hint is the H3-suppressed recomputation (the failed
    item's canvas already offers its own recovery), so the button reads
    "Start a conversation" -- but the press handler used to navigate from
    the UNSUPPRESSED ``summarize_home_dashboard`` action ("Review failed
    work" -> library), landing the user on a route the button never named.
    """
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        console_ready=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:ingest:job-1",
                title="failed_import.txt",
                source="Library",
                status="failed",
                detail_route="library",
            ),
        ),
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        # The failed ingest job auto-selects (approval > failed > ...), and
        # H3 suppresses the "Review failed work" suggestion for it -- the
        # canvas falls through to the ready-Console suggestion.
        primary = home.query_one("#home-primary-action")
        assert "Start a conversation" in str(primary.label)
        callout = str(home.query_one("#home-next-action-callout").renderable)
        assert "Start a conversation" in callout
        # The unsuppressed dashboard action still targets the failed item's
        # route -- that is exactly the disagreement this test pins.
        assert home._current_dashboard.next_action.action_id == "review_failed_work"
        assert home._current_dashboard.next_action.target_route == "library"

        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "chat", (
        "primary action navigated from a different HomeAction than the one "
        "its label displays"
    )
    # start_console carries no nav context; asserting it pins that the press
    # context is built from the SAME (suppressed) action too.
    assert host.seen_contexts[-1] == {}


@pytest.mark.asyncio
async def test_home_screen_shows_lightweight_agent_and_schedule_controls():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        pending_approval_count=1,
        running_run_count=1,
        paused_run_count=1,
        failed_run_count=1,
        failed_schedule_count=1,
        active_run_count=3,
        has_library_content=True,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        toolbar = home.query_one("#home-canvas-actions .ds-toolbar")
        for selector in [
            "#home-approve",
            "#home-reject",
            "#home-pause",
            "#home-resume",
            "#home-retry",
            "#home-open-details",
            "#home-open-in-console",
        ]:
            button = home.query_one(selector)
            assert button.has_class("home-canvas-action")
            assert toolbar in button.ancestors


@pytest.mark.asyncio
async def test_home_screen_renders_unread_notification_snapshot_without_controls():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        notification_count=2,
        has_library_content=True,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert "Notifications: 2 unread" in str(
            home.query_one("#home-details-body").renderable
        )
        assert len(home.query("#home-approve")) == 0
        assert len(home.query("#home-pause")) == 0
        assert len(home.query("#home-open-in-console")) == 0


@pytest.mark.asyncio
async def test_home_notification_primary_action_opens_watchlists_notifications_context():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        notification_count=2,
        has_library_content=True,
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "subscriptions"
    assert host.seen_contexts[-1] == {"section": "notifications"}


@pytest.mark.asyncio
async def test_home_failed_watchlist_primary_action_opens_watchlist_runs_context():
    """TASK-2760 companion: with a failed watchlist item selected on its own
    route, the H3-suppressed canvas hint is the ready-Console fallback (the
    failed canvas already offers that item's own Retry/Open-details), so the
    primary button reads "Start in Console" and must navigate to Console --
    NOT to the unsuppressed "Review failed work" action's subscriptions
    route, which the button never named. (Pinned the old disagreeing
    behavior before TASK-2760; the runs-section context stays covered by the
    no-selection count-driven canvas.)"""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:watchlist_run:5",
                title="Daily security feed",
                source="W+C",
                status="failed",
                detail_route="subscriptions",
            ),
        ),
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)
        primary = home.query_one("#home-primary-action")
        assert "Start in Console" in str(primary.label)
        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "chat"
    assert host.seen_contexts[-1] == {}


@pytest.mark.asyncio
async def test_home_failed_count_primary_action_opens_watchlist_runs_context():
    """Count-only input (no selectable row, so no H3 suppression): the
    canvas IS the "Review failed work" suggestion, and the primary press
    still lands on Watchlists with the runs-section context."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        failed_run_count=2,
        # No failed item row exists to source a route from, so the
        # suggestion follows the adapter's declared detail route.
        active_detail_route="subscriptions",
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)
        primary = home.query_one("#home-primary-action")
        assert "Review failed work" in str(primary.label)
        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "subscriptions"
    assert host.seen_contexts[-1] == {"section": "runs"}


@pytest.mark.asyncio
async def test_home_control_clicks_call_available_runtime_hooks():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        pending_approval_count=1,
        running_run_count=1,
        paused_run_count=1,
        failed_run_count=1,
        failed_schedule_count=1,
        active_run_count=3,
        has_library_content=True,
    )
    app.approve_active_home_item = Mock()
    app.reject_active_home_item = Mock()
    app.pause_active_home_item = Mock()
    app.resume_active_home_item = Mock()
    app.retry_active_home_item = Mock()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        for selector in [
            "#home-approve",
            "#home-reject",
            "#home-pause",
            "#home-resume",
            "#home-retry",
        ]:
            await pilot.click(selector)
            await pilot.pause(HOME_MOUNT_PAUSE)

    app.approve_active_home_item.assert_called_once()
    app.reject_active_home_item.assert_called_once()
    app.pause_active_home_item.assert_called_once()
    app.resume_active_home_item.assert_called_once()
    app.retry_active_home_item.assert_called_once()


def test_app_exposes_home_runtime_control_hooks():
    app = _build_test_app()

    for method_name in [
        "approve_active_home_item",
        "reject_active_home_item",
        "pause_active_home_item",
        "resume_active_home_item",
        "retry_active_home_item",
    ]:
        assert callable(getattr(app, method_name, None))


@pytest.mark.asyncio
async def test_home_screen_uses_active_work_adapter_for_dashboard_and_controls():
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter()
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-approve")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert adapter.dashboard_calls == 1
    assert adapter.control_actions == [HomeControlAction.APPROVE]
    app.notify.assert_called_once_with(
        "approve handled by adapter",
        severity="information",
    )


@pytest.mark.asyncio
async def test_home_detail_controls_do_not_directly_navigate_without_adapter_payload():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        pending_approval_count=1,
        active_run_count=1,
        has_library_content=True,
        active_detail_route="workflows",
    )
    app.notify = Mock()
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-details")
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-in-console")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen == []
    assert app.notify.call_count == 2


@pytest.mark.asyncio
async def test_home_detail_and_console_buttons_call_runtime_hooks_with_target_route():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        pending_approval_count=1,
        active_run_count=1,
        has_library_content=True,
        active_detail_route="workflows",
    )
    app.open_active_home_item_details = Mock()
    app.open_active_home_item_in_console = Mock()
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-details")
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-in-console")
        await pilot.pause(HOME_MOUNT_PAUSE)

    app.open_active_home_item_details.assert_called_once_with(target_route="workflows")
    app.open_active_home_item_in_console.assert_called_once_with(target_route="chat")
    assert seen == []


@pytest.mark.asyncio
async def test_home_active_work_item_controls_pass_target_id_to_runtime_hooks():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="run-1",
                title="Daily digest",
                source="workflows",
                status="running",
                detail_route="workflows",
                console_available=True,
            ),
        ),
    )
    app.pause_active_home_item = Mock()
    app.open_active_home_item_details = Mock()
    app.open_active_home_item_in_console = Mock()
    host = HomeHarness(app, [])

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-pause")
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-details")
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-in-console")
        await pilot.pause(HOME_MOUNT_PAUSE)

    app.pause_active_home_item.assert_called_once_with(target_id="run-1")
    app.open_active_home_item_details.assert_called_once_with(
        target_id="run-1",
        target_route="workflows",
    )
    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="run-1",
        target_route="chat",
    )


@pytest.mark.asyncio
async def test_home_saved_chatbook_artifact_resume_controls_pass_artifact_target():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:chatbook:77",
                title="Grounded Answer",
                source="Artifacts",
                status="ready",
                detail_route="artifacts",
                console_available=True,
            ),
        ),
    )
    app.open_active_home_item_details = Mock()
    app.open_active_home_item_in_console = Mock()
    host = HomeHarness(app, [])

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        active_work_text = str(home.query_one("#home-canvas-lines").renderable)
        assert "Grounded Answer" in canvas_title
        assert "Artifacts" in active_work_text
        assert "ready" in active_work_text

        await pilot.click("#home-open-details")
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-in-console")
        await pilot.pause(HOME_MOUNT_PAUSE)

    app.open_active_home_item_details.assert_called_once_with(
        target_id="local:chatbook:77",
        target_route="artifacts",
    )
    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:chatbook:77",
        target_route="chat",
    )


@pytest.mark.asyncio
async def test_home_mixed_active_work_exposes_chatbook_artifact_resume_controls():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:watchlist_run:5",
                title="Daily Feed",
                source="W+C",
                status="running",
                detail_route="watchlists",
                console_available=True,
            ),
            HomeActiveWorkItem(
                item_id="local:chatbook:77",
                title="Grounded Answer",
                source="Artifacts",
                status="ready",
                detail_route="artifacts",
                console_available=True,
            ),
        ),
    )
    app.open_active_home_item_details = Mock()
    app.open_active_home_item_in_console = Mock()
    host = HomeHarness(app, [])

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert len(home.query("#home-open-chatbook-details")) == 1
        assert len(home.query("#home-open-chatbook-in-console")) == 1
        await pilot.click("#home-open-chatbook-details")
        await pilot.pause(HOME_MOUNT_PAUSE)
        await pilot.click("#home-open-chatbook-in-console")
        await pilot.pause(HOME_MOUNT_PAUSE)

    app.open_active_home_item_details.assert_called_once_with(
        target_id="local:chatbook:77",
        target_route="artifacts",
    )
    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:chatbook:77",
        target_route="chat",
    )


def test_app_detail_hook_delegates_to_adapter_and_navigates_handled_route():
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_DETAILS: HomeControlResult(
                action=HomeControlAction.OPEN_DETAILS,
                status=HomeControlResultStatus.HANDLED,
                message="Opening workflow details.",
                target_route="workflows",
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.post_message = Mock()

    result = app.open_active_home_item_details(
        target_id="run-1", target_route="schedules"
    )

    assert result.status is HomeControlResultStatus.HANDLED
    assert adapter.control_actions == [HomeControlAction.OPEN_DETAILS]
    assert adapter.control_target_ids == ["run-1"]
    assert adapter.control_target_routes == ["schedules"]
    app.notify.assert_called_once_with(
        "Opening workflow details.", severity="information"
    )
    app.post_message.assert_called_once()
    assert app.post_message.call_args.args[0].screen_name == "workflows"


def test_app_detail_hook_stages_watchlist_runs_context_for_handled_watchlist_detail():
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_DETAILS: HomeControlResult(
                action=HomeControlAction.OPEN_DETAILS,
                status=HomeControlResultStatus.HANDLED,
                message="Opening W+C run details for Daily security feed.",
                target_id="local:watchlist_run:5",
                target_route="subscriptions",
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.post_message = Mock()

    result = app.open_active_home_item_details(
        target_id="local:watchlist_run:5",
        target_route="subscriptions",
    )

    assert result.status is HomeControlResultStatus.HANDLED
    app.post_message.assert_called_once()
    navigation = app.post_message.call_args.args[0]
    assert navigation.screen_name == "watchlists_collections"
    assert navigation.screen_context == {
        "section": "runs",
        "backend": "local",
        "run_id": "local:watchlist_run:5",
    }
    assert not hasattr(app, "pending_watchlists_section")
    assert not hasattr(app, "pending_watchlists_run_id")


def test_app_detail_hook_preserves_context_for_canonical_watchlists_route():
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_DETAILS: HomeControlResult(
                action=HomeControlAction.OPEN_DETAILS,
                status=HomeControlResultStatus.HANDLED,
                message="Opening server Watchlists run.",
                target_id="server:watchlist_run:8",
                target_route="watchlists_collections",
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.post_message = Mock()

    result = app.open_active_home_item_details(
        target_id="server:watchlist_run:8",
        target_route="watchlists_collections",
    )

    assert result.status is HomeControlResultStatus.HANDLED
    navigation = app.post_message.call_args.args[0]
    assert navigation.screen_name == "watchlists_collections"
    assert navigation.screen_context == {
        "section": "runs",
        "backend": "server",
        "run_id": "server:watchlist_run:8",
    }


def test_app_console_hook_requires_adapter_launch_payload():
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_IN_CONSOLE: HomeControlResult(
                action=HomeControlAction.OPEN_IN_CONSOLE,
                status=HomeControlResultStatus.UNAVAILABLE,
                message="Open in Console is not connected.",
                severity="warning",
                recovery_route="chat",
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.open_console_for_live_work = Mock()

    result = app.open_active_home_item_in_console(
        target_id="run-1", target_route="chat"
    )

    assert result.status is HomeControlResultStatus.UNAVAILABLE
    assert adapter.control_actions == [HomeControlAction.OPEN_IN_CONSOLE]
    assert adapter.control_target_ids == ["run-1"]
    assert adapter.control_target_routes == ["chat"]
    app.notify.assert_called_once_with(
        "Open in Console is not connected.", severity="warning"
    )
    app.open_console_for_live_work.assert_not_called()


def test_app_console_hook_opens_console_with_adapter_launch_payload():
    app = _build_test_app()
    launch = HomeConsoleLaunch(
        source="workflows",
        title="Daily digest",
        payload={"run_id": "run-1"},
    )
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_IN_CONSOLE: HomeControlResult(
                action=HomeControlAction.OPEN_IN_CONSOLE,
                status=HomeControlResultStatus.HANDLED,
                message="Opening Console for Daily digest.",
                console_launch=launch,
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.open_console_for_live_work = Mock()

    result = app.open_active_home_item_in_console(
        target_id="run-1", target_route="chat"
    )

    assert result.status is HomeControlResultStatus.HANDLED
    assert adapter.control_target_ids == ["run-1"]
    app.notify.assert_called_once_with(
        "Opening Console for Daily digest.", severity="information"
    )
    app.open_console_for_live_work.assert_called_once_with(
        source="workflows",
        title="Daily digest",
        payload={"run_id": "run-1"},
    )


def test_app_console_hook_preserves_status_recovery_and_action_label():
    app = _build_test_app()
    launch = HomeConsoleLaunch(
        source="W+C",
        title="Daily security feed",
        payload={"run_id": 5, "target_id": "local:watchlist_run:5"},
        status="failed",
        recovery="Review the W+C run details or retry from W+C.",
        action_label="Open W+C run",
    )
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_IN_CONSOLE: HomeControlResult(
                action=HomeControlAction.OPEN_IN_CONSOLE,
                status=HomeControlResultStatus.HANDLED,
                message="Opening Console for Daily security feed.",
                console_launch=launch,
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.open_console_for_live_work = Mock()

    result = app.open_active_home_item_in_console(
        target_id="local:watchlist_run:5",
        target_route="chat",
    )

    assert result.status is HomeControlResultStatus.HANDLED
    app.open_console_for_live_work.assert_called_once_with(
        source="W+C",
        title="Daily security feed",
        payload={"run_id": 5, "target_id": "local:watchlist_run:5"},
        status="failed",
        recovery="Review the W+C run details or retry from W+C.",
        action_label="Open W+C run",
    )


@pytest.mark.asyncio
async def test_pending_chat_handoff_does_not_create_live_work_controls():
    app = _build_test_app()
    app.pending_chat_handoff = ChatHandoffPayload(
        source="library",
        item_type="note",
        title="Research note",
        body="Context to stage in Console.",
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert len(home.query("#home-pause")) == 0
        assert len(home.query("#home-resume")) == 0
        assert len(home.query("#home-retry")) == 0
        assert len(home.query("#home-open-in-console")) == 0


@pytest.mark.asyncio
async def test_home_flashcards_due_row_and_control_route_one_hop_to_study():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        flashcards_due_count=12,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == HOME_FLASHCARDS_DUE_ROW_ID
        )
        assert "Flashcards due: 12" in str(row_button.label)

        await pilot.click(f"#{row_button.id}")
        await pilot.pause(HOME_MOUNT_PAUSE)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        assert canvas_title == "Flashcards due: 12"

        await pilot.click("#home-review-flashcards")
        await pilot.pause(HOME_MOUNT_PAUSE)

    # The app instance is not the running harness App, so its navigation message
    # does not bubble into host.on_navigate_to_screen. The one-hop action must
    # still stage the memory-only Study section handoff for the real consumer.
    assert app.pending_handoffs.has_pending(HandoffChannel.STUDY_INITIAL_SECTION)


@pytest.mark.asyncio
async def test_home_flashcards_due_row_absent_when_count_zero():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        flashcards_due_count=0,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert not any(
            str(getattr(btn, "row_id", "")) == HOME_FLASHCARDS_DUE_ROW_ID
            for btn in home.query("Button")
        )
        assert len(home.query("#home-review-flashcards")) == 0


@pytest.mark.asyncio
async def test_home_canvas_primary_control_follows_selection_between_failed_item_and_flashcards():
    """C1: primary emphasis follows the selected row rather than sticking
    to one permanently-accented button. Failed ingest item selected (the
    default selection here, since it is the only attention-worthy item) ->
    Retry is primary; selecting the flashcards-due row flips primary
    emphasis to Review flashcards.

    H2 (fix batch F1b): the global "Review flashcards" shortcut is scoped
    to "no real item selected" -- while the failed ingest item is selected,
    the control is not merely non-primary, it is absent entirely (it isn't
    about this item). It (re)appears once the flashcards row itself is
    selected.
    """
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        flashcards_due_count=12,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:ingest:1",
                title="report.xyz",
                source="Library",
                status="failed",
                detail_route="library",
            ),
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        retry_button = home.query_one("#home-retry")
        assert retry_button.has_class("console-action-primary")
        assert len(home.query("#home-review-flashcards")) == 0

        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == HOME_FLASHCARDS_DUE_ROW_ID
        )
        await pilot.click(f"#{row_button.id}")
        await pilot.pause(HOME_MOUNT_PAUSE)

        review_flashcards_button = home.query_one("#home-review-flashcards")
        assert review_flashcards_button.has_class("console-action-primary")
        # The Retry control itself stays available (the failed item is
        # still active work), it just no longer carries primary emphasis.
        assert not home.query_one("#home-retry").has_class("console-action-primary")


@pytest.mark.asyncio
async def test_home_flashcards_due_snapshot_reads_in_memory_db_via_real_worker():
    """F4b (PR #590 review, Qodo): ``_refresh_home_chatbook_artifact_snapshot``
    (``@work(thread=True)``) must not call the flashcards-due provider
    directly on its own worker thread when ChaChaNotes is an in-memory
    SQLite DB -- the connection is thread-local (``threading.local``), so
    the worker thread would open a brand-new, unmigrated ``:memory:``
    connection and ``count_due_flashcards`` would fail, degrading the
    dashboard count to 0 even though a due card exists. Exercises the real
    mount-time worker (not the ``_home_dashboard_test_input`` override) with
    a real in-memory ``CharactersRAGDB`` seeded via the real
    ``TldwCli._local_flashcards_due_count`` provider wiring.
    """
    app = _build_test_app()
    db = CharactersRAGDB(":memory:", client_id="test-client")
    try:
        deck_id = db.learning.create_deck("Biology")
        db.learning.create_flashcard(
            {
                "deck_id": deck_id,
                "front": "ATP",
                "back": "Energy",
                "tags": "",
                "type": "basic",
            }
        )
        app.chachanotes_db = db
        host = HomeHarness(app)

        async with host.run_test(size=HOME_TEST_SIZE) as pilot:
            home = _active_home_screen(host)

            row_button = None
            for _ in range(150):
                row_button = next(
                    (
                        btn
                        for btn in home.query("Button")
                        if str(getattr(btn, "row_id", "")) == HOME_FLASHCARDS_DUE_ROW_ID
                    ),
                    None,
                )
                if row_button is not None:
                    break
                await pilot.pause(0.02)

            assert row_button is not None, "Flashcards-due row never appeared."
            assert "Flashcards due: 1" in str(row_button.label)
    finally:
        db.close_connection()


@pytest.mark.asyncio
@private_profile_test
async def test_chatbook_snapshot_completion_syncs_in_place_without_recompose(
    monkeypatch, request
):
    """PERF-05 (TASK-33264): the reused Home screen whole-screen recomposed
    every time its chatbook-artifact snapshot worker finished -- once per
    visit, ~68 ms against ~3 ms for the targeted ``_sync_home_triage()`` --
    and each recompose left the discarded tree pinned in the screen's
    ``query_one`` cache (keyed by the child-list generation it bumps).
    """
    app = _build_test_app()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)
        rail = home.query_one("#home-rail")
        syncs = []
        original_sync = home._sync_home_triage

        def recording_sync():
            syncs.append(True)
            original_sync()

        monkeypatch.setattr(home, "_sync_home_triage", recording_sync)

        for _ in range(3):  # one completion per warm visit
            home._refresh_after_chatbook_artifact_snapshot()
            await pilot.pause(HOME_MOUNT_PAUSE)
            home.query_one("#home-rail")  # what a later triage sync looks up

        assert home.query_one("#home-rail") is rail, "Home recomposed"
        cache = home._query_one_cache
        cached = [cache.get(key) for key in list(cache.keys())]
        assert all(node.is_attached for node in cached), (
            "the query_one cache pins widgets that left the DOM"
        )
        # >= : Home's own content/active-work workers may also sync once.
        assert len(syncs) >= 3, "each completion must sync the triage in place"


@pytest.mark.asyncio
async def test_pending_console_launch_does_not_create_home_live_work_controls():
    app = _build_test_app()
    app.pending_handoffs.stage(
        HandoffChannel.CONSOLE_LIVE_WORK,
        {
            "source": "workflows",
            "title": "Daily digest",
            "payload": {},
        },
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        assert len(home.query("#home-pause")) == 0
        assert len(home.query("#home-open-in-console")) == 0
        assert app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)


# --- Library ingest jobs -> Home Running / Needs Attention (L3b Task 6) ---


@pytest.mark.asyncio
async def test_home_running_section_shows_parsing_library_ingest_job():
    """(F3 re-anchor) PARSING replaced the old single RUNNING ingest-job
    state -- its "parsing" status string must still land in Home's Running
    rail section."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:ingest:ingest-job-1",
                title="quarterly.txt",
                source="Library",
                status="parsing",
                detail_route="library",
                console_available=False,
                updated_at="",
            ),
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        running_body = home.query_one("#home-rail-section-body-running")
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == "local:ingest:ingest-job-1"
        )
        assert row_button in running_body.children
        assert "quarterly.txt" in str(row_button.label)
        assert "Library" in str(row_button.label)
        assert not any(
            str(getattr(btn, "row_id", "")) == "local:ingest:ingest-job-1"
            for btn in home.query_one("#home-rail-section-body-attention").query(
                "Button"
            )
        )


@pytest.mark.asyncio
async def test_home_running_section_shows_writing_library_ingest_job():
    """(F3) WRITING -- the other half of the old single RUNNING state --
    must also land in Home's Running rail section."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:ingest:ingest-job-2",
                title="archive.zip",
                source="Library",
                status="writing",
                detail_route="library",
                console_available=False,
                updated_at="",
            ),
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        running_body = home.query_one("#home-rail-section-body-running")
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == "local:ingest:ingest-job-2"
        )
        assert row_button in running_body.children
        assert "archive.zip" in str(row_button.label)
        assert "Library" in str(row_button.label)
        assert not any(
            str(getattr(btn, "row_id", "")) == "local:ingest:ingest-job-2"
            for btn in home.query_one("#home-rail-section-body-attention").query(
                "Button"
            )
        )


@pytest.mark.asyncio
async def test_home_needs_attention_section_shows_failed_library_ingest_job():
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:ingest:ingest-job-3",
                title="broken.pdf",
                source="Library",
                status="failed",
                detail_route="library",
                console_available=False,
                updated_at="",
            ),
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        attention_body = home.query_one("#home-rail-section-body-attention")
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == "local:ingest:ingest-job-3"
        )
        assert row_button in attention_body.children
        assert "broken.pdf" in str(row_button.label)


@pytest.mark.asyncio
async def test_home_running_section_survives_markup_hostile_ingest_job_title():
    """(Critical, L3b Task 6 fix wave) A running ingest job whose source
    filename contains Rich-markup-like bracket syntax (e.g. dropped into
    the Library ingest form) must not crash Home's mount. The raw
    basename flows from ``LibraryIngestJob.source_path`` through the
    real ``LocalNotificationHomeActiveWorkAdapter`` into a Textual
    ``Button`` label in ``HomeRail.compose()`` -- Button labels parse
    Rich markup, so an unescaped hostile title previously raised
    ``MarkupError`` during compose, breaking Home's mount entirely for
    as long as the job stayed queued/running/failed.

    Uses ``a [b="c].txt`` rather than the reviewer's illustrative
    ``weird [/bracket].txt``: title is derived via
    ``Path(source_path).name``, and a literal ``/`` can never survive
    inside a real basename (POSIX reserves it as the separator, so
    ``Path.name`` strips everything before it) -- confirmed empirically
    that ``[/bracket].txt`` alone does not reproduce a crash through this
    exact code path, while an unterminated-quoted-value bracket sequence
    does (same hazard class, same ``MarkupError`` failure mode, verified
    against ``textual.markup.to_content`` directly). Kept short so the
    escaped form survives HomeRail's 20-char row-title truncation intact.

    Deliberately drives the REAL adapter (submitting to
    ``app.library_ingest_jobs``, exactly like the Library ingest canvas
    does) rather than ``_home_dashboard_test_input``, so this exercises
    the actual fix in ``_local_ingest_job_items`` -- not just HomeRail's
    own row-title truncation.
    """
    app = _build_test_app()
    job = app.library_ingest_jobs.submit(source_path='/tmp/a [b="c].txt')
    app.library_ingest_jobs.mark_parsing(job.job_id)
    app.library_ingest_jobs.mark_writing(job.job_id)
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        # Reaching this line at all is the core assertion: a MarkupError
        # during compose/mount would have raised before ``run_test``'s
        # context manager ever returned control here.
        home = _active_home_screen(host)

        running_body = home.query_one("#home-rail-section-body-running")
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")).startswith("local:ingest:")
        )
        assert row_button in running_body.children
        # The rendered (parsed) label shows the literal filename text --
        # rich.markup.escape's backslash is consumed by the markup parser
        # itself, leaving the bracket as a plain character rather than the
        # start of a (would-be-crashing) tag.
        assert 'a [b="c].txt' in str(row_button.label)


def test_app_detail_hook_navigates_library_with_ingest_context_for_handled_ingest_detail():
    """Home's ``Open details`` control on a Library ingest job routes to the
    Library screen carrying the ingest nav-context flag -- the one-hop route
    an ingest job takes from Home's Running/Needs Attention feed back to the
    in-canvas ingest queue (mirrors the subscriptions staging special-case
    right above this test).
    """
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_DETAILS: HomeControlResult(
                action=HomeControlAction.OPEN_DETAILS,
                status=HomeControlResultStatus.HANDLED,
                message="Opening Library import job details.",
                target_id="local:ingest:ingest-job-1",
                target_route="library",
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.post_message = Mock()

    result = app.open_active_home_item_details(
        target_id="local:ingest:ingest-job-1",
        target_route="library",
    )

    assert result.status is HomeControlResultStatus.HANDLED
    app.post_message.assert_called_once()
    posted = app.post_message.call_args.args[0]
    assert posted.screen_name == "library"
    assert posted.screen_context == {LIBRARY_NAV_CONTEXT_INGEST: True}


def test_app_detail_hook_navigates_library_for_ingest_detail():
    """Home's ``Open details`` deep link posts a Library navigation with the
    ingest nav-context (screen instance caching was removed entirely after
    the rapid-tab-switch freeze, so every navigation now composes a fresh,
    cleanly repainted Library screen -- no invalidation step remains).
    """
    app = _build_test_app()
    adapter = RecordingHomeActiveWorkAdapter(
        responses={
            HomeControlAction.OPEN_DETAILS: HomeControlResult(
                action=HomeControlAction.OPEN_DETAILS,
                status=HomeControlResultStatus.HANDLED,
                message="Opening Library import job details.",
                target_id="local:ingest:ingest-job-1",
                target_route="library",
            ),
        }
    )
    app.home_active_work_adapter = adapter
    app.notify = Mock()
    app.post_message = Mock()

    app.open_active_home_item_details(
        target_id="local:ingest:ingest-job-1",
        target_route="library",
    )

    posted = app.post_message.call_args.args[0]
    assert posted.screen_name == "library"
    assert posted.screen_context == {LIBRARY_NAV_CONTEXT_INGEST: True}


@pytest.mark.asyncio
async def test_home_open_details_button_click_navigates_library_for_failed_ingest_job():
    """(L3b live-QA repro) Clicking the REAL ``Open details`` canvas button on
    a failed Library ingest job in Needs Attention must drive the full UI hop
    -- button press -> _activate_home_control -> app.open_active_home_item_details
    -> NavigateToScreen("library", {ingest}) -- not just the direct app-method
    call the sibling test above exercises. Uses the real registry + real
    adapter (submit + mark_failed, exactly like the Library ingest canvas) so
    the failed job flows through ``_local_ingest_job_items`` into active work.
    """
    app = _build_test_app()
    job = app.library_ingest_jobs.submit(source_path="/tmp/report.xyz")
    app.library_ingest_jobs.mark_failed(job.job_id, error="Unsupported extension")
    app.notify = Mock()
    app.post_message = Mock()
    # Navigation composes a FRESH Library screen on every visit (screen
    # instance caching was removed after it caused the rapid-tab-switch
    # freeze), so the deep link always lands on a cleanly mounted,
    # repainted ingest canvas.
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        # Select the failed ingest row in Needs Attention via a real press.
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == f"local:ingest:{job.job_id}"
        )
        await pilot.click(row_button)
        await pilot.pause(HOME_MOUNT_PAUSE)

        await pilot.click("#home-open-details")
        await pilot.pause(HOME_MOUNT_PAUSE)

    navigations = [
        call.args[0]
        for call in app.post_message.call_args_list
        if getattr(call.args[0], "screen_name", None) == "library"
    ]
    assert navigations, (
        "Open details did not post a Library navigation; "
        f"post_message calls: {app.post_message.call_args_list}"
    )
    assert navigations[-1].screen_context == {LIBRARY_NAV_CONTEXT_INGEST: True}


def test_retry_active_home_item_requeues_ingest_job_via_real_seam():
    """(L3b live-QA repro) Retry on a failed Library ingest job in Needs
    Attention must requeue through the real ``retry_library_ingest_job``
    seam (L3b Task 2) instead of degrading to the adapter's honest
    "not connected to an active run service yet" fallback -- the adapter has
    no visibility into the in-memory ingest job registry, so it can never
    handle this target shape on its own.
    """
    app = _build_test_app()
    job = app.library_ingest_jobs.submit(source_path="/tmp/report.xyz")
    app.library_ingest_jobs.mark_failed(job.job_id, error="Unsupported extension")
    app.notify = Mock()
    jobs_before = len(app.library_ingest_jobs.jobs())

    result = app.retry_active_home_item(target_id=f"local:ingest:{job.job_id}")

    assert result.status is HomeControlResultStatus.HANDLED
    app.notify.assert_called_once_with(
        "Retry queued for report.xyz.",
        severity="information",
    )
    jobs_after = app.library_ingest_jobs.jobs()
    # (L3b AB wave, B1) Retry supersedes the original failed job instead of
    # leaving both visible -- net job count is unchanged.
    assert len(jobs_after) == jobs_before
    newest = jobs_after[0]  # jobs() is newest-first.
    assert newest.job_id != job.job_id
    assert newest.source_path == "/tmp/report.xyz"


def test_retry_active_home_item_unknown_ingest_id_warns_without_requeue():
    """An ingest target id that no longer maps to a ``FAILED`` job (already
    retried, unknown, or finished by the time Retry is pressed) must warn
    honestly rather than silently no-op or crash --
    ``LibraryIngestJobRegistry.requeue`` is a documented no-op (returns
    ``None``) for exactly this case.
    """
    app = _build_test_app()
    app.notify = Mock()
    jobs_before = len(app.library_ingest_jobs.jobs())

    result = app.retry_active_home_item(target_id="local:ingest:does-not-exist")

    assert result.status is HomeControlResultStatus.UNAVAILABLE
    app.notify.assert_called_once_with(
        "This import job can no longer be retried.",
        severity="warning",
    )
    assert len(app.library_ingest_jobs.jobs()) == jobs_before


def test_retry_active_home_item_non_ingest_target_still_routes_through_adapter():
    """Non-ingest Retry targets (approvals/watchlist runs/schedules) must be
    unaffected by the ingest special-case and keep degrading through the
    adapter's honest "not connected" fallback -- regression guard for
    existing behavior the ingest fix must not disturb.
    """
    app = _build_test_app()
    app.notify = Mock()

    result = app.retry_active_home_item(target_id="local:watchlist_run:5")

    assert result.status is HomeControlResultStatus.UNAVAILABLE
    app.notify.assert_called_once_with(
        "Retry is not connected to an active run service yet. "
        "Open details or Console to inspect the work.",
        severity="warning",
    )


@pytest.mark.asyncio
async def test_home_retry_button_click_requeues_failed_ingest_job():
    """(L3b live-QA repro) Clicking the REAL ``Retry`` canvas button on a
    failed Library ingest job in Needs Attention must drive the full UI hop
    -- button press -> _activate_home_control -> app.retry_active_home_item
    -> the real ``retry_library_ingest_job`` requeue seam -- not just the
    direct app-method call the sibling test above exercises, and not the
    adapter's generic "not connected to an active run service yet" toast
    (the live-QA finding this test guards against). Uses the real registry
    (submit + mark_failed, exactly like the Library ingest canvas), mirroring
    ``test_home_open_details_button_click_navigates_library_for_failed_ingest_job``.
    """
    app = _build_test_app()
    job = app.library_ingest_jobs.submit(source_path="/tmp/report.xyz")
    app.library_ingest_jobs.mark_failed(job.job_id, error="Unsupported extension")
    app.notify = Mock()
    jobs_before = len(app.library_ingest_jobs.jobs())
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        # Select the failed ingest row in Needs Attention via a real press.
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == f"local:ingest:{job.job_id}"
        )
        await pilot.click(row_button)
        await pilot.pause(HOME_MOUNT_PAUSE)

        await pilot.click("#home-retry")
        await pilot.pause(HOME_MOUNT_PAUSE)

    notify_messages = [call.args[0] for call in app.notify.call_args_list]
    assert "Retry queued for report.xyz." in notify_messages, (
        f"Retry did not requeue the failed ingest job; notify calls: {notify_messages}"
    )
    assert not any("not connected" in str(message) for message in notify_messages)
    # (L3b AB wave, B1) Retry supersedes the original failed job -- net job
    # count is unchanged (one hidden, one added).
    assert len(app.library_ingest_jobs.jobs()) == jobs_before


@pytest.mark.asyncio
async def test_home_retry_requeues_selected_failed_item_not_first():
    """T152: with 2+ retryable failed items, Retry must requeue the
    SELECTED failed item, not just the first failed item in the list.

    ``build_home_controls`` already scopes ``home-retry.target_id`` to the
    selected item (the ``selected_item_is_failed`` override), but
    ``_activate_home_control`` was dispatching from the UNSCOPED
    ``self._current_dashboard.controls`` (``summarize_home_dashboard(...)``
    output, whose ``home-retry.target_id`` is always
    ``_first_item_for_status`` -- the FIRST failed item) instead of the
    selection-scoped ``triage.canvas.actions`` the user actually sees and
    presses. Fixed by dispatching from the scoped canvas controls first.
    """
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="local:watchlist_run:1",
                title="First failed run",
                source="W+C",
                status="failed",
                detail_route="subscriptions",
            ),
            HomeActiveWorkItem(
                item_id="local:watchlist_run:2",
                title="Second failed run",
                source="W+C",
                status="failed",
                detail_route="subscriptions",
            ),
        ),
    )
    app.retry_active_home_item = Mock()
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        # Select the SECOND failed item's rail row via a real press.
        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == "local:watchlist_run:2"
        )
        await pilot.click(row_button)
        await pilot.pause(HOME_MOUNT_PAUSE)

        await pilot.click("#home-retry")
        await pilot.pause(HOME_MOUNT_PAUSE)

    app.retry_active_home_item.assert_called_once_with(
        target_id="local:watchlist_run:2"
    )


@pytest.mark.asyncio
async def test_home_recent_only_item_selection_gets_open_details_control():
    """T153: a selected item that lives ONLY in ``recent_work_items`` (a
    finished import, a chatbook artifact) bumps no active/failed/running/
    paused count, so the canvas's count-driven ``home-open-details`` block
    was skipped entirely -- selecting it left the item with no control to
    open it at all. Also covers AC#2: pressing the real button for a
    recent-only item must not raise (``open_active_home_item_details``
    already accepts recent/ingest ids per the F1b review).
    """
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        recent_work_items=(
            HomeActiveWorkItem(
                item_id="local:ingest:done-1",
                title="report.pdf",
                source="Library",
                status="done",
                detail_route="library",
            ),
        ),
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        row_button = next(
            btn
            for btn in home.query("Button")
            if str(getattr(btn, "row_id", "")) == "local:ingest:done-1"
        )
        await pilot.click(row_button)
        await pilot.pause(HOME_MOUNT_PAUSE)

        assert home.query_one("#home-open-details"), (
            "recent-only selected item has no home-open-details control"
        )

        # AC#2: pressing it must not raise even though the item only ever
        # lived in recent_work_items (never active/failed/running/paused).
        await pilot.click("#home-open-details")
        await pilot.pause(HOME_MOUNT_PAUSE)


# --- T190: Home reflects real state (start conversation, counts, resume) ---


@pytest.mark.asyncio
async def test_home_ready_idle_canvas_primary_start_conversation_routes_to_console():
    """AC1+AC2: with the provider verifiably ready over real content and a
    recent conversation, the idle canvas leads with a primary
    "Resume last conversation" control that deep-links that conversation
    into Console (spec §4), above a compact real-content counts line."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        console_ready=True,
        conversation_count=5,
        note_count=3,
        media_count=0,
        resume_kind="conversation",
        resume_id="conv-9",
        resume_title="Daily standup chat",
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        canvas_lines = str(home.query_one("#home-canvas-lines").renderable)
        assert "Resume last conversation" in canvas_title
        assert "Conversations: 5 · Notes: 3" in canvas_lines
        assert "Media" not in canvas_lines

        primary = home.query_one("#home-primary-action")
        assert "Resume last conversation" in str(primary.label)
        assert primary.has_class("console-action-primary")

        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "chat"
    assert host.seen_contexts[-1] == {
        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-9"
    }


@pytest.mark.asyncio
async def test_home_resume_latest_note_routes_to_library_notes_editor():
    """AC3: the newest-note resume row one-clicks into the Library notes
    editor via the existing note_id navigation-context deep link."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        console_ready=True,
        note_count=2,
        resume_kind="note",
        resume_id="note-7",
        resume_title="Research summary",
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        resume_button = home.query_one("#home-resume-latest")
        assert "Research summary" in str(resume_button.label)

        await pilot.click("#home-resume-latest")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == TAB_LIBRARY
    assert host.seen_contexts[-1] == {LIBRARY_NAV_CONTEXT_NOTE_ID: "note-7"}


@pytest.mark.asyncio
async def test_home_resume_latest_conversation_routes_to_console():
    """AC3: the newest-conversation resume row one-clicks into Console."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        console_ready=True,
        conversation_count=5,
        resume_kind="conversation",
        resume_id="conv-9",
        resume_title="Daily standup chat",
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        resume_button = home.query_one("#home-resume-latest")
        assert "Daily standup chat" in str(resume_button.label)

        await pilot.click("#home-resume-latest")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "chat"
    assert host.seen_contexts[-1] == {
        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-9"
    }


def test_open_content_item_routes_by_prefix():
    """Content deep-links route by prefixed id: conversations carry the
    Console nav-context id, notes the Library note id, media the Library
    open-source pair."""
    app = _build_test_app()
    home = HomeScreen(app)

    posted = []
    home.post_message = lambda message: posted.append(message)

    home._open_content_item("local:conversation:42")
    home._open_content_item("local:note:7")
    home._open_content_item("local:media:9")
    home._open_content_item("local:ingest:3")  # unknown prefix: no-op

    assert [message.screen_name for message in posted] == [
        "chat",
        "library",
        "library",
    ]
    assert posted[0].screen_context == {
        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "42"
    }
    assert posted[1].screen_context == {LIBRARY_NAV_CONTEXT_NOTE_ID: "7"}
    assert posted[2].screen_context == {
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: "9",
    }


@pytest.mark.asyncio
@private_profile_test
async def test_home_ready_empty_profile_offers_start_conversation_beside_import_card(
    request,
):
    """AC4: provider ready but no content -> the import suggestion card is
    kept, with a primary Start-a-conversation control beside it."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=False,
        console_ready=True,
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        assert "Import Library sources" in canvas_title
        assert "Import Library sources" in str(
            home.query_one("#home-primary-action").label
        )

        start_button = home.query_one("#home-start-conversation")
        assert "Start a conversation" in str(start_button.label)
        assert start_button.has_class("console-action-primary")

        await pilot.click("#home-start-conversation")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "chat"


@pytest.mark.asyncio
@private_profile_test
async def test_home_not_ready_empty_profile_keeps_import_card_only(request):
    """AC4: no content AND provider not ready -> the import card exactly as
    today, with none of the new elements (no zero-count clutter)."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=False,
        console_ready=False,
        conversation_count=0,
        note_count=0,
        media_count=0,
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        canvas_lines = str(home.query_one("#home-canvas-lines").renderable)
        assert "Import Library sources" in canvas_title
        assert "Conversations" not in canvas_lines
        assert "Notes" not in canvas_lines
        assert len(home.query("#home-start-conversation")) == 0
        assert len(home.query("#home-resume-latest")) == 0


@pytest.mark.asyncio
async def test_home_resume_control_survives_markup_hostile_title():
    """Hard repo rule: user titles are escaped before Button labels. A
    markup-hostile note title must neither crash Home's mount nor render as
    Rich markup."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        console_ready=True,
        resume_kind="note",
        resume_id="note-1",
        resume_title='a [b="c] note',
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        # Reaching this line is the core assertion: an unescaped hostile
        # title would raise MarkupError during compose/mount.
        home = _active_home_screen(host)

        resume_button = home.query_one("#home-resume-latest")
        assert 'a [b="c] note' in str(resume_button.label)


@pytest.mark.asyncio
@private_profile_test
async def test_home_content_snapshot_uses_library_rail_seams(request):
    """AC2 seam contract: counts and the resume candidate come from the SAME
    scope-service seams the Library rail uses -- count_notes, and the
    conversation snapshot with scope_type='all' (workspace-scoped Console
    chats must be counted). Exercises the real snapshot builder against
    recording fakes mounted on the app seam attributes."""
    app = _build_test_app()
    recorded_conversation_kwargs = {}

    class FakeNotesScopeService:
        async def count_notes(self, *, scope, user_id):
            assert scope == "local_note"
            return 3

        async def list_notes(self, *, scope, limit, user_id):
            assert scope == "local_note"
            return [
                {
                    "id": "note-1",
                    "title": "Research summary",
                    "last_modified": "2026-07-10T10:00:00Z",
                }
            ]

    class FakeConversationScopeService:
        async def list_conversations(self, **kwargs):
            recorded_conversation_kwargs.update(kwargs)
            return {
                "items": [
                    {
                        "id": "conv-9",
                        "title": "Daily standup chat",
                        "last_modified": "2026-07-11T09:00:00Z",
                    }
                ],
                "pagination": {"limit": 1, "offset": 0, "total": 5, "has_more": True},
            }

    class FakeMediaScopeService:
        async def list_media_items(self, **kwargs):
            return {
                "items": [],
                "pagination": {"page": 1, "results_per_page": 1, "total_items": 2},
            }

    app.notes_scope_service = FakeNotesScopeService()
    app.chat_conversation_scope_service = FakeConversationScopeService()
    app.media_reading_scope_service = FakeMediaScopeService()

    screen = HomeScreen(app)
    snapshot = await screen._build_home_content_snapshot()

    assert recorded_conversation_kwargs["scope_type"] == "all"
    assert recorded_conversation_kwargs["mode"] == "local"
    assert snapshot.note_count == 3
    assert snapshot.conversation_count == 5
    assert snapshot.media_count == 2
    # The conversation is newer than the note -> it wins the resume slot.
    assert snapshot.resume_kind == "conversation"
    assert snapshot.resume_id == "conv-9"
    assert snapshot.resume_title == "Daily standup chat"
    # Hermetic test config (no disk-load markers) -> readiness is honored
    # verbatim and reports not-ready rather than reading the real config.
    assert snapshot.console_ready is False


# --- Task 3: open-task providers (eval runs / read-it-later) ---------------


def test_local_eval_open_run_counts_never_queries_running():
    """The provider must only ever query pending/failed -- 'running' rows are
    orphaned forever by a crash and would permanently pin the suggestion."""
    from types import SimpleNamespace

    from tldw_chatbook.app import TldwCli

    queried = []

    class FakeEvalService:
        def list_runs(self, *, status=None, limit=100, offset=0):
            queried.append(status)
            return [{"run_id": f"{status}-{i}"} for i in range(3)]

    counts = TldwCli._local_eval_open_run_counts(
        SimpleNamespace(local_evaluation_service=FakeEvalService())
    )
    assert counts == {"pending": 3, "failed": 3}
    assert set(queried) == {"pending", "failed"}


def test_local_eval_open_run_counts_degrade_quietly():
    from types import SimpleNamespace

    from tldw_chatbook.app import TldwCli

    class BrokenEvalService:
        def list_runs(self, **kwargs):
            raise RuntimeError("db unavailable")

    assert TldwCli._local_eval_open_run_counts(
        SimpleNamespace(local_evaluation_service=BrokenEvalService())
    ) == {"pending": 0, "failed": 0}
    assert TldwCli._local_eval_open_run_counts(
        SimpleNamespace(local_evaluation_service=None)
    ) == {"pending": 0, "failed": 0}


def test_local_read_later_count_provider():
    from types import SimpleNamespace

    from tldw_chatbook.app import TldwCli

    fake = SimpleNamespace(
        media_db=SimpleNamespace(count_read_it_later_media=lambda: 3)
    )
    assert TldwCli._local_read_later_count(fake) == 3
    assert TldwCli._local_read_later_count(SimpleNamespace(media_db=None)) is None


# --- Rebase reconciliation + review fixes ------------------------------------


@pytest.mark.asyncio
async def test_home_read_it_later_primary_lands_on_queue_subview():
    """Qodo #1: the read-it-later primary action carries a Media nav context
    selecting the saved-reading subview, not the generic list."""
    app = _build_test_app()
    app._home_dashboard_test_input = HomeDashboardInput(
        model_ready=True,
        has_library_content=True,
        console_ready=True,
        read_later_count=2,
    )
    seen = []
    host = HomeHarness(app, seen)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        canvas_title = str(home.query_one("#home-canvas-title").renderable)
        assert "Read-it-later" in canvas_title

        await pilot.click("#home-primary-action")
        await pilot.pause(HOME_MOUNT_PAUSE)

    assert seen[-1] == "media"
    assert host.seen_contexts[-1] == {
        MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW: MEDIA_BROWSE_SUBVIEW_READ_IT_LATER
    }


def test_open_tasks_provider_wiring_flows_to_dashboard_input():
    """Qodo #12: the production app-to-adapter wiring (constructor lambdas
    closing over the real provider methods) actually feeds the counts
    through refresh + build -- not just each side in isolation."""
    from types import SimpleNamespace

    app = _build_test_app()
    adapter = getattr(app, "home_active_work_adapter", None)
    assert adapter is not None, "production adapter must be wired"

    app.local_evaluation_service = SimpleNamespace(
        list_runs=lambda *, status=None, limit=100, offset=0, **kw: [
            {"run_id": f"{status}-{i}"} for i in range(2 if status == "pending" else 1)
        ]
    )
    app.media_db = SimpleNamespace(count_read_it_later_media=lambda: 7)

    adapter.refresh_open_tasks_snapshot()
    state = adapter.build_dashboard_input(providers_models={}, has_recent_work=False)
    assert state.pending_eval_run_count == 2
    assert state.failed_eval_run_count == 1
    assert state.read_later_count == 7


# ---------------------------------------------------------------------------
# TASK-31805: the "Model:" badge derives from the send-path readiness check,
# not the mere presence of a provider catalog. A fresh profile with a
# populated ``providers_models`` map but NO API key overstated availability
# ("Model: Ready") while an actual send failed with "API Key is required but
# not found." Paired arms: no-credential reports Blocked; a resolvable
# credential still reports Ready (no over-correction).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_home_model_badge_reports_blocked_without_credential(
    monkeypatch, request
):
    """No valid credential for the selected provider -> 'Model: Not set up'.

    The old weak check ``model_ready = bool(providers_models)`` reported ready
    off a non-empty catalog alone, regardless of whether a send could
    authenticate. This drives the badge from the SAME readiness Console's send
    path enforces (``get_provider_readiness`` via
    ``build_console_settings_readiness``).
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    # Non-empty catalog: the old check said "ready" off this alone.
    app.providers_models = {"OpenAI": ["gpt-4.1"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    api_settings = app.app_config.setdefault("api_settings", {})
    api_settings.setdefault("openai", {})["api_key"] = ""
    # Pin the async content-snapshot's fresh-config read to this same no-key
    # config so the badge stays deterministic once that worker lands.
    monkeypatch.setattr(
        home_screen_module, "load_settings", lambda *args, **kwargs: app.app_config
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        status_text = str(home.query_one("#home-details-body").renderable)
        assert "Model: Not set up" in status_text
        assert "Model: Ready" not in status_text
        # The honest signal also drives the next-best action guidance.
        assert home._current_dashboard.next_action.action_id == "fix_model_setup"


@pytest.mark.asyncio
@private_profile_test
async def test_home_model_badge_reports_ready_with_credential(monkeypatch, request):
    """Paired arm: a resolvable API key still reports 'Model: Ready'.

    Guards the TASK-31805 honesty fix against over-correcting a genuinely
    send-ready provider into a permanent 'Blocked'.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4.1"]}
    app.app_config["chat_defaults"] = {"provider": "OpenAI", "model": "gpt-4.1"}
    api_settings = app.app_config.setdefault("api_settings", {})
    api_settings.setdefault("openai", {})["api_key"] = "sk-test-home-ready-0123456789"
    monkeypatch.setattr(
        home_screen_module, "load_settings", lambda *args, **kwargs: app.app_config
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        status_text = str(home.query_one("#home-details-body").renderable)
        assert "Model: Ready" in status_text
        assert "Model: Not set up" not in status_text
        assert home._current_dashboard.next_action.action_id != "fix_model_setup"


# --- TASK-2763: Home refreshes itself (no click needed) --------------------


def _find_rail_row(home, row_id: str):
    return next(
        (
            button
            for button in home.query("Button.home-rail-row")
            if str(getattr(button, "row_id", "")) == row_id
        ),
        None,
    )


@pytest.mark.asyncio
async def test_home_auto_refresh_updates_running_ingest_without_clicks(monkeypatch):
    """TASK-2763 AC1+AC3: a Library ingest job progressing queued -> parsing
    moves Home's rail on its own -- no click, no remount. Drives the REAL
    adapter (no test-input override) with a live ingest-jobs provider; the
    auto-refresh interval is shrunk via the module constant the production
    timer reads (its default is pinned separately to the adapter's TTL)."""
    import time as _time

    from tldw_chatbook.Home.active_work_adapter import (
        LocalNotificationHomeActiveWorkAdapter,
    )
    from tldw_chatbook.Library.library_ingest_jobs import (
        IngestJobState,
        LibraryIngestJob,
    )

    monkeypatch.setattr(home_screen_module, "_HOME_AUTO_REFRESH_INTERVAL_SECONDS", 0.2)

    def _job(state: IngestJobState) -> LibraryIngestJob:
        return LibraryIngestJob(
            job_id="ingest-job-1",
            source_path="/tmp/report.txt",
            state=state,
        )

    jobs: list[LibraryIngestJob] = [_job(IngestJobState.QUEUED)]
    app = _build_test_app()
    app.home_active_work_adapter = LocalNotificationHomeActiveWorkAdapter(
        ingest_jobs_provider=lambda: tuple(jobs)
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)

        # The auto-selected job's canvas status line carries the state.
        def canvas_lines() -> str:
            return str(home.query_one("#home-canvas-lines").renderable)

        assert _find_rail_row(home, "local:ingest:ingest-job-1") is not None
        assert "queued" in canvas_lines()

        # The job progresses with no user interaction on Home.
        jobs[0] = _job(IngestJobState.PARSING)
        updated = False
        deadline = _time.monotonic() + 10.0
        while _time.monotonic() < deadline:
            await pilot.pause(0.2)
            if "parsing" in canvas_lines():
                updated = True
                break
        assert updated, "Home never reflected the ingest state change"


@pytest.mark.asyncio
async def test_home_auto_refresh_pauses_while_another_screen_is_on_top(monkeypatch):
    """TASK-2763 AC2 companion: the tick must not churn (or re-sync) while
    Home is suspended under another route; resuming re-enables it."""
    import time as _time

    from textual.screen import Screen as TextualScreen

    from tldw_chatbook.Home.active_work_adapter import (
        LocalNotificationHomeActiveWorkAdapter,
    )
    from tldw_chatbook.Library.library_ingest_jobs import (
        IngestJobState,
        LibraryIngestJob,
    )

    monkeypatch.setattr(home_screen_module, "_HOME_AUTO_REFRESH_INTERVAL_SECONDS", 0.2)

    def _job(state: IngestJobState) -> LibraryIngestJob:
        return LibraryIngestJob(
            job_id="ingest-job-2",
            source_path="/tmp/notes.txt",
            state=state,
        )

    jobs: list[LibraryIngestJob] = [_job(IngestJobState.QUEUED)]
    app = _build_test_app()
    app.home_active_work_adapter = LocalNotificationHomeActiveWorkAdapter(
        ingest_jobs_provider=lambda: tuple(jobs)
    )
    host = HomeHarness(app)

    async with host.run_test(size=HOME_TEST_SIZE) as pilot:
        await pilot.pause(HOME_MOUNT_PAUSE)
        home = _active_home_screen(host)
        assert _find_rail_row(home, "local:ingest:ingest-job-2") is not None

        await host.push_screen(TextualScreen())
        await pilot.pause(HOME_MOUNT_PAUSE)
        jobs[0] = _job(IngestJobState.PARSING)
        await pilot.pause(1.0)
        # Home is suspended: the rail (read straight off the live widget
        # tree) must not have re-synced while covered.
        assert host.screen is not home

        def canvas_lines() -> str:
            return str(home.query_one("#home-canvas-lines").renderable)

        assert _find_rail_row(home, "local:ingest:ingest-job-2") is not None
        assert "queued" in canvas_lines(), (
            "auto-refresh must not run while Home is suspended"
        )

        await host.pop_screen()
        await pilot.pause(HOME_MOUNT_PAUSE)
        updated = False
        deadline = _time.monotonic() + 10.0
        while _time.monotonic() < deadline:
            await pilot.pause(0.2)
            if "parsing" in canvas_lines():
                updated = True
                break
        assert updated, "auto-refresh did not resume after popping back"


def test_home_auto_refresh_interval_follows_adapter_cache_ttl():
    """TASK-2763 AC2: the poll cadence IS the adapter's cache TTL -- no
    busy-loop, no redundant seam queries."""
    from tldw_chatbook.Home.active_work_adapter import (
        ACTIVE_WORK_CACHE_TTL_SECONDS,
    )

    assert (
        home_screen_module._HOME_AUTO_REFRESH_INTERVAL_SECONDS
        == ACTIVE_WORK_CACHE_TTL_SECONDS
    )
