"""Console live-work launch and staged-context handoff boundary tests."""

import json
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from textual.css.query import NoMatches
from textual.pilot import Pilot
from textual.widgets import Button, Static

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app, run_on_host, swap_app_aliases

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _CssTrueDestinationHarness,
    _WatchlistsScopeContract,
)
from Tests.UI import test_destination_shells as _shells
from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.Chat.citation_evidence_models import (
    EvidenceBundle,
    EvidenceReference,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chatbooks.local_chatbook_service import LocalChatbookService
from tldw_chatbook.Event_Handlers.Chat_Events.chat_rag_events import (
    capture_console_staged_evidence_for_chat,
)
from tldw_chatbook.RAG_Search.scope_evidence import LocalRagContextResult
from Tests.app_services_doubles import with_alias_services
from tldw_chatbook.Home.dashboard_state import HomeActiveWorkItem, HomeDashboardInput
from tldw_chatbook.Library.library_artifacts_state import ArtifactKey
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
from tldw_chatbook.UI.Screens import chat_screen as chat_screen_module
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState
from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import (
    SchedulesWorkbench,
)
from tldw_chatbook.UI.Workflows_Modules.console_context import WorkflowConsoleContext

#: One poll of a UI condition. Small enough that a satisfied condition exits
#: promptly, large enough not to spin the event loop.
_POLL_INTERVAL_SECONDS = 0.02

#: Polls to wait for the Console-follow RECOVERY (~12s). Deliberately generous:
#: the loop exits the instant the condition holds, so the budget only bounds
#: the failure case -- and this recovery is the load-sensitive one documented
#: on `test_watchlists_destination_retries_console_follow_after_initial_adapter_failure`.
_RECOVERY_POLL_LIMIT = 600

#: Seconds to wait for a page or an effect the test depends on. Every wait ends
#: as soon as its condition holds, so this only bounds a real failure.
_READY_TIMEOUT_SECONDS = 30.0

_wait_for_mock_call = partial(
    _shells._wait_for_mock_call, timeout=_READY_TIMEOUT_SECONDS
)
_wait_for_selector = partial(_shells._wait_for_selector, timeout=_READY_TIMEOUT_SECONDS)
_wait_for_visible_text = partial(
    _shells._wait_for_visible_text, timeout=_READY_TIMEOUT_SECONDS
)


@pytest.fixture(autouse=True)
def _allow_a_slow_app_start(monkeypatch):
    """Give the app's first settle 120 s; later pauses keep Textual's 30 s.

    Starting the full app takes about 36 s on throttled cores (TASK-49035).
    """
    settle = Pilot._wait_for_screen

    async def first_settle(pilot):
        monkeypatch.setattr(Pilot, "_wait_for_screen", settle)
        return await settle(pilot, 120.0)

    monkeypatch.setattr(Pilot, "_wait_for_screen", first_settle)


REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_STATUS_CARD_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-console-live-work-status-card-seam.md"
)
PHASE3_HOME_WC_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-home-wc-active-work-console-launch.md"
)
PHASE3_CONSOLE_WC_ACTION_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-console-wc-action-routing.md"
)
PHASE3_CONSOLE_SOURCE_READINESS_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-console-live-work-source-readiness.md"
)
PHASE3_WC_DESTINATION_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-wc-destination-console-launch.md"
)
PHASE3_SCHEDULES_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-schedules-console-launch.md"
)
PHASE3_SCHEDULES_DIGEST_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-schedules-digest-console-launch.md"
)
PHASE3_RAG_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-rag-search-console-launch.md"
)
PHASE3_ARTIFACTS_CHATBOOK_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-artifacts-chatbook-console-launch.md"
)
PHASE3_WORKFLOWS_CONSOLE_EVIDENCE = (
    REPO_ROOT
    / "Docs/superpowers/qa/unified-shell/phase-3/2026-05-03-workflows-console-launch.md"
)


def _load_console_live_work_contract():
    try:
        from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
    except ModuleNotFoundError:
        pytest.fail("Console live-work launch contract module is missing")
    return ConsoleLiveWorkLaunch


@pytest.fixture(autouse=True)
def _disable_unrelated_splash_animation(isolate_test_environment):
    """Exercise handoffs after startup, without the seven-second splash."""
    from tldw_chatbook.config import save_setting_to_cli_config

    save_setting_to_cli_config("splash_screen", "enabled", False)


def _load_console_live_work_status_card_state():
    try:
        from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkStatusCardState
    except ImportError:
        pytest.fail("Console live-work status card state is missing")
    return ConsoleLiveWorkStatusCardState


def _load_console_live_work_source_readiness_state():
    try:
        from tldw_chatbook.Chat.console_live_work import (
            ConsoleLiveWorkSourceReadinessState,
        )
    except ImportError:
        pytest.fail("Console live-work source readiness state is missing")
    return ConsoleLiveWorkSourceReadinessState


class ConsoleHarness(ConsolidatedCSSApp):
    def __init__(self, app_instance):
        super().__init__()
        self.app_instance = app_instance

    async def on_mount(self) -> None:
        run_on_host(self.app_instance, self)
        await self.push_screen(ChatScreen(self.app_instance))


def _active_console_screen(host: ConsoleHarness):
    return host.screen_stack[-1]


async def _wait_for_production_chat_screen(
    app, pilot, *, timeout: float = _READY_TIMEOUT_SECONDS
) -> ChatScreen:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        screen = app.screen
        if isinstance(screen, ChatScreen) and screen.region.width > 0:
            await pilot.pause()
            return screen
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for production ChatScreen; active={type(app.screen).__name__}"
    )


async def _wait_until(pilot, condition, what: str) -> None:
    deadline = time.monotonic() + _READY_TIMEOUT_SECONDS
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for {what}")
        await pilot.pause(_POLL_INTERVAL_SECONDS)


def _screen_static_text(screen) -> str:
    return " ".join(str(widget.renderable) for widget in screen.query("Static"))


class StaticHomeActiveWorkAdapter:
    def __init__(self, items):
        self.items = tuple(items)
        self.build_calls = []

    def build_dashboard_input(self, *, providers_models, has_recent_work):
        self.build_calls.append(
            {
                "providers_models": providers_models,
                "has_recent_work": has_recent_work,
            }
        )
        return HomeDashboardInput(active_work_items=self.items)

    def handle_control(self, action, *, target_id=None, target_route=None):
        raise AssertionError(
            f"Unexpected direct control call: {action} {target_id} {target_route}"
        )


class ThreadRecordingHomeActiveWorkAdapter(StaticHomeActiveWorkAdapter):
    def __init__(self, items):
        super().__init__(items)
        self.call_threads = []

    def build_dashboard_input(self, *, providers_models, has_recent_work):
        self.call_threads.append(threading.get_ident())
        return super().build_dashboard_input(
            providers_models=providers_models,
            has_recent_work=has_recent_work,
        )


class RaisingHomeActiveWorkAdapter:
    def build_dashboard_input(self, *, providers_models, has_recent_work):
        raise RuntimeError("adapter unavailable")


class RotatingHomeActiveWorkAdapter:
    def __init__(self, *snapshots):
        self.snapshots = tuple(tuple(snapshot) for snapshot in snapshots)
        self.build_calls = 0

    def build_dashboard_input(self, *, providers_models, has_recent_work):
        snapshot_index = min(self.build_calls, len(self.snapshots) - 1)
        self.build_calls += 1
        return HomeDashboardInput(active_work_items=self.snapshots[snapshot_index])


class FailOnceHomeActiveWorkAdapter:
    def __init__(self, items):
        self.items = tuple(items)
        self.build_calls = 0

    def build_dashboard_input(self, *, providers_models, has_recent_work):
        self.build_calls += 1
        if self.build_calls == 1:
            raise RuntimeError("temporary adapter failure")
        return HomeDashboardInput(active_work_items=self.items)


class StaticReadingDigestService:
    def __init__(self, outputs):
        self.outputs = tuple(outputs)
        self.calls = []

    def list_reading_digest_outputs(self, *, schedule_id=None, limit=50, offset=0):
        self.calls.append(
            {
                "schedule_id": schedule_id,
                "limit": limit,
                "offset": offset,
            }
        )
        return {
            "items": list(self.outputs),
            "total": len(self.outputs),
            "limit": limit,
            "offset": offset,
        }


class StaticLocalChatbookService:
    def __init__(self, chatbooks):
        self.chatbooks = tuple(chatbooks)
        self.calls = []

    async def list_chatbooks(self, *, q=None, limit=100, offset=0, **kwargs):
        self.calls.append(
            {
                "q": q,
                "limit": limit,
                "offset": offset,
                "kwargs": dict(kwargs),
            }
        )
        return list(self.chatbooks)[int(offset) : int(offset) + int(limit)]

    async def get_chatbook(self, chatbook_id):
        for chatbook in self.chatbooks:
            record_id = chatbook.get("chatbook_id") or chatbook.get("id")
            if str(record_id) == str(chatbook_id):
                return dict(chatbook)
        raise KeyError(chatbook_id)


async def _wait_for_destination_recovery_state(
    screen,
    pilot,
    *,
    button_selector: str,
    static_selector: str,
    expected_tooltip: str,
    expected_fragments: tuple[str, ...],
    timeout: float = _READY_TIMEOUT_SECONDS,
) -> tuple[object, str]:
    deadline = time.monotonic() + timeout
    last_recovery_text = ""
    while time.monotonic() < deadline:
        if screen.query(button_selector) and screen.query(static_selector):
            button = screen.query_one(button_selector)
            last_recovery_text = str(screen.query_one(static_selector).renderable)
            if (
                button.disabled is True
                and str(button.tooltip) == expected_tooltip
                and all(
                    fragment in last_recovery_text for fragment in expected_fragments
                )
            ):
                return button, last_recovery_text
        await pilot.pause(0.02)
    raise AssertionError(
        "Destination recovery state did not become ready. "
        f"selector={static_selector!r} last_text={last_recovery_text!r}"
    )


@pytest.mark.parametrize(
    (
        "route",
        "button_selector",
        "static_selector",
        "service_setup",
        "expected_fragments",
        "expected_tooltip",
    ),
    [
        (
            "acp",
            "#acp-launch-agent",
            "#acp-empty-state",
            "default",
            (
                "Runtime not configured",
                "Unavailable: ACP agent launch.",
                "Why: no ACP-compatible runtime is configured.",
                "Next: Configure ACP runtime setup in ACP before launch.",
                "Recovery: ACP.",
                "Owner: ACP runtime.",
            ),
            "Configure an ACP-compatible runtime in ACP before launching an ACP agent.",
        ),
        (
            "workflows",
            "#workflows-launch-in-console",
            "#workflows-console-unavailable",
            "empty-workflows",
            ("No active workflow run",),
            "Start or select a workflow run before opening it in Console.",
        ),
        (
            "artifacts",
            "#artifacts-use-in-console",
            "#artifacts-console-unavailable",
            "empty-chatbooks",
            (
                "Select an artifact",
                "Unavailable: Console launch for Chatbook artifacts.",
                "Why: no local Chatbook artifact exists.",
                "Next: Create or import a Chatbook artifact before opening it in Console.",
                "Recovery: Artifacts.",
                "Owner: local Chatbook service.",
            ),
            "Create or import a Chatbook artifact before opening it in Console.",
        ),
    ],
)
@pytest.mark.asyncio
@private_profile_test
async def test_phase_five_destination_blockers_expose_taxonomy_recovery_fields(
    request,
    route,
    button_selector,
    static_selector,
    service_setup,
    expected_fragments,
    expected_tooltip,
):
    app = _build_test_app()
    if service_setup == "empty-schedules":
        app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
        app.local_media_reading_service = StaticReadingDigestService(())
    elif service_setup == "empty-workflows":
        app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
    elif service_setup == "empty-chatbooks":
        app.local_chatbook_service = StaticLocalChatbookService(())

    host = DestinationHarness(app, route)

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        button, recovery_text = await _wait_for_destination_recovery_state(
            screen,
            pilot,
            button_selector=button_selector,
            static_selector=static_selector,
            expected_tooltip=expected_tooltip,
            expected_fragments=expected_fragments,
        )

        assert button.disabled is True
        assert str(button.tooltip) == expected_tooltip
        for fragment in expected_fragments:
            assert fragment in recovery_text


class RaisingLocalChatbookService:
    async def list_chatbooks(self, *, q=None, limit=100, offset=0, **kwargs):
        raise RuntimeError("registry read failed")


class StaticWatchlistSnapshotService(_WatchlistsScopeContract):
    async def list_watch_items(self, **kwargs):
        return []


class StaticReadItLaterSnapshotService:
    async def list_read_it_later(self, **kwargs):
        return {"items": [], "total": 0}


@private_profile_test
def test_app_exposes_open_console_for_live_work_helper(request):
    app = _build_test_app()

    assert hasattr(app, "open_console_for_live_work")


def test_console_live_work_launch_contract_normalizes_defaults_and_metadata():
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()

    launch = ConsoleLiveWorkLaunch.from_values(
        source=" workflows ",
        title=" ",
        payload={"run_id": "run-1", "attempt": 2},
        status=" running ",
        recovery=" Workflow is starting. ",
        action_label=" Open workflow run ",
    )

    assert launch.source == "workflows"
    assert launch.title == "Untitled"
    assert launch.payload == {"run_id": "run-1", "attempt": 2}
    assert launch.status == "running"
    assert launch.recovery == "Workflow is starting."
    assert launch.action_label == "Open workflow run"
    assert launch.to_pending_payload() == {
        "source": "workflows",
        "title": "Untitled",
        "payload": {"run_id": "run-1", "attempt": 2},
        "status": "running",
        "recovery": "Workflow is starting.",
        "action_label": "Open workflow run",
    }


def test_console_setup_staged_receipt_is_empty_with_no_pending_launch():
    """Task-2852: nothing staged means nothing to receipt."""
    from tldw_chatbook.Chat.console_live_work import console_setup_staged_receipt

    assert console_setup_staged_receipt(None) == ""


def test_console_setup_staged_receipt_names_the_launch_source():
    """Task-2852: the locked-Console receipt names WHAT is staged (the
    launch's own source), so a Library handoff and a Watchlists handoff read
    differently -- not a single generic "something is staged" line."""
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    from tldw_chatbook.Chat.console_live_work import console_setup_staged_receipt

    launch = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Incident Review",
        payload={"result_id": "note-42:chunk-7"},
        status="staged",
    )

    receipt = console_setup_staged_receipt(launch)

    assert "Library Search/RAG" in receipt
    assert "staged" in receipt.lower()
    assert "finish provider setup" in receipt.lower()


@private_profile_test
def test_open_console_for_live_work_routes_to_chat_route(request):
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    app = _build_test_app()
    seen = []
    app.post_message = lambda message: seen.append(
        getattr(message, "screen_name", None)
    )

    app.open_console_for_live_work(
        source="workflows",
        title="Daily digest",
        payload={"run_id": "run-1"},
        status="running",
        recovery="Workflow is starting.",
        action_label="Open workflow run",
    )

    assert seen == ["chat"]
    claim = app.pending_handoffs.claim(HandoffChannel.CONSOLE_LIVE_WORK)
    assert claim is not None
    assert isinstance(claim.value, ConsoleLiveWorkLaunch)
    assert claim.value.to_pending_payload() == {
        "source": "workflows",
        "title": "Daily digest",
        "payload": {"run_id": "run-1"},
        "status": "running",
        "recovery": "Workflow is starting.",
        "action_label": "Open workflow run",
    }
    assert app.pending_handoffs.acknowledge(claim) is True
    assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)


@private_profile_test
def test_open_console_for_live_work_preserves_minimal_call_defaults(request):
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    app = _build_test_app()
    app.post_message = lambda message: None

    app.open_console_for_live_work(source="workflows", title="Daily digest")

    claim = app.pending_handoffs.claim(HandoffChannel.CONSOLE_LIVE_WORK)
    assert claim is not None
    assert isinstance(claim.value, ConsoleLiveWorkLaunch)
    assert claim.value.to_pending_payload() == {
        "source": "workflows",
        "title": "Daily digest",
        "payload": {},
        "status": "pending",
        "recovery": "Console has staged this live-work request.",
        "action_label": "Open in Console",
    }
    assert app.pending_handoffs.acknowledge(claim) is True
    assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)


def test_console_live_work_status_card_state_derives_stable_rows_from_launch():
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    ConsoleLiveWorkStatusCardState = _load_console_live_work_status_card_state()
    launch = ConsoleLiveWorkLaunch.from_values(
        source="workflows",
        title="Daily digest",
        payload={"attempt": 2, "run_id": "run-1"},
        status="running",
        recovery="Workflow is starting.",
        action_label="Open workflow run",
    )

    card_state = ConsoleLiveWorkStatusCardState.from_launch(launch)

    assert card_state.container_id == "console-pending-launch-card"
    assert "console-live-work-status-card" in card_state.container_classes
    assert card_state.badge_text == "Pending Console launch"
    rows_by_id = {row.widget_id: row.text for row in card_state.rows}
    assert rows_by_id == {
        "console-live-work-source": "Source: workflows",
        "console-live-work-title": "Title: Daily digest",
        "console-live-work-status": "Status: running",
        "console-live-work-recovery": "Recovery: Workflow is starting.",
        "console-live-work-action": "Action: Open workflow run",
        "console-live-work-payload-attempt": "attempt: 2",
        "console-live-work-payload-run-id": "run_id: run-1",
    }
    payload_row = next(
        row
        for row in card_state.rows
        if row.widget_id == "console-live-work-payload-run-id"
    )
    assert "console-live-work-payload-row" in payload_row.classes


def test_console_live_work_status_card_state_exposes_wc_primary_action():
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    ConsoleLiveWorkStatusCardState = _load_console_live_work_status_card_state()
    launch = ConsoleLiveWorkLaunch.from_values(
        source="Watchlists",
        title="Daily security feed",
        payload={"target_id": "local:watchlist_run:91", "run_id": 91},
        status="failed",
        recovery="Review the Watchlists run details or retry from Watchlists.",
        action_label="Open Watchlists run",
    )

    card_state = ConsoleLiveWorkStatusCardState.from_launch(launch)

    assert card_state.primary_action is not None
    assert card_state.primary_action.widget_id == "console-live-work-primary-action"
    assert card_state.primary_action.label == "Open Watchlists run"
    assert card_state.primary_action.target_route == "watchlists_collections"
    assert card_state.primary_action.target_id == "local:watchlist_run:91"


def test_console_live_work_status_card_state_keeps_unsupported_payloads_non_actionable():
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    ConsoleLiveWorkStatusCardState = _load_console_live_work_status_card_state()
    launch = ConsoleLiveWorkLaunch.from_values(
        source="workflows",
        title="Daily digest",
        payload={"run_id": "run-1"},
        status="running",
        recovery="Workflow detail routing is not wired yet.",
        action_label="Open workflow run",
    )

    card_state = ConsoleLiveWorkStatusCardState.from_launch(launch)

    assert card_state.primary_action is None


def test_console_live_work_source_readiness_marks_connected_sources_and_future_sources_unavailable():
    ConsoleLiveWorkSourceReadinessState = (
        _load_console_live_work_source_readiness_state()
    )

    state = ConsoleLiveWorkSourceReadinessState.default()

    assert state.container_id == "console-live-work-source-readiness"
    assert "console-live-work-source-readiness" in state.container_classes
    rows_by_id = {row.widget_id: row for row in state.rows}
    # TASK-24601: these four are in-app handoff DESTINATIONS, not probed
    # connections. This test previously asserted them as "Connected", which
    # is what made the card's readiness vocabulary untrustworthy -- the
    # assertion pinned the defect in place rather than catching it.
    assert rows_by_id["console-live-work-source-wc"].text == (
        "Watchlists: Available - Home run details."
    )
    assert (
        "console-live-work-source-connected"
        in rows_by_id["console-live-work-source-wc"].classes
    )
    assert rows_by_id["console-live-work-source-schedules"].text == (
        "Schedules: Available - Open job context."
    )
    assert (
        "console-live-work-source-connected"
        in rows_by_id["console-live-work-source-schedules"].classes
    )
    assert rows_by_id["console-live-work-source-workflows"].text == (
        "Workflows: Available - Stage run context."
    )
    assert (
        "console-live-work-source-connected"
        in rows_by_id["console-live-work-source-workflows"].classes
    )
    assert rows_by_id["console-live-work-source-artifacts"].text == (
        "Artifacts: Available - Launch Chatbooks."
    )
    assert (
        "console-live-work-source-connected"
        in rows_by_id["console-live-work-source-artifacts"].classes
    )
    # RAG and MCP are measurable; with nothing passed, neither may claim one.
    assert rows_by_id["console-live-work-source-rag"].text == (
        "RAG: Not checked - Stage search evidence."
    )
    assert rows_by_id["console-live-work-source-acp"].text == (
        "ACP: Blocked - Configure ACP runtime."
    )
    assert (
        "console-live-work-source-unavailable"
        in rows_by_id["console-live-work-source-acp"].classes
    )
    # TASK-24704: an absent MCP count and a probed-but-empty catalog both
    # publish None, so the row reports the thing true in both cases.
    for source_id in ("console-live-work-source-mcp",):
        assert "Not wired" in rows_by_id[source_id].text
        assert "console-live-work-source-unavailable" in rows_by_id[source_id].classes


def test_console_live_work_readiness_never_claims_connected_without_evidence():
    """TASK-24601: "Connected" is reserved for a probed runtime connection.

    Five of the seven rows used to be the literal string ``status="Connected"``
    with no input behind them -- under a heading that reads as measured
    readiness. One user discovering that has reason to distrust every other
    status line in the rail, including the ones that are real.
    """
    ConsoleLiveWorkSourceReadinessState = (
        _load_console_live_work_source_readiness_state()
    )

    unprobed = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status(
        "not_configured"
    )
    claimed = [row.label for row in unprobed.rows if row.status == "Connected"]
    assert claimed == [], (
        f"{claimed} claim a connection with nothing probed behind them"
    )

    # And the two that CAN be probed say so once they are.
    probed = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status(
        "running", mcp_tool_count=4, rag_available=True
    )
    by_id = {row.widget_id: row for row in probed.rows}
    assert by_id["console-live-work-source-acp"].status == "Connected"
    assert by_id["console-live-work-source-mcp"].text == (
        "MCP: Connected - 4 tools ready."
    )
    assert by_id["console-live-work-source-rag"].status == "Ready"

    absent = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status(
        "not_configured", mcp_tool_count=0, rag_available=False
    )
    absent_by_id = {row.widget_id: row for row in absent.rows}
    assert absent_by_id["console-live-work-source-mcp"].status == "Not wired"
    # Copy is deliberately short: these rows render at a 39-column content
    # width, and a longer recovery wrapped this row, moving the live-work
    # card's measured demand from 21 to 22 and failing the swap-geometry pin.
    assert absent_by_id["console-live-work-source-rag"].text == (
        "RAG: Unavailable - Install embeddings."
    )
    assert len(absent_by_id["console-live-work-source-rag"].text) <= 39


@pytest.mark.parametrize("mcp_tool_count", [None, 0, 4])
def test_console_live_work_mcp_row_names_the_unbound_store_reason(mcp_tool_count):
    """TASK-41631: an unbound MCP store says off, and why, as the Inspector does.

    The reason wins over the counts, as in `_mcp_inspector_row`; without one,
    the row keeps "Not wired" / "Connected".
    """
    from tldw_chatbook.MCP.console_snapshot import UNBOUND_MCP_STORE_REASON

    ConsoleLiveWorkSourceReadinessState = (
        _load_console_live_work_source_readiness_state()
    )

    def mcp_row(**kwargs):
        state = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status(
            "not_configured", mcp_tool_count=mcp_tool_count, **kwargs
        )
        return next(
            row for row in state.rows if row.widget_id == "console-live-work-source-mcp"
        )

    off = mcp_row(mcp_unavailable_reason=UNBOUND_MCP_STORE_REASON)
    assert off.text == f"MCP: Off - {UNBOUND_MCP_STORE_REASON}"
    assert "console-live-work-source-unavailable" in off.classes
    assert mcp_row(mcp_unavailable_reason="").text == mcp_row().text == (
        "MCP: Connected - 4 tools ready."
        if mcp_tool_count
        else "MCP: Not wired - MCP servers."
    )


def test_console_live_work_source_readiness_reflects_acp_runtime_state():
    ConsoleLiveWorkSourceReadinessState = (
        _load_console_live_work_source_readiness_state()
    )

    blocked = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status(
        "not_configured"
    )
    starting = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status("starting")
    running = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status("running")
    failed = ConsoleLiveWorkSourceReadinessState.from_acp_runtime_status("failed")

    blocked_rows = {row.widget_id: row for row in blocked.rows}
    starting_rows = {row.widget_id: row for row in starting.rows}
    running_rows = {row.widget_id: row for row in running.rows}
    failed_rows = {row.widget_id: row for row in failed.rows}

    assert blocked_rows["console-live-work-source-acp"].text == (
        "ACP: Blocked - Configure ACP runtime."
    )
    assert (
        "console-live-work-source-unavailable"
        in blocked_rows["console-live-work-source-acp"].classes
    )
    assert starting_rows["console-live-work-source-acp"].text == (
        "ACP: Starting - Waiting for runtime."
    )
    assert running_rows["console-live-work-source-acp"].text == (
        "ACP: Connected - Follow ACP session."
    )
    assert (
        "console-live-work-source-connected"
        in running_rows["console-live-work-source-acp"].classes
    )
    assert failed_rows["console-live-work-source-acp"].text == (
        "ACP: Failed - Review ACP runtime."
    )


def test_console_live_work_primary_action_routes_acp_session_details():
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    ConsoleLiveWorkStatusCardState = _load_console_live_work_status_card_state()
    launch = ConsoleLiveWorkLaunch.from_values(
        source="ACP",
        title="Research agent",
        payload={"target_id": "local:acp_session:session-1", "session_id": "session-1"},
        status="running",
        recovery="Console can follow this ACP session payload.",
        action_label="Open ACP session",
    )

    card_state = ConsoleLiveWorkStatusCardState.from_launch(launch)

    assert card_state.primary_action is not None
    assert card_state.primary_action.label == "Open ACP session"
    assert card_state.primary_action.target_route == "acp"
    assert card_state.primary_action.target_id == "local:acp_session:session-1"


@private_profile_test
def test_app_console_live_work_primary_action_routes_wc_run_details(request):
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    app = _build_test_app()
    app.post_message = Mock()
    app.notify = Mock()
    launch = ConsoleLiveWorkLaunch.from_values(
        source="Watchlists",
        title="Daily security feed",
        payload={"target_id": "local:watchlist_run:91", "run_id": 91},
        status="failed",
        recovery="Review the Watchlists run details or retry from Watchlists.",
        action_label="Open Watchlists run",
    )

    handled = app.open_console_live_work_primary_action(launch)

    assert handled is True
    app.post_message.assert_called_once()
    navigation = app.post_message.call_args.args[0]
    assert navigation.screen_name == "watchlists_collections"
    assert navigation.screen_context == {
        "section": "runs",
        "backend": "local",
        "run_id": "local:watchlist_run:91",
    }
    assert not hasattr(app, "pending_watchlists_section")
    assert not hasattr(app, "pending_watchlists_run_id")
    app.notify.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_schedules_console_follow_uses_home_dashboard_app_inputs(request):
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4.1"]}
    app.screen_state_store.save(
        "chat",
        {"conversation_id": "c1"},
        app._current_runtime_identity(),
    )
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="schedule:run:11",
                title="Daily digest schedule",
                source="Schedules",
                status="running",
                detail_route="schedules",
                console_available=True,
            ),
        )
    )
    screen = SchedulesWorkbench(app)

    item = await screen._latest_console_follow_item_from_adapter()

    assert getattr(item, "item_id", None) == "schedule:run:11"
    assert app.home_active_work_adapter.build_calls == [
        {
            "providers_models": {"OpenAI": ["gpt-4.1"]},
            "has_recent_work": True,
        }
    ]


@pytest.mark.parametrize(
    ("route", "button_id", "expected_copy"),
    [
        (
            "workflows",
            "workflows-launch-in-console",
            "No active workflow run",
        ),
        (
            "acp",
            "acp-follow-in-console",
            "Unavailable: Console follow for ACP sessions.",
        ),
    ],
)
@pytest.mark.asyncio
@private_profile_test
async def test_skeletal_destination_console_actions_are_disabled_with_recovery_copy(
    request,
    route,
    button_id,
    expected_copy,
):
    app = _build_test_app()
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, route)

    async with host.run_test(size=(180, 40)) as pilot:
        deadline = time.monotonic() + _READY_TIMEOUT_SECONDS
        while expected_copy not in _screen_static_text(host.screen):
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for recovery copy: {expected_copy}"
                )
            await pilot.pause(0.01)
        button = host.screen.query_one(f"#{button_id}")
        assert button.disabled is True
        assert (
            str(button.label) == "Open in Console"
            if route == "workflows"
            else "unavailable" in str(button.label).lower()
        )
        assert expected_copy in _screen_static_text(host.screen)
        await pilot.click(f"#{button_id}")
        await pilot.pause(0.1)

    app.open_console_for_live_work.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_schedules_destination_keeps_console_follow_disabled_without_active_run(
    request,
):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        button = screen.query_one("#schedules-follow-in-console")

        assert button.disabled is True
        assert str(button.label) == "Follow in Console"
        assert str(button.tooltip) == (
            "Start or select a schedule run to enable Console follow."
        )

    app.open_active_home_item_in_console.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_schedules_destination_routes_latest_active_run_to_console(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="schedule:run:7",
                title="Daily digest schedule",
                source="Schedules",
                status="failed",
                detail_route="schedules",
                console_available=True,
            ),
            HomeActiveWorkItem(
                item_id="local:watchlist_run:9",
                title="Watchlist run",
                source="Watchlists",
                status="failed",
                detail_route="subscriptions",
                console_available=True,
            ),
        )
    )
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        # The button starts off; a worker turns it on once the queue has loaded.
        await _wait_for_selector(screen, pilot, "#schedules-follow-in-console:enabled")
        button = screen.query_one("#schedules-follow-in-console")

        assert button.disabled is False
        assert str(button.label) == "Follow in Console"

        button.press()
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="schedule:run:7",
        target_route="chat",
    )


@private_profile_test
def test_workflows_console_launch_uses_home_dashboard_app_inputs(request):
    app = _build_test_app()
    app.providers_models = {"OpenAI": ["gpt-4.1"]}
    app.screen_state_store.save(
        "chat",
        {"conversation_id": "c1"},
        app._current_runtime_identity(),
    )
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="workflow:run:11",
                title="Digest workflow",
                source="Workflows",
                status="running",
                detail_route="workflows",
                console_available=True,
            ),
        )
    )
    context = WorkflowConsoleContext(app)
    item = context.latest_item(
        app.screen_state_store.has_snapshots(app._current_runtime_identity())
    )

    assert getattr(item, "item_id", None) == "workflow:run:11"
    assert app.home_active_work_adapter.build_calls == [
        {
            "providers_models": {"OpenAI": ["gpt-4.1"]},
            "has_recent_work": True,
        }
    ]


@private_profile_test
def test_workflows_console_launch_accepts_route_style_source(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="workflow:run:12",
                title="Route style workflow",
                source="workflows",
                status="running",
                detail_route="workflows",
                console_available=True,
            ),
        )
    )
    context = WorkflowConsoleContext(app)
    item = context.latest_item(
        app.screen_state_store.has_snapshots(app._current_runtime_identity())
    )

    assert getattr(item, "item_id", None) == "workflow:run:12"


@pytest.mark.asyncio
@private_profile_test
async def test_workflows_destination_loads_console_follow_item_off_main_thread(request):
    main_thread_id = threading.get_ident()
    app = _build_test_app()
    app.home_active_work_adapter = ThreadRecordingHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="workflow:run:11",
                title="Digest workflow",
                source="Workflows",
                status="running",
                detail_route="workflows",
                console_available=True,
            ),
        )
    )
    host = DestinationHarness(app, "workflows")

    async with host.run_test(size=(180, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: app.home_active_work_adapter.call_threads,
            "the workflow run lookup",
        )

    assert main_thread_id not in app.home_active_work_adapter.call_threads


@pytest.mark.asyncio
@private_profile_test
async def test_workflows_destination_keeps_console_launch_disabled_without_active_run(
    request,
):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "workflows")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        # The page says this only once it has finished loading.
        await _wait_for_visible_text(screen, pilot, "Run a saved revision")
        button = screen.query_one("#workflows-launch-in-console")
        # The tooltip changes once the worker has looked for an active run.
        await _wait_until(
            pilot,
            lambda: "workflow run" in str(button.tooltip),
            "the workflow run lookup",
        )

        assert button.disabled is True
        assert str(button.label) == "Open in Console"
        screen_text = _screen_static_text(screen)
        assert "No existing Console handoff" in screen_text
        assert "Start or select a workflow run" in str(button.tooltip)

    app.open_active_home_item_in_console.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_workflows_destination_routes_latest_active_run_to_console(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="workflow:run:7",
                title="Daily digest workflow",
                source="Workflows",
                status="failed",
                detail_route="workflows",
                console_available=True,
            ),
            HomeActiveWorkItem(
                item_id="schedule:run:7",
                title="Schedule run",
                source="Schedules",
                status="failed",
                detail_route="schedules",
                console_available=True,
            ),
        )
    )
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "workflows")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        # Loading rebuilds the page once, which replaces and moves the button.
        for selector in ("#workflow-panes", "#workflows-launch-in-console:enabled"):
            await _wait_for_selector(screen, pilot, selector)
        button = screen.query_one("#workflows-launch-in-console")

        assert button.disabled is False
        assert str(button.label) == "Open in Console"
        screen_text = _screen_static_text(screen)
        assert "Daily digest workflow · failed" in screen_text
        assert screen.query_one("#workflow-run").disabled

        await pilot.click("#workflows-launch-in-console")
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="workflow:run:7",
        target_route="chat",
    )


@pytest.mark.asyncio
@private_profile_test
async def test_workflows_destination_preserves_existing_pending_status(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="workflow:run:8",
                title="Approval workflow",
                source="Workflows",
                status="pending",
                detail_route="workflows",
                console_available=True,
            ),
        )
    )
    host = DestinationHarness(app, "workflows")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        for selector in ("#workflow-panes", "#workflows-launch-in-console:enabled"):
            await _wait_for_selector(screen, pilot, selector)
        screen_text = _screen_static_text(screen)

        assert "Approval workflow · pending" in screen_text
        assert not screen.query_one("#workflows-launch-in-console").disabled
        assert screen.query_one("#workflow-run").disabled


@pytest.mark.asyncio
@private_profile_test
async def test_watchlists_destination_keeps_console_follow_disabled_without_active_run(
    request,
):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        button = screen.query_one("#watchlists-follow-in-console")

        assert button.disabled is True
        # TASK-2313, AC#6: "Console follow" appeared twice in two
        # adjacent lines; the disabled button's label now matches the
        # enabled state's own "Follow ... in Console" phrasing rather
        # than restating the noun phrase a second time. `disabled=True`
        # (asserted above) already conveys unavailability visually.
        assert str(button.label) == "Follow in Console"
        text = _screen_static_text(screen)
        assert "No active Watchlists run is available for Console follow." in text

    app.open_active_home_item_in_console.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_watchlists_destination_routes_latest_active_run_to_console(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="local:watchlist_run:5",
                title="Daily security feed",
                source="Watchlists",
                status="failed",
                detail_route="subscriptions",
                console_available=True,
            ),
            HomeActiveWorkItem(
                item_id="local:watchlist_run:9",
                title="Other source",
                source="Watchlists",
                status="queued",
                detail_route="subscriptions",
                console_available=False,
            ),
        )
    )
    app.open_active_home_item_in_console = Mock()
    # The inspector action sits below its content and needs the real app's
    # scrolling styles, which the lightweight destination harness omits.
    host = _CssTrueDestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        button = screen.query_one("#watchlists-follow-in-console")

        assert button.disabled is False
        assert "Daily security feed" in str(button.label)
        assert "failed" in _screen_static_text(screen)

        button.scroll_visible(immediate=True, force=True)
        await pilot.pause()
        assert button.region.bottom <= screen.region.bottom
        assert screen.get_widget_at(*button.region.center)[0] is button
        await pilot.click("#watchlists-follow-in-console")
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:watchlist_run:5",
        target_route="chat",
    )


@pytest.mark.asyncio
@private_profile_test
async def test_watchlists_destination_logs_adapter_failure_and_disables_follow(
    request,
    monkeypatch,
):
    from tldw_chatbook.UI.Watchlists_Modules import watchlists_console_handoff

    app = _build_test_app()
    app.home_active_work_adapter = RaisingHomeActiveWorkAdapter()
    app.open_active_home_item_in_console = Mock()
    logger = Mock()
    monkeypatch.setattr(watchlists_console_handoff, "logger", logger, raising=False)
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        button = screen.query_one("#watchlists-follow-in-console")

        assert button.disabled is True
        assert (
            "No active Watchlists run is available for Console follow."
            in _screen_static_text(screen)
        )

    # The call site is `logger.opt(exception=True).warning(...)` -- loguru's
    # traceback capture (the stdlib `exc_info=True` kwarg is a silent no-op
    # under loguru) -- so the warning lands on the Mock returned by `.opt()`.
    # It now lives on the extracted WatchlistsConsoleHandoff object (moved off
    # the screen), so assert on the chained warning mock rather than pinning
    # an exact `.opt()` call count.
    assert logger.opt.call_args_list
    assert all(c.kwargs.get("exception") is True for c in logger.opt.call_args_list)
    opt_warning = logger.opt.return_value.warning
    opt_warning.assert_called_once()
    assert "Watchlists Console follow" in opt_warning.call_args.args[0]
    app.open_active_home_item_in_console.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_watchlists_destination_retries_console_follow_after_initial_adapter_failure(
    request,
):
    """Console follow recovers after the adapter's first build fails.

    **task-2769 -- this test is load-sensitive.**
    Three genuine races were fixed here: `query_one` was called inside the
    retry loop and RAISED on a not-yet-mounted node (making the first
    iteration fatal rather than a retry); the gate waited on the label alone,
    so a press could land while the control was still disabled; and a fixed
    `pause(0.1)` after the press assumed the async handler had finished.

    What remains is not a test artifact. `pilot.click()` computes an offset
    and then dispatches mouse events, and the recovery re-renders this rail
    between those steps: measured on a quiet machine, `pilot.click()` passed
    6 of 10 isolated runs where `press()` passed 10 of 10, while
    `get_widget_at` resolved to this button every time. So reachability is
    asserted directly and the button is pressed, rather than the click
    standing in for both. Cross-size hit-testing has its own coverage in
    `Tests/UI/test_console_shell_regions.py`.

    A later failure at any speed was not timing: the stub service lacked
    `list_reader_items_page`, so the page's refresh crashed (TASK-49035).
    """
    app = _build_test_app()
    app.home_active_work_adapter = FailOnceHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="local:watchlist_run:11",
                title="Recovered run",
                source="Watchlists",
                status="running",
                detail_route="subscriptions",
                console_available=True,
            ),
        )
    )
    app.watchlist_scope_service = StaticWatchlistSnapshotService()
    app.media_reading_scope_service = StaticReadItLaterSnapshotService()
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        # task-2769: `query_one` RAISES when the node is not mounted yet, so
        # calling it inside the retry loop made the first iteration fatal
        # rather than a retry -- the loop only ever tolerated the label being
        # stale, never the button being absent. 4 of 5 isolated runs failed,
        # about half of them on `NoMatches`.
        button = None
        # 600 x 0.02s = 12s. The original budget was 2s and the recovery
        # genuinely exceeds it on a loaded machine -- raising it is not
        # papering over a race, because the loop exits the instant the
        # condition holds; the budget only bounds the failure case.
        for _ in range(_RECOVERY_POLL_LIMIT):
            try:
                button = screen.query_one("#watchlists-follow-in-console")
            except NoMatches:
                button = None
            else:
                # Gate on the button being both recovered AND enabled: the
                # label can be repainted while the control is still disabled,
                # and a press in that window is dropped.
                if "Recovered run" in str(button.label) and not button.disabled:
                    break
            await pilot.pause(_POLL_INTERVAL_SECONDS)
        else:
            raise AssertionError(
                f"Console follow did not recover. Text: {_screen_static_text(screen)}"
            )

        assert button.disabled is False
        # Reachability is asserted directly rather than implied by a
        # coordinate click: `pilot.click()` computes an offset and then
        # dispatches mouse events, and the recovery re-renders this rail
        # between those two steps, so the press can land on a stale position.
        # Measured: `pilot.click()` passed 6 of 10 isolated runs, `press()`
        # 10 of 10, while `get_widget_at` resolved to this button every time
        # (task-2769). The user-facing property -- the control is hit-testable
        # where it is drawn -- is what the click was really standing in for,
        # so assert THAT, then press. Cross-size hit-testing has its own
        # coverage in `Tests/UI/test_console_shell_regions.py`.
        # The Inspector is scrollable and this action may start below the
        # viewport at shorter terminal heights. Bring the live control into
        # view before asserting hit-testability; testing its pre-scroll
        # document coordinate against screen coordinates is invalid.
        button.scroll_visible()
        await pilot.pause()
        assert button.region.area, "follow button has no drawn region"
        button.press()
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    assert app.home_active_work_adapter.build_calls >= 2
    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:watchlist_run:11",
        target_route="chat",
    )


@pytest.mark.asyncio
@private_profile_test
async def test_watchlists_destination_click_uses_item_promised_by_button_label(request):
    app = _build_test_app()
    app.home_active_work_adapter = RotatingHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="local:watchlist_run:5",
                title="First visible run",
                source="Watchlists",
                status="failed",
                detail_route="subscriptions",
                console_available=True,
            ),
        ),
        (
            HomeActiveWorkItem(
                item_id="local:watchlist_run:7",
                title="Newer unseen run",
                source="Watchlists",
                status="running",
                detail_route="subscriptions",
                console_available=True,
            ),
        ),
    )
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        button = screen.query_one("#watchlists-follow-in-console")

        assert "First visible run" in str(button.label)
        assert "Newer unseen run" not in str(button.label)

        button.scroll_visible()
        await pilot.pause()
        button.press()
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:watchlist_run:5",
        target_route="chat",
    )


@pytest.mark.asyncio
@private_profile_test
async def test_watchlists_destination_escapes_console_follow_markup_labels(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        (
            HomeActiveWorkItem(
                item_id="local:watchlist_run:5",
                title="[red]Daily[/red] feed",
                source="Watchlists",
                status="[bold]failed[/bold]",
                detail_route="subscriptions",
                console_available=True,
            ),
        )
    )
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        button = screen.query_one("#watchlists-follow-in-console")
        static_text = _screen_static_text(screen)

        assert "[red]Daily[/red] feed" in str(button.label)
        assert getattr(button.label, "spans", []) == []
        assert "[red]Daily[/red] feed" in static_text
        assert "[bold]failed[/bold]" in static_text


@pytest.mark.asyncio
@private_profile_test
async def test_schedules_destination_keeps_console_launch_disabled_without_digest_output(
    request,
):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
    app.local_media_reading_service = StaticReadingDigestService(())
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 40)) as pilot:
        await _wait_until(
            pilot,
            lambda: app.local_media_reading_service.calls,
            "the digest output lookup",
        )
        screen = _active_console_screen(host)
        button = screen.query_one("#schedules-follow-in-console")

        assert button.disabled is True
        assert str(button.label) == "Follow in Console"
        assert str(button.tooltip) == (
            "Start or select a schedule run to enable Console follow."
        )

    assert app.local_media_reading_service.calls == [
        {
            "schedule_id": None,
            "limit": 1,
            "offset": 0,
        }
    ]
    app.open_console_for_live_work.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_schedules_destination_routes_latest_digest_output_to_console(request):
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(())
    app.local_media_reading_service = StaticReadingDigestService(
        (
            {
                "output_id": 91,
                "schedule_id": "local-digest-12",
                "title": "Morning Digest Output",
                "format": "md",
                "download_url": "local://reading_digest/12/91",
                "created_at": "2026-05-03T08:00:00Z",
                "metadata": {"item_count": 2, "schedule_name": "Morning Digest"},
            },
        )
    )
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        # The button starts off; a worker turns it on once the queue has loaded.
        await _wait_for_selector(screen, pilot, "#schedules-follow-in-console:enabled")
        button = screen.query_one("#schedules-follow-in-console")

        assert button.disabled is False
        assert str(button.label) == "Follow in Console"

        button.press()
        await _wait_for_mock_call(app.open_console_for_live_work, pilot)

    app.open_console_for_live_work.assert_called_once_with(
        source="schedules",
        title="Morning Digest Output",
        payload={
            "target_id": "local:reading_digest_output:91",
            "output_id": 91,
            "schedule_id": "local-digest-12",
            "schedule_name": "Morning Digest",
            "download_url": "local://reading_digest/12/91",
            "created_at": "2026-05-03T08:00:00Z",
            "item_count": 2,
        },
        status="ready",
        recovery="Review this reading digest output from Schedules or return to Library.",
        action_label="Open schedule output",
    )


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_keeps_console_launch_disabled_without_chatbooks(
    request,
):
    app = _build_test_app()
    app.local_chatbook_service = StaticLocalChatbookService(())
    app.open_console_for_live_work = Mock()
    app.open_chat_with_handoff = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-unavailable")
        button = screen.query_one("#artifacts-use-in-console")

        assert button.disabled is True
        assert str(button.label) == "Open selected in Console"
        assert (
            "Unavailable: Console launch for Chatbook artifacts."
            in _screen_static_text(screen)
        )
        assert (
            "Next: Create or import a Chatbook artifact before opening it in Console."
            in _screen_static_text(screen)
        )

        await pilot.click("#artifacts-use-in-console")

    app.open_console_for_live_work.assert_not_called()
    app.open_chat_with_handoff.assert_not_called()
    assert app.local_chatbook_service.calls == [
        {"q": None, "limit": 25, "offset": 0, "kwargs": {}}
    ]


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_launches_latest_local_chatbook_in_console(request):
    app = _build_test_app()
    app.local_chatbook_service = StaticLocalChatbookService(
        (
            {
                "chatbook_id": 41,
                "id": "41",
                "name": "Older Pack",
                "description": "Previous bundle",
                "file_path": "/tmp/older-pack.chatbook",
                "tags": ["archive"],
                "categories": ["Library"],
                "updated_at": "2026-05-02T20:00:00Z",
            },
            {
                "chatbook_id": 42,
                "id": "42",
                "name": "Research Pack",
                "description": "A portable research bundle",
                "file_path": "/tmp/research-pack.chatbook",
                "tags": ["research", "portable"],
                "categories": ["Library"],
                "updated_at": "2026-05-03T20:00:00Z",
            },
        )
    )
    app.open_console_for_live_work = Mock()
    app.open_chat_with_handoff = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-available")
        button = screen.query_one("#artifacts-use-in-console")

        assert button.disabled is False
        assert "Research Pack" in str(button.label)
        text = _screen_static_text(screen)
        assert "Open Console for latest Chatbook artifact: Research Pack." in text
        assert "A portable research bundle" in text

        await pilot.click("#artifacts-use-in-console")

    app.open_console_for_live_work.assert_called_once_with(
        source="artifacts",
        title="Research Pack",
        payload={
            "target_id": "local:chatbook:42",
            "chatbook_id": 42,
            "record_id": "42",
            "file_path": "/tmp/research-pack.chatbook",
            "description": "A portable research bundle",
            "tags": "research, portable",
            "categories": "Library",
            "updated_at": "2026-05-03T20:00:00Z",
        },
        status="ready",
        recovery="Review this Chatbook artifact in Console or return to Artifacts.",
        action_label="Open Chatbook artifact",
    )
    app.open_chat_with_handoff.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_reopens_console_saved_chatbook_with_provenance(
    request,
):
    app = _build_test_app()
    app.local_chatbook_service = StaticLocalChatbookService(
        (
            {
                "chatbook_id": 77,
                "id": "77",
                "name": "Grounded Answer",
                "description": "Saved from Console assistant response. Preview: Grounded answer body.",
                "file_path": "/tmp/grounded-answer.chatbook",
                "tags": ["console", "artifact"],
                "categories": ["Console", "Artifacts"],
                "metadata": {
                    "artifact_source": "console",
                    "artifact_kind": "assistant-response",
                    "conversation_id": "conv-123",
                    "message_id": "msg-456",
                    "message_role": "Assistant",
                    "provider": "OpenAI",
                    "model": "gpt-4.1",
                    "content": "Grounded answer body from saved artifact.",
                    "content_truncated": False,
                },
                "updated_at": "2026-05-05T20:00:00Z",
            },
        )
    )
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-available")
        text = _screen_static_text(screen)

        assert "Open Console for latest Chatbook artifact: Grounded Answer." in text
        assert "Saved from Console assistant response." in text
        assert "OpenAI / gpt-4.1" in text
        assert "Grounded answer body from saved artifact." in text

        await pilot.click("#artifacts-use-in-console")

    app.open_console_for_live_work.assert_called_once()
    launch_kwargs = app.open_console_for_live_work.call_args.kwargs
    assert launch_kwargs["source"] == "artifacts"
    assert launch_kwargs["title"] == "Grounded Answer"
    assert launch_kwargs["payload"] == {
        "target_id": "local:chatbook:77",
        "chatbook_id": 77,
        "record_id": "77",
        "file_path": "/tmp/grounded-answer.chatbook",
        "description": "Saved from Console assistant response. Preview: Grounded answer body.",
        "tags": "console, artifact",
        "categories": "Console, Artifacts",
        "updated_at": "2026-05-05T20:00:00Z",
        "artifact_source": "console",
        "artifact_kind": "assistant-response",
        "conversation_id": "conv-123",
        "message_id": "msg-456",
        "message_role": "Assistant",
        "provider": "OpenAI",
        "model": "gpt-4.1",
        "content_preview": "Grounded answer body from saved artifact.",
        "content_truncated": False,
    }


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_reopens_console_saved_chatbook_with_citation_metadata(
    request,
):
    app = _build_test_app()
    app.local_chatbook_service = StaticLocalChatbookService(
        (
            {
                "chatbook_id": 77,
                "id": "77",
                "name": "Grounded Answer",
                "description": "Saved from Console assistant response.",
                "file_path": "/tmp/grounded-answer.chatbook",
                "tags": ["console", "artifact"],
                "categories": ["Console", "Artifacts"],
                "metadata": {
                    "artifact_source": "console",
                    "artifact_kind": "assistant-response",
                    "content": "The credential expired [S1].",
                    "citation_validation": {
                        "status": "validated",
                        "citations": [
                            {
                                "evidence_id": "S1",
                                "source_id": "note-1",
                                "status": "validated",
                                "quote": "The credential expired [S1].",
                            }
                        ],
                        "cited_evidence_ids": ["S1"],
                        "unknown_citation_ids": [],
                        "uncited_evidence_ids": [],
                        "recovery": "",
                    },
                    "evidence_bundle": {
                        "bundle_id": "library-rag:incident",
                        "query": "Why did the incident happen?",
                        "status": "available",
                        "references": [
                            {
                                "evidence_id": "S1",
                                "source_id": "note-1",
                                "source_type": "note",
                                "title": "Incident Review",
                                "snippet": "Expired credential caused the incident.",
                                "authority_label": "Source authority: local",
                                "status": "available",
                            }
                        ],
                    },
                },
                "updated_at": "2026-05-05T20:00:00Z",
            },
        )
    )
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-available")
        await pilot.click("#artifacts-use-in-console")

    launch_payload = app.open_console_for_live_work.call_args.kwargs["payload"]
    assert launch_payload["citation_status"] == "validated"
    assert launch_payload["citation_cited_evidence_ids"] == "S1"
    assert launch_payload["citation_count"] == 1
    assert launch_payload["evidence_bundle_id"] == "library-rag:incident"
    assert launch_payload["evidence_source_count"] == 1
    assert launch_payload["evidence_snippet_count"] == 1


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_sanitizes_chatbook_metadata_before_console_launch(
    request,
):
    app = _build_test_app()
    app.local_chatbook_service = StaticLocalChatbookService(
        (
            {
                "chatbook_id": "7",
                "id": "7",
                "name": "Research <script>alert(1)</script> Pack\x00",
                "description": "Open javascript:alert(1) and onerror=bad",
                "file_path": "/tmp/<script>bad</script>.chatbook\x00",
                "tags": ["safe", "<script>tag</script>"],
                "categories": ["onclick=bad", "Library"],
                "metadata": {
                    "artifact_source": "console",
                    "artifact_kind": "assistant-response",
                    "conversation_id": "conv-<script>bad</script>",
                    "message_id": "msg-onclick=bad",
                    "message_role": "Assistant",
                    "provider": "javascript:alert(1)",
                    "model": "onerror=bad",
                    "content": "<script>bad</script> onerror=bad",
                    "content_truncated": False,
                    "citation_validation": {
                        "status": "<script>validated</script>",
                        "cited_evidence_ids": ["S1", "javascript:bad"],
                        "citations": [{"evidence_id": "S1"}],
                    },
                    "evidence_bundle": {
                        "bundle_id": "bundle-onclick=bad",
                        "query": "<script>query</script>",
                        "references": [{"snippet": "safe"}],
                    },
                },
                "updated_at": "2026-05-03T20:00:00Z",
            },
        )
    )
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-available")
        await pilot.click("#artifacts-use-in-console")

    launch_kwargs = app.open_console_for_live_work.call_args.kwargs
    payload_strings = [launch_kwargs["title"]]
    payload_strings.extend(
        str(value) for value in launch_kwargs["payload"].values() if value is not None
    )
    combined = " ".join(payload_strings).lower()
    assert "\x00" not in combined
    assert "<script" not in combined
    assert "javascript:" not in combined
    assert "onclick=" not in combined
    assert "onerror=" not in combined
    assert "&lt;script&gt;" in combined


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_uses_numeric_id_tie_break_for_latest_chatbook(
    request,
):
    app = _build_test_app()
    app.local_chatbook_service = StaticLocalChatbookService(
        (
            {
                "chatbook_id": 9,
                "id": "9",
                "name": "Nine Pack",
                "updated_at": "2026-05-03T20:00:00Z",
            },
            {
                "chatbook_id": 10,
                "id": "10",
                "name": "Ten Pack",
                "updated_at": "2026-05-03T20:00:00Z",
            },
        )
    )
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-available")
        button = screen.query_one("#artifacts-use-in-console")

        assert "Ten Pack" in str(button.label)

        await pilot.click("#artifacts-use-in-console")

    app.open_console_for_live_work.assert_called_once()
    assert (
        app.open_console_for_live_work.call_args.kwargs["payload"]["chatbook_id"] == 10
    )


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_consumes_pending_chatbook_target_before_latest_fallback(
    request, tmp_path
):
    """The Artifacts route opens Library on the requested Chatbook (ADR-172)."""
    app = _build_test_app()
    service = LocalChatbookService(registry_path=tmp_path / "chatbooks.json")
    # The newest Chatbook opens by default, so the requested one must be older.
    service._utc_now = lambda: "2026-05-01T20:00:00+00:00"
    requested = await service.create_chatbook(name="Requested Pack")
    service._utc_now = lambda: "2026-05-05T20:00:00+00:00"
    await service.create_chatbook(name="Latest Pack")
    target = ArtifactKey("chatbook", requested["chatbook_id"])
    app.open_console_for_live_work = Mock()

    async with app.run_test(size=(180, 40)) as pilot:
        await _wait_for_production_chat_screen(app, pilot)
        app.local_chatbook_service = service
        app.pending_handoffs.stage(
            HandoffChannel.ARTIFACT_CHATBOOK_TARGET,
            f"local:chatbook:{target.native_id}",
        )
        app.post_message(NavigateToScreen("artifacts"))

        def requested_is_open() -> bool:
            controller = getattr(app.screen, "_artifacts_controller", None)
            detail = getattr(controller, "detail", None)
            return detail is not None and detail.key == target and not controller.busy

        await _wait_until(pilot, requested_is_open, "the requested Chatbook in Library")
        assert app.screen._artifacts_controller.selected == target
        assert not app.pending_handoffs.has_pending(
            HandoffChannel.ARTIFACT_CHATBOOK_TARGET
        )
        assert (
            app.pending_handoffs.claim(HandoffChannel.ARTIFACT_CHATBOOK_TARGET) is None
        )

        app.screen.query_one("#library-artifacts-console", Button).press()
        await _wait_for_mock_call(app.open_console_for_live_work, pilot)

    app.open_console_for_live_work.assert_called_once()
    launch = app.open_console_for_live_work.call_args.kwargs
    assert launch["title"] == "Requested Pack"
    assert launch["payload"]["target_id"] == f"local:chatbook:{target.native_id}"


@pytest.mark.asyncio
@private_profile_test
async def test_artifacts_destination_distinguishes_chatbook_service_failure_from_empty_state(
    request,
):
    app = _build_test_app()
    app.local_chatbook_service = RaisingLocalChatbookService()
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "artifacts")

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#artifacts-console-unavailable")
        button = screen.query_one("#artifacts-use-in-console")
        text = _screen_static_text(screen)

        assert button.disabled is True
        assert "Unavailable: Console launch for Chatbook artifacts." in text
        assert "Why: the local Chatbook service is unavailable." in text
        assert (
            "Next: Retry Artifacts after the local Chatbook service is available."
            in text
        )
        assert "Why: no local Chatbook artifact exists." not in text

        await pilot.click("#artifacts-use-in-console")

    app.open_console_for_live_work.assert_not_called()


@pytest.mark.asyncio
@private_profile_test
async def test_console_renders_pending_launch_context(request):
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    app = _build_test_app()
    app.pending_handoffs.stage(
        HandoffChannel.CONSOLE_LIVE_WORK,
        {
            "source": "workflows",
            "title": "Daily digest",
            "payload": {"attempt": 2, "run_id": "run-1"},
            "status": "running",
            "recovery": "Workflow is starting.",
            "action_label": "Open workflow run",
        },
    )

    async with app.run_test(size=(180, 40)) as pilot:
        screen = await _wait_for_production_chat_screen(app, pilot)
        await _wait_for_selector(screen, pilot, "#console-pending-launch-card")

        assert screen.query_one("#console-pending-launch-card")
        assert len(screen.query("#console-live-work-source-readiness")) == 0
        assert (
            screen.query_one("#console-live-work-source").renderable
            == "Source: workflows"
        )
        assert (
            screen.query_one("#console-live-work-title").renderable
            == "Title: Daily digest"
        )
        assert (
            screen.query_one("#console-live-work-status").renderable
            == "Status: running"
        )
        assert (
            screen.query_one("#console-live-work-recovery").renderable
            == "Recovery: Workflow is starting."
        )
        assert (
            screen.query_one("#console-live-work-action").renderable
            == "Action: Open workflow run"
        )
        assert (
            screen.query_one("#console-live-work-payload-attempt").renderable
            == "attempt: 2"
        )
        assert (
            screen.query_one("#console-live-work-payload-run-id").renderable
            == "run_id: run-1"
        )
        text = _screen_static_text(screen)
        assert "Source: workflows" in text
        assert "Title: Daily digest" in text
        assert "Status: running" in text
        assert "Recovery: Workflow is starting." in text
        assert "Action: Open workflow run" in text
        assert "attempt: 2" in text
        assert "run_id: run-1" in text
        assert isinstance(screen._pending_console_launch_context, ConsoleLiveWorkLaunch)
        assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)
        assert app.pending_handoffs.claim(HandoffChannel.CONSOLE_LIVE_WORK) is None


def _bare_console_screen_for_restore(app_instance=None) -> ChatScreen:
    """Build a native-console screen shell for direct restore-path calls.

    Mirrors ``test_console_native_chat_flow.py``'s own ``_bare_console_
    screen`` helper: bypasses ``ChatScreen.__init__`` (heavy, requires a
    mounted Textual app) while resolving the class's inherited restore/
    consume helpers normally, so the D3 (staged-evidence-survives-
    navigation) tests below can drive
    ``_restore_native_console_state``/``_consume_pending_console_launch``
    as plain, fast calls instead of a full pilot-driven screen.

    Unlike that helper, this one also accepts ``app_instance`` -- the whole
    point of the regression tests below is proving a *restored* launch does
    NOT reach back into the real ``PendingHandoffStore`` on ``app_instance``,
    which ``_consume_pending_console_launch`` only touches when
    ``_pending_console_launch_context`` is still ``None``.

    Args:
        app_instance: The (real or fake) app instance to attach, or ``None``
            for callers that never exercise the handoff-store seam.

    Returns:
        ChatScreen: A bare ChatScreen instance suitable for unit-level
            restore-path testing.
    """
    from Tests.UI.console_controller_stubs import (
        NO_APP,
        stub_fleet_controller,
        stub_image_controller,
        stub_library_activity_controller,
        stub_message_controller,
        stub_session_controller,
    )

    screen = ChatScreen.__new__(ChatScreen)
    screen.app_instance = app_instance
    # Three of the six call sites pass no app at all -- they exercise restore
    # paths that read `app_instance` only through `getattr(..., None)`. The
    # stub factories refuse to INFER a missing app (an inferred `None`
    # snapshot is a silent-default hole), so the absence is declared once
    # here and handed to all three. task-3024/2769.
    resolved_app = app_instance if app_instance is not None else NO_APP
    screen._retrieval = SimpleNamespace(_capture_console_staged_rag=Mock())
    # Precede the `_console_chat_store` assignment: that setter reaches
    # `ConsoleRuntime.attach_view` -> `ChatScreen.console_view_hooks`, which
    # reads `self._fleet._console_wake_user_priority` (TASK-21381) and
    # `self._library_activity.build_provider` (TASK-23144) unguarded.
    stub_fleet_controller(screen, context="live work handoffs screen")
    stub_library_activity_controller(
        screen,
        context="live work handoffs screen",
        app_instance=resolved_app,
    )
    # TASK-38988: the store setter's hook build reads `_session`'s project-
    # instruction projections; the restore paths below use a bare session.
    stub_session_controller(
        screen, context="live work handoffs screen", app_instance=resolved_app
    )
    # A real app's store outlives its screens and says which chat owns the staged
    # evidence (TASK-33620.7), so only a shell without one gets a new store.
    if screen._console_chat_store is None:
        screen._console_chat_store = ConsoleChatStore()
    screen._session = ConsoleSessionController.__new__(ConsoleSessionController)
    # The `__new__` session lacks the attribute its `__init__` seeds, and the
    # screen proxy's setter reads it first (TASK-38988).
    screen._session._console_visible_draft_session_id = None
    screen._console_composer_or_none = lambda: None
    screen._task_resume_state = TaskResumeState()
    # `_restore_native_console_state` calls the three
    # `_rehydrate_console_message_*` helpers, which moved to
    # `ConsoleMessageController` (wave-3 console decomposition, task 1) and
    # are reached through `ChatScreen`'s delegations. `ChatScreen.__new__`
    # skips the construction `__init__` would do. Those three read only
    # `app_instance`, so nothing else is wired.
    stub_message_controller(
        screen,
        context="test_console_live_work_handoffs._bare_console_screen",
        app_instance=resolved_app,
    )
    stub_image_controller(
        screen,
        context="test_console_live_work_handoffs._bare_console_screen",
        app_instance=resolved_app,
    )
    return screen


@pytest.mark.asyncio
@private_profile_test
async def test_console_staged_launch_with_evidence_bundle_survives_screen_recreation_and_a_fresh_handoff_supersedes_it(
    request,
):
    """D3: a staged live-work launch (with its real evidence bundle) must
    survive screen re-creation; PR-T1 C1: a launch staged AFTER it must
    supersede it on the next consume.

    This test explicitly constructs fresh screens; ordinary navigation now
    reuses the mounted Console. In the same app the launch and its sent notice
    live in the shared runtime; a runtime without them takes both from the
    saved state. Before D3, neither
    ``_serialize_native_console_state`` nor ``_restore_native_console_state``
    touched either field at all: ANY navigation away from Console silently
    dropped staged evidence with no error and no user-visible warning.

    UPDATED BY PR-T1's final review (C1). This test previously asserted the
    opposite of the second half: that a decoy staged into the store while a
    restored launch was resident stayed there UNTOUCHED, as proof that a
    restored launch never re-claims the channel. That "resident always
    wins" rule was safe only while a launch could not survive navigation.
    Once D3 made it survive, the leftover store entry was not a decoy at
    all -- it was the user's newest "Use in Console" click, left invisible
    and later spent on an unrelated message (see
    ``_consume_pending_console_launch``). The store entry is
    now claimed and staged, and the assertions below are inverted to match:
    the newer launch becomes resident and the channel is drained.

    What the original test protected is still protected, by construction:
    the restore itself is asserted in full (evidence bundle, sent notice)
    BEFORE the newer launch is staged, and the no-newer-entry case -- the
    plain tab-switch survivor, which must still not reach into the store --
    is covered by
    ``test_console_restored_launch_does_not_touch_an_empty_handoff_channel``
    below.
    """
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    from tldw_chatbook.UI.Views.RAGSearch.search_handoff import (
        build_library_rag_console_live_work_payload,
    )

    app = _build_test_app()
    result = {
        "result_id": "note-42:chunk-7",
        "title": "Incident Review",
        "snippet": "Expired credential caused the incident.",
        "source_id": "note-42",
        "chunk_id": "chunk-7",
        "score": 0.93,
        "runtime_backend": "local-fts",
    }
    # Built the exact same way `library_screen.py::_stage_library_rag_
    # result_in_console` builds it, so `evidence_bundle` is real
    # `to_payload()`-shaped data, not a hand-rolled stand-in.
    launch_payload = build_library_rag_console_live_work_payload(
        result, query="Why did the incident happen?"
    )
    original_launch = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title=result["title"],
        payload=launch_payload,
        status="staged",
        recovery="Review citations before sending.",
        action_label="Review evidence in Console",
    )
    app.pending_handoffs.stage(HandoffChannel.CONSOLE_LIVE_WORK, original_launch)

    async with app.run_test(size=(180, 40)) as pilot:
        screen1 = await _wait_for_production_chat_screen(app, pilot)
        await _wait_for_selector(screen1, pilot, "#console-pending-launch-card")

        launch1 = screen1._pending_console_launch_context
        assert isinstance(launch1, ConsoleLiveWorkLaunch)
        assert launch1.title == "Incident Review"
        assert launch1.payload.get("evidence_bundle", {}).get("references")
        assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)

        # Simulate a leftover "evidence sent" memory from an earlier send in
        # this same screen instance (PR-4/task-1) coexisting with the launch
        # just consumed via the handoff store --
        # Fresh staging clears this field; subsequent state restoration must
        # preserve a notice set after that staging.
        screen1._console_evidence_sent_notice = 2

        state = screen1.save_state()
        saved = state["native_console_state"]
        assert saved["pending_console_launch"]["title"] == "Incident Review"
        assert (
            saved["pending_console_launch"]["payload"]["evidence_bundle"]
            == launch1.payload["evidence_bundle"]
        )
        assert saved["console_evidence_sent_notice"] == 2

        # Stage a NEWER launch after the original was consumed and
        # acknowledged -- the store's slot is empty at this point, so this
        # is a legitimate fresh stage (the user's next "Use in Console"
        # click), not an overwrite of anything still owned by screen1.
        newer_launch = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Rotation Runbook",
            payload={},
            status="staged",
        )
        app.pending_handoffs.stage(HandoffChannel.CONSOLE_LIVE_WORK, newer_launch)

        screen2 = _bare_console_screen_for_restore(app)
        screen2._restore_native_console_state(saved)

        # This one has no app, so its runtime knows only the saved state.
        saved_only = _bare_console_screen_for_restore()
        saved_only._restore_native_console_state(saved)

        # The restore itself is complete and faithful, newer store entry or
        # not: this is the D3 half of the test, asserted before any consume.
        for restored in (saved_only, screen2):
            launch2 = restored._pending_console_launch_context
            assert isinstance(launch2, ConsoleLiveWorkLaunch)
            assert launch2.title == "Incident Review"
            assert launch2.source == "Library Search/RAG"
            assert (
                launch2.payload["evidence_bundle"] == launch1.payload["evidence_bundle"]
            )
            assert restored._console_evidence_sent_notice == 2

        strip_state = screen2._build_console_staged_evidence_strip_state(launch2)
        assert strip_state.visible is True
        assert strip_state.rows
        assert strip_state.rows[0].title == "Incident Review"

        # C1: consume supersedes -- the newer explicit user action wins over
        # the stale survivor, and the channel is DRAINED so no later send can
        # be ambushed by it.
        consumed = screen2._consume_pending_console_launch()
        assert consumed is not launch2
        assert consumed is not None
        assert consumed.title == "Rotation Runbook"
        assert screen2._pending_console_launch_context is consumed
        assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)
        assert app.pending_handoffs.claim(HandoffChannel.CONSOLE_LIVE_WORK) is None
        # Superseding is a fresh staging: the previous send's "evidence
        # sent" line must not survive onto unrelated new evidence.
        assert screen2._console_evidence_sent_notice is None
        assert screen2._pending_console_launch_auto_open_inspector is True


@pytest.mark.asyncio
@private_profile_test
async def test_locked_console_shows_staged_evidence_receipt_task_2852(request):
    """Task-2852 AC#2, end to end: a Library "Use in Console" handoff that
    lands on a locked (setup-incomplete) Console must show a visible
    receipt naming what's staged -- the original UAT repro found zero trace
    of the selection on the blocking "Get started" overlay.

    `_build_test_app()`'s synthetic config carries no `api_settings`, so a
    fresh app here reproduces the "fresh profile with no provider" repro
    state without any extra config wiring.
    """
    from tldw_chatbook.Widgets.Console.console_setup_modal import ConsoleSetupModal

    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    app = _build_test_app()
    launch = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Incident Review",
        payload={"result_id": "note-42:chunk-7"},
        status="staged",
        recovery="Review citations before sending.",
        action_label="Review evidence in Console",
    )
    app.pending_handoffs.stage(HandoffChannel.CONSOLE_LIVE_WORK, launch)

    async with app.run_test(size=(180, 40)) as pilot:
        screen = await _wait_for_production_chat_screen(app, pilot)
        await _wait_for_selector(screen, pilot, "#console-pending-launch-card")

        modal = screen.query_one("#console-setup-modal", ConsoleSetupModal)
        # The repro's precondition: Console really is locked here, not
        # already past setup for some other reason (e.g. a previous test's
        # config leaking through).
        assert modal.is_blocking is True

        notice = screen.query_one("#console-setup-modal-staged-notice", Static)
        assert notice.display is True
        rendered = str(notice.renderable).strip()
        assert "Library Search/RAG" in rendered
        assert "staged" in rendered.lower()
        assert "finish provider setup" in rendered.lower()


@pytest.mark.asyncio
@private_profile_test
async def test_configured_console_staged_strip_unaffected_by_receipt_task_2852(request):
    """Task-2852 AC#3 regression guard: once Console is configured, PR
    #1320's staged-evidence strip must render exactly as before, and the
    new locked-Console receipt (which only exists inside the setup modal's
    blocking overlay) must stay hidden -- the fix must not touch the
    already-shipped configured path.
    """
    from tldw_chatbook.Chat.console_display_state import (
        ConsoleStagedEvidenceStripState,
    )
    from tldw_chatbook.Widgets.Console.console_setup_modal import ConsoleSetupModal

    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {
            "provider": "OpenAI",
            "model": "gpt-4.1-2025-04-14",
        },
        "api_settings": {"openai": {"api_key": "configured-test-key"}},
    }
    launch = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Incident Review",
        payload={"result_id": "note-42:chunk-7"},
        status="staged",
        recovery="Review citations before sending.",
        action_label="Review evidence in Console",
    )
    app.pending_handoffs.stage(HandoffChannel.CONSOLE_LIVE_WORK, launch)

    async with app.run_test(size=(180, 40)) as pilot:
        screen = await _wait_for_production_chat_screen(app, pilot)
        await _wait_for_selector(screen, pilot, "#console-staged-evidence-strip")

        modal = screen.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.is_blocking is False

        notice = screen.query_one("#console-setup-modal-staged-notice", Static)
        assert notice.display is False

        strip_state = screen._build_console_staged_evidence_strip_state(
            screen._pending_console_launch_context
        )
        assert isinstance(strip_state, ConsoleStagedEvidenceStripState)
        assert strip_state.visible is True
        assert strip_state.rows
        assert strip_state.rows[0].title == "Incident Review"


@pytest.mark.asyncio
@private_profile_test
async def test_console_restored_launch_does_not_touch_an_empty_handoff_channel(request):
    """PR-T1 C1: superseding is scoped to an actually-pending store entry.

    The C1 fix loosened ``_consume_pending_console_launch``'s resident-wins
    early return. This pins the other side of that loosening: with nothing
    staged in the channel, a restored (tab-switch survivor) launch is still
    returned as-is, is still not re-claimed, and the store is left exactly
    as it was -- no spurious claim left in flight to poison the next real
    handoff.
    """
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()

    app = _build_test_app()
    async with app.run_test(size=(180, 40)):
        survivor = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Tab-switch survivor",
            payload={"source_id": "note-9"},
            status="staged",
        )
        screen = _bare_console_screen_for_restore(app)
        screen._pending_console_launch_context = survivor
        screen._console_evidence_sent_notice = 3

        assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)

        consumed = screen._consume_pending_console_launch()

        assert consumed is survivor
        # Untouched: no clear of the sent notice, no claim left in flight.
        assert screen._console_evidence_sent_notice == 3
        assert not app.pending_handoffs.has_pending(HandoffChannel.CONSOLE_LIVE_WORK)

        # A real handoff arriving later is still claimable, which it would
        # not be if the consume above had left an unsettled in-flight claim.
        later = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Later handoff",
            payload={},
            status="staged",
        )
        app.pending_handoffs.stage(HandoffChannel.CONSOLE_LIVE_WORK, later)
        assert screen._consume_pending_console_launch().title == "Later handoff"


@pytest.mark.asyncio
@pytest.mark.parametrize("resident_launch", [True, False])
@private_profile_test
async def test_console_stage_then_navigate_then_stage_again_displays_the_newest_launch(
    request,
    resident_launch,
):
    """A first or replacement live-work launch paints on the reused Console."""
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    channel = HandoffChannel.CONSOLE_LIVE_WORK
    app = _build_test_app()
    if resident_launch:
        app.pending_handoffs.stage(
            channel,
            ConsoleLiveWorkLaunch.from_values(
                source="Library Search/RAG",
                title="Launch A (stale survivor)",
                payload={"source_id": "note-a"},
                status="staged",
            ),
        )

    async with app.run_test(size=(180, 40)) as pilot:
        screen1 = await _wait_for_production_chat_screen(app, pilot)
        initial_card = (
            "#console-pending-launch-card"
            if resident_launch
            else "#console-live-work-source-readiness"
        )
        await _wait_for_selector(screen1, pilot, initial_card)
        if resident_launch:
            assert (
                screen1._pending_console_launch_context.title
                == "Launch A (stale survivor)"
            )
        else:
            assert screen1._pending_console_launch_context is None
        draft = "Keep my unrelated unfinished draft."
        composer = screen1._console_composer_or_none()
        composer.load_draft(draft)
        store = screen1._console_chat_store
        keeper = store.active_session_id

        app.post_message(NavigateToScreen("library"))
        deadline = time.monotonic() + _READY_TIMEOUT_SECONDS
        while (
            type(app.screen).__name__ != "LibraryScreen" and time.monotonic() < deadline
        ):
            await pilot.pause(0.02)
        assert type(app.screen).__name__ == "LibraryScreen"
        await pilot.pause()

        launch_b = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Launch B (the click that must not die)",
            payload={"source_id": "note-b"},
            status="staged",
            recovery="Review citations before sending.",
            action_label="Review evidence in Console",
        )
        revision = app.pending_handoffs.stage(channel, launch_b)
        app.post_message(NavigateToScreen("chat"))
        screen2 = await _wait_for_production_chat_screen(app, pilot)
        assert screen2 is screen1
        deadline = time.monotonic() + _READY_TIMEOUT_SECONDS
        while (
            app.pending_handoffs.exact_revision_status(channel, revision) != "settled"
            and time.monotonic() < deadline
        ):
            await pilot.pause(0.02)
        assert (
            app.pending_handoffs.exact_revision_status(channel, revision) == "settled"
        )
        await _wait_for_selector(screen2, pilot, "#console-pending-launch-card")
        await pilot.pause()

        staged = screen2._pending_console_launch_context
        assert staged is not None and staged.title == launch_b.title
        assert (
            screen2.query_one("#console-live-work-title").renderable
            == f"Title: {launch_b.title}"
        )
        assert len(screen2.query("#console-pending-launch-card")) == 1
        assert not screen2.query("#console-live-work-source-readiness")
        strip = screen2.query_one("#console-staged-evidence-strip")
        assert strip.display
        assert launch_b.title in _screen_static_text(strip)
        assert (
            "Launch B (the click that must not die)"
            in screen2._build_console_staged_context_state(staged).summary
        )
        assert store.active_session_id == keeper
        assert screen2._console_composer_or_none().draft_text() == draft
        assert store.session_draft(keeper) == draft
        assert not store.messages_for_session(keeper)
        assert not app.pending_handoffs.has_pending(channel)
        assert app.pending_handoffs.claim(channel) is None


@pytest.mark.parametrize("resident_launch", [True, False])
@private_profile_test
def test_console_live_work_presentation_failure_keeps_owned_claim_settled(
    request,
    resident_launch,
):
    """A failed repaint cannot put already-owned evidence back in the queue."""
    launch_type = _load_console_live_work_contract()
    app = _build_test_app()
    screen = _bare_console_screen_for_restore(app)
    if resident_launch:
        screen._pending_console_launch_context = launch_type.from_values(
            source="audit", title="Earlier launch", payload={}, status="staged"
        )
    screen._console_evidence_sent_notice = 2
    stage = Mock(side_effect=RuntimeError("synthetic surface failure"))
    screen._retrieval = SimpleNamespace(_stage_console_library_rag_launch=stage)
    launch = launch_type.from_values(
        source="audit", title="New launch", payload={}, status="staged"
    )
    channel = HandoffChannel.CONSOLE_LIVE_WORK
    revision = app.pending_handoffs.stage(channel, launch)

    assert screen._consume_pending_console_launch() == launch
    assert app.pending_handoffs.exact_revision_status(channel, revision) == "settled"
    assert screen._console_evidence_sent_notice is None
    assert screen._pending_console_launch_auto_open_inspector is True
    assert screen._consume_pending_console_launch() == launch
    stage.assert_called_once_with(launch, allow_recompose=False)
    assert app.pending_handoffs.claim(channel) is None


@pytest.mark.asyncio
async def test_console_armed_sent_notice_round_trips_to_a_fresh_screen():
    """D3: the one-send sent-sources receipt
    (``_console_evidence_sent_notice``) must also survive screen
    re-creation, independent of any staged launch.

    Unlike the staged-launch case above, a sent notice has nothing to do
    with ``PendingHandoffStore`` -- it is purely local memory of what the
    LAST send consumed (PR-4/task-1) -- so this is a plain serialize/
    restore round trip, mirroring the existing unit-level round-trip tests
    in ``test_console_native_chat_flow.py``.
    """
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession

    store = ConsoleChatStore()
    session = ConsoleChatSession(id="session-a", title="Chat 1")
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    screen = _bare_console_screen_for_restore()
    screen._console_chat_store = store
    screen._pending_console_launch_context = None
    screen._console_evidence_sent_notice = 5

    payload = screen._serialize_native_console_state()
    assert payload is not None
    assert payload["pending_console_launch"] is None
    assert payload["console_evidence_sent_notice"] == 5

    restored_store = ConsoleChatStore()
    restored_screen = _bare_console_screen_for_restore()
    restored_screen._console_chat_store = restored_store
    restored_screen._restore_native_console_state(payload)

    assert restored_screen._pending_console_launch_context is None
    assert restored_screen._console_evidence_sent_notice == 5

    # TASK-33620.7: the receipt survives for the Inspector; the strip shows
    # only staged evidence, so it stays hidden.
    strip_state = restored_screen._build_console_staged_evidence_strip_state(
        restored_screen._pending_console_launch_context
    )
    assert strip_state.visible is False


def test_console_native_state_restore_tolerates_legacy_payload_without_launch_or_notice_keys():
    """D3 legacy tolerance: a payload saved before this fix (no
    ``pending_console_launch``/``console_evidence_sent_notice`` keys at all)
    must restore cleanly to "nothing staged, nothing sent" instead of
    raising.
    """
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession

    store = ConsoleChatStore()
    session = ConsoleChatSession(id="session-a", title="Chat 1")
    store.restore_state(
        sessions=[session],
        messages_by_session={session.id: []},
        active_session_id=session.id,
    )
    legacy_payload = {
        "version": "1.0",
        "active_session_id": session.id,
        "task_resume_state": {},
        "sessions": [
            {
                "id": session.id,
                "title": "Chat 1",
                "workspace_id": "default",
                "persisted_conversation_id": None,
                "draft": "",
                "settings": None,
                "updated_at": None,
                "character_id": None,
                "character_name": None,
            }
        ],
        "messages_by_session": {session.id: []},
        "image_view_modes": {},
        # Deliberately no "pending_console_launch"/"console_evidence_sent_
        # notice" keys -- this is what every payload saved before PR-T1
        # task-3 looks like.
    }

    screen = _bare_console_screen_for_restore()
    screen._console_chat_store = store

    screen._restore_native_console_state(legacy_payload)

    assert screen._pending_console_launch_context is None
    assert screen._console_evidence_sent_notice is None


@pytest.mark.asyncio
@private_profile_test
async def test_console_renders_source_readiness_summary_without_pending_launch(request):
    from tldw_chatbook.config import get_user_data_dir

    # At the profile's own data folder the MCP store binds, as by default in
    # the app; the factory's folder leaves it unbound, and the MCP row then
    # names that reason instead of "Not wired" (TASK-41631).
    app = _build_test_app(user_data_dir=get_user_data_dir())
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-live-work-source-readiness")

        assert len(screen.query("#console-pending-launch-card")) == 0
        assert (
            screen.query_one("#console-live-work-source-readiness-title").renderable
            == "Live work sources"
        )
        assert screen.query_one("#console-live-work-source-wc").renderable == (
            "Watchlists: Available - Home run details."
        )
        assert "Workflows: Available" in str(
            screen.query_one("#console-live-work-source-workflows").renderable
        )
        assert "Schedules: Available" in str(
            screen.query_one("#console-live-work-source-schedules").renderable
        )
        assert screen.query_one("#console-live-work-source-acp").renderable == (
            "ACP: Blocked - Configure ACP runtime."
        )
        assert "MCP: Not wired" in str(
            screen.query_one("#console-live-work-source-mcp").renderable
        )
        # TASK-24601: RAG reports from its optional extras, so the value
        # depends on the environment the suite runs in. What must hold in
        # every environment is that it never claims a connection it did not
        # measure.
        rag_text = str(screen.query_one("#console-live-work-source-rag").renderable)
        assert rag_text.startswith("RAG: ")
        assert "Connected" not in rag_text, rag_text
        assert rag_text.split(" - ")[0] in {
            "RAG: Ready",
            "RAG: Unavailable",
            "RAG: Not checked",
        }, rag_text
        assert "Artifacts: Available" in str(
            screen.query_one("#console-live-work-source-artifacts").renderable
        )


@pytest.mark.asyncio
@private_profile_test
async def test_console_wc_live_work_action_button_routes_run_details(request):
    app = _build_test_app()
    app.pending_handoffs.stage(
        HandoffChannel.CONSOLE_LIVE_WORK,
        {
            "source": "Watchlists",
            "title": "Daily security feed",
            "payload": {"target_id": "local:watchlist_run:91", "run_id": 91},
            "status": "failed",
            "recovery": ("Review the Watchlists run details or retry from Watchlists."),
            "action_label": "Open Watchlists run",
        },
    )

    async with app.run_test(size=(180, 40)) as pilot:
        screen = await _wait_for_production_chat_screen(app, pilot)
        await _wait_for_selector(screen, pilot, "#console-live-work-primary-action")
        navigation_messages = []
        original_post_message = app.post_message

        def record_and_post(message):
            if getattr(message, "screen_name", None) is not None:
                navigation_messages.append(message)
            return original_post_message(message)

        app.post_message = record_and_post
        button = screen.query_one("#console-live-work-primary-action")
        assert str(button.label) == "Open Watchlists run"

        button.press()
        deadline = time.monotonic() + _READY_TIMEOUT_SECONDS
        while time.monotonic() < deadline and not navigation_messages:
            await pilot.pause(0.01)

        assert len(navigation_messages) == 1
        navigation = navigation_messages[0]
        assert navigation.screen_name == "watchlists_collections"
        assert navigation.screen_context == {
            "section": "runs",
            "backend": "local",
            "run_id": "local:watchlist_run:91",
        }
        assert not hasattr(app, "pending_watchlists_section")
        assert not hasattr(app, "pending_watchlists_run_id")
        app.post_message = original_post_message


# ---------------------------------------------------------------------------
# TASK-259: staging a Library Search/RAG launch must NOT recompose the whole
# ChatScreen -- the pending-launch card and every launch-context reader are
# refreshed with targeted widget updates instead.
# ---------------------------------------------------------------------------


def _library_rag_launch(status: str = "searching"):
    ConsoleLiveWorkLaunch = _load_console_live_work_contract()
    return ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Library Search/RAG retrieval",
        payload={
            "query": "vector fusion",
            "source_scope": "media, notes, conversations",
        },
        status=status,
        recovery="Retrieving Library Search/RAG evidence.",
        action_label="Review evidence in Console",
    )


def _spy_screen_recompose(screen):
    """Wrap ``screen.refresh`` recording any recompose=True calls."""
    recompose_calls = []
    original_refresh = screen.refresh

    def spy_refresh(*args, **kwargs):
        if kwargs.get("recompose"):
            recompose_calls.append(kwargs)
        return original_refresh(*args, **kwargs)

    screen.refresh = spy_refresh
    return recompose_calls


@pytest.mark.asyncio
@private_profile_test
async def test_stage_console_library_rag_launch_swaps_card_without_screen_recompose(
    request,
):
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-live-work-source-readiness")
        transcript_before = screen.query_one("#console-native-transcript")
        composer_before = screen.query_one("#console-native-composer")
        recompose_calls = _spy_screen_recompose(screen)

        screen._retrieval._stage_console_library_rag_launch(_library_rag_launch())
        await pilot.pause()
        await _wait_for_selector(screen, pilot, "#console-pending-launch-card")

        assert recompose_calls == []
        # A screen recompose would have replaced these widget instances.
        assert screen.query_one("#console-native-transcript") is transcript_before
        assert screen.query_one("#console-native-composer") is composer_before
        assert len(screen.query("#console-live-work-source-readiness")) == 0
        assert (
            screen.query_one("#console-live-work-source").renderable
            == "Source: Library Search/RAG"
        )
        assert (
            screen.query_one("#console-live-work-status").renderable
            == "Status: searching"
        )
        # Launch-context readers refreshed without recompose:
        staged_tray = screen.query_one("#console-staged-context-tray")
        assert not staged_tray.state.is_empty
        inspector = screen.query_one("#console-run-inspector-state")
        # A deferred refresh names the launch here, after the card is up.
        await _wait_until(
            pilot,
            lambda: (
                ("Live work", "Library Search/RAG retrieval")
                in [(row.label, row.value) for row in inspector.state.rows]
            ),
            "the Live work row to name the launch",
        )
        assert recompose_calls == []


@pytest.mark.asyncio
@private_profile_test
async def test_stage_console_library_rag_launch_restage_replaces_single_card(request):
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-live-work-source-readiness")
        recompose_calls = _spy_screen_recompose(screen)

        screen._retrieval._stage_console_library_rag_launch(
            _library_rag_launch("searching")
        )
        await pilot.pause()
        await _wait_for_selector(screen, pilot, "#console-pending-launch-card")

        screen._retrieval._stage_console_library_rag_launch(
            _library_rag_launch("staged")
        )
        await _wait_until(
            pilot,
            lambda: (
                [w.renderable for w in screen.query("#console-live-work-status")]
                == ["Status: staged"]
            ),
            "the staged card",
        )

        assert recompose_calls == []
        assert len(screen.query("#console-pending-launch-card")) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_console_live_work_card_swap_keeps_tray_on_top_and_cards_at_bottom(
    request,
):
    """Task-400: swaps keep the pre-move card slot; the tray stays on top.

    ``_frame_console_region`` styles the tray IN PLACE (adds a class and an
    inline border, returns the same widget -- no wrapper container), so the
    tray is a direct child of the inspector rail body, mounted right after
    the Environment, Tasks and Fleet sections. Live-work cards keep anchoring
    inside the bounded live-work section after the run-inspector block at
    the bottom. This drives the real swap seam both directions.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-live-work-source-readiness")

        rail_body = screen.query_one("#console-inspector-rail-body")
        tray = screen.query_one("#console-staged-context-tray")
        run_inspector = screen.query_one("#console-run-inspector")
        live_work = screen.query_one("#console-live-work-section")
        bounded = screen.query_one("#console-bounded-section-live-work")
        assert live_work.parent is rail_body
        assert bounded.parent is live_work
        assert bounded.viewport.parent is bounded
        # Ancestry evidence: the framed tray is a DIRECT child of the rail
        # body (no frame wrapper), composed right after the task-9
        # Environment and Tasks sections (TASK-41959 moved the Fleet section
        # below the tray's group).
        assert tray.parent is rail_body
        assert tray.has_class("console-frame-quiet")
        children = list(rail_body.children)
        assert [child.id for child in children[: children.index(tray)]] == [
            "console-environment-section",
            "console-tasks-section",
        ]

        # Readiness -> pending-launch swap mounts after the run inspector.
        screen._retrieval._stage_console_library_rag_launch(
            _library_rag_launch("searching")
        )
        await pilot.pause()
        await _wait_for_selector(screen, pilot, "#console-pending-launch-card")
        card = screen.query_one("#console-pending-launch-card")
        children = list(rail_body.children)
        assert card.parent is bounded.viewport
        assert len(screen.query("#console-pending-launch-card")) == 1
        assert len(screen.query("#console-live-work-source-readiness")) == 0
        assert (
            children.index(tray)
            < children.index(run_inspector)
            < children.index(live_work)
        )

        # Pending-launch -> readiness swap (launch resolved) re-anchors too.
        screen._pending_console_launch_context = None
        assert screen._sync_console_pending_launch_surfaces() is True
        await pilot.pause()
        await _wait_for_selector(screen, pilot, "#console-live-work-source-readiness")
        assert len(screen.query("#console-pending-launch-card")) == 0
        readiness = screen.query_one("#console-live-work-source-readiness")
        children = list(rail_body.children)
        assert readiness.parent is bounded.viewport
        assert len(screen.query("#console-live-work-source-readiness")) == 1
        assert (
            children.index(tray)
            < children.index(run_inspector)
            < children.index(live_work)
        )


@pytest.mark.asyncio
@private_profile_test
async def test_stage_console_library_rag_launch_still_auto_opens_inspector(request):
    """The blocked-outcome auto-open must survive the recompose removal."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-right-rail")

        screen._set_console_rail_preference(right_open=False)
        await pilot.pause()
        assert screen.query_one("#console-right-rail").styles.display == "none"

        # Mirrors `_apply_console_library_rag_search_outcome`'s blocked
        # branch: flag set BEFORE staging (TASK-259 ordering).
        screen._pending_console_launch_auto_open_inspector = True
        screen._retrieval._stage_console_library_rag_launch(
            _library_rag_launch("blocked")
        )
        # A deferred refresh opens the rail, and can wait for a fresh settings copy.
        await _wait_until(
            pilot,
            lambda: screen.query_one("#console-right-rail").styles.display != "none",
            "the Inspector rail to open",
        )


# --------------------------------------------------------------------------
# Task 9 (Task-2 review bonus find): non-RAG "Use in Console" handoffs
# silently sent zero staged content to the model. Only a handoff whose
# `payload.source` contained the substring "rag" reached the
# `evidence_bundle`-building branch of `_stage_handoff_as_console_live_work`
# -- so Library media/conversation handoffs (`source="library"`) and Library
# note handoffs (`source="notes"`) staged visibly in the strip/tray but
# `capture_console_staged_evidence_for_chat` short-circuited to
# `LocalRagContextResult(None, None)` on send, because
# `payload.get("evidence_bundle")` was never a mapping for them.
# --------------------------------------------------------------------------


def _media_handoff_payload() -> ChatHandoffPayload:
    return ChatHandoffPayload(
        source="library",
        item_type="media",
        title="Transformer notes",
        body="Attention is all you need. " * 5,
        source_id="media-77",
        content_ref="media-77#c1",
        display_summary="Media staged: Transformer notes",
        suggested_prompt="Use this media as source context for my next question.",
        runtime_backend="local",
        source_owner="local",
        source_selector_state="local",
    )


def _notes_handoff_payload() -> ChatHandoffPayload:
    return ChatHandoffPayload(
        source="notes",
        item_type="note",
        title="Meeting notes",
        body="Discussed the Q3 roadmap and follow-up owners.",
        source_id="42",
        suggested_prompt="Use this note as context and help me work with it.",
        runtime_backend="local",
        source_owner="local",
        source_selector_state="local",
    )


def _conversation_handoff_payload() -> ChatHandoffPayload:
    return ChatHandoffPayload(
        source="library",
        item_type="conversation",
        title="Prior planning chat",
        body=(
            "Conversation excerpt:\nuser: Schedule the review for Friday.\n\n"
            "assistant: Bring the draft proposal.\n\nConversation: Prior planning chat\n"
            "Conversation ID: conv-9\n"
            "Messages: 12\n"
            "Workspace: unassigned\n"
            "Updated: unknown\n"
            "Source authority: local"
        ),
        source_id="conv-9",
        display_summary="Conversation staged: Prior planning chat",
        suggested_prompt="Use this conversation as source context for my next question.",
        runtime_backend="local",
        source_owner="local",
        source_selector_state="local",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build_payload",
    (_media_handoff_payload, _notes_handoff_payload, _conversation_handoff_payload),
    ids=("media", "notes", "conversation"),
)
@private_profile_test
async def test_non_rag_handoff_stages_a_non_empty_evidence_bundle(
    request, build_payload
):
    """A Library/Notes handoff (no "rag" token in its source) must still
    carry a real, non-empty `evidence_bundle` after staging -- the strip and
    the model must agree on what content is staged."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")

        payload = build_payload()
        screen._stage_handoff_as_console_live_work(payload)
        await pilot.pause()

        launch = screen._pending_console_launch_context
        assert launch is not None
        bundle_payload = launch.payload.get("evidence_bundle")
        assert isinstance(bundle_payload, dict), (
            "evidence_bundle must be a real mapping, not absent -- "
            "capture_console_staged_evidence_for_chat treats anything else "
            "as if nothing were staged at all"
        )
        references = bundle_payload.get("references")
        assert references, "bundle must carry at least one reference"
        reference = references[0]
        assert reference["source_id"] == payload.source_id
        assert reference["snippet"].strip()
        assert reference["title"].strip()


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", [None, "Retrieved exact passage."])
@private_profile_test
async def test_rag_labeled_handoff_evidence_bundle_shape_is_byte_unchanged(
    request, summary
):
    """Pin: dropping the `"rag" in source` gate so every handoff builds a
    bundle must not change the bundle a RAG-labeled handoff already built.
    The expected shape below is hand-derived from the branch's own formula
    (see `_stage_handoff_as_console_live_work`), independent of the
    production code path, so a regression in field derivation trips this."""
    payload = ChatHandoffPayload(
        source="Library Search/RAG",
        item_type="rag-result",
        title="Transformer notes",
        body="Attention is all you need.",
        display_summary=summary,
        source_id="media-77",
        content_ref="media-77#c1",
        suggested_prompt="Use this retrieved result as context.",
        runtime_backend="local",
    )
    expected_bundle = EvidenceBundle(
        bundle_id="media-77#c1",
        query="Use this retrieved result as context.",
        source="Library Search/RAG",
        references=(
            EvidenceReference(
                evidence_id="S1",
                source_id="media-77",
                source_type="rag-result",
                title="Transformer notes",
                snippet=summary or "Attention is all you need.",
                authority_label="local",
                content_ref="media-77#c1",
            ),
        ),
    ).to_payload()

    app = _build_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(payload)
        await pilot.pause()
        launch = screen._pending_console_launch_context
        assert launch is not None
        actual_bundle = launch.payload["evidence_bundle"]

    assert actual_bundle == expected_bundle


class _RowsDouble:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _ExistingMediaDBDouble:
    """Minimal double for `app.media_db`'s existence-check seam.

    Module name starts with "Tests." so `_sensitive_fetchall`'s test-double
    allowance (`chat_rag_events._sensitive_fetchall`) accepts `execute_query`
    in place of the production `get_connection` path.
    """

    is_memory_db = True

    def __init__(self, *existing_ids: str):
        self.existing_ids = set(existing_ids)

    def execute_query(self, _query, params):
        requested = set(json.loads(params[0]))
        return _RowsDouble(
            [(source_id,) for source_id in sorted(requested & self.existing_ids)]
        )


class _ExistingChaChaDBDouble:
    """Minimal double for `app.chachanotes_db`'s existence-check seam."""

    is_memory_db = True

    def __init__(self, *, note_ids=(), conversation_ids=()):
        self.note_ids = set(note_ids)
        self.conversation_ids = set(conversation_ids)

    def execute_query(self, _query, params):
        requested_notes = set(json.loads(params[0]))
        requested_conversations = set(json.loads(params[1]))
        rows = [
            ("notes", note_id) for note_id in sorted(requested_notes & self.note_ids)
        ]
        rows += [
            ("chat_history", conversation_id)
            for conversation_id in sorted(
                requested_conversations & self.conversation_ids
            )
        ]
        return _RowsDouble(rows)


@pytest.mark.asyncio
@private_profile_test
async def test_media_handoff_evidence_bundle_reaches_capture_as_real_context(
    request, monkeypatch
):
    """Mounted handoff staging reaches real canonical capture and provider dispatch."""
    from Tests.UI.app_factory import attach_chachanotes_db
    from Tests.Chat.test_console_local_citation_boundary import (
        _ScriptedCitationGateway,
        _active_citation_repair_session,
    )
    from tldw_chatbook.Event_Handlers.Chat_Events import chat_rag_events

    from tldw_chatbook.Chat.citation_provenance_runtime import (
        CitationProvenanceRuntimePolicy,
    )
    from tldw_chatbook.Chat.citation_trace_identity import CitationFingerprintCodec
    from tldw_chatbook.Chat.citation_trace_repository import (
        CitationTraceRepository,
        load_local_citation_identity_context,
    )

    app = _build_test_app()
    db = attach_chachanotes_db(app)
    # TASK-33620.8 (AC#4): evidence carries [S#] labels and a repair
    # contract only when a citation record can cover the reply, so this
    # canonical round trip needs a ready repository (key already loaded).
    swap_app_aliases(
        app,
        citation_trace_repository=CitationTraceRepository(
            db,
            policy=CitationProvenanceRuntimePolicy(canonical_writes_enabled=True),
            identity_context=load_local_citation_identity_context(db),
            fingerprint_codec=CitationFingerprintCodec(b"k" * 32),
        ),
        media_db=_ExistingMediaDBDouble("media-77"),
    )
    captured = []

    async def capture(app_instance, launch, *, user_message):
        result = await capture_console_staged_evidence_for_chat(
            app_instance,
            launch,
            user_message=user_message,
        )
        captured.append(result)
        return result

    monkeypatch.setattr(
        chat_rag_events, "capture_console_staged_evidence_for_chat", capture
    )
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(_media_handoff_payload())
        await pilot.pause()
        launch = screen._pending_console_launch_context
        assert launch is not None
        controller = screen._ensure_console_chat_controller()
        gateway = _ScriptedCitationGateway((("README.md describes the app.",),))
        controller.provider_gateway = gateway
        controller._agent_runtime_enabled = False
        contract_identity = []

        def observe(_call_index):
            assert len(captured) == 1
            contract_identity.append(
                _active_citation_repair_session(controller).contract
                is captured[0].citation_repair_contract
            )

        gateway.on_call = observe
        sent = await controller.submit_draft("Explain this project from README.md")

        assert sent.accepted
        assert sent.visible_copy == "README.md describes the app."
        assert len(captured) == len(gateway.calls) == 1
        result = captured[0]
        assert isinstance(result, LocalRagContextResult)
        assert "Attention is all you need. " * 4 in result.context
        assert "Media staged:" not in result.context
        provider_text = gateway.calls[0]["messages"][-1]["content"]
        instructions, exact_evidence = provider_text.split("Evidence: ", 1)
        assert "[S#] labels only for the supplied Library references" in instructions
        assert (
            "cite claims supported by those references with their labels"
            in instructions
        )
        assert (
            "binding label, relative path, and line range when available"
            in instructions
        )
        assert "do not assign Library labels" in instructions
        assert exact_evidence.startswith(result.context + "\n\n---\n\n")
        assert result.citation_repair_contract.require_markers is False
        assert contract_identity == [True]
        assert screen._pending_console_launch_context is None


@pytest.mark.asyncio
@private_profile_test
async def test_notes_handoff_evidence_bundle_reaches_capture_as_real_context(request):
    """Same round trip as the media case, for a Library note handoff."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(_notes_handoff_payload())
        await pilot.pause()
        launch = screen._pending_console_launch_context
        assert launch is not None

    capture_app = with_alias_services(
        SimpleNamespace(chachanotes_db=_ExistingChaChaDBDouble(note_ids={"42"}))
    )
    result = await capture_console_staged_evidence_for_chat(
        capture_app, launch, user_message="What should I follow up on?"
    )

    assert isinstance(result, LocalRagContextResult)
    assert result.context is not None
    assert "Discussed the Q3 roadmap" in result.context


@pytest.mark.asyncio
@private_profile_test
async def test_conversation_handoff_evidence_bundle_reaches_capture_as_real_context(
    request,
):
    """Same round trip as the media/notes cases, for a Library conversation
    handoff -- the third of the three brief-named kinds. Rounds out the
    suite so all three kinds this task actually fixes (media, notes,
    conversations) get the same deep, unmocked capture-round-trip proof,
    not just two of the three."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(_conversation_handoff_payload())
        await pilot.pause()
        launch = screen._pending_console_launch_context
        assert launch is not None

    capture_app = with_alias_services(
        SimpleNamespace(chachanotes_db=_ExistingChaChaDBDouble(conversation_ids={"conv-9"}))
    )
    result = await capture_console_staged_evidence_for_chat(
        capture_app, launch, user_message="What did we plan?"
    )

    assert isinstance(result, LocalRagContextResult)
    assert result.context is not None
    # `item_type="conversation"` maps to `CanonicalSourceKind.CHAT_HISTORY`,
    # labeled "CHAT HISTORY" in the formatted context (`_SOURCE_LABELS` in
    # `RAG_Search/local_citation_capture.py`).
    assert "CHAT HISTORY" in result.context
    assert "user: Schedule the review for Friday." in result.context
    assert "assistant: Bring the draft proposal." in result.context
    assert "Conversation staged:" not in result.context


@pytest.mark.asyncio
@private_profile_test
async def test_a_cut_conversation_excerpt_reads_as_partial_before_and_on_send(
    request,
):
    """TASK-41102: Library cuts a long conversation at its 3,000-character
    excerpt cap and sets ``body_truncated``; the staged strip and tray rows
    and the context the model receives say the excerpt is partial."""
    from Tests.UI.test_library_handoff_excerpts import _screen_with_conversation

    payload = _screen_with_conversation(
        "x" * 2994, "Later message."
    )._selected_conversation_handoff_payload()
    assert payload is not None and payload.body_truncated
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(payload)
        await _wait_for_selector(
            screen, pilot, "#console-staged-source-primary-0", timeout=30
        )
        strip_row = screen.query_one("#console-staged-evidence-row-0", Static)
        tray_row = screen.query_one("#console-staged-source-primary-0")
        assert "Planning (partial excerpt)" in str(strip_row.renderable)
        assert "Ready · Partial · Planning · conversations" == tray_row.label.plain
        launch = screen._pending_console_launch_context
        assert launch is not None

    capture_app = with_alias_services(
        SimpleNamespace(chachanotes_db=_ExistingChaChaDBDouble(conversation_ids={"chat-a"}))
    )
    result = await capture_console_staged_evidence_for_chat(
        capture_app, launch, user_message="What did we plan?"
    )
    assert result.context is not None
    assert "Planning (partial excerpt)" in result.context


def _cut_media_payload() -> ChatHandoffPayload:
    """Library's own media builder over stored text past its 500-character cap."""
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    screen = LibraryScreen(_build_test_app())
    screen._media_state.detail = {
        "id": 7,
        "title": "Transformer notes",
        "content": "x" * 600,
        "type": "document",
    }
    payload = screen._media_controller._selected_media_handoff_payload()
    assert payload is not None and payload.body_truncated
    return payload


def _long_note_payload() -> ChatHandoffPayload:
    """A note body over the 4,000-character staging cap, which nothing flags."""
    return ChatHandoffPayload(
        source="notes",
        item_type="note",
        title="Meeting notes",
        body="y" * 4_100,
        source_id="42",
        suggested_prompt="Use this note as context and help me work with it.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build_payload", (_cut_media_payload, _long_note_payload), ids=("media", "note")
)
@private_profile_test
async def test_a_cut_media_or_note_excerpt_is_staged_as_partial(request, build_payload):
    """TASK-41102 review r15co-rev1: media cut at Library's 500-character
    excerpt (``body_truncated``) and a note cut only by the staging cap."""
    payload = build_payload()
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(payload)
        await _wait_for_selector(
            screen, pilot, "#console-staged-evidence-row-0", timeout=30
        )
        row = screen.query_one("#console-staged-evidence-row-0", Static)
        assert f"{payload.title} (partial excerpt)" in str(row.renderable)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((235, 52), (211, 44)), ids=("235x52", "211x44"))
@private_profile_test
async def test_a_partial_tray_row_shows_partial_before_a_long_title(request, size):
    """TASK-41102 review r15co-rev1: the Sources tray row is one 36-40 cell
    button at the owner's full-screen sizes, so a title suffix is clipped for
    any real title. The row says Partial beside its status word instead."""
    import dataclasses

    from Tests.UI.test_library_handoff_excerpts import _screen_with_conversation

    payload = dataclasses.replace(
        _screen_with_conversation(
            "x" * 2994, "Later message."
        )._selected_conversation_handoff_payload(),
        title="Q3 planning review with design and research",
    )
    app = _build_test_app()  # The app's own Console, with its real CSS.
    async with app.run_test(size=size) as pilot:
        for _ in range(1200):
            screen = app.screen
            if isinstance(screen, ChatScreen) and screen.query(
                "#console-native-composer"
            ):
                break
            await pilot.pause(0.05)
        screen._stage_handoff_as_console_live_work(payload)
        await _wait_for_selector(
            screen, pilot, "#console-staged-source-primary-0", timeout=30
        )
        # The row mounts before the Inspector rail opens itself around it; on a
        # busy runner that took longer than a fixed half second (TASK-49230).
        # `query`, because a tray rebuild can leave the row out for a moment.
        deadline = time.monotonic() + 30
        while not any(
            row.region.area
            for row in screen.query("#console-staged-source-primary-0")
        ):
            assert time.monotonic() < deadline, (
                "the staged source row was never laid out; Inspector rail display="
                f"{screen.query_one('#console-right-rail').display}"
            )
            await pilot.pause(0.05)
        for _ in range(10):
            await pilot.pause(0.05)
        row = screen.query_one("#console-staged-source-primary-0")
        rendered = row.render_line(row.size.height // 2).text
        geometry = screen.find_widget(row)
        visible = geometry.region.intersection(geometry.clip)
        start = rendered.find("Partial")
        assert start >= 0, (rendered, geometry.region)
        assert visible.x <= geometry.region.x + start, (rendered, visible)
        assert geometry.region.x + start + len("Partial") <= visible.right, (
            rendered,
            visible,
        )


@pytest.mark.asyncio
@private_profile_test
async def test_console_send_blocked_reason_sendable_for_media_handoff_with_new_bundle(
    request,
):
    """Send-gating blast radius: `_console_send_blocked_reason` only checks
    available evidence for a RAG-labeled source (`_source_mentions_rag`).
    `"library"` never matches that token, so a media handoff gaining a real
    `evidence_bundle` here must not newly block the send."""
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {
            "provider": "OpenAI",
            "model": "gpt-4.1-2025-04-14",
        },
        "api_settings": {"openai": {"api_key": "configured-test-key"}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = "gpt-4.1-2025-04-14"
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")

        screen._stage_handoff_as_console_live_work(_media_handoff_payload())
        await pilot.pause()

        launch = screen._pending_console_launch_context
        assert launch is not None
        assert isinstance(launch.payload.get("evidence_bundle"), dict)
        assert chat_screen_module._source_mentions_rag(launch.source) is False
        assert screen._console_send_blocked_reason() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["media", "conversation"])
@private_profile_test
async def test_source_body_is_capped_and_sanitized_before_evidence_staging(
    request, kind
):
    app = _build_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        screen = _active_console_screen(host)
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        screen._stage_handoff_as_console_live_work(
            ChatHandoffPayload(
                source="library",
                item_type=kind,
                title="Bounded source",
                body="Keep [this] café\x00\x01\n" + "x" * 8000 + "OUTSIDE LIMIT",
                display_summary="Generic label",
                source_id="bounded-source",
            )
        )
        launch = screen._pending_console_launch_context
        assert launch is not None
        snippet = launch.payload["evidence_bundle"]["references"][0]["snippet"]
        assert snippet.startswith("Keep [this] café\n")
        assert "OUTSIDE LIMIT" not in snippet
        assert "\x00" not in snippet and "\x01" not in snippet
        assert len(snippet) <= 4000
        assert launch.payload["snippet"] == snippet
