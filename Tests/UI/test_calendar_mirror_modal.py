"""Textual Pilot and guardrail tests for CalendarMirrorModal and CalendarScreen M binding (TASK-47973)."""

from __future__ import annotations

import ast
import asyncio
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.app import App
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from Tests.UI.consolidated_css import CSS_DIR, ConsolidatedCSSApp
from tldw_chatbook.Calendar_Interop import (
    CalendarScopeService,
    LocalCalendarService,
    ServerCalendarService,
)
from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (
    CalendarMirrorApplyResult,
    CalendarMirrorConflict,
    CalendarMirrorJournal,
    CalendarMirrorJournalStep,
    CalendarMirrorOperation,
    CalendarMirrorPlan,
    CalendarMirrorResolution,
    CalendarMirrorScope,
    CalendarMirrorSkipped,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarPermissionDenied,
    CalendarRouteDisabledError,
    CalendarSyncError,
)
from tldw_chatbook.UI.Calendar.calendar_mirror_modal import (
    CalendarMirrorModal,
    format_mirror_error_message,
)
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.client import TLDWAPIClient
from tldw_chatbook.tldw_api.exceptions import AuthenticationError

pytestmark = pytest.mark.bootstrap_profile

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TEST_DATE = date(2026, 12, 8)


def _sample_scope() -> CalendarMirrorScope:
    return CalendarMirrorScope(
        server_profile_id="srv-primary",
        authenticated_principal_id="user-1",
        workspace_scope=None,
        source_authority="server",
    )


def _make_server_client() -> TLDWAPIClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/calendar/calendars":
            return httpx.Response(200, json={"items": []})
        if request.method == "GET" and path == "/api/v1/calendar/views/agenda":
            return httpx.Response(
                200,
                json={
                    "view_mode": "agenda",
                    "timezone": "UTC",
                    "start_at": "2026-12-07T00:00:00Z",
                    "end_at": "2026-12-21T00:00:00Z",
                    "items": [],
                    "partial": False,
                    "warnings": [],
                },
            )
        return httpx.Response(200, json={"items": []})

    client = TLDWAPIClient(base_url="https://server.example.test", token="tok")
    client._client = httpx.AsyncClient(
        base_url="https://server.example.test",
        transport=httpx.MockTransport(_handler),
        headers={"X-API-KEY": "tok"},
    )
    return client


class _FakeMirrorService:
    """In-memory test double for CalendarMirrorService."""

    def __init__(
        self,
        *,
        plan: CalendarMirrorPlan | None = None,
        preview_error: Exception | None = None,
        pending: CalendarMirrorJournal | None = None,
        apply_result: CalendarMirrorApplyResult | None = None,
        resume_result: CalendarMirrorApplyResult | None = None,
    ) -> None:
        self.plan = plan
        self.preview_error = preview_error
        self.pending = pending
        self.apply_result = apply_result or CalendarMirrorApplyResult(
            run_id="cal-run-apply1",
            applied_count=1,
            skipped_count=0,
            resolved_conflicts=0,
            deferred_conflicts=0,
            warnings=(),
            errors=(),
            resumed=False,
        )
        self.resume_result = resume_result or CalendarMirrorApplyResult(
            run_id="cal-run-resume1",
            applied_count=2,
            skipped_count=0,
            resolved_conflicts=0,
            deferred_conflicts=0,
            warnings=(),
            errors=(),
            resumed=True,
        )
        self.preview_calls: int = 0
        self.apply_calls: list[
            tuple[CalendarMirrorPlan, dict[str, CalendarMirrorResolution]]
        ] = []
        self.resume_calls: int = 0

    def pending_journal(self) -> CalendarMirrorJournal | None:
        return self.pending

    async def preview(self, *, window_days: int = 365) -> CalendarMirrorPlan:
        del window_days
        self.preview_calls += 1
        if self.preview_error is not None:
            raise self.preview_error
        assert self.plan is not None
        return self.plan

    async def apply(
        self,
        plan: CalendarMirrorPlan,
        resolutions: dict[str, CalendarMirrorResolution] | None = None,
    ) -> CalendarMirrorApplyResult:
        self.apply_calls.append((plan, dict(resolutions or {})))
        return self.apply_result

    async def resume_pending_journal(self) -> CalendarMirrorApplyResult:
        self.resume_calls += 1
        self.pending = None
        return self.resume_result


class _MirrorModalHostApp(ConsolidatedCSSApp):
    CSS_PATH = [
        str(CSS_DIR / "tldw_cli_modular.tcss"),
        str(CSS_DIR / "screen_feature_calendar.tcss"),
    ]

    def __init__(self, mirror_service: Any) -> None:
        super().__init__()
        self.mirror_service = mirror_service
        self.dismiss_results: list[bool | None] = []

    def on_mount(self) -> None:
        self.push_screen(
            CalendarMirrorModal(mirror_service=self.mirror_service),
            callback=self._record_dismiss,
        )

    def _record_dismiss(self, result: bool | None) -> None:
        self.dismiss_results.append(result)


class _CalendarScreenHostApp(App):
    def __init__(
        self,
        scope_service: CalendarScopeService,
        mirror_service: Any | None = None,
    ) -> None:
        super().__init__()
        self.calendar_scope_service = scope_service
        if mirror_service is not None:
            self.calendar_mirror_service = mirror_service

    def on_mount(self) -> None:
        self.push_screen(
            CalendarScreen(
                scope_service=self.calendar_scope_service,
                initial_date=_DEFAULT_TEST_DATE,
            )
        )


async def _wait_for(pilot, predicate, description: str, steps: int = 60) -> None:
    for _ in range(steps):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"Timed out waiting for: {description}")


@pytest.mark.asyncio
async def test_calendar_screen_m_binding_gating_and_dismiss_refresh(tmp_path):
    """M binding is gated truthfully by _is_server_configured and refreshes only on applied=True."""
    local = LocalCalendarService(db_path=tmp_path / "local.db")
    server_client = _make_server_client()
    try:
        # 1. Server unconfigured => check_action("open_mirror_modal") is False
        scope_local_only = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app_unconfigured = _CalendarScreenHostApp(scope_local_only)
        async with app_unconfigured.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            screen = app_unconfigured.screen
            assert isinstance(screen, CalendarScreen)
            assert screen.check_action("open_mirror_modal", ()) is False
            footer = screen._footer_status()
            assert footer is not None
            assert "M mirror" not in footer.shortcut_text

        # 2. Server configured => check_action("open_mirror_modal") is True, M opens modal
        plan = CalendarMirrorPlan(
            plan_id="plan-screen-1",
            scope=_sample_scope(),
            window_start="2026-11-21T00:00:00Z",
            window_end="2027-11-21T00:00:00Z",
            remote_partial=False,
            operations=(
                CalendarMirrorOperation(
                    op_id="op-1",
                    op_kind="push_item_create",
                    entity_type="item",
                    local_id=1,
                    remote_id=None,
                    local_calendar_id=1,
                    remote_calendar_id=2,
                    title="Launch Review",
                    summary="Push 'Launch Review' to server",
                ),
            ),
        )
        mirror_svc = _FakeMirrorService(plan=plan)
        server_svc = ServerCalendarService(client=server_client)
        scope_with_server = CalendarScopeService(
            local_service=local,
            server_service=server_svc,
            active_source_provider=lambda: "server",
        )
        app_configured = _CalendarScreenHostApp(
            scope_with_server,
            mirror_service=mirror_svc,
        )
        async with app_configured.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            screen = app_configured.screen
            assert isinstance(screen, CalendarScreen)
            assert screen.check_action("open_mirror_modal", ()) is True
            footer = screen._footer_status()
            assert footer is not None
            assert "M mirror" in footer.shortcut_text

            refresh_count = 0
            orig_refresh = screen.refresh_calendar

            def _counting_refresh() -> None:
                nonlocal refresh_count
                refresh_count += 1
                orig_refresh()

            screen.refresh_calendar = _counting_refresh  # type: ignore[method-assign]

            # Press M -> opens CalendarMirrorModal; press Escape -> dismisses False
            # (only Textual's on_screen_resume runs once; _on_dismiss does NOT add a refresh)
            await pilot.press("M")
            await _wait_for(
                pilot,
                lambda: isinstance(app_configured.screen, CalendarMirrorModal),
                "CalendarMirrorModal to open on M",
            )
            await _wait_for(
                pilot,
                lambda: mirror_svc.preview_calls == 1,
                "initial preview to complete",
            )
            await pilot.press("escape")
            await _wait_for(
                pilot,
                lambda: isinstance(app_configured.screen, CalendarScreen),
                "return to CalendarScreen on Escape",
            )
            after_escape_refreshes = refresh_count
            assert after_escape_refreshes == 1

            # Press M again -> Apply -> dismisses True -> _on_dismiss triggers refresh_calendar()
            # (total +2: on_screen_resume + _on_dismiss(True))
            await pilot.press("M")
            await _wait_for(
                pilot,
                lambda: isinstance(app_configured.screen, CalendarMirrorModal),
                "CalendarMirrorModal to reopen on M",
            )
            modal = app_configured.screen
            assert isinstance(modal, CalendarMirrorModal)
            await _wait_for(
                pilot,
                lambda: not modal.query_one("#calendar-mirror-apply", Button).disabled,
                "Apply button enabled",
            )
            await pilot.click("#calendar-mirror-apply")
            await _wait_for(
                pilot,
                lambda: isinstance(app_configured.screen, CalendarScreen),
                "dismiss back to CalendarScreen after Apply",
            )
            assert refresh_count == after_escape_refreshes + 2
    finally:
        await server_client.close()
        local.close()


def test_calendar_screen_zero_new_top_level_imports():
    """calendar_screen.py must not add top-level imports for mirror modal or mirror service."""
    screen_path = _REPO_ROOT / "tldw_chatbook/UI/Calendar/calendar_screen.py"
    tree = ast.parse(screen_path.read_text(encoding="utf-8"))

    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_modules.add(node.module)

    forbidden_prefixes = (
        "tldw_chatbook.UI.Calendar.calendar_mirror_modal",
        "tldw_chatbook.Calendar_Interop.calendar_mirror",
    )
    for mod in top_level_modules:
        assert not mod.startswith(forbidden_prefixes), (
            f"Unexpected top-level mirror import in calendar_screen.py: {mod}"
        )


@pytest.mark.asyncio
async def test_calendar_mirror_modal_preview_markup_safety_and_apply():
    """Preview displays counts, warnings, literal bracket markup, and applies cleanly."""
    literal_title = "[red]Board [Sync][/red]"
    plan = CalendarMirrorPlan(
        plan_id="plan-preview-1",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        remote_partial=True,
        operations=(
            CalendarMirrorOperation(
                op_id="op-create",
                op_kind="push_item_create",
                entity_type="item",
                local_id=10,
                remote_id=None,
                local_calendar_id=1,
                remote_calendar_id=2,
                title=literal_title,
                summary=f"Create remote item '{literal_title}'",
            ),
            CalendarMirrorOperation(
                op_id="op-update",
                op_kind="pull_item_update",
                entity_type="item",
                local_id=11,
                remote_id=21,
                local_calendar_id=1,
                remote_calendar_id=2,
                title="Design Review",
                summary="Update local item 'Design Review'",
            ),
            CalendarMirrorOperation(
                op_id="op-delete",
                op_kind="push_item_delete",
                entity_type="item",
                local_id=12,
                remote_id=22,
                local_calendar_id=1,
                remote_calendar_id=2,
                title="Cancelled Sync",
                summary="Delete remote item 'Cancelled Sync'",
            ),
        ),
        conflicts=(),
        skipped=(
            CalendarMirrorSkipped(
                entity_type="item",
                side="local",
                entity_id="99",
                title="Provider CalDAV Meeting",
                reason="provider-owned item excluded",
            ),
        ),
        warnings=("Remote agenda response was partial; deletes suppressed.",),
        has_pending_journal=False,
    )
    svc = _FakeMirrorService(plan=plan)
    app = _MirrorModalHostApp(svc)

    async with app.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted",
        )
        modal = app.screen
        assert isinstance(modal, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: svc.preview_calls == 1
            and not modal.query_one("#calendar-mirror-apply", Button).disabled,
            "preview rendered and Apply enabled",
        )

        # Verify summary counts & warning banner
        summary = str(modal.query_one("#calendar-mirror-summary", Static).content)
        assert "Creates: 1" in summary
        assert "Updates: 1" in summary
        assert "Deletes: 1" in summary
        assert "Skipped: 1" in summary

        warnings_widget = modal.query_one("#calendar-mirror-warnings", Static)
        assert not warnings_widget.has_class("calendar-pane-hidden")
        assert "partial" in str(warnings_widget.content).lower()

        # Verify literal Rich-like brackets survive rendering untouched (markup=False)
        all_statics = list(modal.query(Static))
        rendered_texts = [str(s.render()) for s in all_statics]
        assert any(literal_title in text for text in rendered_texts), (
            f"Expected literal '{literal_title}' in preview rows, got: {rendered_texts}"
        )

        # Clicking Apply calls apply(plan, {}) and dismisses True
        await pilot.click("#calendar-mirror-apply")
        await _wait_for(
            pilot,
            lambda: len(app.dismiss_results) == 1,
            "modal dismissal after Apply",
        )
        assert app.dismiss_results == [True]
        assert len(svc.apply_calls) == 1
        called_plan, called_resolutions = svc.apply_calls[0]
        assert called_plan.plan_id == "plan-preview-1"
        assert called_resolutions == {}


@pytest.mark.asyncio
async def test_calendar_mirror_modal_conflict_resolution_defaults_and_cycling():
    """Conflicts default to defer-later; cycling selects exact resolutions passed to apply()."""
    c1 = CalendarMirrorConflict(
        conflict_key="item:1:101",
        kind="both_modified",
        entity_type="item",
        local_id=1,
        remote_id=101,
        item_label="[red]Board [Sync][/red]",
        cause="Both local and remote changed since baseline.",
        local_summary="Local title: Board Sync (v1)",
        remote_summary="Remote title: Board Sync (v2)",
    )
    c2 = CalendarMirrorConflict(
        conflict_key="item:2:102",
        kind="local_deleted_remote_modified",
        entity_type="item",
        local_id=2,
        remote_id=102,
        item_label="Roadmap Sync",
        cause="Deleted locally while modified on server.",
        local_summary="Deleted locally",
        remote_summary="Updated on server",
    )
    c3 = CalendarMirrorConflict(
        conflict_key="item:3:103",
        kind="remote_deleted_local_modified",
        entity_type="item",
        local_id=3,
        remote_id=103,
        item_label="Retro",
        cause="Deleted on server while modified locally.",
        local_summary="Updated locally",
        remote_summary="Deleted on server",
    )
    plan = CalendarMirrorPlan(
        plan_id="plan-conflicts-1",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        remote_partial=False,
        operations=(),
        conflicts=(c1, c2, c3),
        skipped=(),
        warnings=(),
        has_pending_journal=False,
    )
    svc = _FakeMirrorService(plan=plan)
    app = _MirrorModalHostApp(svc)

    async with app.run_test(size=(110, 40)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted",
        )
        modal = app.screen
        assert isinstance(modal, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: len(modal.query(".calendar-mirror-conflict-btn")) == 3,
            "3 conflict resolution buttons mounted",
        )

        # All conflicts MUST default to "defer-later", and with 0 ops Apply stays disabled!
        assert modal.selected_resolutions == {
            "item:1:101": "defer-later",
            "item:2:102": "defer-later",
            "item:3:103": "defer-later",
        }
        assert modal.query_one("#calendar-mirror-apply", Button).disabled is True

        list_scroll = modal.query_one("#calendar-mirror-list")

        async def _click_conflict_btn(btn_id: str, times: int = 1) -> None:
            btn = modal.query_one(f"#{btn_id}", Button)
            list_scroll.scroll_to_widget(btn, animate=False, center=True, force=True)
            await pilot.pause(0.05)
            await _wait_for(
                pilot,
                lambda: list_scroll.content_region.contains_point(btn.region.center),
                f"{btn_id} scrolled into visible content region",
            )
            for _ in range(times):
                await _wait_for(
                    pilot,
                    lambda: not btn.has_class("-active"),
                    f"{btn_id} active state cleared",
                )
                hit = await pilot.click(f"#{btn_id}")
                assert hit is True, f"Click missed {btn_id}"
                await pilot.pause(0.05)

        # Cycle c1 once -> "keep-local"
        await _click_conflict_btn("calendar-mirror-conflict-btn-0", times=1)
        assert modal.selected_resolutions["item:1:101"] == "keep-local"
        assert modal.query_one("#calendar-mirror-apply", Button).disabled is False

        # Cycle c2 twice -> "accept-remote"
        await _click_conflict_btn("calendar-mirror-conflict-btn-1", times=2)
        assert modal.selected_resolutions["item:2:102"] == "accept-remote"

        # Cycle c3 three times -> "duplicate-fork"
        await _click_conflict_btn("calendar-mirror-conflict-btn-2", times=3)
        assert modal.selected_resolutions["item:3:103"] == "duplicate-fork"

        # Verify conflict button label renders literal Rich-like brackets without parsing
        btn0 = modal.query_one("#calendar-mirror-conflict-btn-0", Button)
        assert "[red]Board [Sync][/red]" in str(btn0.label)

        # Apply passes exact resolution map
        apply_btn = modal.query_one("#calendar-mirror-apply", Button)
        apply_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#calendar-mirror-apply")
        await _wait_for(
            pilot,
            lambda: len(app.dismiss_results) == 1,
            "dismiss after conflict resolution apply",
        )
        assert app.dismiss_results == [True]
        assert len(svc.apply_calls) == 1
        assert svc.apply_calls[0][1] == {
            "item:1:101": "keep-local",
            "item:2:102": "accept-remote",
            "item:3:103": "duplicate-fork",
        }


@pytest.mark.asyncio
async def test_calendar_mirror_modal_crash_resume_banner_and_action():
    """Pending journal renders Resume Interrupted Sync banner/button and invokes resume_pending_journal."""
    pending = CalendarMirrorJournal(
        run_id="cal-run-interrupted",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        status="running",
        started_at="2026-12-21T10:00:00Z",
        updated_at="2026-12-21T10:00:05Z",
        steps=(
            CalendarMirrorJournalStep(
                step_id="step-0001",
                op_kind="push_item_create",
                entity_type="item",
                status="in_progress",
                local_id=1,
                title="Interrupted Event",
            ),
        ),
    )
    clean_plan = CalendarMirrorPlan(
        plan_id="plan-after-resume",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        remote_partial=False,
        operations=(),
        conflicts=(),
        skipped=(),
        warnings=(),
        has_pending_journal=False,
    )
    svc = _FakeMirrorService(plan=clean_plan, pending=pending)
    app = _MirrorModalHostApp(svc)

    async with app.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted",
        )
        modal = app.screen
        assert isinstance(modal, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: not modal.query_one("#calendar-mirror-resume-banner").has_class(
                "calendar-pane-hidden"
            ),
            "Resume Interrupted Sync banner visible",
        )
        resume_btn = modal.query_one("#calendar-mirror-resume-btn", Button)
        assert "Resume Interrupted Sync" in str(resume_btn.label)
        assert modal.query_one("#calendar-mirror-apply", Button).disabled is True

        await pilot.click("#calendar-mirror-resume-btn")
        await _wait_for(
            pilot,
            lambda: svc.resume_calls == 1
            and modal.query_one("#calendar-mirror-resume-banner").has_class(
                "calendar-pane-hidden"
            ),
            "resume_pending_journal completed and banner hidden",
        )

        # Verify resume status is shown right after resume and cleared on manual refresh
        status_widget = modal.query_one("#calendar-mirror-status", Static)
        assert not status_widget.has_class("calendar-pane-hidden")
        assert "Resumed interrupted sync" in str(status_widget.content)

        await pilot.click("#calendar-mirror-refresh")
        await _wait_for(
            pilot,
            lambda: svc.preview_calls >= 3
            and status_widget.has_class("calendar-pane-hidden"),
            "manual Refresh Preview cleared stale status message",
        )

        # Closing modal after successful resume reports True so parent screen refreshes
        await pilot.click("#calendar-mirror-close")
        await _wait_for(
            pilot,
            lambda: len(app.dismiss_results) == 1,
            "modal closed after resume",
        )
        assert app.dismiss_results == [True]


@pytest.mark.asyncio
async def test_calendar_mirror_modal_covered_apply_dismisses_on_resume_and_disables_conflict_buttons():
    """Covering modal during async apply defers dismissal via dismiss_safe_once_when_on_top(True); conflict buttons disable while busy."""
    apply_started = asyncio.Event()
    release_apply = asyncio.Event()

    class _CoveringModal(ModalScreen[None]):
        def compose(self):
            yield Static("Covering confirmation prompt", markup=False)

    class _BlockingApplyMirrorService(_FakeMirrorService):
        async def apply(
            self,
            plan: CalendarMirrorPlan,
            resolutions: dict[str, CalendarMirrorResolution] | None = None,
        ) -> CalendarMirrorApplyResult:
            self.apply_calls.append((plan, dict(resolutions or {})))
            apply_started.set()
            await release_apply.wait()
            return self.apply_result

    conflict = CalendarMirrorConflict(
        conflict_key="item:1:101",
        kind="both_modified",
        entity_type="item",
        local_id=1,
        remote_id=101,
        item_label="Sync Item",
        cause="Both modified.",
        local_summary="Local v1",
        remote_summary="Remote v2",
    )
    plan = CalendarMirrorPlan(
        plan_id="plan-covered-1",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        remote_partial=False,
        operations=(
            CalendarMirrorOperation(
                op_id="op-1",
                op_kind="push_item_create",
                entity_type="item",
                local_id=5,
                remote_id=None,
                local_calendar_id=1,
                remote_calendar_id=2,
                title="Queued Event",
                summary="Push 'Queued Event'",
            ),
        ),
        conflicts=(conflict,),
        skipped=(),
        warnings=(),
        has_pending_journal=False,
    )
    svc = _BlockingApplyMirrorService(plan=plan)
    app = _MirrorModalHostApp(svc)

    async with app.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted",
        )
        modal = app.screen
        assert isinstance(modal, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: len(modal.query(".calendar-mirror-conflict-btn")) == 1
            and not modal.query_one("#calendar-mirror-apply", Button).disabled,
            "preview rendered with conflict button and Apply enabled",
        )

        conflict_btn = modal.query_one("#calendar-mirror-conflict-btn-0", Button)
        assert conflict_btn.disabled is False

        # Let post-mount modal layout settle before clicking Apply
        await pilot.pause()
        # Trigger async apply and wait until it is actively in flight
        hit = await pilot.click("#calendar-mirror-apply")
        assert hit is True
        await _wait_for(
            pilot,
            apply_started.is_set,
            "apply() coroutine started",
        )
        await pilot.pause()

        # Conflict button must be visually disabled while apply is busy
        assert conflict_btn.disabled is True

        # Push a covering modal (simulating Ctrl+Q quit confirmation) while apply finishes
        covering = _CoveringModal()
        app.push_screen(covering)
        await _wait_for(
            pilot,
            lambda: app.screen is covering,
            "covering modal on top",
        )

        # Let apply() finish while CalendarMirrorModal is covered
        release_apply.set()
        await pilot.pause(0.05)

        # Covering modal stays on top and CalendarMirrorModal has NOT popped it or dismissed yet
        assert app.screen is covering
        assert app.dismiss_results == []

        # Dismiss covering modal -> CalendarMirrorModal resumes and closes automatically with True
        covering.dismiss(None)
        await _wait_for(
            pilot,
            lambda: app.dismiss_results == [True],
            "CalendarMirrorModal deferred dismissal completed on ScreenResume",
        )
        assert not isinstance(app.screen, CalendarMirrorModal)


@pytest.mark.asyncio
async def test_calendar_mirror_modal_policy_denied_wrong_source_and_redacted_errors():
    """Local-mode PolicyDeniedError shows safe notice with Apply disabled and zero raw exc leakage."""
    svc = _FakeMirrorService(
        preview_error=PolicyDeniedError(
            action_id="sync.v2.dry_run.server",
            reason_code="wrong_source",
            user_message="RAW_INTERNAL_SECRET_TOKEN_XYZ",
            effective_source="local",
            authority_owner="server",
        )
    )
    app = _MirrorModalHostApp(svc)

    async with app.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted",
        )
        modal = app.screen
        assert isinstance(modal, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: not modal.query_one("#calendar-mirror-error", Static).has_class(
                "calendar-pane-hidden"
            ),
            "error notice displayed",
        )

        error_text = str(modal.query_one("#calendar-mirror-error", Static).content)
        assert error_text == "Switch to Server mode (s) to mirror with companion server."
        assert "RAW_INTERNAL_SECRET_TOKEN_XYZ" not in error_text
        assert modal.query_one("#calendar-mirror-apply", Button).disabled is True

    # Verify redacted fixed copy for all mapped exception categories (zero raw str(exc))
    secret_marker = "Bearer top-secret-token-99999"
    for exc in (
        CalendarRouteDisabledError(secret_marker),
        AuthenticationError(secret_marker),
        CalendarPermissionDenied(secret_marker),
        CalendarSyncError(secret_marker),
        RuntimeError(secret_marker),
    ):
        msg = format_mirror_error_message(exc)
        assert msg
        assert secret_marker not in msg


@pytest.mark.asyncio
async def test_calendar_mirror_modal_policy_blocked_disables_resume_and_partial_error_sets_applied_any():
    """PolicyDeniedError disables Resume button while blocked; error with done steps dismisses True."""
    pending_blocked = CalendarMirrorJournal(
        run_id="cal-run-policy-blocked",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        status="running",
        started_at="2026-12-21T10:00:00Z",
        updated_at="2026-12-21T10:00:05Z",
        steps=(
            CalendarMirrorJournalStep(
                step_id="step-0001",
                op_kind="push_item_create",
                entity_type="item",
                status="in_progress",
                local_id=1,
                title="Pending Event",
            ),
        ),
    )
    clean_plan = CalendarMirrorPlan(
        plan_id="plan-policy-recovered",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        remote_partial=False,
        operations=(),
        conflicts=(),
        skipped=(),
        warnings=(),
        has_pending_journal=True,
    )
    svc = _FakeMirrorService(
        plan=clean_plan,
        pending=pending_blocked,
        preview_error=PolicyDeniedError(
            action_id="sync.v2.dry_run.server",
            reason_code="wrong_source",
            user_message="Switch to server",
            effective_source="local",
            authority_owner="server",
        ),
    )
    app = _MirrorModalHostApp(svc)

    async with app.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted",
        )
        modal = app.screen
        assert isinstance(modal, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: not modal.query_one("#calendar-mirror-error", Static).has_class(
                "calendar-pane-hidden"
            ),
            "policy error shown",
        )
        # Resume banner is visible, but Resume button MUST be disabled while policy-blocked
        assert not modal.query_one("#calendar-mirror-resume-banner").has_class("calendar-pane-hidden")
        assert modal.query_one("#calendar-mirror-resume-btn", Button).disabled is True

        # Recover from policy block and refresh -> Resume button becomes enabled again
        svc.preview_error = None
        await pilot.click("#calendar-mirror-refresh")
        await _wait_for(
            pilot,
            lambda: svc.preview_calls >= 2
            and not modal.query_one("#calendar-mirror-resume-btn", Button).disabled,
            "Resume button re-enabled after policy recovery",
        )

    # Part 2: apply() raises after completing step-1 (refreshed pending journal has status=="done")
    # -> closing modal must report True so parent CalendarScreen refreshes!
    partial_done_journal = CalendarMirrorJournal(
        run_id="cal-run-partial-err",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        status="failed",
        started_at="2026-12-21T10:00:00Z",
        updated_at="2026-12-21T10:00:05Z",
        steps=(
            CalendarMirrorJournalStep(
                step_id="step-0001",
                op_kind="push_calendar_create",
                entity_type="calendar",
                status="done",
                local_id=1,
                remote_id=10,
                title="Work",
            ),
            CalendarMirrorJournalStep(
                step_id="step-0002",
                op_kind="push_item_create",
                entity_type="item",
                status="failed",
                local_id=2,
                title="Broken Item",
            ),
        ),
    )

    class _PartialCrashMirrorService(_FakeMirrorService):
        async def apply(
            self,
            plan: CalendarMirrorPlan,
            resolutions: dict[str, CalendarMirrorResolution] | None = None,
        ) -> CalendarMirrorApplyResult:
            self.apply_calls.append((plan, dict(resolutions or {})))
            self.pending = partial_done_journal
            raise RuntimeError("network drop on step 2")

        async def resume_pending_journal(self) -> CalendarMirrorApplyResult:
            self.resume_calls += 1
            self.pending = partial_done_journal
            raise RuntimeError("still failing on step 2")

    apply_plan = CalendarMirrorPlan(
        plan_id="plan-partial-err",
        scope=_sample_scope(),
        window_start="2026-11-21T00:00:00Z",
        window_end="2027-11-21T00:00:00Z",
        remote_partial=False,
        operations=(
            CalendarMirrorOperation(
                op_id="op-1",
                op_kind="push_calendar_create",
                entity_type="calendar",
                local_id=1,
                remote_id=None,
                local_calendar_id=1,
                remote_calendar_id=None,
                title="Work",
                summary="Create Work",
            ),
        ),
    )
    crash_svc = _PartialCrashMirrorService(plan=apply_plan)
    app2 = _MirrorModalHostApp(crash_svc)
    async with app2.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app2.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted for apply crash test",
        )
        modal2 = app2.screen
        assert isinstance(modal2, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: not modal2.query_one("#calendar-mirror-apply", Button).disabled,
            "Apply enabled",
        )
        await pilot.click("#calendar-mirror-apply")
        await _wait_for(
            pilot,
            lambda: not modal2.query_one("#calendar-mirror-error", Static).has_class(
                "calendar-pane-hidden"
            ),
            "apply error banner displayed",
        )
        await pilot.click("#calendar-mirror-close")
        await _wait_for(
            pilot,
            lambda: len(app2.dismiss_results) == 1,
            "modal closed after partial apply error",
        )
        assert app2.dismiss_results == [True]

    # Part 3: resume_pending_journal() raises with refreshed journal having a done step -> dismisses True
    resume_crash_svc = _PartialCrashMirrorService(plan=clean_plan, pending=partial_done_journal)
    app3 = _MirrorModalHostApp(resume_crash_svc)
    async with app3.run_test(size=(110, 36)) as pilot:
        await _wait_for(
            pilot,
            lambda: isinstance(app3.screen, CalendarMirrorModal),
            "CalendarMirrorModal mounted for resume crash test",
        )
        modal3 = app3.screen
        assert isinstance(modal3, CalendarMirrorModal)
        await _wait_for(
            pilot,
            lambda: not modal3.query_one("#calendar-mirror-resume-btn", Button).disabled,
            "Resume enabled",
        )
        await pilot.click("#calendar-mirror-resume-btn")
        await _wait_for(
            pilot,
            lambda: not modal3.query_one("#calendar-mirror-error", Static).has_class(
                "calendar-pane-hidden"
            ),
            "resume error banner displayed",
        )
        await pilot.click("#calendar-mirror-close")
        await _wait_for(
            pilot,
            lambda: len(app3.dismiss_results) == 1,
            "modal closed after partial resume error",
        )
        assert app3.dismiss_results == [True]


def test_calendar_mirror_modules_ast_no_set_interval_and_no_app_string_lookups():
    """AST guard: zero set_interval calls and zero getattr/hasattr on app-like receivers."""
    target_paths = (
        _REPO_ROOT / "tldw_chatbook/UI/Calendar/calendar_mirror_modal.py",
        _REPO_ROOT / "tldw_chatbook/Calendar_Interop/calendar_mirror_service.py",
        _REPO_ROOT / "tldw_chatbook/Calendar_Interop/calendar_mirror_store.py",
        _REPO_ROOT / "tldw_chatbook/Calendar_Interop/calendar_mirror_models.py",
    )
    app_like = {"app", "app_instance", "tldw_app", "_app", "_app_instance"}

    for path in target_paths:
        assert path.is_file(), f"Missing mirror module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_interval"
            ):
                raise AssertionError(
                    f"Forbidden set_interval call found in {path.name}:{node.lineno}"
                )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "hasattr"}
                and node.args
            ):
                receiver = node.args[0]
                recv_name = (
                    receiver.id
                    if isinstance(receiver, ast.Name)
                    else receiver.attr
                    if isinstance(receiver, ast.Attribute)
                    else None
                )
                assert recv_name not in app_like, (
                    f"Forbidden {node.func.id}({recv_name}, ...) in {path.name}:{node.lineno}"
                )

    # Every Static(...) call in calendar_mirror_modal.py must explicitly pass markup=False
    modal_tree = ast.parse(target_paths[0].read_text(encoding="utf-8"))
    for node in ast.walk(modal_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Static"
        ):
            markup_kw = next((kw for kw in node.keywords if kw.arg == "markup"), None)
            assert (
                markup_kw is not None
                and isinstance(markup_kw.value, ast.Constant)
                and markup_kw.value.value is False
            ), f"Static(...) at line {node.lineno} must pass markup=False"
