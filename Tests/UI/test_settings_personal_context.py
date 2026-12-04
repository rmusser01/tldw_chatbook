"""Personal Context lifecycle controls in canonical Settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from time import monotonic
from types import SimpleNamespace

import pytest
from textual.screen import Screen
from textual.widgets import Button, Input, Select, Static
from tldw_profile_core import (
    AgentVisibility,
    PreferencePayload,
    ProfileControls,
    ProfileProvenance,
    ProfileRecord,
    ProfileScope,
    RecordState,
    ScopeKind,
    SemanticKey,
    SyncMode,
)

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _visible_text,
)
from Tests.UI.test_personal_context_provenance import until as _until
from Tests.UI.test_screen_navigation import _build_test_app as _build_app
from Tests.UI.test_settings_category_sweep import (
    _click_settings_category,
    _settle_settings,
)
from Tests.UI.test_settings_narrow_layout import _SettingsCssHarness
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Personal_Context.key_protector import (
    InMemoryProfileKeyProtector,
    ProfileLockedError,
)
from Tests.Personal_Context.installation import (
    ProvisionedPersonalContextRepository as PersonalContextRepository,
)
from tldw_chatbook.Personal_Context.runtime_policy import AgentAuthority
from tldw_chatbook.Personal_Context.service import (
    PersonalContextService,
    PersonalContextSettingsSnapshot,
    ProfileConflictError,
    ProfileKeyCollisionError,
    ProfileOperationalState,
    ProfileOperationalStatus,
    SettingsScopeSnapshot,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileSave
from tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel import (
    PersonalContextSettingsPanel,
    RecoveryPassphraseDialog,
)

# Real app imports bind config at collection; retain its hermetic test profile.
pytestmark = pytest.mark.bootstrap_profile

_build_test_app = partial(_build_app, provision_profile_registry=True)

NOW = datetime(2026, 8, 29, 12, 0, tzinfo=UTC)


async def _wait_profile_record(pilot, panel, record):
    """A save's worker may finish before its follow-up Settings read renders."""
    await _until(
        pilot,
        lambda: (
            panel._selected_record() is not None
            and panel._selected_record().version_id == record.version_id
        ),
    )
    await pilot.pause()


class _ProfileServiceStub:
    def __init__(self, snapshot: PersonalContextSettingsSnapshot) -> None:
        self.snapshot = snapshot
        self.runtime_changes: list[bool] = []
        self.authority_changes: list[tuple[str, AgentAuthority, str | None]] = []
        self.finish_secure_removal_calls = 0

    def settings_snapshot(self) -> PersonalContextSettingsSnapshot:
        return self.snapshot

    def set_runtime_enabled(self, enabled: bool) -> None:
        self.runtime_changes.append(enabled)

    def set_scope_authority(
        self,
        scope_id: str,
        authority: AgentAuthority,
        *,
        expected_policy_version_id: str | None,
    ) -> None:
        self.authority_changes.append((scope_id, authority, expected_policy_version_id))

    def finish_secure_removal(self) -> None:
        self.finish_secure_removal_calls += 1


class _ExplodingProfileService:
    def settings_snapshot(self):
        raise RuntimeError("private-value-that-must-never-render")


class _ProfileProjectionHost(ConsolidatedCSSApp):
    """View fixture only; injected snapshots are not app admission authority."""

    def __init__(self, service) -> None:
        super().__init__()
        self.service = service

    def compose(self):
        yield PersonalContextSettingsPanel(self.service)


class _ConflictProfileService(_ProfileServiceStub):
    def update_record(self, *_args, **_kwargs):
        raise ProfileConflictError("private-conflict-detail")


class _ExportCaptureService(_ProfileServiceStub):
    def __init__(self, snapshot: PersonalContextSettingsSnapshot) -> None:
        super().__init__(snapshot)
        self.plaintext_requests: list[object] = []
        self.recovery_requests: list[object] = []

    def export_plaintext(self, request):
        self.plaintext_requests.append(request)

    def export_recovery(self, request):
        self.recovery_requests.append(request)


class _CollisionProfileService(_ProfileServiceStub):
    def _collision(self, *_args, **_kwargs):
        raise ProfileKeyCollisionError("private-colliding-record-id")

    create_manual_record = _collision
    update_record = _collision
    restore_record = _collision


def _status(state: ProfileOperationalState) -> ProfileOperationalStatus:
    return ProfileOperationalStatus(
        state=state,
        profile_present=state
        not in {ProfileOperationalState.ABSENT, ProfileOperationalState.REMOVED},
        locked=state is ProfileOperationalState.LOCKED,
        runtime_enabled=state is ProfileOperationalState.READY,
        reason_code=(
            "personal_context_disabled"
            if state is ProfileOperationalState.DISABLED
            else None
        ),
    )


def _ready_snapshot() -> PersonalContextSettingsSnapshot:
    scope = ProfileScope(
        scope_id="scope-global",
        profile_id="profile-local",
        kind=ScopeKind.GLOBAL,
        version_id="scope-version",
        created_at=NOW,
        updated_at=NOW,
    )
    record = ProfileRecord(
        profile_id="profile-local",
        record_id="record-1",
        scope_id=scope.scope_id,
        kind="preference",
        payload=PreferencePayload(
            subject="response.detail", polarity="like", value="concise answers"
        ),
        semantic_key=SemanticKey(namespace="preference", subject="response.detail"),
        state=RecordState.ACTIVE,
        controls=ProfileControls(
            sync_mode=SyncMode.SYNCABLE,
            agent_visibility=AgentVisibility.AGENT_VISIBLE,
        ),
        provenance=ProfileProvenance(
            source="manual", actor="user", reason_code="settings_edit"
        ),
        version_id="record-version",
        parent_version_id=None,
        created_at=NOW,
        updated_at=NOW,
    )
    return PersonalContextSettingsSnapshot(
        status=_status(ProfileOperationalState.READY),
        scopes=(
            SettingsScopeSnapshot(
                scope=scope,
                label="Global",
                linked=True,
                authority=AgentAuthority.PROPOSE,
            ),
        ),
        records=(record,),
    )


def _multi_scope_snapshot() -> PersonalContextSettingsSnapshot:
    ready = _ready_snapshot()
    global_scope = ready.scopes[0]
    linked_scope = ProfileScope(
        scope_id="scope-workspace-linked",
        profile_id="profile-local",
        kind=ScopeKind.WORKSPACE,
        version_id="scope-linked-version",
        created_at=NOW,
        updated_at=NOW,
    )
    unlinked_scope = ProfileScope(
        scope_id="scope-workspace-unlinked",
        profile_id="profile-local",
        kind=ScopeKind.WORKSPACE,
        version_id="scope-unlinked-version",
        created_at=NOW,
        updated_at=NOW,
    )
    base_record = ready.records[0]
    linked_record = base_record.model_copy(
        update={
            "record_id": "record-workspace-linked",
            "scope_id": linked_scope.scope_id,
            "payload": PreferencePayload(
                subject="project.detail", polarity="like", value="project context"
            ),
            "semantic_key": SemanticKey(
                namespace="preference", subject="project.detail"
            ),
            "version_id": "record-linked-version",
        }
    )
    unlinked_record = base_record.model_copy(
        update={
            "record_id": "record-workspace-unlinked",
            "scope_id": unlinked_scope.scope_id,
            "payload": PreferencePayload(
                subject="legacy.detail", polarity="like", value="retained context"
            ),
            "semantic_key": SemanticKey(
                namespace="preference", subject="legacy.detail"
            ),
            "version_id": "record-unlinked-version",
        }
    )
    return replace(
        ready,
        scopes=(
            global_scope,
            SettingsScopeSnapshot(
                scope=linked_scope,
                label="Project Atlas",
                linked=True,
                authority=AgentAuthority.PROPOSE,
            ),
            SettingsScopeSnapshot(
                scope=unlinked_scope,
                label="Unlinked workspace",
                linked=False,
                authority=AgentAuthority.PROPOSE,
            ),
        ),
        records=(base_record, linked_record, unlinked_record),
    )


def _real_service(tmp_path, *, with_record: bool = False) -> PersonalContextService:
    service = PersonalContextService(
        PersonalContextRepository(
            tmp_path / "personal-context.db",
            key_protector=InMemoryProfileKeyProtector(),
        )
    )
    service.create_profile()
    service.set_runtime_enabled(True)
    if with_record:
        scope = service.list_scopes()[0]
        service.create_manual_record(
            scope_id=scope.scope_id,
            payload=PreferencePayload(
                subject="response.detail", polarity="like", value="concise answers"
            ),
            semantic_key=SemanticKey(namespace="preference", subject="response.detail"),
            controls=ProfileControls(
                sync_mode=SyncMode.SYNCABLE,
                agent_visibility=AgentVisibility.AGENT_VISIBLE,
            ),
        )
    return service


async def _wait_for_record_rows(panel, pilot, count: int) -> None:
    for _ in range(20):
        await pilot.pause()
        if len(panel.query(".personal-context-record-row")) == count:
            return
    assert len(panel.query(".personal-context-record-row")) == count


async def _wait_for_profile_snapshot(
    panel: PersonalContextSettingsPanel,
    pilot,
    predicate: Callable[[PersonalContextSettingsSnapshot], bool],
) -> None:
    """Wait for the mutation's follow-up reload and its UI recomposition."""
    deadline = monotonic() + 15.0
    while True:
        await pilot.pause(0.02)
        assert not panel.load_failed, "Profile snapshot reload failed"
        if panel.snapshot is not None and predicate(panel.snapshot):
            await pilot.pause()
            return
        if monotonic() >= deadline:
            raise AssertionError("Updated profile snapshot never reached the panel")


def test_my_profile_is_registered_in_data_privacy_and_settings_contracts() -> None:
    screen = SettingsScreen(_build_test_app())

    summaries = {summary.category: summary for summary in screen._category_summaries()}
    groups = dict(screen._category_groups())

    assert summaries[SettingsCategoryId.PERSONAL_CONTEXT].title == "My Profile"
    assert SettingsCategoryId.PERSONAL_CONTEXT in groups["Data & Privacy"]
    assert SettingsCategoryId.PERSONAL_CONTEXT in screen._build_ownership_by_category()
    assert screen._inspector_guidance(SettingsCategoryId.PERSONAL_CONTEXT)
    assert (
        screen._persistence_badge(SettingsCategoryId.PERSONAL_CONTEXT)
        == "Applies immediately"
    )
    assert "Encrypted local profile" in screen._category_state_scope_text(
        SettingsCategoryId.PERSONAL_CONTEXT
    )
    assert callable(getattr(TldwCli, "launch_personal_context_link", None))


def test_profile_detail_compose_does_not_resolve_app_service() -> None:
    app = _build_test_app()
    resolutions: list[object] = []

    def resolve_service():
        resolutions.append(object())
        return _ProfileServiceStub(_ready_snapshot())

    app.get_personal_context_service = resolve_service
    screen = SettingsScreen(app)
    screen.active_category = SettingsCategoryId.PERSONAL_CONTEXT.value

    rendered = list(screen._render_detail_pane())

    assert resolutions == []
    assert len(rendered) == 1
    assert isinstance(rendered[0], PersonalContextSettingsPanel)


def test_app_personal_context_service_is_lazy_and_reused(monkeypatch) -> None:
    app = _build_test_app()
    created: list[object] = []

    def bootstrap():
        service = SimpleNamespace(marker=len(created))
        created.append(service)
        return service

    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.bootstrap.bootstrap_personal_context_service",
        bootstrap,
    )

    assert created == []
    assert app.get_personal_context_service() is app.get_personal_context_service()
    assert len(created) == 1


@pytest.mark.asyncio
async def test_fresh_profile_settings_visit_retries_a_locked_app_service(
    monkeypatch,
) -> None:
    app = _build_test_app()
    locked = PersonalContextService.locked("profile_locked", profile_present=True)
    available = _ProfileServiceStub(_ready_snapshot())
    app._personal_context_service = locked
    calls: list[None] = []

    def bootstrap():
        calls.append(None)
        return available

    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.bootstrap.bootstrap_personal_context_service",
        bootstrap,
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = _active_destination_screen(host)

        assert (
            str(screen.query_one("#personal-context-status").renderable) == "Available"
        )
        assert app._personal_context_service is available
        assert calls == [None]


@pytest.mark.asyncio
async def test_my_profile_renders_content_safe_status_records_and_local_actions() -> (
    None
):
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert (
            str(screen.query_one("#personal-context-status").renderable) == "Available"
        )
        assert screen.query(".personal-context-record-row")
        assert screen.query("#personal-context-remove-local")
        assert not screen.query("#personal-context-delete-everywhere")
        assert "concise answers" in _visible_text(screen)


@pytest.mark.asyncio
async def test_scope_filter_browses_global_linked_and_unlinked_records() -> None:
    snapshot = _multi_scope_snapshot()
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(snapshot)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        screen = _active_destination_screen(host)
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        assert len(panel.query(".personal-context-record-row")) == 3
        assert "Global" in _visible_text(panel)
        assert "Project Atlas" in _visible_text(panel)
        assert "Unlinked workspace" in _visible_text(panel)

        scope_filter = panel.query_one("#personal-context-scope-filter", Select)
        scope_filter.value = "scope-workspace-linked"
        await _wait_for_record_rows(panel, pilot, 1)

        rows = list(panel.query(".personal-context-record-row"))
        assert len(rows) == 1
        assert "Project Atlas" in str(rows[0].label)
        assert panel.selected_record_id == "record-workspace-linked"

        scope_filter = panel.query_one("#personal-context-scope-filter", Select)
        scope_filter.value = "__all__"
        await _wait_for_record_rows(panel, pilot, 3)
        assert panel.selected_record_id == "record-workspace-linked"

        scope_filter = panel.query_one("#personal-context-scope-filter", Select)
        scope_filter.value = "scope-workspace-unlinked"
        await _wait_for_record_rows(panel, pilot, 1)

        rows = list(panel.query(".personal-context-record-row"))
        assert len(rows) == 1
        assert "Unlinked workspace" in str(rows[0].label)
        assert panel.selected_record_id == "record-workspace-unlinked"


@pytest.mark.asyncio
async def test_run_interview_again_passes_selected_linked_scope_audience_and_mode() -> (
    None
):
    launched: list[tuple[str, str, str]] = []
    panel = PersonalContextSettingsPanel(
        _ProfileServiceStub(_multi_scope_snapshot()),
        interview_launcher=lambda kind, scope_id, mode: launched.append(
            (kind, scope_id, mode)
        ),
    )

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 30)) as pilot:
        await host.workers.wait_for_complete()
        panel.selected_scope_id = "scope-workspace-linked"
        await pilot.pause()
        panel.query_one("#personal-context-interview-mode", Select).value = "adaptive"
        panel.action_run_interview()

        assert launched == [("workspace", "scope-workspace-linked", "adaptive")]


@pytest.mark.asyncio
async def test_run_interview_again_is_disabled_for_unlinked_scope() -> None:
    launched: list[tuple[str, str, str]] = []
    panel = PersonalContextSettingsPanel(
        _ProfileServiceStub(_multi_scope_snapshot()),
        interview_launcher=lambda kind, scope_id, mode: launched.append(
            (kind, scope_id, mode)
        ),
    )

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 30)) as pilot:
        await host.workers.wait_for_complete()
        panel.selected_scope_id = "scope-workspace-unlinked"
        await pilot.pause()

        assert panel.query_one("#personal-context-run-interview", Button).disabled
        panel.action_run_interview()
        assert launched == []


@pytest.mark.asyncio
async def test_run_interview_does_not_fall_back_to_global_for_selected_unlinked_record() -> (
    None
):
    launched: list[tuple[str, str, str]] = []
    panel = PersonalContextSettingsPanel(
        _ProfileServiceStub(_multi_scope_snapshot()),
        interview_launcher=lambda kind, scope_id, mode: launched.append(
            (kind, scope_id, mode)
        ),
    )

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 30)) as pilot:
        await host.workers.wait_for_complete()
        panel.selected_scope_id = "__all__"
        panel.selected_record_id = "record-workspace-unlinked"
        await pilot.pause()

        assert panel.query_one("#personal-context-run-interview", Button).disabled
        panel.action_run_interview()
        assert launched == []


@pytest.mark.asyncio
async def test_missing_interview_launcher_reports_content_safe_unavailable_state() -> (
    None
):
    panel = PersonalContextSettingsPanel(_ProfileServiceStub(_ready_snapshot()))
    notices: list[tuple[str, str]] = []

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 30)):
        await host.workers.wait_for_complete()
        panel.notify = lambda message, *, severity="information", **_kwargs: (
            notices.append((message, severity))
        )
        panel.action_run_interview()

        assert notices == [
            (
                "Interview setup is unavailable in this Settings session.",
                "warning",
            )
        ]


@pytest.mark.asyncio
async def test_link_action_is_exposed_only_on_canonical_profile_panel() -> None:
    launched: list[str] = []
    panel = PersonalContextSettingsPanel(
        _ProfileServiceStub(_ready_snapshot()),
        link_launcher=lambda: launched.append("link"),
    )

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 34)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.click("#personal-context-link-server")
        await pilot.pause()

        assert launched == ["link"]


@pytest.mark.asyncio
async def test_plaintext_export_uses_selected_scope_or_all_scopes(
    tmp_path, monkeypatch
) -> None:
    service = _ExportCaptureService(_multi_scope_snapshot())
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        selected_paths = iter((tmp_path / "workspace.json", True))

        async def workspace_prompt(_prompt):
            return next(selected_paths)

        monkeypatch.setattr(host, "push_screen_wait", workspace_prompt)
        panel.query_one(
            "#personal-context-scope-filter", Select
        ).value = "scope-workspace-linked"
        await pilot.pause()
        await panel._choose_plaintext_export()
        await host.workers.wait_for_complete()

        assert service.plaintext_requests[-1].scope_ids == ("scope-workspace-linked",)

        selected_paths = iter((tmp_path / "all.json", True))
        panel.query_one("#personal-context-scope-filter", Select).value = "__all__"
        await pilot.pause()
        await panel._choose_plaintext_export()
        await host.workers.wait_for_complete()

        assert service.plaintext_requests[-1].scope_ids is None


@pytest.mark.asyncio
async def test_plaintext_export_captures_scope_when_export_is_confirmed(
    tmp_path, monkeypatch
) -> None:
    service = _ExportCaptureService(_multi_scope_snapshot())
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        selected_paths = iter((tmp_path / "workspace.json", True))

        async def prompt(_prompt):
            return next(selected_paths)

        pending_operations = []
        monkeypatch.setattr(host, "push_screen_wait", prompt)
        monkeypatch.setattr(
            panel,
            "_run_export",
            lambda operation, _message: pending_operations.append(operation),
        )
        panel.query_one(
            "#personal-context-scope-filter", Select
        ).value = "scope-workspace-linked"
        await pilot.pause()

        await panel._choose_plaintext_export()
        panel.query_one("#personal-context-scope-filter", Select).value = "__all__"
        await pilot.pause()
        pending_operations[0]()

        assert service.plaintext_requests[-1].scope_ids == ("scope-workspace-linked",)


@pytest.mark.asyncio
async def test_plaintext_export_confirmation_locks_scope_and_explicit_overwrite(
    tmp_path, monkeypatch
) -> None:
    service = _ExportCaptureService(_multi_scope_snapshot())
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")
    destination = tmp_path / "workspace.json"
    destination.write_text("existing", encoding="utf-8")
    prompts: list[object] = []

    async def prompt(dialog):
        prompts.append(dialog)
        return destination if len(prompts) == 1 else True

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.query_one(
            "#personal-context-scope-filter", Select
        ).value = "scope-workspace-linked"
        await pilot.pause()
        assert "Project Atlas" in str(
            panel.query_one("#personal-context-export-plaintext", Button).label
        )
        monkeypatch.setattr(host, "push_screen_wait", prompt)

        await panel._choose_plaintext_export()
        await host.workers.wait_for_complete()

        confirmation = prompts[1]
        assert isinstance(confirmation, ConfirmationDialog)
        assert "Project Atlas" in confirmation.message
        assert "file already exists" in confirmation.message
        request = service.plaintext_requests[-1]
        assert request.scope_ids == ("scope-workspace-linked",)
        assert request.confirm_overwrite is True


@pytest.mark.asyncio
async def test_plaintext_export_does_not_authorize_a_file_appearing_after_selection(
    tmp_path, monkeypatch
) -> None:
    service = _ExportCaptureService(_ready_snapshot())
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")
    destination = tmp_path / "appears-late.json"
    prompts: list[object] = []

    async def prompt(dialog):
        prompts.append(dialog)
        if len(prompts) == 1:
            return destination
        destination.write_text("raced", encoding="utf-8")
        return True

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        monkeypatch.setattr(host, "push_screen_wait", prompt)

        await panel._choose_plaintext_export()
        await host.workers.wait_for_complete()

        assert service.plaintext_requests[-1].confirm_overwrite is False


@pytest.mark.asyncio
async def test_recovery_export_requires_explicit_existing_file_replacement(
    tmp_path, monkeypatch
) -> None:
    service = _ExportCaptureService(_ready_snapshot())
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")
    destination = tmp_path / "recovery.json"
    destination.write_text("existing", encoding="utf-8")
    prompts: list[object] = []

    async def prompt(dialog):
        prompts.append(dialog)
        if len(prompts) == 1:
            return destination
        if len(prompts) == 2:
            return True
        return "correct horse battery staple"

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        monkeypatch.setattr(host, "push_screen_wait", prompt)

        await panel._choose_recovery_export()
        await host.workers.wait_for_complete()

        assert isinstance(prompts[1], ConfirmationDialog)
        assert "file already exists" in prompts[1].message
        assert isinstance(prompts[2], RecoveryPassphraseDialog)
        assert service.recovery_requests[-1].confirm_overwrite is True


@pytest.mark.asyncio
async def test_profile_panel_discards_stale_background_snapshot() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        current = panel.snapshot
        assert current is not None
        stale = replace(
            current,
            status=_status(ProfileOperationalState.LOCKED),
            records=(),
        )

        panel._apply_snapshot(panel._load_generation - 1, stale)
        await pilot.pause()

        assert panel.snapshot is current


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "label", "expected_action"),
    [
        (ProfileOperationalState.ABSENT, "Empty", "#personal-context-create"),
        (ProfileOperationalState.DISABLED, "Disabled", "#personal-context-runtime"),
        (ProfileOperationalState.LOCKED, "Locked", None),
        (ProfileOperationalState.REMOVED, "Removed", "#personal-context-start-fresh"),
    ],
)
async def test_my_profile_named_states_are_safe_and_actionable(
    state: ProfileOperationalState, label: str, expected_action: str | None
) -> None:
    snapshot = PersonalContextSettingsSnapshot(status=_status(state))
    host = _ProfileProjectionHost(_ProfileServiceStub(snapshot))

    async with host.run_test(size=(100, 30)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = host.screen

        assert str(screen.query_one("#personal-context-status").renderable) == label
        if expected_action is not None:
            assert screen.query(expected_action)
        if state is ProfileOperationalState.DISABLED:
            assert "Agent use is disabled" in _visible_text(screen)
        if state in {ProfileOperationalState.LOCKED, ProfileOperationalState.REMOVED}:
            assert "concise answers" not in _visible_text(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "copy"),
    [
        ("personal_context_key_not_in_backup", "this backup did not include its key"),
        ("personal_context_keyring_unavailable", "can't open in a separately restored copy"),
        ("personal_context_key_install_unavailable", "no secure keyring to hold its key"),
        ("personal_context_key_mismatch", "belongs to a different copy of the profile"),
        ("profile_locked", "Unlock secure key storage and try again."),
    ],
)
async def test_locked_profile_says_why_and_offers_only_what_a_locked_profile_allows(
    reason: str, copy: str
) -> None:
    """TASK-40136 AC#5: each locked reason has the spec's copy; restore cases
    name only Backup & Restore and Try again (Remove and Start fresh refuse
    while locked)."""
    status = ProfileOperationalStatus(
        state=ProfileOperationalState.LOCKED,
        profile_present=True,
        locked=True,
        runtime_enabled=False,
        reason_code=reason,
    )
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(
        PersonalContextSettingsSnapshot(status=status)
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        await pilot.pause()

        text = str(screen.query_one("#personal-context-locked-reason").renderable)
        assert copy in text
        assert screen.query("#personal-context-reload")
        for absent in (
            "#personal-context-finish-removal",
            "#personal-context-start-fresh",
            "#personal-context-create",
        ):
            assert not screen.query(absent)
        if reason != "profile_locked":
            assert "Unlock secure key storage" not in text


@pytest.mark.asyncio
async def test_profile_load_error_is_content_free() -> None:
    host = _ProfileProjectionHost(_ExplodingProfileService())

    async with host.run_test(size=(100, 30)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = host.screen

        assert str(screen.query_one("#personal-context-status").renderable) == "Error"
        assert "private-value-that-must-never-render" not in _visible_text(screen)


@pytest.mark.asyncio
async def test_unlinked_workspace_authority_is_legible_but_not_editable() -> None:
    ready = _ready_snapshot()
    unlinked = replace(ready.scopes[0], label="Unlinked workspace", linked=False)
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(
        replace(ready, scopes=(unlinked,))
    )
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(100, 30)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        await pilot.pause()

        authority = screen.query_one("#personal-context-authority-0", Select)
        assert authority.value == AgentAuthority.PROPOSE.value
        assert authority.disabled is True
        assert "Unlinked workspace" in _visible_text(screen)


@pytest.mark.asyncio
async def test_add_editor_offers_only_linked_scopes_and_explains_sync_privacy() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_multi_scope_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel.action_add_record()
        await pilot.pause()

        scope = panel.query_one("#personal-context-scope", Select)
        assert set(scope._legal_values) == {
            "scope-global",
            "scope-workspace-linked",
        }
        assert scope.disabled is False
        assert (
            "An authorized home server can read syncable content. "
            "Device-only content stays on this device." in _visible_text(panel)
        )


@pytest.mark.asyncio
async def test_editor_has_persistent_labels_and_kind_specific_controls() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 42)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel.action_add_record()
        await pilot.pause()

        labels = {
            str(widget.renderable)
            for widget in panel.query("#personal-context-editor .settings-input-label")
            if isinstance(widget, Static)
        }
        assert {
            "Kind",
            "Scope",
            "Subject",
            "Value",
            "Polarity",
            "Syncability",
            "Visibility",
            "Retention",
        } <= labels
        polarity = panel.query_one("#personal-context-polarity", Select)
        retention = panel.query_one("#personal-context-retention", Select)
        assert polarity.disabled is False
        assert retention.disabled is True

        panel.query_one("#personal-context-kind", Select).value = "working_context"
        await pilot.pause()
        assert panel.query_one("#personal-context-polarity", Select).disabled is True
        assert panel.query_one("#personal-context-retention", Select).disabled is False
        assert panel.query_one("#personal-context-retention", Select).value == "30_days"


@pytest.mark.asyncio
async def test_working_context_retention_defaults_can_be_overridden_and_are_preserved(
    tmp_path,
) -> None:
    service = _real_service(tmp_path)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(130, 44)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel.action_add_record()
        await pilot.pause()
        panel.query_one("#personal-context-kind", Select).value = "working_context"
        panel.query_one("#personal-context-subject", Input).value = "current task"
        panel.query_one("#personal-context-value", Input).value = "draft"
        await pilot.pause()
        panel._save_editor()
        await _wait_for_profile_snapshot(
            panel, pilot, lambda snapshot: len(snapshot.records) == 1
        )
        bounded = service.settings_snapshot().records[0]
        assert bounded.expires_at == bounded.created_at + timedelta(days=30)
        assert bounded.no_expiry is False
        await _wait_profile_record(pilot, panel, bounded)

        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.action_edit_record()
        await pilot.pause()
        assert panel.query_one("#personal-context-kind", Select).disabled is True
        assert (
            panel.query_one("#personal-context-retention", Select).value == "preserve"
        )
        panel.query_one("#personal-context-value", Input).value = "revised"
        panel._save_editor()
        await _wait_for_profile_snapshot(
            panel,
            pilot,
            lambda snapshot: snapshot.records[0].payload.value == "revised",
        )
        preserved = service.settings_snapshot().records[0]
        assert preserved.expires_at == bounded.expires_at
        await _wait_profile_record(pilot, panel, preserved)

        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.action_add_record()
        await pilot.pause()
        panel.query_one("#personal-context-kind", Select).value = "working_context"
        panel.query_one("#personal-context-subject", Input).value = "long term"
        panel.query_one("#personal-context-value", Input).value = "keep"
        panel.query_one("#personal-context-retention", Select).value = "no_expiry"
        panel._save_editor()
        await _wait_for_profile_snapshot(
            panel, pilot, lambda snapshot: len(snapshot.records) == 2
        )
        records = service.settings_snapshot().records
        forever = next(
            record for record in records if record.payload.subject == "long term"
        )
        assert forever.expires_at is None
        assert forever.no_expiry is True


@pytest.mark.asyncio
async def test_edit_scope_is_immutable_and_scope_moves_are_rejected() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_multi_scope_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.selected_record_id = "record-workspace-linked"

        panel.action_edit_record()
        await pilot.pause()

        scope = panel.query_one("#personal-context-scope", Select)
        assert scope.value == "scope-workspace-linked"
        assert scope.disabled is True
        kind = panel.query_one("#personal-context-kind", Select)
        assert kind.value == "preference"
        assert kind.disabled is True

        kind.disabled = False
        kind.value = "goal"
        panel._save_editor()
        await pilot.pause()
        assert panel.query("#personal-context-editor")
        assert "Kind cannot be changed while editing" in _visible_text(panel)
        kind = panel.query_one("#personal-context-kind", Select)
        kind.value = "preference"

        scope.disabled = False
        scope.value = "scope-global"
        panel._save_editor()
        await pilot.pause()

        assert panel.query("#personal-context-editor")
        assert "Scope cannot be changed while editing" in _visible_text(panel)


@pytest.mark.asyncio
async def test_unlinked_scope_records_browse_but_cannot_be_added_or_edited() -> None:
    snapshot = _multi_scope_snapshot()
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(snapshot)
    host = DestinationHarness(app, "settings")
    toasts: list[str] = []
    host.notify = lambda message, **_kwargs: toasts.append(str(message))

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.query_one(
            "#personal-context-scope-filter", Select
        ).value = "scope-workspace-unlinked"
        await pilot.pause()

        assert "retained context" in _visible_text(panel)
        assert panel.query_one("#personal-context-edit", Button).disabled is True
        assert (
            panel.query_one("#personal-context-archive-restore", Button).disabled
            is True
        )
        assert panel.query_one("#personal-context-delete", Button).disabled is True
        panel.action_edit_record()
        await pilot.pause()
        assert not panel.query("#personal-context-editor")
        assert any("no longer linked" in toast for toast in toasts)

        toasts.clear()
        panel._archive_or_restore()
        panel.action_delete_record()
        await pilot.pause()
        assert not isinstance(host.screen, ConfirmationDialog)
        assert len(toasts) == 2
        assert all("browse and export only" in toast for toast in toasts)

        panel.snapshot = replace(
            snapshot,
            scopes=(snapshot.scopes[2],),
            records=(snapshot.records[2],),
        )
        await pilot.pause()
        toasts.clear()
        panel.action_add_record()
        await pilot.pause()

        assert not panel.query("#personal-context-editor")
        assert any("No linked scope" in toast for toast in toasts)


@pytest.mark.asyncio
async def test_edit_conflict_reloads_latest_and_shows_content_free_recovery() -> None:
    app = _build_test_app()
    service = _ConflictProfileService(_ready_snapshot())
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")
    toasts: list[str] = []
    host.notify = lambda message, **_kwargs: toasts.append(str(message))

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel.action_edit_record()
        await pilot.pause()
        panel.query_one("#personal-context-value", Input).value = "new value"
        panel._save_editor()
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert not screen.query("#personal-context-editor")
        assert any("reloaded the latest version" in toast for toast in toasts)
        assert all("private-conflict-detail" not in toast for toast in toasts)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["add", "edit"])
async def test_record_collision_preserves_editor_with_actionable_safe_copy(
    mode: str,
) -> None:
    app = _build_test_app()
    app._personal_context_service = _CollisionProfileService(_ready_snapshot())
    host = DestinationHarness(app, "settings")
    toasts: list[str] = []
    host.notify = lambda message, **_kwargs: toasts.append(str(message))

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        if mode == "add":
            panel.action_add_record()
            await pilot.pause()
            panel.query_one(
                "#personal-context-subject", Input
            ).value = "response.detail"
            panel.query_one("#personal-context-value", Input).value = "brief"
        else:
            panel.action_edit_record()
            await pilot.pause()
            panel.query_one("#personal-context-value", Input).value = "brief"

        panel._save_editor()
        await host.workers.wait_for_complete()
        await pilot.pause()

        copy = _visible_text(panel)
        assert panel.query("#personal-context-editor")
        assert "same kind and subject is already active in this scope" in copy
        assert "Change the kind or subject, or archive the other record" in copy
        assert "private-colliding-record-id" not in copy
        assert all("private-colliding-record-id" not in toast for toast in toasts)


@pytest.mark.asyncio
async def test_restore_collision_keeps_record_archived_and_gives_safe_recovery() -> (
    None
):
    ready = _ready_snapshot()
    archived = ready.records[0].model_copy(update={"state": RecordState.ARCHIVED})
    service = _CollisionProfileService(replace(ready, records=(archived,)))
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")
    toasts: list[str] = []
    host.notify = lambda message, **_kwargs: toasts.append(str(message))

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel._archive_or_restore()
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert panel._selected_record().state is RecordState.ARCHIVED
        assert any(
            "same kind and subject is already active in this scope" in toast
            for toast in toasts
        )
        assert all("private-colliding-record-id" not in toast for toast in toasts)


def test_my_profile_footer_contract_advertises_only_working_actions() -> None:
    # task-35150: the mapping is an instance method (the TOOLS branch reads
    # the mounted hub pane's mode), so the call needs a screen instance.
    shortcuts = SettingsScreen(_build_test_app())._category_footer_shortcuts(
        SettingsCategoryId.PERSONAL_CONTEXT
    )
    assert shortcuts == (
        ("a", "add record"),
        ("e", "edit record"),
        ("d", "delete record"),
        ("x", "export profile"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("snapshot", "expected"),
    [
        (
            _ready_snapshot(),
            (
                ("a", "add record"),
                ("e", "edit record"),
                ("d", "delete record"),
                ("x", "export profile"),
            ),
        ),
        (
            replace(_ready_snapshot(), records=()),
            (("a", "add record"), ("x", "export profile")),
        ),
        (
            replace(
                _multi_scope_snapshot(),
                scopes=(_multi_scope_snapshot().scopes[2],),
                records=(_multi_scope_snapshot().records[2],),
            ),
            (("x", "export profile"),),
        ),
        (
            PersonalContextSettingsSnapshot(
                status=_status(ProfileOperationalState.ABSENT)
            ),
            (),
        ),
        (
            PersonalContextSettingsSnapshot(
                status=_status(ProfileOperationalState.LOCKED)
            ),
            (),
        ),
        (
            PersonalContextSettingsSnapshot(
                status=_status(ProfileOperationalState.REMOVED)
            ),
            (),
        ),
    ],
)
async def test_profile_footer_and_f1_help_match_current_working_actions(
    snapshot: PersonalContextSettingsSnapshot,
    expected: tuple[tuple[str, str], ...],
) -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(snapshot)
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = _active_destination_screen(host)

        assert screen._footer_shortcut_entries() == expected
        screen.action_show_workbench_help()
        await pilot.pause()
        assert isinstance(host.screen, WorkbenchHelpPanel)
        assert host.screen.state.shortcuts == expected


def test_profile_loading_and_error_states_have_no_advertised_mutation_shortcuts() -> (
    None
):
    panel = PersonalContextSettingsPanel(_ProfileServiceStub(_ready_snapshot()))

    assert panel.available_shortcuts() == ()
    panel.load_failed = True
    assert panel.available_shortcuts() == ()


@pytest.mark.asyncio
async def test_profile_record_add_edit_archive_restore_and_delete_use_service(
    tmp_path,
) -> None:
    service = _real_service(tmp_path)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(140, 42)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel.action_add_record()
        await pilot.pause()
        panel.query_one("#personal-context-subject", Input).value = "response.detail"
        panel.query_one("#personal-context-value", Input).value = "brief"
        panel._save_editor()
        await _wait_for_profile_snapshot(
            panel, pilot, lambda snapshot: len(snapshot.records) == 1
        )
        record = service.settings_snapshot().records[0]
        assert record.payload.value == "brief"
        await _wait_profile_record(pilot, panel, record)

        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.action_edit_record()
        await pilot.pause()
        panel.query_one("#personal-context-value", Input).value = "detailed"
        panel.query_one("#personal-context-sync-mode", Select).value = "device_only"
        panel.query_one("#personal-context-visibility", Select).value = "user_only"
        panel._save_editor()
        await _wait_for_profile_snapshot(
            panel,
            pilot,
            lambda snapshot: snapshot.records[0].payload.value == "detailed",
        )
        record = service.settings_snapshot().records[0]
        assert record.payload.value == "detailed"
        assert record.controls.sync_mode is SyncMode.DEVICE_ONLY
        assert record.controls.agent_visibility is AgentVisibility.USER_ONLY
        await _wait_profile_record(pilot, panel, record)

        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel._archive_or_restore()
        await _wait_for_profile_snapshot(
            panel,
            pilot,
            lambda snapshot: snapshot.records[0].state is RecordState.ARCHIVED,
        )
        assert service.settings_snapshot().records[0].state is RecordState.ARCHIVED
        await _until(
            pilot, lambda: panel._selected_record().state is RecordState.ARCHIVED
        )
        await pilot.pause()
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel._archive_or_restore()
        await _wait_for_profile_snapshot(
            panel,
            pilot,
            lambda snapshot: snapshot.records[0].state is RecordState.ACTIVE,
        )
        assert service.settings_snapshot().records[0].state is RecordState.ACTIVE
        await _until(
            pilot, lambda: panel._selected_record().state is RecordState.ACTIVE
        )
        await pilot.pause()

        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.action_delete_record()
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await _wait_for_profile_snapshot(
            panel, pilot, lambda snapshot: not snapshot.records
        )
        assert not service.settings_snapshot().records


@pytest.mark.asyncio
async def test_delete_confirmation_identifies_exact_safe_selected_target(
    monkeypatch,
) -> None:
    service = _ProfileServiceStub(_multi_scope_snapshot())
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")
    prompts: list[object] = []

    async def prompt(dialog):
        prompts.append(dialog)
        return False

    async with host.run_test(size=(120, 38)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        panel.selected_record_id = "record-workspace-linked"
        monkeypatch.setattr(host, "push_screen_wait", prompt)

        panel.action_delete_record()
        await host.workers.wait_for_complete()

        assert len(prompts) == 1
        dialog = prompts[0]
        assert isinstance(dialog, ConfirmationDialog)
        assert "Project Atlas · Preference · project.detail" in dialog.message
        assert "project context" not in dialog.message
        assert "response.detail" not in dialog.message


@pytest.mark.asyncio
async def test_runtime_and_scope_authority_controls_show_exact_state_and_persist(
    tmp_path,
) -> None:
    service = _real_service(tmp_path, with_record=True)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        assert "Disable agent use" in str(
            panel.query_one("#personal-context-runtime").label
        )
        panel._toggle_runtime()
        await _wait_for_profile_snapshot(
            panel,
            pilot,
            lambda snapshot: snapshot.status.state is ProfileOperationalState.DISABLED,
        )
        assert service.status().state is ProfileOperationalState.DISABLED
        await _until(
            pilot,
            lambda: panel.snapshot.status.state is ProfileOperationalState.DISABLED,
        )
        await pilot.pause()

        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        authority = panel.query_one("#personal-context-authority-0", Select)
        assert authority.value == AgentAuthority.PROPOSE.value
        authority.value = AgentAuthority.READ_ONLY.value
        await _wait_for_profile_snapshot(
            panel,
            pilot,
            lambda snapshot: snapshot.scopes[0].authority is AgentAuthority.READ_ONLY,
        )
        assert (
            service.get_scope_authority(service.list_scopes()[0].scope_id)
            is AgentAuthority.READ_ONLY
        )
        # TASK-41121 fix round 3: the select drives Off too, and shows it.
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        authority = panel.query_one("#personal-context-authority-0", Select)
        authority.value = AgentAuthority.OFF.value
        await pilot.pause()
        await host.workers.wait_for_complete()
        await _until(
            pilot,
            lambda: panel.snapshot.scopes[0].authority is AgentAuthority.OFF,
        )
        await pilot.pause()
        assert (
            service.get_scope_authority(service.list_scopes()[0].scope_id)
            is AgentAuthority.OFF
        )
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        assert (
            panel.query_one("#personal-context-authority-0", Select).value
            == AgentAuthority.OFF.value
        )


@pytest.mark.asyncio
async def test_scope_authority_control_carries_snapshot_policy_version() -> None:
    snapshot = _ready_snapshot()
    snapshot = replace(
        snapshot,
        scopes=(replace(snapshot.scopes[0], policy_version_id="scope-policy-version"),),
    )
    service = _ProfileServiceStub(snapshot)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        authority = panel.query_one("#personal-context-authority-0", Select)
        authority.value = AgentAuthority.READ_ONLY.value
        await host.workers.wait_for_complete()

    assert service.authority_changes == [
        (
            snapshot.scopes[0].scope.scope_id,
            AgentAuthority.READ_ONLY,
            "scope-policy-version",
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["scope", "policy"])
@pytest.mark.parametrize("timing", ["before_recompose", "after_recompose"])
async def test_obsolete_scope_authority_control_cannot_mutate_replacement(
    replacement,
    timing,
) -> None:
    snapshot = _multi_scope_snapshot()
    service = _ProfileServiceStub(snapshot)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        origin = panel.query_one("#personal-context-authority-0", Select)
        held = Select.Changed(origin, AgentAuthority.READ_ONLY.value)
        scopes = snapshot.scopes
        if replacement == "scope":
            scopes = (scopes[1], scopes[0], scopes[2])
        else:
            scopes = (replace(scopes[0], policy_version_id="new-policy"), *scopes[1:])
        service.snapshot = replace(snapshot, scopes=scopes)
        if timing == "before_recompose":
            panel._apply_snapshot(panel._load_generation, service.snapshot, service)
            assert panel.query_one("#personal-context-authority-0", Select) is origin
        else:
            panel.load_records()
            await host.workers.wait_for_complete()
            await pilot.pause()
            assert (
                panel.query_one("#personal-context-authority-0", Select) is not origin
            )

        panel.handle_select_changed(held)
        await host.workers.wait_for_complete()
        assert service.authority_changes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["runtime", "record"])
@pytest.mark.parametrize("timing", ["before_recompose", "after_recompose"])
async def test_obsolete_profile_button_cannot_act_on_replacement(
    control,
    timing,
) -> None:
    snapshot = _multi_scope_snapshot()
    service = _ProfileServiceStub(snapshot)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        button_id = (
            "personal-context-runtime"
            if control == "runtime"
            else "personal-context-record-1"
        )
        origin = panel.query_one(f"#{button_id}", Button)
        held = Button.Pressed(origin)
        if control == "runtime":
            service.snapshot = replace(
                snapshot,
                status=replace(
                    snapshot.status, runtime_enabled=not snapshot.status.runtime_enabled
                ),
            )
        else:
            service.snapshot = replace(
                snapshot,
                records=(snapshot.records[0], snapshot.records[2], snapshot.records[1]),
            )
        if timing == "before_recompose":
            panel._apply_snapshot(panel._load_generation, service.snapshot, service)
            assert panel.query_one(f"#{button_id}", Button) is origin
        else:
            panel.load_records()
            await host.workers.wait_for_complete()
            await pilot.pause()
            assert panel.query_one(f"#{button_id}", Button) is not origin
        selected = panel.selected_record_id

        panel.handle_button_pressed(held)
        await host.workers.wait_for_complete()
        assert panel.selected_record_id == selected
        assert service.runtime_changes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["record", "edit"])
@pytest.mark.parametrize("timing", ["before_recompose", "after_recompose"])
async def test_obsolete_profile_button_cannot_act_on_changed_local_view(
    control,
    timing,
) -> None:
    snapshot = _multi_scope_snapshot()
    service = _ProfileServiceStub(snapshot)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        await host.workers.wait_for_complete()
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        button_id = (
            "personal-context-record-0"
            if control == "record"
            else "personal-context-edit"
        )
        origin = panel.query_one(f"#{button_id}", Button)
        held = Button.Pressed(origin)
        if control == "record":
            panel.selected_scope_id = snapshot.scopes[1].scope.scope_id
        else:
            panel.selected_record_id = snapshot.records[1].record_id
        assert panel.snapshot is snapshot
        if timing == "before_recompose":
            assert panel.query_one(f"#{button_id}", Button) is origin
        else:
            await pilot.pause()
            assert panel.query_one(f"#{button_id}", Button) is not origin
        selected = panel.selected_record_id

        panel.handle_button_pressed(held)
        await host.workers.wait_for_complete()
        assert panel.selected_record_id == selected
        assert panel.editor_mode == ""


@pytest.mark.asyncio
async def test_profile_panel_is_contained_and_actions_reachable_at_80x24(
    tmp_path,
) -> None:
    service = _real_service(tmp_path, with_record=True)
    app = _build_test_app()
    app._personal_context_service = service
    host = _SettingsCssHarness(app, "settings")

    async with host.run_test(size=(80, 24)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        await pilot.pause()
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        detail_body = screen.query_one("#settings-detail-pane-body")

        assert panel.content_size.width <= detail_body.content_size.width
        assert panel.region.x >= detail_body.region.x
        assert panel.region.right <= detail_body.region.right

        screen.query_one("#settings-category-personal-context").focus()
        await pilot.press("a")
        await pilot.pause()
        assert panel.query("#personal-context-editor")
        panel.editor_mode = ""
        await pilot.pause()

        screen.query_one("#settings-category-personal-context").focus()
        await pilot.press("e")
        await pilot.pause()
        assert panel.query("#personal-context-editor")
        panel.editor_mode = ""
        await pilot.pause()

        screen.query_one("#settings-category-personal-context").focus()
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.click("#cancel-button")

        screen.query_one("#settings-category-personal-context").focus()
        await pilot.press("x")
        await pilot.pause()
        assert isinstance(host.screen, EnhancedFileSave)
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_local_removal_is_confirmed_and_only_start_fresh_recreates_storage(
    tmp_path,
) -> None:
    service = _real_service(tmp_path, with_record=True)
    host = _ProfileProjectionHost(service)

    async with host.run_test(size=(120, 35)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = host.screen
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        panel._confirm_remove_local()
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)
        assert "not Delete Everywhere" in host.screen.message
        await pilot.click("#confirm-button")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert service.status().state is ProfileOperationalState.REMOVED
        deadline = monotonic() + 15
        while not screen.query("#personal-context-start-fresh"):
            assert monotonic() < deadline
            await host.workers.wait_for_complete()
            await pilot.pause(0.02)
        assert screen.query("#personal-context-start-fresh")
        assert not screen.query("#personal-context-delete-everywhere")

        await pilot.click("#personal-context-start-fresh")
        await pilot.pause()
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await host.workers.wait_for_complete()
        await pilot.pause()
        deadline = monotonic() + 15
        while service.status().state is not ProfileOperationalState.DISABLED:
            assert monotonic() < deadline
            await host.workers.wait_for_complete()
            await pilot.pause(0.02)
        assert service.status().state is ProfileOperationalState.DISABLED


@pytest.mark.asyncio
async def test_partial_local_removal_failure_redacts_stale_snapshot_and_reloads_removed(
    tmp_path, monkeypatch
) -> None:
    from Tests.UI.test_personal_context_provenance import until

    protector = InMemoryProfileKeyProtector()
    service = PersonalContextService(
        PersonalContextRepository(
            tmp_path / "personal-context.db", key_protector=protector
        )
    )
    service.create_profile()
    scope = service.list_scopes()[0]
    service.create_manual_record(
        scope_id=scope.scope_id,
        payload=PreferencePayload(
            subject="removal.canary", polarity="like", value="private removal canary"
        ),
        semantic_key=SemanticKey(namespace="preference", subject="removal.canary"),
        controls=ProfileControls(
            sync_mode=SyncMode.SYNCABLE,
            agent_visibility=AgentVisibility.AGENT_VISIBLE,
        ),
    )
    monkeypatch.setattr(
        protector,
        "delete",
        lambda _profile_ref: (_ for _ in ()).throw(
            ProfileLockedError("injected key deletion failure")
        ),
    )
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        panel = _active_destination_screen(host).query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )
        await until(pilot, lambda: panel.snapshot is not None)
        assert "private removal canary" in _visible_text(panel)

        panel._confirm_remove_local()
        await until(
            pilot,
            lambda: (
                isinstance(host.screen, ConfirmationDialog)
                and bool(host.screen.query("#confirm-button"))
            ),
        )
        host.screen.query_one("#confirm-button", Button).focus()
        await pilot.press("enter")
        # Completion is this mutation's rendered removed state, not idleness
        # of every unrelated app worker. Keep the existing bounded UI wait.
        await until(
            pilot,
            lambda: bool(
                panel.snapshot
                and panel.snapshot.status.state is ProfileOperationalState.REMOVED
                and panel.query("#personal-context-finish-removal")
            ),
        )
        screen = _active_destination_screen(host)

        assert service.status().state is ProfileOperationalState.REMOVED
        assert "private removal canary" not in _visible_text(screen)
        assert screen.query("#personal-context-finish-removal")
        assert screen.query("#personal-context-start-fresh")


@pytest.mark.asyncio
async def test_removed_state_can_finish_secure_removal_without_starting_fresh() -> None:
    service = _ProfileServiceStub(
        PersonalContextSettingsSnapshot(status=_status(ProfileOperationalState.REMOVED))
    )
    host = _ProfileProjectionHost(service)

    async with host.run_test(size=(100, 30)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        screen = host.screen

        assert "retry deletion of the old encryption keys" in _visible_text(screen)
        assert screen.query("#personal-context-finish-removal")
        await pilot.click("#personal-context-finish-removal")
        await host.workers.wait_for_complete()

        assert service.finish_secure_removal_calls == 1
        assert service.snapshot.status.state is ProfileOperationalState.REMOVED


@pytest.mark.asyncio
async def test_exports_require_selected_destination_warning_and_masked_confirmation(
    tmp_path, monkeypatch
) -> None:
    service = _real_service(tmp_path, with_record=True)
    app = _build_test_app()
    app._personal_context_service = service
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        await host.workers.wait_for_complete()
        panel = screen.query_one(
            "#personal-context-settings-panel", PersonalContextSettingsPanel
        )

        plaintext_path = tmp_path / "profile.json"
        plaintext_prompts: list[object] = []

        async def plaintext_prompt(prompt):
            plaintext_prompts.append(prompt)
            return plaintext_path if len(plaintext_prompts) == 1 else True

        monkeypatch.setattr(host, "push_screen_wait", plaintext_prompt)
        await panel._choose_plaintext_export()
        await host.workers.wait_for_complete()
        assert isinstance(plaintext_prompts[0], EnhancedFileSave)
        assert isinstance(plaintext_prompts[1], ConfirmationDialog)
        assert "not encrypted" in plaintext_prompts[1].message
        assert plaintext_path.is_file()

        recovery_path = tmp_path / "recovery.json"
        recovery_prompts: list[object] = []

        async def recovery_prompt(prompt):
            recovery_prompts.append(prompt)
            return (
                recovery_path
                if len(recovery_prompts) == 1
                else "correct horse battery staple"
            )

        monkeypatch.setattr(host, "push_screen_wait", recovery_prompt)
        await panel._choose_recovery_export()
        await host.workers.wait_for_complete()
        assert isinstance(recovery_prompts[0], EnhancedFileSave)
        assert isinstance(recovery_prompts[1], RecoveryPassphraseDialog)
        assert recovery_path.is_file()


@pytest.mark.asyncio
async def test_recovery_passphrase_fields_are_masked() -> None:
    host = ConsolidatedCSSApp()
    async with host.run_test(size=(80, 24)):
        await host.push_screen(RecoveryPassphraseDialog())
        inputs = list(host.screen.query(Input))
        assert inputs
        assert all(widget.password for widget in inputs)
        labels = {
            str(widget.renderable)
            for widget in host.screen.query(".settings-input-label")
            if isinstance(widget, Static)
        }
        assert labels == {"Recovery passphrase", "Confirm recovery passphrase"}


@pytest.mark.asyncio
async def test_my_profile_is_discoverable_through_live_category_search() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        screen = _active_destination_screen(host)

        await pilot.press("/")
        await pilot.pause()
        search = screen.query_one("#settings-category-search", Input)
        assert search.has_focus

        await pilot.press(*"my profile")
        await pilot.pause()
        await pilot.pause()

        assert screen._filtered_category_values() == ["personal-context"]
        assert screen.query_one("#settings-category-personal-context").display

        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()

        assert screen.active_category == SettingsCategoryId.PERSONAL_CONTEXT.value
        assert screen.query("#personal-context-settings-panel")


@pytest.mark.asyncio
async def test_my_profile_f1_help_advertises_exact_working_category_actions() -> None:
    app = _build_test_app()
    app._personal_context_service = _ProfileServiceStub(_ready_snapshot())
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)

        screen.action_show_workbench_help()
        await pilot.pause()

        panel = host.screen
        assert isinstance(panel, WorkbenchHelpPanel)
        assert panel.state.shortcuts == SettingsScreen.PERSONAL_CONTEXT_SHORTCUTS
        assert panel.state.render_text().splitlines()[-4:] == [
            "- a: add record",
            "- e: edit record",
            "- d: delete record",
            "- x: export profile",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(100, 35), (60, 24)])
@private_profile_test
async def test_production_settings_inspects_private_and_deleted_metadata(
    tmp_path, size, request
):
    from Tests.UI.test_personal_context_provenance import rendered, until
    from tldw_chatbook.Widgets.Settings_Widgets.personal_context_provenance import (
        PersonalContextProvenanceDetails,
    )

    service = _real_service(tmp_path)
    record = service.create_manual_record(
        scope_id=service.list_scopes()[0].scope_id,
        payload=PreferencePayload(
            subject="private preference",
            polarity="like",
            value="DELETED_PAYLOAD_MARKER",
        ),
        semantic_key=None,
        controls={"sync_mode": "syncable", "agent_visibility": "user_only"},
    )
    app = _build_test_app()
    app._personal_context_service = service
    host = _SettingsCssHarness(app, "settings")
    async with host.run_test(size=size) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "personal-context")
        screen = _active_destination_screen(host)
        panel = screen.query_one(PersonalContextSettingsPanel)
        await until(pilot, lambda: panel.snapshot is not None)
        detail = panel.query_one(PersonalContextProvenanceDetails)
        detail.query_one("CollapsibleTitle").focus()
        await pilot.press("enter")
        await until(
            pilot,
            lambda: "Recorded source: manual" in rendered(detail),
            state=lambda: rendered(detail),
        )
        assert "DELETED_PAYLOAD_MARKER" not in rendered(detail)
        detail.query_one("CollapsibleTitle").scroll_visible(
            top=True, animate=False, force=True
        )
        await pilot.pause()
        assert detail.query_one("CollapsibleTitle").is_on_screen
        assert detail.query_one("CollapsibleTitle").region.right <= detail.region.right
        host.save_screenshot(f"provenance-record-{size[0]}.svg", path=str(tmp_path))
        await host.push_screen(Screen())
        await pilot.pause()
        assert "Recorded source: manual" not in rendered(detail)
        await host.pop_screen()
        await until(
            pilot,
            lambda: "Recorded source: manual" in rendered(detail),
            state=lambda: rendered(detail),
        )
        service.delete_record(record.record_id, expected_version_id=record.version_id)
        detail._tick()
        await until(
            pilot,
            lambda: "Record changed; reload details" in rendered(detail),
            state=lambda: rendered(detail),
        )
        button = detail.query_one(".personal-context-provenance-reload", Button)
        button.focus()
        await pilot.press("enter")
        await until(
            pilot, lambda: bool(panel.snapshot and panel.snapshot.deleted_records)
        )
        await until(
            pilot,
            lambda: bool(
                panel.query("#personal-context-deleted-metadata CollapsibleTitle")
            ),
        )
        deleted = panel.query_one("#personal-context-deleted-metadata")
        deleted.query_one("CollapsibleTitle").focus()
        await pilot.press("enter")
        panel.query_one("#personal-context-deleted-0", Button).focus()
        await pilot.press("enter")
        await until(pilot, lambda: panel.selected_deleted_record_id == record.record_id)
        await until(
            pilot,
            lambda: bool(
                panel.query("PersonalContextProvenanceDetails CollapsibleTitle")
            ),
        )
        detail = panel.query_one(PersonalContextProvenanceDetails)
        await until(pilot, lambda: detail.is_mounted and not detail._latched)
        title = detail.query_one("CollapsibleTitle")
        title.focus()
        await pilot.pause()
        assert host.focused is title
        await pilot.press("enter")
        await until(
            pilot,
            lambda: "State: deleted" in rendered(detail),
            state=lambda: rendered(detail),
        )
        assert "DELETED_PAYLOAD_MARKER" not in rendered(detail)
        for name in ("edit", "archive-restore", "delete"):
            assert panel.query_one(f"#personal-context-{name}", Button).disabled
        assert detail.region.right <= size[0]
        detail.query_one("CollapsibleTitle").scroll_visible(
            top=True, animate=False, force=True
        )
        await pilot.pause()
        assert detail.query_one("CollapsibleTitle").is_on_screen
        assert detail.query_one("CollapsibleTitle").region.right <= detail.region.right
        host.save_screenshot(f"provenance-deleted-{size[0]}.svg", path=str(tmp_path))


def test_profile_reload_resolves_replacement_without_stale_worker_overwriting_owner():
    first = _ProfileServiceStub(_ready_snapshot())
    replacement = _ProfileServiceStub(_ready_snapshot())
    panel = PersonalContextSettingsPanel(lambda **_kwargs: replacement)
    panel._service = first
    assert panel._fresh_service() is replacement
    assert panel._service is first  # Cache changes only when the UI accepts the result.
    panel._load_generation = 2
    panel._apply_snapshot(2, replacement.snapshot, replacement)
    panel._apply_snapshot(1, first.snapshot, first)
    assert panel._service is replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["current", "replacement", "absent", "injected"])
@pytest.mark.parametrize("object_type", ["record", "proposal"])
async def test_canonical_settings_pending_provenance_uses_cheap_current_owner(
    change, object_type
):
    from threading import Event, get_ident

    from Tests.UI.test_personal_context_provenance import Reader, rendered, until
    from tldw_chatbook.Personal_Context.settings_provenance import (
        SettingsProfileIdentity,
        provenance_subject,
    )
    from tldw_chatbook.Widgets.Settings_Widgets.personal_context_provenance import (
        PersonalContextProvenanceDetails,
    )

    ui_thread = get_ident()
    snapshot = _ready_snapshot()
    identity = SettingsProfileIdentity(snapshot.records[0].profile_id, 0)
    from Tests.UI.test_personal_context_proposal_review import (
        _proposal,
        _ProposalService,
    )

    proposal = _proposal()
    selected = proposal if object_type == "proposal" else snapshot.records[0]
    subject = provenance_subject(identity, selected)
    snapshot = replace(
        snapshot,
        profile_identity=identity,
        provenance_subjects=(subject,),
        proposals=(proposal,) if object_type == "proposal" else (),
    )

    class CurrentReader(Reader):
        def proposal_service(self):
            return _ProposalService(proposal)

        def settings_snapshot(self):
            assert get_ident() != ui_thread
            return snapshot

        def status(self):
            raise AssertionError("The UI identity check must not read service status")

        def settings_provenance(self, requested):
            assert get_ident() != ui_thread
            return super().settings_provenance(requested)

    original = CurrentReader()
    original.gate = Event()
    app = _build_test_app()
    app._personal_context_service = original
    resolutions = []

    def resolve(**_kwargs):
        assert get_ident() != ui_thread
        resolutions.append(app._personal_context_service)
        return app._personal_context_service

    app.get_personal_context_service = resolve
    screen = SettingsScreen(
        app, personal_context_service=original if change == "injected" else None
    )
    screen.active_category = SettingsCategoryId.PERSONAL_CONTEXT.value
    # Use the actual canonical host's composition, then mount its exact panel.
    panel = next(screen._render_detail_pane())
    assert resolutions == []

    class PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = PanelHost()
    async with host.run_test(size=(100, 35)) as pilot:
        await until(pilot, lambda: panel.snapshot is not None)
        if object_type == "proposal":
            panel._review_proposal_index("personal-context-proposal-0")
            await until(
                pilot, lambda: bool(host.screen.query(PersonalContextProvenanceDetails))
            )
            detail = host.screen.query_one(PersonalContextProvenanceDetails)
        else:
            await until(
                pilot, lambda: bool(panel.query(PersonalContextProvenanceDetails))
            )
            detail = panel.query_one(PersonalContextProvenanceDetails)
        detail.collapsed = False
        await until(pilot, original.entered.is_set)
        assert detail._owner is None
        resolved_before_finish = len(resolutions)
        try:
            if change in {"replacement", "injected"}:
                app._personal_context_service = CurrentReader()
            elif change == "absent":
                app._personal_context_service = None
        finally:
            original.gate.set()
        await until(pilot, lambda: not detail._pending)
        assert ("SOURCE_MARKER" in rendered(detail)) is (
            change in {"current", "injected"}
        )
        assert len(resolutions) == resolved_before_finish
        if change == "injected":
            assert not resolutions


@pytest.mark.asyncio
async def test_export_and_deleted_labels_keep_literal_metadata(monkeypatch):
    from tldw_chatbook.Personal_Context.settings_provenance import (
        SettingsDeletedRecord,
        SettingsProfileIdentity,
        SettingsProvenanceSubject,
    )

    snapshot = _ready_snapshot()
    identity = SettingsProfileIdentity(snapshot.records[0].profile_id, 0)
    object_id = "[bold]retired[/bold]\x1b\u202e"
    subject = SettingsProvenanceSubject(identity, "record", object_id, "deleted-v1")
    snapshot = replace(
        snapshot,
        profile_identity=identity,
        deleted_records=(
            SettingsDeletedRecord(subject, snapshot.scopes[0].scope.scope_id, NOW),
        ),
    )
    panel = PersonalContextSettingsPanel(_ProfileServiceStub(snapshot))
    scope_label = "[bold]workspace[/bold]"
    monkeypatch.setattr(panel, "_selected_export_scope", lambda: (None, scope_label))

    class PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    async with PanelHost().run_test(size=(100, 35)) as pilot:
        await _until(pilot, lambda: bool(panel.query("#personal-context-deleted-0")))
        export = panel.query_one("#personal-context-export-plaintext", Button).label
        deleted = panel.query_one("#personal-context-deleted-0", Button).label
        assert not export.spans
        assert export.plain == "Export plaintext: " + scope_label
        assert not deleted.spans
        assert (
            deleted.plain
            == f"Deleted · [bold]retired[/bold]   · Updated {NOW.isoformat()}"
        )


class _RestoredProfileService(_ProfileServiceStub):
    _repository = SimpleNamespace(db_path="restored-personal-context.db")

    def __init__(
        self, snapshot, *, fail_reencrypt: bool = False, damaged=None
    ) -> None:
        super().__init__(snapshot)
        self.fail_reencrypt = fail_reencrypt
        self.damaged = damaged or {}
        self.steps: list[str] = []

    def damaged_object_counts(self) -> dict[str, int]:
        return self.damaged

    def reencrypt_after_restore(self, *, expected_damaged=None) -> str:
        self.steps.append(("reencrypt", expected_damaged) if expected_damaged else "reencrypt")
        if self.fail_reencrypt:
            raise RuntimeError("private-key-detail-that-must-never-render")
        return "personal-context:profile_" + "f" * 32


@pytest.mark.asyncio
@pytest.mark.parametrize("review", ["available", "link_state", "unavailable"])
async def test_restored_profile_review_never_claims_sync_resumes(
    monkeypatch, review
) -> None:
    """TASK-40134 AC#10, TASK-40139 AC#8: Settings offers the Personal Context
    review whenever it can approve it, its copy keeps sync off, and a restore that
    brought back link state says to link again and to remove a lost old device
    on the server."""
    import tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel as module
    from tldw_chatbook.Personal_Context import recovery

    state = {
        "available": recovery.REVIEW_AVAILABLE,
        "link_state": recovery.RESTORED_LINK_STATE,
        "unavailable": recovery.REVIEW_UNAVAILABLE,
    }[review]
    reviewed: list[str] = []
    monkeypatch.setattr(module, "restore_review", lambda path: None if reviewed else state)
    monkeypatch.setattr(module, "approve_restore_review", lambda path: reviewed.append(path))
    panel = PersonalContextSettingsPanel(_RestoredProfileService(_ready_snapshot()))

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 40)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        copy = str(panel.query_one("#personal-context-restore-review-copy", Static).render())
        assert "sync" in copy.lower() and "off" in copy
        assert "resume" not in copy.replace("resume the old device", "")
        buttons = panel.query("#personal-context-restore-review")
        if review == "link_state":
            assert "because this profile was restored" in copy
            assert "Link to home server again" in copy
            assert "If the old device is lost, remove it on your server" in copy
        if review == "unavailable":
            assert "could not be read" in copy
            assert not buttons
            return
        await pilot.click("#personal-context-restore-review")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert reviewed == ["restored-personal-context.db"]
        assert not panel.query("#personal-context-restore-review-copy")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["reencrypted", "reencrypt_failed"])
async def test_restored_profile_review_reencrypts_before_it_approves(
    monkeypatch, outcome
) -> None:
    """TASK-40140, owner decision 2026-11-13 ("As part of the restored-profile
    review"): confirming Review restored profile re-encrypts on a worker, then
    approves. A failed re-encryption approves nothing, keeps the review
    offered, and shows the panel's content-free failure copy."""
    import tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel as module
    from tldw_chatbook.Personal_Context import recovery

    service = _RestoredProfileService(
        _ready_snapshot(), fail_reencrypt=outcome == "reencrypt_failed"
    )
    monkeypatch.setattr(
        module,
        "restore_review",
        lambda path: None if "approve" in service.steps else recovery.REVIEW_AVAILABLE,
    )
    monkeypatch.setattr(
        module, "approve_restore_review", lambda path: service.steps.append("approve")
    )
    panel = PersonalContextSettingsPanel(service)
    notices: list[str] = []
    monkeypatch.setattr(panel, "notify", lambda message, **_: notices.append(message))

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 40)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        await pilot.click("#personal-context-restore-review")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert notices[0] == "Re-encrypting the restored profile under a new key…"
        if outcome == "reencrypted":
            assert service.steps == ["reencrypt", "approve"]
            assert notices[-1] == (
                "Restored profile reviewed and re-encrypted under a new key."
            )
            assert not panel.query("#personal-context-restore-review")
            return
        assert service.steps == ["reencrypt"]
        assert notices[-1].startswith("The profile change could not be saved.")
        assert "private-key-detail" not in " ".join(notices)
        assert panel.query("#personal-context-restore-review")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("damaged", "copy"),
    [
        ({"record": 2}, "2 damaged records can't be read and will be removed"),
        # TASK-41121, owner decision 2026-11-15: other kinds, counted by kind.
        (
            {"scope_binding": 1, "record": 2, "undo": 2, "manifest_history": 1},
            "2 damaged records, 1 damaged older profile version, 2 damaged undo "
            "entries and 1 damaged workspace mapping can't be read and will be "
            "removed",
        ),
        # Owner decisions 2026-11-16: a damaged scope is rebuilt with its
        # records, and a lost agent access setting is Off.
        (
            {"scope": 1, "rebuilt_scope_records": 3, "runtime_policy": 1},
            "1 damaged scope will be rebuilt; its 3 records are kept. 1 damaged "
            "agent access setting can't be read and will be removed. Agent access "
            "for that scope is Off until you set it again",
        ),
        (
            {"scope": 2, "rebuilt_scope_records": 1, "scope_binding_history": 1},
            "2 damaged scopes will be rebuilt; their 1 record is kept. 1 damaged "
            "older workspace mapping version can't be read and will be removed",
        ),
        # Fix round 3: no records, the global switch, and ambiguous scopes.
        (
            {"scope": 1, "rebuilt_scope_records": 0, "runtime_switch": 1},
            "1 damaged scope will be rebuilt; it has no records. 1 damaged Personal "
            "Context on/off setting can't be read and will be removed. Agent use of "
            "Personal Context stays off until you turn it on",
        ),
        (
            {"runtime_policy": 2},
            "2 damaged agent access settings can't be read and will be removed. "
            "Agent access for those scopes is Off until you set it again",
        ),
        (
            {
                "scope": 2,
                "rebuilt_scope_records": 2,
                "personal_context_damaged_scopes_ambiguous": 2,
            },
            "Some damaged scopes can't be told apart, so this restored profile can't "
            "be confirmed. Restore Personal Context again from another backup, or "
            "roll the restore back in Backup & Restore > Recovery copies",
        ),
    ],
)
async def test_restored_profile_review_shows_and_removes_the_damaged_count(
    monkeypatch, damaged, copy
) -> None:
    """TASK-40140 AC#5, owner decision 2026-11-14: before confirming, the review
    says "N damaged records can't be read and will be removed"; confirming
    passes exactly that count to re-encryption. TASK-41121: any other kind
    counts the same way, by kind."""
    import tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel as module
    from tldw_chatbook.Personal_Context import recovery

    service = _RestoredProfileService(_ready_snapshot(), damaged=damaged)
    monkeypatch.setattr(
        module,
        "restore_review",
        lambda path: None if "approve" in service.steps else recovery.REVIEW_AVAILABLE,
    )
    monkeypatch.setattr(
        module, "approve_restore_review", lambda path: service.steps.append("approve")
    )
    panel = PersonalContextSettingsPanel(service)

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 40)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        line = str(
            panel.query_one("#personal-context-restore-review-damaged", Static).render()
        )
        assert line == copy
        await pilot.click("#personal-context-restore-review")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert service.steps == [("reencrypt", damaged), "approve"]


@pytest.mark.asyncio
async def test_sync_stays_named_off_until_the_sync_identity_review(monkeypatch) -> None:
    """TASK-40139 (review r14pccB): after the Personal Context review, while sync
    is still off, the panel names the Backup & Restore step; no review button."""
    import tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel as module
    from tldw_chatbook.Personal_Context import recovery

    monkeypatch.setattr(
        module, "restore_review", lambda path: recovery.SYNC_IDENTITY_PENDING
    )
    panel = PersonalContextSettingsPanel(_RestoredProfileService(_ready_snapshot()))

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 40)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        copy = str(panel.query_one("#personal-context-restore-review-copy", Static).render())
        assert "sync is still off" in copy
        assert "Backup & Restore > Restored profiles > Sync identity review" in copy
        assert not panel.query("#personal-context-restore-review")



@pytest.mark.asyncio
async def test_a_refused_review_reloads_the_damaged_count(monkeypatch) -> None:
    """TASK-40140 (review r14pcc-rev2): one damaged record reads in the
    singular; when re-encryption refuses (the count changed), the panel reloads
    and shows the new count before the next confirm."""
    import tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel as module
    from tldw_chatbook.Personal_Context import recovery

    class _CountChanged(_RestoredProfileService):
        def reencrypt_after_restore(self, *, expected_damaged=None) -> str:
            self.steps.append(("reencrypt", expected_damaged))
            self.damaged = {"record": 2}
            raise RuntimeError("damaged records changed since review")

    service = _CountChanged(_ready_snapshot(), damaged={"record": 1})
    monkeypatch.setattr(module, "restore_review", lambda path: recovery.REVIEW_AVAILABLE)
    monkeypatch.setattr(
        module, "approve_restore_review", lambda path: service.steps.append("approve")
    )
    panel = PersonalContextSettingsPanel(service)

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    def damaged_line():
        return str(
            panel.query_one("#personal-context-restore-review-damaged", Static).render()
        )

    host = _PanelHost()
    async with host.run_test(size=(100, 40)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert damaged_line() == "1 damaged record can't be read and will be removed"
        await pilot.click("#personal-context-restore-review")
        await host.workers.wait_for_complete()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert service.steps == [("reencrypt", {"record": 1})]
        assert damaged_line() == "2 damaged records can't be read and will be removed"


@pytest.mark.asyncio
async def test_an_ambiguous_scope_refusal_says_what_to_do(monkeypatch) -> None:
    """TASK-41121 fix round 3: when re-encryption refuses because damaged scopes
    can't be told apart, the notice says to restore from another backup or roll
    back, not the generic failure copy, and the review stays offered."""
    import tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel as module
    from tldw_chatbook.Personal_Context import recovery
    from tldw_chatbook.Personal_Context.repository_keys import AMBIGUOUS_SCOPES

    class _Ambiguous(_RestoredProfileService):
        def reencrypt_after_restore(self, *, expected_damaged=None) -> str:
            self.steps.append("reencrypt")
            refusal = ProfileLockedError("private-scope-detail")
            refusal.reason_code = AMBIGUOUS_SCOPES
            raise refusal

    service = _Ambiguous(_ready_snapshot())
    monkeypatch.setattr(module, "restore_review", lambda path: recovery.REVIEW_AVAILABLE)
    monkeypatch.setattr(
        module, "approve_restore_review", lambda path: service.steps.append("approve")
    )
    panel = PersonalContextSettingsPanel(service)
    notices: list[str] = []
    monkeypatch.setattr(panel, "notify", lambda message, **_: notices.append(message))

    class _PanelHost(ConsolidatedCSSApp):
        def compose(self):
            yield panel

    host = _PanelHost()
    async with host.run_test(size=(100, 40)) as pilot:
        await host.workers.wait_for_complete()
        await pilot.pause()
        await pilot.click("#personal-context-restore-review")
        await host.workers.wait_for_complete()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert service.steps == ["reencrypt"]
        assert notices[-1].startswith("Some damaged scopes can't be told apart"), notices
        assert "another backup" in notices[-1]
        assert "private-scope-detail" not in " ".join(notices)
        assert panel.query("#personal-context-restore-review")
