"""Canonical My Profile buttons reach original finite purge recovery owners."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import ClassVar

import httpx
import pytest
from textual.widgets import Button

from Tests.Personal_Context import test_purge_owner_composition as owners
from Tests.Personal_Context import test_purge_service as coordinator
from Tests.Sync_Interop import test_personal_context_committed_purge_ack as ack
from Tests.UI import test_personal_context_purge_app_flow as flow
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.test_settings_personal_context import _ready_snapshot
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Personal_Context.link_service import PersonalContextLinkService
from tldw_chatbook.Personal_Context.purge_models import PersonalContextPurgeResult
from tldw_chatbook.Personal_Context.purge_settings import PurgeSettingsControls
from tldw_chatbook.Personal_Context.service import (
    PersonalContextService,
    PersonalContextSettingsSnapshot,
    ProfileOperationalState,
    ProfileOperationalStatus,
)
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.UI.Screens.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.Settings_Widgets.personal_context_panel import (
    PersonalContextSettingsPanel,
)

installation = flow.installation
canonical = flow.canonical
composition = flow.composition
record_factory = flow.record_factory
observed_binding = flow.observed_binding
transport = flow.transport
factory_app = flow.factory_app

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def unadmitted_check(observed_binding, request, monkeypatch):
    parameters = getattr(getattr(request.node, "callspec", None), "params", {})
    if (
        request.node.name.startswith("test_check_")
        or parameters.get("action") == "check"
    ):
        monkeypatch.setattr(
            owners, "_begin", lambda case: ack._link(case[2], case[5].binding)
        )


def _canonical_panel(model):
    # Exercise the canonical renderer without constructing unrelated destinations.
    destination = SimpleNamespace(
        app_instance=model,
        active_category=SettingsCategoryId.PERSONAL_CONTEXT.value,
        _personal_context_service_injection=PersonalContextService.locked(
            "profile_locked", profile_present=True
        ),
    )
    (panel,) = list(SettingsScreen._render_detail_pane(destination))
    assert isinstance(panel, PersonalContextSettingsPanel)
    return panel


class _PurgeHost(ConsolidatedCSSApp):
    CSS_PATH: ClassVar[list] = list(APP_STYLESHEETS)

    def __init__(self, model):
        super().__init__()
        self.panel = _canonical_panel(model)

    def compose(self):
        yield self.panel


async def _controls(panel, pilot):
    deadline = monotonic() + 15
    while getattr(panel, "purge_controls", None) is None or getattr(
        panel, "purge_busy", False
    ):
        if monotonic() >= deadline:
            pytest.fail("Finite local purge status did not settle")
        await pilot.pause(0.02)
    await pilot.pause()
    return panel.purge_controls


@pytest.mark.asyncio
async def test_pending_finish_button_reaches_original_ack_without_content_bootstrap(
    factory_app, composition, transport, monkeypatch
):
    assert callable(getattr(TldwCli, "launch_personal_context_purge", None))
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(120, 40)) as pilot:
        controls = await _controls(host.panel, pilot)
        assert controls.action == "finish"
        assert transport[2] == []
        assert host.panel.query_one("#personal-context-finish-server-deletion", Button)
        assert not host.panel.query("#personal-context-start-fresh")
        assert not host.panel.query("#personal-context-link-server")

        await pilot.click("#personal-context-finish-server-deletion")
        controls = await _controls(host.panel, pilot)

        assert controls.result.state == "acknowledged"
        assert owners._stored(composition[0]).phase == "acknowledged"
        assert [request.method for request in transport[2]] == ["POST"]
        assert factory_app.local_first_sync_service.dataset_keys == {
            "notes-dataset": b"n" * 32
        }
        assert getattr(factory_app, "_personal_context_purge_intent", None) is None
        assert not host.panel._purge_workers
        from tldw_chatbook.Personal_Context import purge_bootstrap

        monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", flow._forbidden)
        monkeypatch.setattr(transport[3], "get_active_context", flow._forbidden)
        monkeypatch.setattr(transport[3], "build_client", flow._forbidden)
        factory_app.server_sync_service = None
        host.panel._launch_purge("status")
        terminal = await _controls(host.panel, pilot)
        assert terminal.result.state == "acknowledged" and terminal.action is None
        assert [request.method for request in transport[2]] == ["POST"]


@pytest.mark.asyncio
async def test_check_button_pulls_only_barrier_then_original_cleanup_ack(
    factory_app, composition, transport
):
    assert callable(getattr(TldwCli, "launch_personal_context_purge", None))
    factory_app._capture_personal_context_purge_sync_sources()

    def respond(request):
        if request.method == "GET":
            assert request.url.params.get_list("domain") == ["personal_context.purge"]
            return httpx.Response(
                200,
                json=coordinator._page(
                    composition, envelopes=[coordinator._barrier(composition)]
                ),
            )
        return httpx.Response(200, json=ack._ack_response(request))

    transport[3].reply = respond
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        controls = await _controls(host.panel, pilot)
        assert controls.action == "check"
        assert transport[2] == []

        await pilot.click("#personal-context-check-server-deletion")
        controls = await _controls(host.panel, pilot)

        assert controls.result.state == "acknowledged"
        assert [request.method for request in transport[2]] == ["GET", "POST"]
        assert owners._stored(composition[0]).phase == "acknowledged"


@pytest.mark.asyncio
async def test_finite_settings_call_settles_creator_native_work_before_cancellation(
    tmp_path,
):
    name = "tldw_chatbook.Personal_Context.purge_settings"
    assert importlib.util.find_spec(name) is not None, "finite settings helper absent"
    settle = importlib.import_module(name).settle_purge_settings_call
    context = contextvars.ContextVar("purge_settings_test", default=None)
    token = context.set("original-intent")
    held, release = threading.Event(), threading.Event()
    evidence = []

    def native():
        creator = threading.get_ident()
        with closing(sqlite3.connect(tmp_path / "native.db")) as connection:
            assert context.get() == "original-intent"
            connection.execute("CREATE TABLE proof (value INTEGER)")
            held.set()
            release.wait()
            assert threading.get_ident() == creator
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")
        evidence.append((creator, "closed"))

    work = asyncio.create_task(settle(native))
    try:
        assert await asyncio.to_thread(held.wait, 10)
        work.cancel()
        await asyncio.sleep(0)
        work.cancel()
        await asyncio.sleep(0)
        assert not work.done() and evidence == []
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        context.reset(token)
    assert len(evidence) == 1 and evidence[0][0] != threading.get_ident()


@pytest.mark.asyncio
async def test_canonical_category_keeps_original_visit_current(factory_app):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        await _controls(host.panel, pilot)
        host.screen.active_category = SettingsCategoryId.PERSONAL_CONTEXT.value
        intent = SimpleNamespace(
            panel=host.panel, visit=host.panel._purge_visit, screen=host.screen
        )
        assert TldwCli._personal_context_purge_visit_current(intent)


@pytest.mark.asyncio
async def test_pending_controls_suppress_cached_ready_shortcuts(factory_app):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        host.panel.snapshot = _ready_snapshot()
        await pilot.pause()
        assert host.panel.available_shortcuts() == ()
        assert not host.panel.query(".personal-context-record-row")


@pytest.mark.parametrize(
    ("state", "generation", "action"),
    [
        ("acknowledged", 2, "finish"),
        ("attention_required", None, "check"),
        ("retry_required", None, "finish"),
        ("no_barrier", None, "finish"),
        ("retry_required", 2, "check"),
        ("no_barrier", None, "delete"),
    ],
)
def test_presentation_rejects_impossible_action_status(state, generation, action):
    with pytest.raises(ValueError, match="controls_invalid"):
        PurgeSettingsControls(PersonalContextPurgeResult(state, generation), action)


@pytest.mark.asyncio
async def test_pending_controls_precede_all_profile_snapshot_early_returns(factory_app):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(80, 24)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        for state in (ProfileOperationalState.LOCKED, ProfileOperationalState.REMOVED):
            host.panel.snapshot = PersonalContextSettingsSnapshot(
                status=ProfileOperationalStatus(
                    state=state,
                    profile_present=True,
                    locked=True,
                    runtime_enabled=False,
                    reason_code=None,
                )
            )
            await pilot.pause()
            button = host.panel.query_one(
                "#personal-context-finish-server-deletion", Button
            )
            assert button.region.width > 0
            assert not host.panel.query("#personal-context-start-fresh")
            assert not host.panel.query("#personal-context-link-server")
        host.panel.load_failed = True
        host.panel.snapshot = None
        await pilot.pause()
        assert host.panel.query_one("#personal-context-finish-server-deletion", Button)


@pytest.mark.asyncio
async def test_check_missing_existing_integrity_is_attention_without_recreation(
    factory_app, composition, transport, monkeypatch
):
    factory_app._capture_personal_context_purge_sync_sources()
    custodian = composition[4]
    fields = PersonalContextLinkService._key_binding(asdict(composition[0][5].binding))
    custodian.delete(**fields)
    with pytest.raises(ValueError, match="staged_integrity_key_binding_mismatch"):
        custodian.load(**fields)
    for operation in ("stage", "load_or_create_storage_key"):
        monkeypatch.setattr(custodian, operation, flow._forbidden)
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        controls = await _controls(host.panel, pilot)
        assert controls.result.state == "attention_required" and controls.action is None
        assert controls.result.reason == "personal_context_purge_proof_required"
        assert not host.panel.query("#personal-context-check-server-deletion")
        assert transport[2] == []
        assert composition[0][2].lifecycle.committed_records(composition[0][3]) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["check", "finish"])
@pytest.mark.parametrize(
    "replacement", ["server_sync_service", "local_first_sync_service"]
)
async def test_action_rejects_app_replacement_during_original_saga(
    factory_app, composition, transport, monkeypatch, action, replacement
):
    factory_app._capture_personal_context_purge_sync_sources()
    held, release = asyncio.Event(), asyncio.Event()
    native_held, native_release = threading.Event(), threading.Event()
    original = factory_app._compose_personal_context_purge

    async def respond(request):
        assert action == "check" and request.method == "GET"
        held.set()
        await release.wait()
        return httpx.Response(
            200,
            json=coordinator._page(
                composition, envelopes=[coordinator._barrier(composition)]
            ),
        )

    def compose():
        service = original()
        assert isinstance(
            service, coordinator.purge_service.PersonalContextPurgeService
        )
        cleanup = service._cleanup

        def finished(receipt, peer):
            result = cleanup(receipt, peer)
            assert result.phase == "keys_removed"
            native_held.set()
            native_release.wait()
            return result

        monkeypatch.setattr(service, "_cleanup", finished)
        return service

    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == action
        if action == "check":
            transport[3].reply = respond
        else:
            monkeypatch.setattr(factory_app, "_compose_personal_context_purge", compose)
        await pilot.click(
            f"#personal-context-{'check' if action == 'check' else 'finish'}-server-deletion"
        )
        try:
            if action == "check":
                await asyncio.wait_for(held.wait(), timeout=15)
            else:
                assert await asyncio.to_thread(native_held.wait, 10)
                assert owners._stored(composition[0]).phase == "keys_removed"
            setattr(factory_app, replacement, SimpleNamespace())
        finally:
            release.set()
            native_release.set()
            deadline = monotonic() + 15
            while (
                getattr(factory_app, "_personal_context_purge_intent", None) is not None
            ):
                assert monotonic() < deadline
                await pilot.pause(0.02)
        assert [request.method for request in transport[2]] == (
            ["GET"] if action == "check" else []
        )
        if action == "check":
            assert (
                composition[0][2].lifecycle.committed_records(composition[0][3]) == ()
            )
        else:
            assert owners._stored(composition[0]).phase == "keys_removed"
        assert not host.panel.profile_actions_available


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["generation", "cache"])
async def test_check_status_keeps_original_peer_through_publication(
    factory_app, composition, transport, monkeypatch, change
):
    factory_app._capture_personal_context_purge_sync_sources()
    provider = transport[3]
    provider._credential_store = SimpleNamespace(_read_generation=1)
    provider._cached_client = transport[1]
    provider._cached_client_key = ("original",)
    original = (
        coordinator.purge_service.PersonalContextPurgeService.check_local_integrity
    )
    held, release = threading.Event(), threading.Event()

    def checked(service):
        result = original(service)
        assert result.state == "no_barrier"
        held.set()
        release.wait()
        return result

    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "check"
        host.panel.snapshot = _ready_snapshot()
        await pilot.pause()
        assert host.panel.query(".personal-context-record-row")
        monkeypatch.setattr(
            coordinator.purge_service.PersonalContextPurgeService,
            "check_local_integrity",
            checked,
        )
        host.panel._launch_purge("status")
        try:
            assert await asyncio.to_thread(held.wait, 10)
            if change == "generation":
                provider._credential_store._read_generation += 1
            else:
                provider._cached_client = None
                provider._cached_client_key = None
        finally:
            release.set()
        controls = await _controls(host.panel, pilot)
        assert controls.result.state == "attention_required" and controls.action is None
        assert not host.panel.query(".personal-context-record-row")
        assert not host.panel.query("#personal-context-check-server-deletion")
        assert transport[2] == []


@pytest.mark.asyncio
async def test_worker_cancelled_before_entry_retires_original_intent(
    factory_app, transport
):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        worker = factory_app.launch_personal_context_purge(host.panel, "finish")
        assert worker.description == "Personal Context purge recovery"
        assert (
            worker is not None
            and factory_app._personal_context_purge_intent is not None
        )
        worker.cancel()
        worker.cancel()
        await pilot.pause()
        assert factory_app._personal_context_purge_intent is None
        assert not host.panel._purge_workers and not host.panel.purge_busy
        assert transport[2] == []
        host.panel._launch_purge("status")
        assert (await _controls(host.panel, pilot)).action == "finish"


@pytest.mark.asyncio
@pytest.mark.parametrize("navigation", ["covered", "remount"])
async def test_visit_owned_busy_retires_after_suspension_or_same_panel_remount(
    factory_app, transport, monkeypatch, navigation
):
    from textual.screen import Screen

    factory_app._capture_personal_context_purge_sync_sources()
    held, release = threading.Event(), threading.Event()
    original = factory_app._compose_personal_context_purge

    def compose():
        value = original()
        assert isinstance(value, coordinator.purge_service.PersonalContextPurgeService)
        held.set()
        release.wait()
        return value

    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        monkeypatch.setattr(factory_app, "_compose_personal_context_purge", compose)
        await pilot.click("#personal-context-finish-server-deletion")
        try:
            assert await asyncio.to_thread(held.wait, 10)
            if navigation == "covered":
                await host.push_screen(Screen())
            else:
                await host.panel.remove()
                await host.screen.mount(host.panel)
        finally:
            release.set()
            deadline = monotonic() + 15
            while (
                getattr(factory_app, "_personal_context_purge_intent", None) is not None
            ):
                assert monotonic() < deadline
                await pilot.pause(0.02)
        if navigation == "covered":
            await host.pop_screen()
        await pilot.pause()
        assert not host.panel.purge_busy
        assert transport[2] == []
        host.panel._launch_purge("status")
        assert (await _controls(host.panel, pilot)).action == "finish"


@pytest.mark.asyncio
async def test_native_unmount_and_duplicate_clicks_settle_original_worker(
    factory_app, composition, transport, monkeypatch
):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    held, release = threading.Event(), threading.Event()
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        original_panel = host.panel
        publications = []
        monkeypatch.setattr(original_panel, "apply_purge_result", publications.append)
        native = ack._observe_native_proof(
            factory_app.sync_state_repository, monkeypatch, held=held, release=release
        )
        await pilot.click("#personal-context-finish-server-deletion")
        try:
            assert await asyncio.to_thread(held.wait, 10)
            intent = factory_app._personal_context_purge_intent
            workers = tuple(original_panel._purge_workers)
            assert intent.action == "finish" and native.active
            assert (
                factory_app.launch_personal_context_purge(original_panel, "finish")
                is None
            )
            assert factory_app._personal_context_purge_intent is intent
            assert tuple(original_panel._purge_workers) == workers
            await original_panel.remove()
            for worker in workers:
                worker.cancel()
                worker.cancel()
            successor = _canonical_panel(factory_app)
            await host.mount(successor)
            await pilot.pause()
            assert successor.purge_controls.action is None
            assert not successor.purge_busy
            assert (
                native.active and factory_app._personal_context_purge_intent is intent
            )
        finally:
            release.set()
            deadline = monotonic() + 15
            while (
                getattr(factory_app, "_personal_context_purge_intent", None) is not None
            ):
                assert monotonic() < deadline, (
                    "Original cancelled native work did not settle"
                )
                await pilot.pause(0.02)
        assert native.opened and native.closed == native.opened and not native.active
        assert publications == [] and transport[2] == []
        assert owners._stored(composition[0]).phase == "received"
        assert not successor.purge_busy
        await pilot.click("#personal-context-reload")
        assert (await _controls(successor, pilot)).action == "finish"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["header", "source", "switch_back"])
async def test_original_action_withholds_stale_pre_action_completion(
    factory_app, composition, transport, monkeypatch, change
):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    held, release = threading.Event(), threading.Event()
    captured = []
    original = factory_app._compose_personal_context_purge

    def capture():
        service = original()
        assert isinstance(
            service, coordinator.purge_service.PersonalContextPurgeService
        )
        assert service._peer[0] is transport[1]
        captured.append(service)
        held.set()
        release.wait()
        return service

    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        monkeypatch.setattr(factory_app, "_compose_personal_context_purge", capture)
        await pilot.click("#personal-context-finish-server-deletion")
        try:
            assert await asyncio.to_thread(held.wait, 10)
            if change == "header":
                provider = transport[3]
                provider.context = SimpleNamespace(
                    **{
                        **vars(provider.context),
                        "server_headers": {
                            **provider.context.server_headers,
                            "X-Intent-Probe": "replacement",
                        },
                    }
                )
            elif change == "source":
                factory_app.server_sync_service = (
                    ServerSyncService.from_server_context_provider(
                        transport[3], state_repository=factory_app.sync_state_repository
                    )
                )
            else:
                transport[3].revision += 2
        finally:
            release.set()
        controls = await _controls(host.panel, pilot)
        assert captured and controls.action is None
        assert controls.result.state in {"attention_required", "retry_required"}
        assert transport[2] == []
        assert owners._stored(composition[0]).phase == "received"


@pytest.mark.asyncio
async def test_pending_status_needs_no_selected_runtime_snapshot(
    factory_app, transport, monkeypatch
):
    monkeypatch.setattr(transport[3], "runtime_context", SimpleNamespace())
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        controls = await _controls(host.panel, pilot)
        assert controls.action == "finish" and controls.result.state == "retry_required"
        assert transport[2] == []


@pytest.mark.asyncio
async def test_original_action_rejects_credential_change_after_final_native_settlement(
    factory_app, composition, transport, monkeypatch
):
    from tldw_chatbook.Personal_Context import purge_settings

    transport[3]._credential_store = SimpleNamespace(_read_generation=1)
    factory_app._capture_personal_context_purge_sync_sources()
    held, release = asyncio.Event(), asyncio.Event()
    original = purge_settings.settle_purge_settings_call

    async def settle(operation):
        value = await original(operation)
        if operation.__name__ == "final_controls":
            assert value.result.state == "acknowledged"
            assert owners._stored(composition[0]).phase == "acknowledged"
            held.set()
            await release.wait()
        return value

    monkeypatch.setattr(purge_settings, "settle_purge_settings_call", settle)
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        native = ack._observe_native_proof(
            factory_app.sync_state_repository, monkeypatch
        )
        await pilot.click("#personal-context-finish-server-deletion")
        try:
            await asyncio.wait_for(held.wait(), timeout=15)
            assert (
                native.opened and native.closed == native.opened and not native.active
            )
            transport[3]._credential_store._read_generation += 1
        finally:
            release.set()
        controls = await _controls(host.panel, pilot)
        assert controls.result.state == "attention_required" and controls.action is None
        assert controls.result.reason == "personal_context_purge_proof_required"
        assert [request.method for request in transport[2]] == ["POST"]
        assert owners._stored(composition[0]).phase == "acknowledged"


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["controls", "compose", "integrity", "check"])
async def test_check_typed_credential_unavailability_is_bounded(
    factory_app, composition, transport, monkeypatch, boundary
):
    from tldw_chatbook.runtime_policy.server_context import ServerCredentialsUnavailable

    factory_app._capture_personal_context_purge_sync_sources()
    service = await asyncio.to_thread(factory_app._compose_personal_context_purge)
    assert isinstance(service, coordinator.purge_service.PersonalContextPurgeService)
    assert (
        await asyncio.to_thread(service.check_local_integrity)
    ).state == "no_barrier"

    def unavailable():
        raise ServerCredentialsUnavailable("private-credential-canary")

    monkeypatch.setattr(transport[3], "get_active_context", unavailable)
    if boundary == "check":
        result = await service.check_server_deletion()
    else:
        operation = {
            "controls": factory_app.get_personal_context_purge_controls,
            "compose": factory_app._compose_personal_context_purge,
            "integrity": service.check_local_integrity,
        }[boundary]
        result = await asyncio.to_thread(operation)
    result = result.result if isinstance(result, PurgeSettingsControls) else result
    assert result.state == "attention_required"
    assert result.reason == "personal_context_purge_proof_required"
    assert transport[2] == []
    assert composition[0][2].lifecycle.committed_records(composition[0][3]) == ()


@pytest.mark.asyncio
async def test_check_stale_status_reload_cannot_reexpose_cached_profile(
    factory_app, composition, transport, monkeypatch
):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    held, release = threading.Event(), threading.Event()
    original = factory_app._prepare_personal_context_purge_controls

    def status():
        prepared = original()
        assert prepared[0].action == "check"
        held.set()
        release.wait()
        return prepared

    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "check"
        host.panel.snapshot = _ready_snapshot()
        await pilot.pause()
        assert host.panel.query(".personal-context-record-row")
        monkeypatch.setattr(
            factory_app, "_prepare_personal_context_purge_controls", status
        )
        host.panel._launch_purge("status")
        try:
            assert await asyncio.to_thread(held.wait, 10)
            factory_app._personal_context_purge_registry = replace(
                factory_app._personal_context_purge_registry
            )
        finally:
            release.set()
        deadline = monotonic() + 15
        while host.panel.purge_busy:
            assert monotonic() < deadline
            await pilot.pause(0.02)
        await pilot.pause()
        assert not host.panel.profile_actions_available
        assert host.panel.available_shortcuts() == ()
        assert not host.panel.query(".personal-context-record-row")
        assert not host.panel.query("#personal-context-check-server-deletion")
        assert transport[2] == []
        assert composition[0][2].lifecycle.committed_records(composition[0][3]) == ()


@pytest.mark.asyncio
async def test_cleanup_cancellation_retains_keys_removed_fence_for_keyless_finish(
    factory_app, composition, transport, monkeypatch
):
    factory_app._capture_personal_context_purge_sync_sources()
    held, release = threading.Event(), threading.Event()
    original = factory_app._compose_personal_context_purge

    def compose():
        service = original()
        assert isinstance(
            service, coordinator.purge_service.PersonalContextPurgeService
        )
        cleanup = service._cleanup

        def settle_cleanup(receipt, peer):
            journal = cleanup(receipt, peer)
            assert journal.phase == "keys_removed"
            assert all(target.deleted for target in journal.custody_targets)
            held.set()
            release.wait()
            return journal

        monkeypatch.setattr(service, "_cleanup", settle_cleanup)
        return service

    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        monkeypatch.setattr(factory_app, "_compose_personal_context_purge", compose)
        native = ack._observe_native_proof(
            factory_app.sync_state_repository, monkeypatch
        )
        await pilot.click("#personal-context-finish-server-deletion")
        try:
            assert await asyncio.to_thread(held.wait, 10)
            assert owners._stored(composition[0]).phase == "keys_removed"
            assert (
                native.opened and native.closed == native.opened and not native.active
            )
            assert transport[2] == []
            assert (
                factory_app.launch_personal_context_purge(host.panel, "finish") is None
            )
            workers = tuple(host.panel._purge_workers)
            assert len(workers) == 1
            workers[0].cancel()
            workers[0].cancel()
            await pilot.pause()
            assert factory_app._personal_context_purge_intent is not None
        finally:
            release.set()
            deadline = monotonic() + 15
            while (
                getattr(factory_app, "_personal_context_purge_intent", None) is not None
            ):
                assert monotonic() < deadline
                await pilot.pause(0.02)
        assert owners._stored(composition[0]).phase == "keys_removed"
        assert transport[2] == [] and not host.panel._purge_workers
        monkeypatch.setattr(factory_app, "_compose_personal_context_purge", original)
        for protector in (composition[1][3], composition[0][1]):
            for operation in ("load", "load_or_create", "replace"):
                monkeypatch.setattr(protector, operation, flow._forbidden)
        for operation in (
            "load",
            "stage",
            "load_storage_key",
            "load_or_create_storage_key",
        ):
            monkeypatch.setattr(composition[4], operation, flow._forbidden)
        host.panel._launch_purge("status")
        assert (await _controls(host.panel, pilot)).action == "finish"
        await pilot.click("#personal-context-finish-server-deletion")
        assert (await _controls(host.panel, pilot)).result.state == "acknowledged"
        assert [request.method for request in transport[2]] == ["POST"]
        assert factory_app.local_first_sync_service.dataset_keys == {
            "notes-dataset": b"n" * 32
        }
        assert native.closed == native.opened and not native.active


@pytest.mark.asyncio
async def test_pending_recovery_wide_narrow_visual(factory_app):
    factory_app._capture_personal_context_purge_sync_sources()
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(120, 40)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "finish"
        for label, size in (("wide", (120, 40)), ("narrow", (80, 24))):
            await pilot.resize_terminal(*size)
            await pilot.pause()
            button = host.panel.query_one(
                "#personal-context-finish-server-deletion", Button
            )
            assert 0 <= button.region.x < button.region.right <= size[0]
            assert 0 <= button.region.y < button.region.bottom <= size[1]
            rows = host.screen._compositor.render_strips()
            text = "\n".join("".join(segment.text for segment in row) for row in rows)
            assert "Finish server deletion" in text
            Path(f"/private/tmp/chatbook39-f9-pending-{label}.svg").write_text(
                host.export_screenshot(title="My Profile"), encoding="utf-8"
            )


@pytest.mark.asyncio
async def test_check_final_integrity_loss_cannot_publish_no_barrier_permission(
    factory_app, composition, transport
):
    factory_app._capture_personal_context_purge_sync_sources()
    fields = PersonalContextLinkService._key_binding(asdict(composition[0][5].binding))

    def respond(request):
        assert request.method == "GET"
        composition[4].delete(**fields)
        return httpx.Response(200, json=coordinator._page(composition))

    transport[3].reply = respond
    host = _PurgeHost(factory_app)
    async with host.run_test(size=(90, 32)) as pilot:
        assert (await _controls(host.panel, pilot)).action == "check"
        host.panel.snapshot = _ready_snapshot()
        await pilot.pause()
        await pilot.click("#personal-context-check-server-deletion")
        controls = await _controls(host.panel, pilot)
        assert controls.result.state == "attention_required" and controls.action is None
        assert controls.result.reason == "personal_context_purge_proof_required"
        assert not host.panel.profile_actions_available
        assert not host.panel.query(".personal-context-record-row")
        assert [request.method for request in transport[2]] == ["GET"]
        assert composition[0][2].lifecycle.committed_records(composition[0][3]) == ()
