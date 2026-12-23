"""Real Models route, service/store/HTTP boundary, and terminal-frame coverage."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import httpx
import pytest
from textual.widgets import Button, Collapsible, DataTable, Input

from Tests.app_module_patches import set_app_global
from Tests.LLM_Management.test_snapshot_admission import (
    _explicit_command,
    _launch_files,
)
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    ServerLaunchClaim,
)
from tldw_chatbook.LLM_Management import snapshot_service
from tldw_chatbook.LLM_Management.snapshot_admission import prepare_launch
from tldw_chatbook.LLM_Management.snapshot_client import SnapshotClient
from tldw_chatbook.LLM_Management.snapshot_store import SnapshotStore
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen

# Every test mounts the real app through Tests.UI.app_factory, whose
# load_settings goes through config-participant admission. Under the per-test
# config redirect that refuses with raw_source_selection_changed, so the file
# keeps the collection-time profile, like the other mounted harnesses in
# Tests/conftest.py's keep_bootstrap_profile (TASK-45926).
pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def no_failed_snapshot_listener(monkeypatch):
    """The service logs and drops a listener's error (TASK-47107), so a
    `_paint` that raises would no longer fail these tests by itself. Fail on
    that warning instead. The module's logger is wrapped rather than given a
    sink, because the app's start-up replaces every loguru handler."""
    failures: list[str] = []
    real = snapshot_service.logger

    class _RecordingLogger:
        def __getattr__(self, name):
            return getattr(real, name)

        def warning(self, message, *args, **kwargs):
            if message.startswith("Snapshot listener failed"):
                failures.append(message.format(*args))
            return real.warning(message, *args, **kwargs)

    monkeypatch.setattr(snapshot_service, "logger", _RecordingLogger())
    yield
    assert failures == []


@pytest.fixture
def snapshot_ui(tmp_path, monkeypatch):
    runtime, model = _launch_files(tmp_path)
    store = SnapshotStore(tmp_path / "snapshot-store")
    claim = ServerLaunchClaim("llamacpp")
    descriptor = prepare_launch(
        _explicit_command(runtime, model), {}, claim, "ui-launch"
    )
    state = SimpleNamespace(
        calls=[], busy=False, unknown=False, hold=asyncio.Event(), claim=claim
    )
    state.hold.set()

    async def transport(request):
        state.calls.append((request.method, request.url.path, request.url.query))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/props":
            return httpx.Response(
                200, json={"build_info": "427291b", "model_path": str(model)}
            )
        if request.url.path == "/slots":
            return httpx.Response(
                200, json=[{"id": 0, "is_processing": state.busy, "n_ctx": 4096}]
            )
        await state.hold.wait()
        if state.unknown:
            raise httpx.ReadTimeout("private detail")
        filename = json.loads(request.content)["filename"]
        if request.url.params["action"] == "save":
            (store.prepare_launch_directory("ui-launch") / filename).write_bytes(
                b"cache"
            )
            return httpx.Response(
                200,
                json={"id_slot": 0, "filename": filename, "n_saved": 7, "n_written": 5},
            )
        return httpx.Response(
            200, json={"id_slot": 0, "filename": filename, "n_restored": 7, "n_read": 5}
        )

    monkeypatch.setattr(
        snapshot_service,
        "SnapshotClient",
        lambda value: SnapshotClient(value, transport=httpx.MockTransport(transport)),
    )
    state.service = snapshot_service.LlamaCppSnapshotService(
        store,
        lambda value: value is state.claim and not value.cancel_event.is_set(),
        owns_listener=lambda _marker, _url: True,
    )
    state.service.attach(descriptor)
    state.store = store
    state.runtime, state.model = runtime, model
    app = _build_test_app()
    app.llamacpp_snapshot_service = state.service
    monkeypatch.setattr(
        LLMManagementWindow,
        "_ollama_api_available",
        lambda self: asyncio.sleep(0, result=False),
    )
    # The app factory has production CSS; disable only the competing splash timer.
    from tldw_chatbook.config import get_cli_setting

    set_app_global(
        monkeypatch,
        "get_cli_setting",
        lambda section, key=None, default=None: (
            False
            if (section, key) == ("splash_screen", "enabled")
            else get_cli_setting(section, key, default)
        ),
    )
    state.app = app
    return state


def frame(app, name):
    svg = app.export_screenshot()
    directory = os.environ.get("SNAPSHOT_CAPTURE_DIR")
    if directory:
        import cairosvg

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}.svg").write_text(svg)
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(target / f"{name}.png"))
    return " ".join(
        " ".join(ElementTree.fromstring(svg).itertext()).replace("│", " ").split()
    )


def painted_text(app, widget):
    region = widget.region
    strips = app.screen._compositor.render_strips()
    return " ".join(
        " ".join(
            strip.crop(region.x, region.right).text
            for strip in strips[max(0, region.y) : region.bottom]
        ).split()
    )


async def wait_for_ui(pilot, condition):
    """Wait for a specific mounted control or worker result."""
    async with asyncio.timeout(20):
        while not condition():
            await pilot.pause(0.02)


async def mount_snapshot_lab(h, pilot):
    """The Lab defers composing its provider window until after first paint."""
    await h.app.push_screen(LLMScreen(h.app))
    await wait_for_ui(pilot, lambda: h.app.screen.query("#snapshot-slots"))
    manager = h.app.screen.query_one("#llamacpp-snapshot-manager")
    await wait_for_ui(pilot, lambda: manager._attachment is not None)
    await pilot.pause()
    await wait_for_ui(
        pilot,
        lambda: (
            not any(
                worker.group == "snapshot-view-refresh" and not worker.is_finished
                for worker in h.app.workers
            )
        ),
    )
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


async def settle_ui(pilot, service):
    async with asyncio.timeout(5):
        while (
            service.view().operation_id is not None
            and service.view().status != "outcome_unknown"
        ):
            await pilot.pause(0.01)
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (140, 45)])
async def test_manager_paints_actions_and_saves_without_modal(snapshot_ui, size):
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    async with h.app.run_test(size=size) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        async with asyncio.timeout(5):
            while manager.query_one("#snapshot-save", Button).disabled:
                await pilot.pause(0.01)
        manager.query_one("#snapshot-save").focus()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        frame(h.app, f"manager-{size[0]}-empty")
        assert "Keeps the newest 10 across all models" == painted_text(
            h.app, manager.query_one("#snapshot-retention")
        )
        for action in ("save", "restore", "delete", "refresh"):
            button = manager.query_one(f"#snapshot-{action}", Button)
            assert button in h.app.screen._compositor.visible_widgets
            assert h.app.screen.content_region.contains_region(button.region)
            assert action.capitalize() in painted_text(h.app, button)
        await pilot.press("enter")
        await wait_for_ui(pilot, lambda: h.store.list_records().records)
        await settle_ui(pilot, h.service)
        assert len(h.store.list_records().records) == 1
        assert h.app.screen.query_one(LlamaCppSnapshotManager) is manager
        manager.query_one("#snapshot-records", DataTable).focus()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        frame(h.app, f"manager-{size[0]}-saved")
        assert "Matching configuration" in painted_text(
            h.app, manager.query_one("#snapshot-records")
        )


@pytest.mark.asyncio
async def test_restore_confirmation_revalidates_launch_and_escape_keeps_source(
    snapshot_ui,
):
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    await h.service.refresh()
    h.service.start_save(0)
    await settle_ui_without_pilot(h.service)
    async with h.app.run_test(size=(80, 24)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        manager.query_one("#snapshot-restore").focus()
        await pilot.press("enter")
        await wait_for_ui(pilot, lambda: h.app.screen.query("#confirm-button"))
        await pilot.pause()
        assert "failure" in frame(h.app, "manager-80-confirmation").lower()
        await pilot.press("escape")
        assert len(h.store.list_records().records) == 1
        manager.query_one("#snapshot-restore").focus()
        await pilot.press("enter")
        h.claim.cancel_event.set()
        h.app.screen.query_one("#confirm-button", Button).press()
        await pilot.pause()
        assert not [call for call in h.calls if call[2] == b"action=restore"]


@pytest.mark.asyncio
async def test_different_typed_projector_disables_mounted_restore(
    snapshot_ui, tmp_path
):
    from Tests.LLM_Management.test_snapshot_admission import _typed_projector_identity
    from tldw_chatbook.Constants import TAB_LLM
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui

    async def select_projector(label, payload):
        await h.service.server_stopped(h.claim, confirmed=True)
        h.claim = ServerLaunchClaim("llamacpp")
        path = (tmp_path / f"{label}.gguf").resolve()
        path.write_bytes(payload)
        return prepare_launch(
            _explicit_command(
                h.runtime,
                h.model,
                "--mmproj-auto",
                "--mmproj",
                str(path),
                "--mmproj-device",
                "none",
            ),
            {},
            h.claim,
            "ui-launch",
            projector_identity=_typed_projector_identity(path),
        )

    try:
        initial = await select_projector("saved", b"projector one")
        h.service.attach(initial)
        await h.service.refresh()
        h.service.start_save(0)
        await settle_ui_without_pilot(h.service)
        saved = h.store.list_records().records[0]
        assert saved.compatibility.projector_sha256 == initial.files[-1].sha256

        changed = await select_projector("different", b"projector two")
        h.service.attach(changed)
        await h.service.refresh()
        assert (
            dict(h.service.view().snapshot_compatibility)[saved.snapshot_id]
            == "different"
        )

        async with h.app.run_test(size=(140, 45)) as pilot:
            async with asyncio.timeout(15):
                while not h.app._ui_ready:  # noqa: ASYNC110 - mounted app readiness
                    await asyncio.sleep(0.05)
                await h.app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
                while not h.app.screen.query(LlamaCppSnapshotManager):  # noqa: ASYNC110 - lazy Lab widgets
                    await asyncio.sleep(0.05)
            manager = h.app.screen.query_one(LlamaCppSnapshotManager)
            await h.service.refresh()
            await pilot.pause()
            restore = manager.query_one("#snapshot-restore", Button)
            assert restore.disabled
            assert "Different configuration" in str(
                manager.query_one("#snapshot-disabled-reason").render()
            )
            before = len(h.calls)
            restore.press()
            await pilot.pause()
            assert not h.app.screen.query("#confirm-button")
            assert not any(method == "POST" for method, *_ in h.calls[before:])
            assert h.store.list_records().records == (saved,)
    finally:
        await h.service.shutdown()


@pytest.mark.asyncio
async def test_manager_shortcuts_do_not_consume_launcher_input(snapshot_ui):
    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        field = h.app.screen.query_one("#llamacpp-additional-args", Input)
        field.focus()
        await pilot.press("s", "r", "d")
        assert field.value == "srd"
        assert not [call for call in h.calls if call[0] == "POST"]


@pytest.mark.asyncio
async def test_busy_unknown_counts_and_unknown_operation_recovery(snapshot_ui):
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    h.busy = True
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        await h.service.refresh()
        assert manager.query_one("#snapshot-save", Button).disabled
        assert manager._slot_id is None  # No automatic busy-slot destination.
        assert "Select an idle slot" in str(
            manager.query_one("#snapshot-disabled-reason").render()
        )
        manager.query_one("#snapshot-slots").scroll_visible(animate=False)
        await pilot.pause()
        assert "Unknown" in frame(h.app, "manager-140-busy")
        h.busy = False
        h.unknown = True
        await h.service.refresh()
        manager.query_one("#snapshot-save", Button).press()
        async with asyncio.timeout(10):
            while h.service.view().status != "outcome_unknown":
                await pilot.pause(0.01)
        await pilot.pause()
        assert h.service.view().status == "outcome_unknown"
        assert manager.query_one("#snapshot-save", Button).disabled
        assert "Stop the server" in str(
            manager.query_one("#snapshot-operation-status").render()
        )
        manager.query_one("#snapshot-operation-status").scroll_visible(animate=False)
        await pilot.pause()
        frame(h.app, "manager-140-unknown")


@pytest.mark.asyncio
async def test_detach_does_not_cancel_submitted_save(snapshot_ui):
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    async with h.app.run_test(size=(80, 24)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        await h.service.refresh()
        h.hold.clear()
        manager.query_one("#snapshot-save", Button).press()
        async with asyncio.timeout(5):
            while not [call for call in h.calls if call[0] == "POST"]:
                await pilot.pause(0.01)
        manager.query_one("#snapshot-operation-status").scroll_visible(animate=False)
        await pilot.pause()
        frame(h.app, "manager-80-pending")
        await h.app.pop_screen()
        h.hold.set()
        await settle_ui(pilot, h.service)
        assert len(h.store.list_records().records) == 1


async def _notify_when(manager, service, condition) -> bool:
    """Notify the service's listeners on the first turn ``condition`` holds,
    while the manager is still attached to the service; True if it painted."""
    for _ in range(5000):
        assert manager._attachment is not None, "the manager unmounted first"
        if condition():
            manager._last_operation_status = None
            service._notify()
            return manager._last_operation_status is not None
        await asyncio.sleep(0)
    raise AssertionError("the removal never reached that point")


@pytest.mark.asyncio
@pytest.mark.parametrize("removal", ["remove", "pop_screen", "close_messages"])
async def test_service_paints_during_removal_do_nothing(snapshot_ui, removal):
    """TASK-45983: Textual drops the manager's tables before it unmounts the
    manager. A service notification in between, from outside the manager's
    own loop, used to raise NoMatches('#snapshot-slots')."""
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    async with h.app.run_test(size=(80, 24)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        await settle_ui(pilot, h.service)
        if removal == "remove":
            done = manager.remove()
        elif removal == "pop_screen":
            done = h.app.pop_screen()
        else:  # App._close_all's call for nodes left after the screens: no prune
            done = asyncio.create_task(manager._close_messages())
        # Removal has begun; the tables are still there.
        early = await _notify_when(
            manager, h.service, lambda: manager._pruning or manager._closing
        )
        # The tables are gone; the manager is not yet unmounted.
        await _notify_when(
            manager, h.service, lambda: not manager.query("#snapshot-slots")
        )
        await done
        assert not manager.is_attached
        assert not early, "a paint ran after removal began"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["saved", "conflict", "failed"])
async def test_preferences_apply_resuming_during_removal_does_nothing(
    snapshot_ui, monkeypatch, outcome
):
    """TASK-45983 review: Apply saves in a thread. Leaving Models before the
    save returned resumed the app-owned worker against dropped inputs, and it
    raised NoMatches."""
    import threading

    from textual.worker import WorkerState

    from tldw_chatbook.LLM_Management import snapshot_settings as preferences
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    entered, release = threading.Event(), threading.Event()

    def held_save(value, *, expected=None):
        entered.set()
        release.wait(10)
        if outcome == "conflict":
            raise preferences.SnapshotPreferencesConflict()
        return outcome == "saved"

    monkeypatch.setattr(preferences, "save_snapshot_preferences", held_save)
    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        await settle_ui(pilot, h.service)
        manager.query_one(Collapsible).collapsed = False
        await pilot.pause()
        hold = asyncio.Event()
        manager.query_one("#snapshot-apply", Button).press()
        # From here the save thread may be parked: every exit releases it.
        try:
            async with asyncio.timeout(5):
                while not entered.is_set():
                    await pilot.pause(0.01)
            (worker,) = [w for w in h.app.workers if w.group == "snapshot-preferences"]
            # Hold one sibling's exit so the window (inputs dropped, manager
            # not yet unmounted) stays open until the worker has resumed in it.
            sibling = manager.children[0]
            sibling_exit = sibling._message_loop_exit

            async def held_exit():
                await hold.wait()
                await sibling_exit()

            sibling._message_loop_exit = held_exit
            removal = manager.remove()
            async with asyncio.timeout(5):
                while list(manager.children) != [sibling]:
                    await asyncio.sleep(0)
            assert manager._attachment is not None
            release.set()
            async with asyncio.timeout(5):
                while not worker.is_finished:
                    await asyncio.sleep(0.01)
        finally:
            release.set()
            hold.set()
        await removal
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)


@pytest.mark.asyncio
async def test_delete_confirmation_removes_only_selected_record(snapshot_ui):
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    await h.service.refresh()
    h.service.start_save(0)
    await settle_ui_without_pilot(h.service)
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        manager.query_one("#snapshot-delete", Button).press()
        await pilot.pause()
        await wait_for_ui(pilot, lambda: h.app.screen.query("#confirm-button"))
        await pilot.pause()
        text = frame(h.app, "manager-140-delete")
        assert "Permanently" in text and "5 bytes" in text
        h.app.screen.query_one("#confirm-button", Button).press()
        async with asyncio.timeout(5):
            while h.store.list_records().records:
                await pilot.pause(0.01)
        assert not [call for call in h.calls if call[2] == b"action=restore"]


@pytest.mark.asyncio
async def test_manager_keep_count_preserves_integer_spellings_and_rejects_invalid_text(
    snapshot_ui,
):
    from tldw_chatbook.LLM_Management import snapshot_settings as preferences
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        field = manager.query_one("#snapshot-keep", Input)
        for raw in ("027", "+27", " 27 "):
            field.value = raw
            await manager._save_preferences(False)
            assert preferences.load_snapshot_preferences().keep_count == 27
            assert field.value == "27"
        for raw in ("27.5", "NaN", "0", "1001"):
            field.value = raw
            await manager._save_preferences(False)
            assert preferences.load_snapshot_preferences().keep_count == 27
            assert "Not saved" in str(
                manager.query_one("#snapshot-preferences-result").render()
            )


@pytest.mark.asyncio
async def test_launcher_refresh_does_not_advance_dirty_preference_baseline(snapshot_ui):
    from tldw_chatbook.LLM_Management import snapshot_settings as preferences
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        manager.query_one(Collapsible).collapsed = False
        async with asyncio.timeout(10):
            while manager.query_one("#snapshot-keep", Input).value != "10":
                await pilot.pause(0.01)
        manager.query_one("#snapshot-keep", Input).value = "20"
        newer = preferences.SnapshotPreferences(enabled=True, keep_count=12)
        await asyncio.to_thread(preferences.save_snapshot_preferences, newer)
        manager.request_refresh()
        async with asyncio.timeout(10):
            while manager._effective_keep != newer.keep_count:
                await pilot.pause(0.01)
        manager.query_one("#snapshot-apply", Button).press()
        result = manager.query_one("#snapshot-preferences-result")
        async with asyncio.timeout(10):
            while "Reload" not in str(result.render()):
                await pilot.pause(0.01)
        assert preferences.load_snapshot_preferences() == newer
        assert "Reload" in str(
            manager.query_one("#snapshot-preferences-result").render()
        )


@pytest.mark.asyncio
async def test_storage_location_is_readonly_and_materialized_only_in_details(
    snapshot_ui,
):
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        assert str(h.store.root) not in str(
            manager.query_one("#snapshot-details").render()
        )
        manager.query_one(Collapsible).collapsed = False
        await pilot.pause()
        assert str(h.store.root) in str(manager.query_one("#snapshot-details").render())
        assert not list(manager.query("#snapshot-details Input"))
        manager.query_one("#snapshot-details").scroll_visible(animate=False)
        await pilot.pause()
        frame(h.app, "manager-140-details")
        manager.query_one(Collapsible).collapsed = True
        await pilot.pause()
        assert str(h.store.root) not in str(
            manager.query_one("#snapshot-details").render()
        )


@pytest.mark.asyncio
@private_profile_test
async def test_tick_disables_actions_when_compatibility_is_lost(request, monkeypatch):
    from dataclasses import replace

    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = request.getfixturevalue("snapshot_ui")
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        save = manager.query_one("#snapshot-save", Button)
        restore = manager.query_one("#snapshot-restore", Button)
        async with asyncio.timeout(5):
            while save.disabled:
                await pilot.pause(0.01)
        h.service.start_save(0)
        await settle_ui(pilot, h.service)
        manager.query_one("#snapshot-records", DataTable).focus()
        await pilot.pause()
        assert not restore.disabled
        previous_calls = tuple(h.calls)
        before = h.service.view()
        changed = replace(
            before,
            status="unavailable",
            disabled_reason="Launch compatibility changed.",
        )
        monkeypatch.setattr(h.service, "view", lambda: changed)

        manager._paint_elapsed()

        assert save.disabled and restore.disabled
        assert "Launch compatibility changed." in str(
            manager.query_one("#snapshot-disabled-reason").render()
        )
        assert tuple(h.calls) == previous_calls


@pytest.mark.asyncio
async def test_known_empty_slot_disables_save_with_reason(snapshot_ui, monkeypatch):
    from dataclasses import replace

    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    original = h.service.view

    def known_empty():
        view = original()
        return replace(
            view,
            slots=tuple(slot.model_copy(update={"tokens": 0}) for slot in view.slots),
        )

    monkeypatch.setattr(h.service, "view", known_empty)
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        await h.service.refresh()
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        assert manager.query_one("#snapshot-save", Button).disabled
        assert "empty" in str(manager.query_one("#snapshot-disabled-reason").render())


@pytest.mark.asyncio
async def test_catalog_paging_uses_no_http_and_screen_reentry_refreshes(snapshot_ui):
    from textual.screen import Screen

    from Tests.LLM_Management.snapshot_fixtures import test_evidence as evidence
    from tldw_chatbook.LLM_Management.snapshot_models import SlotReceipt
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    for index in range(51):
        working = h.store.reserve_save("catalog-launch", 0)
        working.path.write_bytes(b"cache")
        h.store.commit_save(
            working,
            SlotReceipt(slot_id=0, filename=working.path.name, tokens=7, bytes=5),
            evidence(),
            f"Model {index}",
            1000,
        )
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        await h.service.refresh()
        await pilot.pause()
        before = len(h.calls)
        manager.query_one("#snapshot-next", Button).press()
        await wait_for_ui(pilot, lambda: len(h.service.view().catalog.records) == 1)
        assert len(h.service.view().catalog.records) == 1
        assert len(h.calls) == before
        manager.query_one("#snapshot-previous", Button).press()
        await wait_for_ui(pilot, lambda: len(h.service.view().catalog.records) == 50)
        assert len(h.service.view().catalog.records) == 50
        assert len(h.calls) == before
        await h.app.push_screen(Screen())
        await h.app.pop_screen()
        await wait_for_ui(pilot, lambda: len(h.calls) > before)
        assert len(h.calls) > before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", [{"keep_count": 0}, {"keep_count": "10"}, {"enabled": "yes"}]
)
async def test_malformed_preferences_keep_models_catalog_usable_and_reload_recovers(
    snapshot_ui, bad
):
    from tldw_chatbook import config
    from tldw_chatbook.LLM_Management import snapshot_settings as preferences
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    await h.service.refresh()
    h.service.start_save(0)
    await settle_ui_without_pilot(h.service)
    assert config.apply_settings_mutation_to_cli_config(
        {"llamacpp_snapshots": bad}
    ).fully_applied
    async with h.app.run_test(size=(80, 24)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        assert manager.query_one("#snapshot-save", Button).disabled
        assert manager.query_one("#snapshot-restore", Button).disabled
        assert manager.query_one("#snapshot-apply", Button).disabled
        assert manager.query_one("#snapshot-keep", Input).disabled
        assert manager.query_one("#snapshot-keep", Input).value == ""
        assert "Advanced Config" in str(
            manager.query_one("#snapshot-disabled-reason").render()
        )
        assert not manager.query_one("#snapshot-delete", Button).disabled
        await pilot.pause()
        async with asyncio.timeout(5):
            while any(
                worker.group == "snapshot-view-refresh" and not worker.is_finished
                for worker in h.app.workers
            ):
                await pilot.pause(0.01)
        before = len(h.calls)
        await h.service.browse_catalog()
        assert len(h.calls) == before
        manager.query_one("#snapshot-delete", Button).press()
        await wait_for_ui(pilot, lambda: h.app.screen.query("#confirm-button"))
        h.app.screen.query_one("#confirm-button", Button).press()
        await wait_for_ui(pilot, lambda: not h.store.list_records().records)
        assert not h.store.list_records().records
        await manager._save_preferences(True)  # Still malformed: no defaults accepted.
        assert manager.query_one("#snapshot-apply", Button).disabled
        assert preferences.save_snapshot_preferences(
            preferences.SnapshotPreferences(enabled=True, keep_count=23)
        )
        await manager._save_preferences(True)
        assert manager.query_one("#snapshot-keep", Input).value == "23"
        assert not manager.query_one("#snapshot-save", Button).disabled
        assert config.apply_settings_mutation_to_cli_config(
            {"llamacpp_snapshots": {"keep_count": True}}
        ).fully_applied
        await manager._refresh()
        assert manager.query_one("#snapshot-save", Button).disabled
        assert manager.query_one("#snapshot-apply", Button).disabled


async def settle_ui_without_pilot(service):
    async with asyncio.timeout(5):
        while service.view().operation_id is not None:  # noqa: ASYNC110 - wait for the exact snapshot operation
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["save", "restore"])
async def test_preferences_invalidated_after_load_fail_safely_without_refresh(
    snapshot_ui, action
):
    from tldw_chatbook import config
    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

    h = snapshot_ui
    await h.service.refresh()
    h.service.start_save(0)
    await settle_ui_without_pilot(h.service)
    async with h.app.run_test(size=(80, 24)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(LlamaCppSnapshotManager)
        assert not manager.query_one(f"#snapshot-{action}", Button).disabled
        if action == "restore":
            manager.query_one("#snapshot-restore", Button).press()
            await wait_for_ui(pilot, lambda: h.app.screen.query("#confirm-button"))
        # Invalidate the persisted profile after the visible draft/confirmation,
        # without refreshing the service or widget before the user acts.
        assert config.apply_settings_mutation_to_cli_config(
            {"llamacpp_snapshots": {"keep_count": 0}}
        ).fully_applied
        before_posts = [call for call in h.calls if call[0] == "POST"]
        before_work = tuple(h.store.working.rglob("*"))
        if action == "restore":
            h.app.screen.query_one("#confirm-button", Button).press()
        else:
            manager.query_one("#snapshot-save", Button).press()
        await wait_for_ui(
            pilot, lambda: manager.query_one("#snapshot-apply", Button).disabled
        )
        await pilot.pause()
        assert [call for call in h.calls if call[0] == "POST"] == before_posts
        assert h.service.view().operation_id is None
        assert tuple(h.store.working.rglob("*")) == before_work
        for name in ("save", "restore", "apply", "keep", "enabled"):
            assert manager.query_one(f"#snapshot-{name}").disabled
        assert "Advanced Config" in str(
            manager.query_one("#snapshot-disabled-reason").render()
        )
        before = len(h.calls)
        await h.service.browse_catalog()
        assert len(h.calls) == before
        assert not manager.query_one("#snapshot-delete", Button).disabled
        manager.query_one("#snapshot-delete", Button).press()
        await wait_for_ui(pilot, lambda: h.app.screen.query("#confirm-button"))
        h.app.screen.query_one("#confirm-button", Button).press()
        await wait_for_ui(pilot, lambda: not h.store.list_records().records)
        assert not h.store.list_records().records


@pytest.mark.asyncio
async def test_details_observation_is_absolute_and_elapsed_timer_does_not_refresh(
    snapshot_ui, monkeypatch
):
    from datetime import datetime

    from tldw_chatbook.Widgets import llamacpp_snapshot_manager as module

    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(module.LlamaCppSnapshotManager)
        manager.query_one("#snapshot-details-panel", Collapsible).collapsed = False
        await h.service.refresh()
        h.hold.clear()
        h.service.start_save(0)
        try:
            async with asyncio.timeout(5):
                while h.service.view().status != "awaiting_ack":
                    await pilot.pause(0.01)
            view = h.service.view()
            clock = [view.started_at + 10]
            wall = [1800000000.0]
            monkeypatch.setattr(
                module,
                "time",
                SimpleNamespace(monotonic=lambda: clock[0], time=lambda: wall[0]),
            )
            manager._paint()
            observed = max(slot.observed_at for slot in view.slots)
            expected = (
                datetime.fromtimestamp(wall[0] - (clock[0] - observed))
                .astimezone()
                .strftime("%Y-%m-%d %H:%M:%S")
            )
            details = str(manager.query_one("#snapshot-details").render())
            assert expected in details and "ago" not in details
            before_calls = tuple(h.calls)

            def no_rebuild(*args, **kwargs):
                raise AssertionError("Elapsed timer rebuilt a table")

            with monkeypatch.context() as timer_guard:
                for selector in ("#snapshot-slots", "#snapshot-records"):
                    timer_guard.setattr(
                        manager.query_one(selector), "clear", no_rebuild
                    )
                clock[0] += 3
                wall[0] += 3
                manager._paint_elapsed()
                assert "13s" in str(
                    manager.query_one("#snapshot-operation-status").render()
                )
                assert str(manager.query_one("#snapshot-details").render()) == details
                assert tuple(h.calls) == before_calls
        finally:
            h.hold.set()
            await settle_ui(pilot, h.service)


# --- TASK-35028: the elapsed-status write is equality-gated --------------------


@pytest.mark.asyncio
@private_profile_test
async def test_paint_elapsed_repaints_only_when_the_status_copy_moves(
    request, monkeypatch
):
    """The 1 Hz tick between whole-second boundaries must cost a compare, not
    a repaint of the bare height:auto status row (TASK-34991 finding)."""
    from textual.widgets import Static

    from tldw_chatbook.Widgets import llamacpp_snapshot_manager as module

    h = request.getfixturevalue("snapshot_ui")
    async with h.app.run_test(size=(140, 45)) as pilot:
        await mount_snapshot_lab(h, pilot)
        manager = h.app.screen.query_one(module.LlamaCppSnapshotManager)
        # Hold the save at the server, or it can pass the transient
        # awaiting_ack between two polls and time out (TASK-45972).
        await h.service.refresh()
        h.hold.clear()
        h.service.start_save(0)
        try:
            async with asyncio.timeout(5):
                while h.service.view().status != "awaiting_ack":
                    await pilot.pause(0.01)
            # Take the live 1 Hz timer out of the race and drive the clock
            # by hand, so the assertions are deterministic.
            if manager._elapsed_timer is not None:
                manager._elapsed_timer.stop()
            clock = [h.service.view().started_at + 10]
            monkeypatch.setattr(
                module,
                "time",
                SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1800000000.0),
            )
            status = manager.query_one("#snapshot-operation-status", Static)
            calls = []
            original_update = status.update

            def counting_update(*args, **kwargs):
                calls.append(args)
                return original_update(*args, **kwargs)

            status.update = counting_update
            manager._paint_elapsed()
            assert len(calls) == 1
            assert str(calls[0][0]).endswith(" · 10s")
            # The same view (no second boundary crossed): no repaint.
            manager._paint_elapsed()
            manager._paint_elapsed()
            assert len(calls) == 1, "unchanged status copy must not repaint"
            # Three seconds later the elapsed suffix moves, and the write
            # happens.
            clock[0] += 3
            manager._paint_elapsed()
            assert len(calls) == 2
            assert str(calls[-1][0]).endswith(" · 13s")
        finally:
            h.hold.set()
            await settle_ui(pilot, h.service)


# --- TASK-47108: which path refreshes the manager on opening Models -----------


@pytest.mark.asyncio
async def test_opening_models_refreshes_the_manager_once_from_its_view_activation(
    snapshot_ui, monkeypatch
):
    """The manager's own on_mount request ran while `is_mounted` was still
    False, so `request_refresh` dropped it; the one refresh on opening came
    from the window's first llama.cpp view activation. Each request is
    labelled by its path (manager mount, view activation, screen re-entry)
    and only refreshes that actually ran are counted."""
    from functools import wraps

    from textual.screen import Screen

    from tldw_chatbook.Widgets.llamacpp_snapshot_manager import (
        LlamaCppSnapshotManager as Manager,
    )

    active, requests, refreshes = [], [], []

    def labelled(owner, name, label):
        method = getattr(owner, name)

        @wraps(method)  # Keep the signature Textual counts for handlers.
        def call(self, *args):
            active.append(label)
            try:
                return method(self, *args)
            finally:
                active.pop()

        monkeypatch.setattr(owner, name, call)

    labelled(Manager, "on_mount", "mount")
    labelled(Manager, "_screen_reentered", "reentry")
    labelled(LLMManagementWindow, "_finish_view_activation", "view")
    request, refresh = Manager.request_refresh, Manager._refresh

    def counted_request(self):
        requests.append(active[-1] if active else "other")
        request(self)

    def counted_refresh(self):
        label = requests[-1]  # request_refresh builds this coroutine itself.

        async def run():
            await refresh(self)
            refreshes.append(label)

        return run()

    monkeypatch.setattr(Manager, "request_refresh", counted_request)
    monkeypatch.setattr(Manager, "_refresh", counted_refresh)

    async def settled(pilot, count):
        try:
            async with asyncio.timeout(15):
                while len(refreshes) < count or any(
                    worker.group == "snapshot-view-refresh" for worker in h.app.workers
                ):
                    await pilot.pause(0.01)
        except TimeoutError:
            pytest.fail(f"refresh never settled: {requests=} {refreshes=}")

    h = snapshot_ui
    async with h.app.run_test(size=(140, 45)) as pilot:
        await h.app.push_screen(LLMScreen(h.app))
        await settled(pilot, 1)
        assert requests == ["view"]
        assert refreshes == ["view"]
        await h.app.push_screen(Screen())
        await pilot.pause()  # LLMScreen handles its suspend before the pop.
        await h.app.pop_screen()
        await settled(pilot, 2)
        assert requests == ["view", "reentry"]
        assert refreshes == ["view", "reentry"]
