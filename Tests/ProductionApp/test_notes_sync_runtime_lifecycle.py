"""Production-app ownership proof for the gated lasting-sync runtime."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from pathlib import Path

import pytest

from tldw_chatbook.Notes.notes_device_state_store import (
    NotesDeviceStateStore,
    NotesSyncStoreSetting,
)
from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRuntimeOwner
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from Tests.ProductionApp.test_personas_library_root_state import _disable_splash
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_shell import _wait_for_condition


# The real app reads process-bound config. Each test's mutable Notes store
# is still separately rooted under tmp_path.
pytestmark = [pytest.mark.unit, pytest.mark.bootstrap_profile]


@pytest.fixture(autouse=True)
def sync_state_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import tldw_chatbook.app_service_wiring as wiring_module

    path = tmp_path / "notes_sync_state.db"
    monkeypatch.setattr(wiring_module, "get_notes_sync_state_db_path", lambda: path)
    _disable_splash(monkeypatch)
    return path


def _legacy_config(state_path: Path) -> dict[str, dict[str, str]]:
    # The file itself is not evidence of active sync: the boot gate accepts
    # a configured root or the legacy key, not an abandoned schema-only store.
    return {"notes": {"sync_directory": str(state_path.parent / "legacy")}}


@dataclass
class _RuntimeProbe:
    events: list[str]
    starts: int = 0
    shutdowns: int = 0

    async def start(self) -> None:
        self.starts += 1
        self.events.append("sync-started")

    async def shutdown(self) -> None:
        self.shutdowns += 1
        self.events.append("sync-stopped")


@dataclass
class _FileOwnerProbe:
    events: list[str]

    async def shutdown_async(self) -> None:
        self.events.append("file-notes-stopped")


def test_app_constructs_exactly_one_cutover_runtime_after_notes_scope_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    runtime = _RuntimeProbe([])

    def build(**kwargs: object) -> _RuntimeProbe:
        calls.append(kwargs)
        return runtime

    # TASK-21108: the builders are imported function-locally inside
    # `TldwCli._construct_notes_sync_runtime_owner`, so the substitution has
    # to land on the defining module; `app_module` no longer holds them.
    import tldw_chatbook.Notes.notes_sync_runtime as runtime_module

    monkeypatch.setattr(runtime_module, "build_notes_sync_runtime_owner", build)

    app = _build_test_app(configured_default="chat")

    # TASK-21108: construction is deferred to first access, not done in
    # `__init__` -- that deferral is what keeps the 15-module lasting-sync
    # chain off the app import path.
    assert calls == []
    assert app.notes_sync_runtime_owner is runtime
    assert len(calls) == 1
    assert calls[0]["notes_scope_service"] is app.notes_scope_service
    assert calls[0]["cutover_admitted"] is True
    assert calls[0]["profile_process_is_sole"] is app._instance_lock_status.acquired


@pytest.mark.asyncio
@pytest.mark.parametrize("marker_present", [False, True])
@pytest.mark.bootstrap_profile
async def test_real_mounted_runtime_migrates_then_opens_the_cutover_gate(
    marker_present: bool,
    monkeypatch: pytest.MonkeyPatch,
    sync_state_path: Path,
) -> None:
    migrations: list[str] = []
    # TASK-21108: patch the defining module -- app.py imports this
    # function-locally now (see _construct_notes_sync_runtime_owner).
    import tldw_chatbook.Notes.notes_sync_runtime as runtime_module

    monkeypatch.setattr(
        runtime_module,
        "build_notes_sync_legacy_migrator",
        lambda **_kwargs: lambda: migrations.append("migrated"),
    )
    store = NotesDeviceStateStore(sync_state_path)
    try:
        store.initialize()
        if marker_present:
            store.set_setting(
                NotesSyncStoreSetting("cutover_marker", "notes-sync-cutover-v1")
            )
    finally:
        store.close()
    app = _build_test_app(
        configured_default="chat", config_overrides=_legacy_config(sync_state_path)
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        start = app._notes_sync_runtime_start_task
        assert start is not None
        await start
        owner = app.notes_sync_runtime_owner
        assert type(owner) is NotesSyncRuntimeOwner
        assert owner.snapshot().status == "active"
        assert owner._coordinator is not None
        assert owner._watcher is None
        assert owner._leases == {}

    assert migrations == ([] if marker_present else ["migrated"])


@pytest.mark.asyncio
async def test_runtime_start_completion_refreshes_the_current_library_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refreshed: list[str] = []
    app = _build_test_app(configured_default="library")
    app.app_config["_first_run"] = False
    app.app_config.setdefault("first_run", {})["setup_completed"] = True
    async with app.run_test(size=(120, 40)) as pilot:
        await _wait_for_condition(
            pilot,
            lambda: isinstance(app.screen, LibraryScreen),
            message="The app did not mount Library.",
        )
        # A mounted screen can still be preparing its runtime off-loop. Its
        # own prepare and start-completion refreshes precede the one we count.
        screen = app.screen
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._notes_sync_runtime_prepared
                and not screen._notes_sync_runtime_preparing
                and app._notes_sync_runtime_start_task is not None
                and app._notes_sync_runtime_start_task.done()
            ),
            message="Library's own runtime preparation did not settle.",
        )
        await pilot.pause()
        monkeypatch.setattr(
            screen,
            "refresh_notes_sync_runtime",
            lambda: refreshed.append("refreshed"),
        )
        task = asyncio.create_task(asyncio.sleep(0))
        await task

        app._observe_notes_sync_runtime_start(task)
        await pilot.pause()

    assert refreshed == ["refreshed"]


@pytest.mark.asyncio
async def test_mounted_migration_failure_is_bounded_and_observed(
    monkeypatch: pytest.MonkeyPatch, sync_state_path: Path
) -> None:
    import tldw_chatbook.Notes.notes_sync_runtime as runtime_module

    migrations = []

    def fail_migration() -> None:
        migrations.append("attempted")
        raise RuntimeError("test migration refusal")

    monkeypatch.setattr(
        runtime_module, "build_notes_sync_legacy_migrator", lambda **_: fail_migration
    )

    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    unhandled: list[dict[str, object]] = []
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    try:
        app = _build_test_app(
            configured_default="chat", config_overrides=_legacy_config(sync_state_path)
        )
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            start = app._notes_sync_runtime_start_task
            assert start is not None
            await start
            assert (
                app.notes_sync_runtime_owner.snapshot().status,
                app.notes_sync_runtime_owner.snapshot().next_action,
            ) == ("failed", "review_settings")
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert migrations == ["attempted"]
    assert unhandled == []


@pytest.mark.asyncio
async def test_runtime_starts_without_library_and_shuts_down_once(
    sync_state_path: Path,
) -> None:
    events: list[str] = []
    app = _build_test_app(
        configured_default="chat", config_overrides=_legacy_config(sync_state_path)
    )
    runtime = _RuntimeProbe(events)
    app.notes_sync_runtime_owner = runtime

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert not isinstance(app.screen, LibraryScreen)
        start = app._notes_sync_runtime_start_task
        assert start is not None
        await start

    assert runtime.starts == 1
    assert runtime.shutdowns == 1


@pytest.mark.asyncio
async def test_sync_runtime_shutdown_precedes_file_notes_and_generic_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    app = _build_test_app(configured_default="chat")
    app.notes_sync_runtime_owner = _RuntimeProbe(events)
    app._notes_sync_runtime_shutdown_task = None
    app.file_notes_session_owner = _FileOwnerProbe(events)
    app._file_notes_session_owner_shutdown_task = None
    app._audio_cpp_artifact_lease_coordinator = None

    async def no_op() -> None:
        events.append("generic-owner-stopped")

    monkeypatch.setattr(app.audio_cpp_model_install_owner, "shutdown", no_op)
    monkeypatch.setattr(app, "_shutdown_console_image_edits", no_op)
    monkeypatch.setattr(app, "_shutdown_console_runtime", no_op)

    await app._shutdown_app_owned_lifecycles()

    assert events.index("sync-stopped") < events.index("file-notes-stopped")
    assert events.index("sync-stopped") < events.index("generic-owner-stopped")


def test_library_screen_does_not_construct_or_own_sync_runtime() -> None:
    source = inspect.getsource(LibraryScreen)

    assert "NotesSyncRuntimeOwner" not in source
    assert "build_notes_sync_runtime_owner" not in source


@pytest.mark.asyncio
async def test_zero_profile_boot_creates_no_notes_sync_state_db(
    sync_state_path: Path,
) -> None:
    """TASK-21112/21247: without evidence, boot does not build or start sync."""
    app = _build_test_app(configured_default="chat")

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app._notes_sync_runtime_start_task is None
        assert app._notes_sync_runtime_owner is None
        assert not sync_state_path.exists()

    # Neither an owner nor its state file is constructed during shutdown.
    assert app._notes_sync_runtime_owner is None
    assert not sync_state_path.exists()


@pytest.mark.asyncio
async def test_legacy_sync_directory_key_still_boots_the_migration_path(
    sync_state_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one-time legacy migration must still run for users with the key."""

    migrations: list[str] = []
    # TASK-21108: patch the defining module -- app.py imports this
    # function-locally now (see _construct_notes_sync_runtime_owner).
    import tldw_chatbook.Notes.notes_sync_runtime as runtime_module

    monkeypatch.setattr(
        runtime_module,
        "build_notes_sync_legacy_migrator",
        lambda **_kwargs: lambda: migrations.append("migrated"),
    )
    app = _build_test_app(
        configured_default="chat",
        config_overrides=_legacy_config(sync_state_path),
    )

    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            start = app._notes_sync_runtime_start_task
            assert start is not None
            await start
            owner = app.notes_sync_runtime_owner
            assert owner.snapshot().status == "active"
            assert migrations == ["migrated"]
            assert sync_state_path.exists()
    finally:
        # config_overrides deep-merge into load_settings()'s cached dict;
        # scrub the legacy key so it cannot leak into later tests.
        notes = app.app_config.get("notes")
        if isinstance(notes, dict):
            notes.pop("sync_directory", None)
