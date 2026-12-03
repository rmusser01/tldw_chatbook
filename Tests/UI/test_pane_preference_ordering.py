"""Persist the last mounted pane choice even if the previous disk write stalls."""

import asyncio
import threading
from copy import deepcopy

import pytest
import toml

from tldw_chatbook import config
from tldw_chatbook.UI.Library_Modules.library_artifacts_controller import (
    LibraryArtifactsController,
)
from tldw_chatbook.UI.Screens import home_screen, library_screen
from Tests.UI.test_home_screen import HomeHarness
from Tests.UI.test_library_shell import LibraryHarness, _build_test_app

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["home", "library", "artifacts"])
async def test_later_gesture_survives_blocked_disk_write_and_remount(
    tmp_path, monkeypatch, surface
):
    sections = {"details_open": True, "extra_preference": True}
    initial = {
        "home": {"rail_state": {"sections": dict(sections)}},
        "library": {
            "rail_state": {"sections": dict(sections)},
            "artifacts_reader": {"items_open": True, "items_width": 41},
        },
    }
    path = tmp_path / "preferences.toml"
    path.write_text(toml.dumps(initial))
    first = threading.Event()
    release = threading.Event()
    second = threading.Event()
    writes = []

    def save(section, key, value):
        writes.append((section, key, value))
        if len(writes) == 1:
            first.set()
            assert release.wait(15)
        else:
            second.set()
        result = toml.loads(path.read_text())
        target = result
        for part in section.split("."):
            target = target.setdefault(part, {})
        target[key] = value
        path.write_text(toml.dumps(result))
        return True

    for module in (config, home_screen, library_screen):
        monkeypatch.setattr(module, "save_setting_to_cli_config", save)
    data = _build_test_app()
    data.app_config.update(deepcopy(initial))
    host = HomeHarness(data) if surface == "home" else LibraryHarness(data)
    async with host.run_test(size=(160, 48)) as pilot:
        screen = host.screen
        await pilot.pause()
        if surface == "artifacts":
            await screen._select_library_rail_row("artifacts-reports")
            await pilot.pause()
            controller = screen._artifacts_controller

            def gesture():
                controller.toggle_pane("items")
        else:

            def gesture():
                screen.query_one(
                    f"#console-rail-section-toggle-{surface}-details"
                ).press()

        gesture()
        try:
            assert await asyncio.to_thread(first.wait, 2)
            gesture()
            # The old independent workers can commit the second choice here.
            assert not await asyncio.to_thread(second.wait, 0.15)
            await host.pop_screen()
        finally:
            release.set()
        await host._pane_preference_writer.flush()
        assert second.is_set()
        data.app_config.update(toml.loads(path.read_text()))
        remounted = type(screen)(data)
        await host.push_screen(remounted)
        await pilot.pause()
        if surface == "artifacts":
            assert LibraryArtifactsController(remounted).preferences().items_open
            assert data.app_config["library"]["artifacts_reader"]["items_width"] == 41
        else:
            reader = (
                remounted._home_rail_preferences
                if surface == "home"
                else remounted._library_rail_preferences
            )
            assert reader().details_open
            assert (
                data.app_config[surface]["rail_state"]["sections"]["extra_preference"]
                is True
            )


@pytest.mark.asyncio
async def test_false_save_warns_and_next_preference_still_commits(monkeypatch):
    data = _build_test_app()
    data.app_config["home"] = {"rail_state": {"sections": {"details_open": True}}}
    app = HomeHarness(data)
    outcomes = iter([False, True])
    calls = []

    def save(section, key, value):
        calls.append((section, key, value))
        return next(outcomes)

    monkeypatch.setattr(home_screen, "save_setting_to_cli_config", save)
    notices = []
    async with app.run_test():
        screen = app.screen
        monkeypatch.setattr(app, "notify", lambda msg, **kwargs: notices.append(msg))
        screen._set_home_rail_section("details", False)
        await app._pane_preference_writer.flush()
        assert any("could not be saved" in message.lower() for message in notices)
        screen._set_home_rail_section("details", True)
        await app._pane_preference_writer.flush()
        assert len(calls) == 2


@pytest.mark.asyncio
async def test_write_error_warns_without_copying_private_details_into_logs():
    from unittest.mock import Mock

    from loguru import logger

    from tldw_chatbook.UI.pane_preferences import PanePreferenceWriter

    def save(*_args):
        raise OSError("private-config-file-marker")

    app = Mock()
    writer = PanePreferenceWriter(app)
    records = []
    sink = logger.add(records.append)
    try:
        writer.submit("library", "details_open", True, save)
        await writer.flush()
    finally:
        logger.remove(sink)
    app.notify.assert_called_once_with(
        "Pane preference could not be saved.", severity="warning"
    )
    assert "private-config-file-marker" not in "".join(records)


@pytest.mark.asyncio
async def test_app_shutdown_waits_for_an_in_flight_pane_preference(monkeypatch):
    from tldw_chatbook.UI.pane_preferences import pane_preference_writer

    app = _build_test_app(configured_default="home")
    writer = pane_preference_writer(app)
    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    flushing = asyncio.Event()

    def save(section, key, value):
        started.set()
        if release.wait(5):
            completed.set()
        return completed.is_set()

    original_flush = writer.flush

    async def observe_flush():
        flushing.set()
        await original_flush()

    async def release_during_shutdown():
        await asyncio.wait_for(flushing.wait(), timeout=10)
        release.set()

    monkeypatch.setattr(writer, "flush", observe_flush)
    try:
        async with app.run_test(size=(120, 36)):
            writer.submit("home.rail_state.sections", "details_open", True, save)
            assert await asyncio.to_thread(started.wait, 3)
            unblock = asyncio.create_task(release_during_shutdown())
        assert completed.is_set()
        await unblock
    finally:
        release.set()
