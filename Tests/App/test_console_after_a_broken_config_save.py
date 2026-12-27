"""Console still opens after config.toml is saved broken while the app runs.

TASK-34700 review r2 (g20-r2-F1). Once external edits were re-read, an
invalid save (an editor's autosave half-way through an edit) emptied the
config cache. Raw-participant profile selection reads that cache directly, so
every ``get_user_data_dir()`` raised ``RecoveryRequired('config_directory_
selection_unavailable')``: opening Console showed "This screen failed to
load", then a Console worker raised and the app exited. This runs the real
``TldwCli`` on its own profile and breaks the real file, the way another
program does, straight to disk.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from Tests.private_profile import private_profile_test

#: The shipped stat throttle plus a margin: the first read after it sees the save.
_WINDOW = 1.1


async def _until(pilot, ready, what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not ready():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await pilot.pause(0.1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cut", ["inside_a_header", "after_general_header", "no_workspace_database"]
)
@private_profile_test
async def test_console_composes_after_a_broken_save_and_the_repair_is_read(
    request, monkeypatch, cut
):
    """``after_general_header`` is valid TOML that drops ``users_name`` (code
    review, Important 1): installed, it moved the running profile to
    ``default_user``, and it is refused like a broken save instead.
    ``no_workspace_database`` is the first cut in an app whose workspace
    database did not open at start-up, so Console names no path for it
    (TASK-51637)."""
    from tldw_chatbook import config

    assert config.save_settings_to_cli_config(
        {
            "splash_screen": {"enabled": False},
            "first_run": {"setup_completed": True},
            "general": {"default_tab": "home", "users_name": "g20user"},
        }
    )
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    if cut == "no_workspace_database":
        monkeypatch.setattr("tldw_chatbook.app_service_wiring.WorkspaceDB", None)
    app = TldwCli()
    assert (app.local_workspace_db is None) == (cut == "no_workspace_database")
    async with app.run_test(size=(160, 45)) as pilot:
        await _until(
            pilot,
            lambda: getattr(app, "_initial_screen_pushed", False)
            and type(app.screen).__name__ != "Screen",
            "the first screen",
        )
        assert not isinstance(app.screen, ChatScreen), "the app did not start on Home"
        path = config._get_effective_config_path()
        good = path.read_text(encoding="utf-8")
        user_dir = config.get_user_data_dir()
        assert user_dir.name == "g20user", user_dir
        # The save stopped part-way through a table header, or just after the
        # [general] header, where TOML is still valid.
        if cut == "after_general_header":
            end = good.index("[general]\n") + len("[general]\n")
        else:
            end = good.rindex("\n[") + 4
        with open(path, "r+", encoding="utf-8") as handle:
            handle.write(good[:end])
            handle.truncate()
        await asyncio.sleep(_WINDOW)
        config.get_cli_setting("general", "users_name")  # sees the broken save
        assert config.get_config_load_failure() is not None, "the broken save was not read"

        await app.handle_screen_navigation(NavigateToScreen("chat"))
        await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
        console = app.screen
        await _until(
            pilot,
            lambda: bool(
                console.query("#console-native-composer")
                or console.query("#screen-content-error")
            ),
            "Console's content",
        )
        await pilot.pause(2.0)  # Console's mount workers run against the broken file.
        failed = [str(widget.render()) for widget in console.query("#screen-content-error-message")]
        assert failed == [], f"Console failed to compose: {failed}"
        assert console.query("#console-native-composer"), "Console has no composer"
        assert app.is_running and app.screen is console, "the app left Console"
        assert config.get_user_data_dir() == user_dir  # the running profile, unchanged

        # The repair is a valid save; the first read after the window takes it.
        with open(path, "r+", encoding="utf-8") as handle:
            handle.write(good.replace("[general]\n", '[general]\ng20_marker = "repaired"\n', 1))
            handle.truncate()
        await asyncio.sleep(_WINDOW)
        assert config.get_cli_setting("general", "g20_marker") == "repaired"
        assert config.get_config_load_failure() is None
        await pilot.pause(0.5)
        assert app.is_running and app.screen is console
