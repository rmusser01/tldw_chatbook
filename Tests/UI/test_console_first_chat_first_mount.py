"""TASK-34100.5 AC#1: the first-run handoff through Console's REAL first mount.

Every older handoff test opens the wizard over a Console that is already
mounted, so Console's "seed what is missing" rail-scope write never lands
between stage and consume (lessons-live-verification, TASK-33001.5 entry).
On a fresh profile that write advanced the global config generation, and the
old generation fence released a perfectly good handoff with "Provider settings
changed before Console opened. Review setup and try again." (8 of 8 live runs,
entry-exit-handoff-04). These tests start on Home so Console has never been
mounted, stage the handoff exactly as Start chatting does, and then let the
app's own wizard-result route open Console for the first time.

TASK-36385 stopped that mount write (its defaults were never a change). The
fence still meets other writes in that window, so
``Tests/Wizards/test_first_run_setup_integration.py`` makes one by hand.
"""

from __future__ import annotations

import time
import tomllib
from collections.abc import Callable

import pytest
from textual.widgets import Button

from Tests.app_module_patches import patch_app_global
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_product_maturity_phase1_first_run import _test_cli_setting
from tldw_chatbook.Chat.console_rail_state import (
    build_console_rail_preference_key,
    serialize_console_rail_stored_preferences,
)
from tldw_chatbook.Chat.provider_readiness import provider_config_key
from tldw_chatbook.config import (
    get_cli_config_path,
    save_setting_to_cli_config,
    save_settings_to_cli_config,
)
from tldw_chatbook.Constants import TAB_CHAT
from tldw_chatbook.UI.Navigation.pending_handoff_store import (
    ConsoleFirstChatIntent,
    HandoffChannel,
)
from tldw_chatbook.UI.Screens import chat_screen as chat_screen_module
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Wizards.first_run_setup_state import (
    SETUP_COMPLETED_KEY,
    SETUP_STARTED_KEY,
    WIZARD_STATE_SECTION,
)
from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import SetupWizardContainer
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID

_SETTLE_TIMEOUT_SECONDS = 30.0


async def _wait_until(pilot, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _SETTLE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        await pilot.pause(0.05)
    assert condition(), "condition was not met in time"


def _persist_setup(model: str = "model-a") -> None:
    assert save_settings_to_cli_config(
        {
            "api_settings.custom": {
                "api_url": "http://127.0.0.1:8080/v1",
                "model": model,
            },
            "chat_defaults": {"provider": "custom", "model": model},
            WIZARD_STATE_SECTION: {
                SETUP_STARTED_KEY: True,
                SETUP_COMPLETED_KEY: True,
            },
        }
    )


def _staged_revision(app) -> int:
    """The staged handoff's exact revision (a claim+release requeues it)."""
    claim = app.pending_handoffs.claim(HandoffChannel.CONSOLE_FIRST_CHAT)
    assert claim is not None
    assert app.pending_handoffs.release(claim)
    return claim.revision


def _handoff_status(app, revision: int) -> str:
    """Review round 1 (F12): ask for the exact revision's state. A claim that
    leaked in flight reads 'in_flight' here; ``claim() is None`` could not
    tell it from a settled one."""
    return app.pending_handoffs.exact_revision_status(
        HandoffChannel.CONSOLE_FIRST_CHAT, revision
    )


def _first_mount_app(monkeypatch, notices: list[tuple[str, str]]):
    _persist_setup()
    app = _build_test_app(first_run_setup_completed=True)
    app._initial_tab_value = "home"
    real_notify = app.notify

    def record(message, *args, **kwargs):
        notices.append((str(message), str(kwargs.get("severity", "information"))))
        return real_notify(message, *args, **kwargs)

    monkeypatch.setattr(app, "notify", record)
    return app


@pytest.mark.asyncio
@private_profile_test
async def test_start_chatting_through_consoles_first_mount_warns_nothing(
    monkeypatch: pytest.MonkeyPatch, request
) -> None:
    notices: list[tuple[str, str]] = []
    app = _first_mount_app(monkeypatch, notices)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: type(app.screen).__name__ == "HomeScreen")
            assert not any(isinstance(s, ChatScreen) for s in app.screen_stack)
            assert SetupWizardContainer(app)._stage_console_first_chat_handoff()
            revision = _staged_revision(app)

            app.handle_first_run_wizard_result(
                {"completed": True, "exit_route": TAB_CHAT}
            )
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            console = app.screen
            await pilot.pause(1.0)

            assert [text for text, severity in notices if severity == "warning"] == []
            assert not any("Provider settings changed" in text for text, _ in notices)
            await _wait_until(pilot, lambda: _handoff_status(app, revision) == "settled")
            # Review round 1 (C-F8): re-check after the settle wait (a late
            # warning would have been missed above), and count: the first-run
            # handoff raises at most one notice (AC#11).
            assert [text for text, severity in notices if severity == "warning"] == []
            assert len(notices) <= 1, notices
            shown = console._session._ensure_active_console_session_settings()
            assert (provider_config_key(shown.provider), shown.model) == (
                "custom",
                "model-a",
            )
            # Live 2026-10-03: once the handoff applied, the tab strip read
            # 'Chat 1 ✕  Chat 1 ✕' -- the reserved first chat opened next to
            # the untouched chat Console's own first mount had just made.
            store = console._console_chat_store
            tabs = [s.title for s in store.sessions() if not s.ephemeral]
            assert len(tabs) == 1, tabs


@pytest.mark.asyncio
@private_profile_test
async def test_start_chatting_keeps_its_chat_when_a_workspace_was_active(
    monkeypatch: pytest.MonkeyPatch, request
) -> None:
    """TASK-57038: setup run again by a user who has a workspace open. The
    first chat is a global one, so the workspace follows it (task-15120), as
    for every other way to open a chat. It did not: Console's next resume saw
    the old workspace and replaced the first chat with a workspace chat."""
    app = _first_mount_app(monkeypatch, [])
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="earlier-work", name="Earlier work")
    registry.set_active_workspace("earlier-work")

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: type(app.screen).__name__ == "HomeScreen")
            assert SetupWizardContainer(app)._stage_console_first_chat_handoff()
            claim = app.pending_handoffs.claim(HandoffChannel.CONSOLE_FIRST_CHAT)
            assert claim is not None and app.pending_handoffs.release(claim)

            app.handle_first_run_wizard_result(
                {"completed": True, "exit_route": TAB_CHAT}
            )
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            await _wait_until(
                pilot, lambda: _handoff_status(app, claim.revision) == "settled"
            )
            await pilot.pause(1.0)

            store = app.screen._console_chat_store
            assert store.active_session_id == claim.value.session_id
            assert registry.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID


@pytest.mark.asyncio
@private_profile_test
async def test_a_default_changed_after_start_chatting_names_the_model_in_use(
    monkeypatch: pytest.MonkeyPatch, request
) -> None:
    notices: list[tuple[str, str]] = []
    app = _first_mount_app(monkeypatch, notices)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(pilot, lambda: type(app.screen).__name__ == "HomeScreen")
            container = SetupWizardContainer(app)
            assert container._stage_console_first_chat_handoff()
            claim = app.pending_handoffs.claim(HandoffChannel.CONSOLE_FIRST_CHAT)
            assert claim is not None
            intent = claim.value
            assert isinstance(intent, ConsoleFirstChatIntent)
            assert app.pending_handoffs.release(claim)
            # A genuine change of the saved default between Start chatting and
            # Console's consume: the stale handoff must never apply.
            _persist_setup(model="model-b")

            app.handle_first_run_wizard_result(
                {"completed": True, "exit_route": TAB_CHAT}
            )
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            console = app.screen
            await _wait_until(
                pilot,
                lambda: _handoff_status(app, claim.revision)
                not in {"pending", "in_flight"},
            )
            await pilot.pause(0.3)

            store = console._session._ensure_console_chat_store()
            assert all(session.id != intent.session_id for session in store.sessions())
            assert not any("Review setup" in text for text, _ in notices)
            changed = [text for text, _ in notices if "model-b" in text]
            assert len(changed) == 1, notices
            assert "model-a" not in changed[0]
            shown = console._session._ensure_active_console_session_settings()
            assert shown.model == "model-b"


_SHARED_RAIL_KEY = build_console_rail_preference_key(layout_scope="global").value


def _saved_rail_layout(key: str = _SHARED_RAIL_KEY) -> dict:
    data = tomllib.loads(get_cli_config_path().read_text(encoding="utf-8"))
    return data.get("console", {}).get("rail_state", {}).get(key, {})


@pytest.mark.asyncio
@private_profile_test
async def test_consoles_first_mount_leaves_config_alone_and_a_rail_toggle_saves(
    request,
) -> None:
    """TASK-36385: mounting Console saved its default rail layout, which
    rewrote config.toml and dropped its comments. A real toggle still saves."""
    _persist_setup()
    config_path = get_cli_config_path()
    commented = b"# a note the user wrote\n" + config_path.read_bytes()
    config_path.write_bytes(commented)
    app = _build_test_app(first_run_setup_completed=True)

    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            await pilot.pause(1.0)
            assert config_path.read_bytes() == commented, (
                "Console's mount rewrote config.toml"
            )

            # The toggle's own Pressed path; a pointer click can miss while the
            # rail is still settling (one run in five here).
            app.screen.query_one("#console-rail-section-toggle-model", Button).press()
            await _wait_until(
                pilot, lambda: _saved_rail_layout().get("model_open") is True
            )
            # A Global edit saves the shared layout and nothing else.
            saved = tomllib.loads(config_path.read_text(encoding="utf-8"))
            assert list(saved["console"]["rail_state"]) == [_SHARED_RAIL_KEY]


@pytest.mark.asyncio
@private_profile_test
async def test_a_per_workspace_edit_leaves_the_global_rail_layout_at_its_defaults(
    request,
) -> None:
    """TASK-36385 review: the mount holds Global's defaults in memory only.
    Seeding is still one-time: a per-workspace edit must not become Global's
    seed at the next launch (the 2026-08-24 rail authority spec)."""
    _persist_setup()

    # Launch 1, Global: the user switches to Per workspace and closes
    # Conversations, which saves the active workspace's record.
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            console = app.screen
            await pilot.pause(0.5)
            assert save_setting_to_cli_config(
                "console", "rail_layout_scope", "workspace"
            )
            app.app_config["console"]["rail_layout_scope"] = "workspace"
            context = console._workspace._current_console_workspace_context()
            workspace_key = build_console_rail_preference_key(
                workspace_id=context.active_workspace_id, layout_scope="workspace"
            ).value
            console.query_one(
                "#console-rail-section-toggle-conversations", Button
            ).press()
            await _wait_until(
                pilot,
                lambda: _saved_rail_layout(workspace_key).get("conversations_open")
                is False,
            )

    # Launch 2, back on Global: its layout is still the defaults.
    assert save_setting_to_cli_config("console", "rail_layout_scope", "global")
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            await pilot.pause(0.5)
            assert app.screen._current_console_rail_state().conversations_open is True
            assert _saved_rail_layout().get("conversations_open") is True


async def _mounted_console_recording_rail_saves(app, pilot, monkeypatch):
    """Console mounted on Global, with every rail-state file write recorded."""
    await _wait_until(
        pilot, lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted
    )
    await pilot.pause(0.5)
    writes: list[tuple[str, dict]] = []
    real_save = chat_screen_module.save_setting_to_cli_config

    def record(section: str, key: str, value: dict) -> bool:
        saved = real_save(section, key, value)
        writes.append((key, dict(value)))  # once the file holds it
        return saved

    monkeypatch.setattr(chat_screen_module, "save_setting_to_cli_config", record)
    return app.screen, writes


@pytest.mark.asyncio
@private_profile_test
async def test_held_shared_defaults_are_written_before_the_workspace_record(
    monkeypatch, request
) -> None:
    """TASK-36385 review 2: the save worker writes held seed defaults before
    its own record, so that record can never be on disk without them."""
    _persist_setup()
    defaults = serialize_console_rail_stored_preferences(None)
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            console, writes = await _mounted_console_recording_rail_saves(
                app, pilot, monkeypatch
            )
            assert console._console_rail_unsaved_seeds == {_SHARED_RAIL_KEY: defaults}

            app.app_config["console"]["rail_layout_scope"] = "workspace"
            context = console._workspace._current_console_workspace_context()
            workspace_key = build_console_rail_preference_key(
                workspace_id=context.active_workspace_id, layout_scope="workspace"
            ).value
            console.query_one(
                "#console-rail-section-toggle-conversations", Button
            ).press()
            # The workspace seed's copy and the edit each save the record.
            await _wait_until(pilot, lambda: len(writes) == 3)

            assert writes[0] == (_SHARED_RAIL_KEY, defaults)
            assert [key for key, _ in writes[1:]] == [workspace_key, workspace_key]
            assert writes[-1][1]["conversations_open"] is False
            assert _saved_rail_layout() == defaults


@pytest.mark.asyncio
@private_profile_test
async def test_a_held_seed_the_user_edits_after_it_was_queued_keeps_the_edit(
    monkeypatch, request
) -> None:
    """TASK-36385 review 2: the queued defaults land before the edit's own
    write, never after it, so a restart shows the edit."""
    _persist_setup()
    defaults = serialize_console_rail_stored_preferences(None)
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            console, writes = await _mounted_console_recording_rail_saves(
                app, pilot, monkeypatch
            )
            # Queued by another record's save whose worker has not run yet;
            # then the user edits the held record itself.
            edited = {**defaults, "model_open": True}
            console._console_rail_state_config()[_SHARED_RAIL_KEY] = edited
            console._console_rail_seed_flush.append((_SHARED_RAIL_KEY, defaults))
            console._save_console_rail_preferences(_SHARED_RAIL_KEY, edited)
            await _wait_until(pilot, lambda: len(writes) == 2)

            assert [value["model_open"] for _, value in writes] == [False, True]
            assert _saved_rail_layout()["model_open"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["false", "exception"])
@private_profile_test
async def test_failed_held_seed_blocks_the_record_and_retries_before_it(
    monkeypatch, request, failure
) -> None:
    """Exercise the real threaded save worker and config file without startup jobs."""
    from textual.app import App
    from textual.widget import Widget

    defaults = serialize_console_rail_stored_preferences(None)
    key = build_console_rail_preference_key(
        workspace_id="seed-failure", layout_scope="workspace"
    ).value
    edited = {**defaults, "model_open": True}
    calls = []
    notices = []

    class RailSaveOwner(Widget):
        _save_console_rail_preferences = ChatScreen._save_console_rail_preferences

        def __init__(self, app):
            super().__init__()
            self.app_instance = app
            self._console_rail_seed_flush = [(_SHARED_RAIL_KEY, defaults)]

        def _notify_console_rail_preference_save_failure(self):
            notices.append(True)

    class RailSaveApp(App):
        def __init__(self):
            super().__init__()
            self.app_config = {"console": {"rail_state": {key: edited}}}
            self.owner = RailSaveOwner(self)

        def compose(self):
            yield self.owner

    real_save = chat_screen_module.save_setting_to_cli_config

    def fail_first_seed(section, saved_key, value):
        calls.append(saved_key)
        if len(calls) == 1:
            assert saved_key == _SHARED_RAIL_KEY
            if failure == "exception":
                raise OSError("injected seed write failure")
            return False
        return real_save(section, saved_key, value)

    monkeypatch.setattr(
        chat_screen_module, "save_setting_to_cli_config", fail_first_seed
    )
    app = RailSaveApp()
    async with app.run_test():
        console = app.owner
        await console._save_console_rail_preferences(
            key, edited, notify_on_failure=True
        ).wait()
        assert calls == [_SHARED_RAIL_KEY]
        assert _saved_rail_layout(key) == {}
        assert console._console_rail_seed_flush == [(_SHARED_RAIL_KEY, defaults)]
        assert notices == [True]

        await console._save_console_rail_preferences(
            key, edited, notify_on_failure=True
        ).wait()
        assert calls == [_SHARED_RAIL_KEY, _SHARED_RAIL_KEY, key]
        assert _saved_rail_layout() == defaults
        assert _saved_rail_layout(key) == edited
        assert console._console_rail_seed_flush == []
        assert notices == [True]


@pytest.mark.asyncio
@private_profile_test
async def test_untouched_workspace_first_use_survives_later_global_edit(request):
    """ADR-083: defaults survive a restart before a different scope is edited."""
    _persist_setup()
    assert save_setting_to_cli_config("console", "rail_layout_scope", "workspace")
    config_path = get_cli_config_path()
    commented = b"# retain this first-use comment\n" + config_path.read_bytes()
    config_path.write_bytes(commented)
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            console = app.screen
            workspace_key = build_console_rail_preference_key(
                workspace_id=console._workspace._current_console_workspace_context().active_workspace_id,
                layout_scope="workspace",
            ).value
            assert console._current_console_rail_state().conversations_open is True
            assert await console._flush_sidebar_state_now()
            state_path = config_path.parent / "ui_state.toml"
            state = (
                tomllib.loads(state_path.read_text(encoding="utf-8"))
                if state_path.exists()
                else {}
            )
            assert (
                state.get("sidebar", {})
                .get("console_rail_seeds", {})
                .get(workspace_key, {})
                .get("conversations_open")
                is True
            ), "first-use workspace defaults were not retained"
            assert config_path.read_bytes() == commented

    # A separate launch changes Global, without visiting this workspace's layout.
    assert save_settings_to_cli_config(
        {
            "console": {"rail_layout_scope": "global"},
            "console.rail_state": {_SHARED_RAIL_KEY: {"conversations_open": False}},
        }
    )
    assert save_setting_to_cli_config("console", "rail_layout_scope", "workspace")
    app = _build_test_app(first_run_setup_completed=True)
    with patch_app_global("get_cli_setting", side_effect=_test_cli_setting):
        async with app.run_test(size=(120, 40)) as pilot:
            await _wait_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
            )
            assert app.screen._current_console_rail_state().conversations_open is True
            # An explicit saved workspace preference still wins over the seed.
            assert save_setting_to_cli_config(
                "console.rail_state", workspace_key, {"conversations_open": False}
            )
            app.app_config["console"]["rail_state"][workspace_key] = {
                "conversations_open": False
            }
            assert app.screen._current_console_rail_state().conversations_open is False
