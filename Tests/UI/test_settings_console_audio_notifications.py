"""Settings UI tests for Console audio notifications and preview worker."""

from __future__ import annotations

import asyncio
import tomllib
import wave
from pathlib import Path

import pytest
from textual.widgets import Button, Checkbox, Collapsible, Input, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_settings_overview_search_journeys import _category
from Tests.UI.test_settings_provider_keyboard_journeys import _settle
from Tests.UI.test_settings_speech_tts_panel import _StyledDestinationHarness
from tldw_chatbook import config
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.Utils.audio_notifications import (
    AUDIO_NOTIFICATION_ENV_VAR,
    AudioNotificationResult,
    ConsoleAudioNotificationSettings,
)


def _write_valid_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00" * 441)
    return path


def _rendered_text(widget: Static) -> str:
    return str(widget.render())


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_mount_defaults_clean_and_custom_inputs_dimmed(
    request,
    monkeypatch,
):
    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)
    app = _build_test_app()
    app.app_config["console"] = {}
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen

        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )

        env_note = screen.query_one(
            "#settings-console-audio-notifications-env-note", Static
        )
        assert env_note.display is False

        assert (
            screen.query_one(
                "#settings-console-audio-notifications-enabled", Checkbox
            ).value
            is False
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-mode", Select
            ).value
            == "chime"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-focus-policy", Select
            ).value
            == "unfocused"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-volume", Input
            ).value
            == "60"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-cooldown", Input
            ).value
            == "1.5"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-suppress-speech", Checkbox
            ).value
            is True
        )
        for selector in (
            "#settings-console-audio-notifications-run-finished",
            "#settings-console-audio-notifications-run-failed",
            "#settings-console-audio-notifications-ask-user",
            "#settings-console-audio-notifications-needs-approval",
        ):
            assert screen.query_one(selector, Checkbox).value is True

        # Custom inputs dimmed (disabled=True), never hidden (display=True)
        for selector in (
            "#settings-console-audio-notifications-custom-path",
            "#settings-console-audio-notifications-custom-run-finished",
            "#settings-console-audio-notifications-custom-run-failed",
            "#settings-console-audio-notifications-custom-ask-user",
            "#settings-console-audio-notifications-custom-needs-approval",
        ):
            widget = screen.query_one(selector, Input)
            assert widget.disabled is True
            assert widget.display is True

        overrides = screen.query_one(
            "#settings-console-audio-notifications-custom-overrides", Collapsible
        )
        assert overrides.collapsed is True

        test_kind = screen.query_one(
            "#settings-console-audio-notifications-test-kind", Select
        )
        assert test_kind.value == "run_finished"
        assert screen.query_one(
            "#settings-console-audio-notifications-test", Button
        )

        # Still clean after full settle
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_round_trip_save_and_reload(
    request, monkeypatch, tmp_path
):
    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)
    wav_path = _write_valid_wav(tmp_path / "custom_chime.wav")

    app = _build_test_app()
    app.app_config["console"] = {}
    host = _StyledDestinationHarness(app, "settings")
    config_path = Path(config.get_cli_config_path())

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen

        enabled_cb = screen.query_one(
            "#settings-console-audio-notifications-enabled", Checkbox
        )
        mode_select = screen.query_one(
            "#settings-console-audio-notifications-mode", Select
        )
        volume_input = screen.query_one(
            "#settings-console-audio-notifications-volume", Input
        )
        cooldown_input = screen.query_one(
            "#settings-console-audio-notifications-cooldown", Input
        )
        ask_user_cb = screen.query_one(
            "#settings-console-audio-notifications-ask-user", Checkbox
        )
        custom_path_input = screen.query_one(
            "#settings-console-audio-notifications-custom-path", Input
        )

        enabled_cb.value = True
        mode_select.value = "custom"
        await _settle(host, pilot)

        # Switching to custom enables all custom inputs
        assert custom_path_input.disabled is False
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-custom-run-finished", Input
            ).disabled
            is False
        )

        volume_input.value = "75"
        cooldown_input.value = "2.5"
        ask_user_cb.value = False
        custom_path_input.value = str(wav_path)
        await _settle(host, pilot)

        assert screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )

        await pilot.press("escape", "s")
        await _settle(host, pilot)

        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )

        saved = tomllib.loads(
            await asyncio.to_thread(config_path.read_text, encoding="utf-8")
        )
        audio_cfg = saved["console"]["audio_notifications"]
        assert audio_cfg["enabled"] is True
        assert audio_cfg["mode"] == "custom"
        assert audio_cfg["volume"] == 0.75
        assert audio_cfg["cooldown_seconds"] == 2.5
        assert audio_cfg["ask_user"] is False
        assert audio_cfg["custom_sound_path"] == str(wav_path)

        # Leave and re-enter category: persisted values must render cleanly with zero dirty state
        await _category(host, pilot, "Overview")
        await _category(host, pilot, "Console Behavior")

        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-enabled", Checkbox
            ).value
            is True
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-mode", Select
            ).value
            == "custom"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-volume", Input
            ).value
            == "75"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-cooldown", Input
            ).value
            == "2.5"
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-ask-user", Checkbox
            ).value
            is False
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-custom-path", Input
            ).value
            == str(wav_path)
        )
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-custom-path", Input
            ).disabled
            is False
        )


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_save_validation_and_blank_custom_fallback(
    request, monkeypatch, tmp_path
):
    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)
    app = _build_test_app()
    app.app_config["console"] = {}
    host = _StyledDestinationHarness(app, "settings")
    config_path = Path(config.get_cli_config_path())

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen

        volume_input = screen.query_one(
            "#settings-console-audio-notifications-volume", Input
        )
        cooldown_input = screen.query_one(
            "#settings-console-audio-notifications-cooldown", Input
        )
        mode_select = screen.query_one(
            "#settings-console-audio-notifications-mode", Select
        )
        custom_path_input = screen.query_one(
            "#settings-console-audio-notifications-custom-path", Input
        )
        result_line = screen.query_one("#settings-console-behavior-result", Static)

        # 1. Invalid volume (> 100) blocks Save
        volume_input.value = "150"
        await _settle(host, pilot)
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        assert "volume" in _rendered_text(result_line).lower()

        # 2. Invalid cooldown (> 30) blocks Save
        volume_input.value = "60"
        cooldown_input.value = "99"
        await _settle(host, pilot)
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        assert "cooldown" in _rendered_text(result_line).lower()

        # 3. Nonexistent custom path in custom mode blocks Save
        cooldown_input.value = "1.5"
        mode_select.value = "custom"
        await _settle(host, pilot)
        custom_path_input.value = str(tmp_path / "does_not_exist.wav")
        await _settle(host, pilot)
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        err_text = _rendered_text(result_line).lower()
        assert "custom sound" in err_text or "not found" in err_text

        # 4. Blank custom paths in custom mode are permitted and note fallback
        custom_path_input.value = ""
        await _settle(host, pilot)
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        saved = tomllib.loads(
            await asyncio.to_thread(config_path.read_text, encoding="utf-8")
        )
        assert saved["console"]["audio_notifications"]["mode"] == "custom"
        assert saved["console"]["audio_notifications"]["custom_sound_path"] == ""
        assert "fallback" in _rendered_text(result_line).lower()


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_env_override_notice(request, monkeypatch):
    monkeypatch.setenv(AUDIO_NOTIFICATION_ENV_VAR, "0")
    app = _build_test_app()
    app.app_config["console"] = {"audio_notifications": {"enabled": True}}
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen

        env_note = screen.query_one(
            "#settings-console-audio-notifications-env-note", Static
        )
        assert env_note.display is True
        note_text = _rendered_text(env_note)
        assert AUDIO_NOTIFICATION_ENV_VAR in note_text
        assert "0" in note_text

        # Loaded checkbox reflects config file value (True), not env override (0)
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-enabled", Checkbox
            ).value
            is True
        )
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_preview_uses_unsaved_draft_and_escapes_markup(
    request,
    monkeypatch,
):
    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)
    app = _build_test_app()
    app.app_config["console"] = {}
    host = _StyledDestinationHarness(app, "settings")

    calls: list[tuple[str, ConsoleAudioNotificationSettings]] = []

    def _fake_preview(
        kind: str, draft_settings: ConsoleAudioNotificationSettings
    ) -> AudioNotificationResult:
        calls.append((kind, draft_settings))
        return AudioNotificationResult(
            played=True,
            backend="chime",
            reason="played",
            message="Played [bracketed] preview [ok]",
        )

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        screen._audio_notification_preview_runner = _fake_preview

        # Keep enabled=False, adjust unsaved volume and preview kind
        assert (
            screen.query_one(
                "#settings-console-audio-notifications-enabled", Checkbox
            ).value
            is False
        )
        screen.query_one(
            "#settings-console-audio-notifications-volume", Input
        ).value = "85"
        screen.query_one(
            "#settings-console-audio-notifications-test-kind", Select
        ).value = "needs_approval"
        await _settle(host, pilot)

        test_btn = screen.query_one(
            "#settings-console-audio-notifications-test", Button
        )
        test_btn.press()
        await asyncio.wait_for(host.workers.wait_for_complete(), timeout=10)
        await _settle(host, pilot)

        assert len(calls) == 1
        kind, settings = calls[0]
        assert kind == "needs_approval"
        assert settings.enabled is True
        assert settings.volume == 0.85

        test_result = screen.query_one(
            "#settings-console-audio-notifications-test-result", Static
        )
        assert test_result.display is True
        assert _rendered_text(test_result) == "Played [bracketed] preview [ok]"

        # Invalid draft volume shows inline error without running preview
        screen.query_one(
            "#settings-console-audio-notifications-volume", Input
        ).value = "150"
        await _settle(host, pilot)
        test_btn.press()
        await _settle(host, pilot)
        assert len(calls) == 1
        assert "volume" in _rendered_text(test_result).lower()


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_rejects_non_ascii_digits_and_keeps_scale_unambiguous(
    request,
    monkeypatch,
):
    from tldw_chatbook.UI.Settings_Modules.console_audio_notifications import (
        format_audio_volume_percent,
        normalise_console_audio_volume,
        parse_audio_volume_percent_input,
    )

    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)

    # Numeric scale is strictly fractional [0.0, 1.0]: int 1 means 1.0 (100%), not 1%.
    assert normalise_console_audio_volume(1) == 1.0
    assert format_audio_volume_percent(1) == "100"
    assert parse_audio_volume_percent_input("1") == 0.01
    for bad in ("٥", "²", "1.5", "-5", "101", ""):
        with pytest.raises(ValueError, match="integer between 0 and 100"):
            parse_audio_volume_percent_input(bad)

    app = _build_test_app()
    app.app_config["console"] = {}
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        result_line = screen.query_one("#settings-console-behavior-result", Static)
        vol_input = screen.query_one(
            "#settings-console-audio-notifications-volume", Input
        )
        vol_input.value = "٥"
        await _settle(host, pilot)
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        assert "volume" in _rendered_text(result_line).lower()


@private_profile_test
@pytest.mark.asyncio
async def test_audio_notifications_staged_save_ack_and_search_fallback(
    request,
    monkeypatch,
):
    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)
    app = _build_test_app()
    app.app_config["console"] = {"paste_collapse_threshold": 50}
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen

        # Saving an unrelated Console Behavior setting must NOT dirty audio_notifications.volume.
        screen.query_one(
            "#settings-console-paste-collapse-threshold", Input
        ).value = "120"
        await _settle(host, pilot)
        await pilot.press("escape", "s")
        await _settle(host, pilot)
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.CONSOLE_BEHAVIOR
        )
        assert SettingsCategoryId.CONSOLE_BEHAVIOR not in screen._settings_drafts

        # Search fallback: disabled custom path focuses Sound mode selector.
        screen._land_search_focus_on_field(
            "settings-console-audio-notifications-custom-path",
            "Custom sound file",
        )
        await _settle(host, pilot)
        mode_select = screen.query_one(
            "#settings-console-audio-notifications-mode", Select
        )
        assert screen.app.focused is mode_select


@private_profile_test
@pytest.mark.asyncio
async def test_audio_preview_fallback_dispatcher_shuts_down_on_leave_and_unmount(
    request,
    monkeypatch,
):
    import tldw_chatbook.Utils.audio_notifications as audio_mod

    monkeypatch.delenv(AUDIO_NOTIFICATION_ENV_VAR, raising=False)
    shutdowns: list[float] = []

    class _TrackedDispatcher:
        def preview(self, kind, *, settings, bell_callback=None, is_headless=False):
            return AudioNotificationResult(
                played=True, backend="chime", reason="ok", message="Preview ok"
            )

        def shutdown(self, timeout: float = 1.0) -> None:
            shutdowns.append(timeout)

    monkeypatch.setattr(
        audio_mod, "ConsoleAudioNotificationDispatcher", _TrackedDispatcher
    )

    app = _build_test_app()
    app.app_config["console"] = {}
    app.console_runtime = None
    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(170, 48)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        test_btn = screen.query_one(
            "#settings-console-audio-notifications-test", Button
        )
        test_btn.press()
        await asyncio.wait_for(host.workers.wait_for_complete(), timeout=10)
        await _settle(host, pilot)
        assert len(shutdowns) == 0
        assert screen._audio_notification_preview_fallback_dispatcher is not None

        # Leaving Console Behavior shuts down the temporary fallback dispatcher.
        await _category(host, pilot, "Overview")
        assert len(shutdowns) == 1
        assert screen._audio_notification_preview_fallback_dispatcher is None

        # Second preview followed by unmount also shuts down cleanly.
        await _category(host, pilot, "Console Behavior")
        screen.query_one("#settings-console-audio-notifications-test", Button).press()
        await asyncio.wait_for(host.workers.wait_for_complete(), timeout=10)
        await _settle(host, pilot)
        assert screen._audio_notification_preview_fallback_dispatcher is not None

    assert len(shutdowns) == 2
