"""Settings ▸ Console Behavior ▸ Stream stall timeout (TASK-47852).

Live (2026-12-19): a local reasoning model paused longer than 90 s, the turn
ended "no reply for 90 s ... raising chat_defaults.stream_stall_timeout_seconds
in config.toml", and Settings had no control for it.
"""

import tomllib
from pathlib import Path

import pytest

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_settings_overview_search_journeys import _category
from Tests.UI.test_settings_provider_keyboard_journeys import _settle
from Tests.UI.test_settings_speech_tts_panel import _StyledDestinationHarness

FIELD = "#settings-console-stream-stall-timeout"


async def _type(host, pilot, control, text):
    control.focus()
    await _settle(host, pilot)
    await pilot.press("end", *["backspace"] * len(control.value), *text)
    await _settle(host, pilot)


@private_profile_test
@pytest.mark.timeout(240)
async def test_the_stall_timeout_saves_and_the_console_reads_it(request, monkeypatch):
    from textual.widgets import Input

    from tldw_chatbook import config
    from tldw_chatbook.Chat.console_agent_bridge import _stall_timeout_seconds
    from tldw_chatbook.Chat.stream_stall_watchdog import _configured_stall_window

    monkeypatch.delenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", raising=False)
    app = _build_test_app()
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())

    async with host.run_test(size=(235, 52)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        control = screen.query_one(FIELD, Input)
        assert control.value == "90"
        help_text = str(screen.query_one(f"{FIELD}-help").render())
        assert "go quiet" in help_text and "0 never stops waiting" not in help_text
        # TASK-47852 review round 1: the connection's own read timeout still ends a
        # silent stream at 0, so the copy says what 0 turns off.
        assert "0 turns the check off; the connection's read timeout" in help_text

        await _type(host, pilot, control, "300")
        await pilot.press("escape", "s")
        await _settle(host, pilot)

        saved = tomllib.loads(path.read_text())["chat_defaults"]
        assert saved["stream_stall_timeout_seconds"] == 300
        # Both readers take it on the next turn, with no restart.
        assert _stall_timeout_seconds() == 300.0
        assert _configured_stall_window() == 300.0

        await _category(host, pilot, "Overview")
        await _category(host, pilot, "Console Behavior")
        assert screen.query_one(FIELD, Input).value == "300"


@private_profile_test
@pytest.mark.timeout(240)
async def test_a_timeout_out_of_range_is_refused_with_the_range(request, monkeypatch):
    from textual.widgets import Input

    from tldw_chatbook import config

    monkeypatch.delenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", raising=False)
    app = _build_test_app()
    host = _StyledDestinationHarness(app, "settings")
    path = Path(config.get_cli_config_path())
    before = path.read_text() if path.exists() else ""

    async with host.run_test(size=(235, 52)) as pilot:
        await _category(host, pilot, "Console Behavior")
        screen = host.screen
        control = screen.query_one(FIELD, Input)
        await _type(host, pilot, control, "5")
        await pilot.press("escape", "s")
        await _settle(host, pilot)

        result = str(screen.query_one("#settings-console-behavior-result").render())
        assert "10 to 3600 seconds, or 0 for no limit" in result
        after = path.read_text() if path.exists() else ""
        assert "stream_stall_timeout_seconds" not in after.replace(before, "")


def test_the_stall_range_accepts_off_and_the_bounds_only():
    from tldw_chatbook.UI.Settings_Modules.console_stream_stall import (
        normalise_stream_stall_seconds,
    )

    assert [normalise_stream_stall_seconds(v) for v in ("0", "10", "3600")] == [
        0,
        10,
        3600,
    ]
    for bad in ("", "9", "3601", "1.5", "-1", "abc"):
        with pytest.raises(ValueError, match="10 to 3600 seconds"):
            normalise_stream_stall_seconds(bad)


def test_the_help_says_when_the_env_var_overrides_it(monkeypatch):
    from types import SimpleNamespace

    from tldw_chatbook.UI.Settings_Modules.console_stream_stall import (
        stream_stall_help,
    )

    monkeypatch.delenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", raising=False)
    screen = SimpleNamespace()
    assert "TLDW_STREAM_STALL_TIMEOUT_SECONDS" not in stream_stall_help(screen)
    monkeypatch.setenv("TLDW_STREAM_STALL_TIMEOUT_SECONDS", "45")
    assert "TLDW_STREAM_STALL_TIMEOUT_SECONDS is set (45)" in stream_stall_help(
        screen
    )


def test_the_stall_failure_points_at_the_settings_control():
    from tldw_chatbook.Chat.provider_failures import describe_stream_failure
    from tldw_chatbook.Chat.stream_stall_watchdog import StreamStallError

    copy = describe_stream_failure(StreamStallError(90, provider="llama_cpp"))
    assert copy == (
        "no reply for 90 s — the provider stopped sending. Retry, or wait "
        "longer by raising Stream stall timeout (Settings ▸ Console Behavior)."
    )


def test_search_finds_the_row_by_its_visible_label():
    """The label sweep in test_settings_search_index needs an indexed label
    that contains the row's own label ("Timeout (seconds)")."""
    from tldw_chatbook.state.settings_config_models import SettingsCategoryId
    from tldw_chatbook.UI.Screens.settings_search_index import FIELD_SEARCH_INDEX
    from tldw_chatbook.UI.Settings_Modules.console_stream_stall import (
        STREAM_STALL_INPUT_ID,
        STREAM_STALL_ROW_LABEL,
    )

    labels = [
        label.lower()
        for field_id, label in FIELD_SEARCH_INDEX[SettingsCategoryId.CONSOLE_BEHAVIOR]
        if field_id == STREAM_STALL_INPUT_ID
    ]
    assert any(STREAM_STALL_ROW_LABEL.lower() in label for label in labels), labels
    assert any("stream stall timeout" in label for label in labels), labels
