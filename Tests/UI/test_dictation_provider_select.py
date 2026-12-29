"""The Speech Recognition view's Provider selector (TASK-45163).

Console dictation reads `dictation.provider`, the setting this selector shows.
A value the list did not offer (the documented `parakeet-onnx`) raised
`InvalidSelectValueError` and took the view down, and a picked engine was never
saved.
"""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Select, Switch

from tldw_chatbook.Chat import console_voice_input
from tldw_chatbook.Local_Ingestion.stt_batch_routing import PARAKEET_V3_MODEL
from tldw_chatbook.UI import Dictation_Window_Improved as dictation_module
from tldw_chatbook.UI.Dictation_Window_Improved import ImprovedDictationWindow

pytestmark = pytest.mark.bootstrap_profile


class _Host(App[None]):
    def compose(self) -> ComposeResult:
        yield ImprovedDictationWindow()


@pytest.fixture
def saved(monkeypatch):
    """Config values the view reads, and every snapshot it writes."""
    values: dict[str, object] = {}
    writes: list[dict] = []
    monkeypatch.setattr(
        dictation_module, "get_cli_setting", lambda key, default=None: values.get(key, default)
    )
    monkeypatch.setattr(dictation_module, "save_settings_to_cli_config", writes.append)
    values["writes"] = writes
    return values


async def _ready(pilot) -> tuple[ImprovedDictationWindow, Select]:
    window = pilot.app.query_one(ImprovedDictationWindow)
    for _ in range(20):
        if not window._settings_are_mounting:
            break
        await pilot.pause()
    return window, window.query_one("#provider-select", Select)


@pytest.mark.parametrize(
    ("provider", "shown"),
    [
        ("parakeet-onnx", "parakeet-onnx"),
        ("canary", "auto"),
        ("openai-whisper", "auto"),
        ("no-such-engine", "auto"),
    ],
)
async def test_any_saved_provider_opens_the_view_and_is_kept(saved, provider, shown):
    saved["dictation.provider"] = provider
    async with _Host().run_test() as pilot:
        window, select = await _ready(pilot)
        assert select.value == shown
        # Saving another setting must not replace what the user wrote.
        window.query_one("#punctuation-switch", Switch).toggle()
        await pilot.pause()
    assert saved["writes"][-1]["dictation"]["provider"] == provider


async def test_a_picked_provider_is_saved_and_survives_the_privacy_switch(saved):
    async with _Host().run_test() as pilot:
        window, select = await _ready(pilot)
        select.value = "faster-whisper"
        await pilot.pause()
        window.query_one("#local-only-switch", Switch).toggle()
        await pilot.pause()
        await pilot.pause()
        assert select.value == "faster-whisper"
    assert saved["writes"][-1]["dictation"]["provider"] == "faster-whisper"


async def test_parakeet_gets_the_apps_executor_and_a_change_rebuilds(saved, monkeypatch):
    class _Service:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def update_privacy_settings(self, _settings) -> None: ...

        def set_buffer_duration(self, _ms) -> None: ...

    direct: list[_Service] = []
    monkeypatch.setattr(
        dictation_module,
        "LazyLiveDictationService",
        lambda **kwargs: direct.append(_Service(**kwargs)) or direct[-1],
    )
    saved["dictation.model"] = "base"
    asked: list[str] = []
    monkeypatch.setattr(
        console_voice_input,
        "parakeet_model_override",
        lambda language: asked.append(language) or PARAKEET_V3_MODEL,
    )
    async with _Host().run_test() as pilot:
        from_app: list[_Service] = []
        pilot.app._create_console_dictation_service = (
            lambda **kwargs: from_app.append(_Service(**kwargs)) or from_app[-1]
        )
        window, select = await _ready(pilot)
        select.value = "faster-whisper"
        await pilot.pause()
        assert window._initialize_service()
        assert window._initialize_service()
        assert [s.kwargs["transcription_model"] for s in direct] == ["base"]
        select.value = "parakeet-onnx"
        await pilot.pause()
        assert window._initialize_service()
        # Never the Whisper name: the installed model for the view's language.
        assert [s.kwargs["transcription_model"] for s in from_app] == [
            PARAKEET_V3_MODEL
        ]
        assert asked == ["en"]
        assert window.dictation_service is from_app[0]
        window.dictation_service = None
