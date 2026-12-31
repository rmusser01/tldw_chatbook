"""The Speech Recognition view's Provider selector (TASK-45163).

Console dictation reads `dictation.provider`, the setting this selector shows.
A value the list did not offer (the documented `parakeet-onnx`) raised
`InvalidSelectValueError` and took the view down, and a picked engine was never
saved.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.screen import ModalScreen
from textual.widgets import Button, Select, Static, Switch

from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Chat import console_voice_input
from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
    PARAKEET_V2_MODEL,
    PARAKEET_V3_MODEL,
)
from tldw_chatbook.UI import Dictation_Window_Improved as dictation_module
from tldw_chatbook.UI.Dictation_Window_Improved import ImprovedDictationWindow
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen
from tldw_chatbook.config import get_cli_setting, save_settings_to_cli_config

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def _one_engine(monkeypatch):
    """What Auto finds: not whatever this machine has installed."""
    monkeypatch.setattr(
        console_voice_input, "installed_local_providers", lambda: ("faster-whisper",)
    )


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


async def _until(pilot, predicate, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline
        await pilot.pause(0.02)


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
    assert saved["writes"] == [{"dictation": {"punctuation": False}}]


async def test_a_picked_provider_is_saved_and_survives_the_privacy_switch(saved):
    async with _Host().run_test() as pilot:
        window, select = await _ready(pilot)
        select.value = "faster-whisper"
        await pilot.pause()
        window.query_one("#local-only-switch", Switch).toggle()
        await pilot.pause()
        await pilot.pause()
        assert select.value == "faster-whisper"
    assert saved["writes"] == [
        {
            "dictation": {"provider": "faster-whisper"},
            "dictation.privacy": {"local_only": False},
        }
    ]


async def test_an_engine_saved_elsewhere_is_shown_unless_a_pick_is_waiting(saved):
    """The setup wizard can open over this view and save another engine."""
    saved["dictation.provider"] = "parakeet-onnx"
    async with _Host().run_test() as pilot:
        window, select = await _ready(pilot)
        saved["dictation.provider"] = "faster-whisper"
        window.adopt_saved_provider()
        await pilot.pause()
        assert select.value == window.settings["provider"] == "faster-whisper"
        assert not window._settings_dirty, "showing it is not an edit"

        select.value = "parakeet-mlx"
        await pilot.pause()
        window.adopt_saved_provider()
        assert select.value == window.settings["provider"] == "parakeet-mlx"
    assert saved["writes"] == [{"dictation": {"provider": "parakeet-mlx"}}]


async def test_adopting_leaves_this_views_own_write_alone(saved):
    async with _Host().run_test() as pilot:
        window, select = await _ready(pilot)
        select.value = "faster-whisper"
        await pilot.pause()
        # Its write has started, and the file does not hold the pick yet.
        window._settings_dirty = False
        window._settings_snapshot()
        window._settings_persist_worker = SimpleNamespace(is_finished=False)
        window.adopt_saved_provider()
        assert select.value == window.settings["provider"] == "faster-whisper"
        window._settings_persist_worker = None


@pytest.mark.parametrize("failure", ["raises", "reports"])
async def test_a_setting_whose_write_failed_is_written_next_time(
    saved, monkeypatch, failure
):
    def failing(_snapshot):
        if failure == "raises":
            raise OSError("disk full")
        return False

    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        monkeypatch.setattr(dictation_module, "save_settings_to_cli_config", failing)
        window.settings["commands"] = False
        window._save_settings()
        monkeypatch.setattr(
            dictation_module, "save_settings_to_cli_config", saved["writes"].append
        )
        window.settings["punctuation"] = False
        window._save_settings()
        window._save_settings()
    assert saved["writes"] == [{"dictation": {"punctuation": False, "commands": False}}]


async def test_a_save_replaced_while_it_waited_for_a_thread_is_not_lost(saved):
    """A newer save cancels an older one, whose settings counted as saved."""
    async with _Host().run_test() as pilot:
        window, select = await _ready(pilot)
        loop = asyncio.get_running_loop()
        free = threading.Event()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
        busy = loop.run_in_executor(None, free.wait)
        try:
            # Not through the timer: on Windows it needs a free thread as well.
            select.value = "faster-whisper"
            await _until(pilot, lambda: window._settings_dirty)
            window._flush_settings_after_debounce()
            first = window._settings_persist_worker
            await _until(pilot, lambda: not window._settings_dirty)

            window.query_one("#punctuation-switch", Switch).toggle()
            await _until(pilot, lambda: window._settings_dirty)
            window._flush_settings_after_debounce()
            await _until(pilot, lambda: first.is_finished)
            assert first.is_cancelled
        finally:
            free.set()
        await busy
        await _until(pilot, lambda: window._settings_persist_worker.is_finished)
        assert saved["writes"] == [
            {"dictation": {"provider": "faster-whisper", "punctuation": False}}
        ]


async def test_starting_leaves_a_newer_privacy_setting_alone():
    """The real service and config file: Start wrote the view's older switches
    back, and turned saved history off."""
    save_settings_to_cli_config(
        {"dictation.privacy": {"local_only": False, "save_history": True}}
    )
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        save_settings_to_cli_config({"dictation.privacy": {"local_only": True}})
        assert await window._initialize_service(), window.initialization_error
        service = window.dictation_service
        assert service.privacy_settings["local_only"] is True

        window.query_one("#auto-clear-switch", Switch).toggle()
        await _until(
            pilot,
            lambda: "auto_clear_buffer" in get_cli_setting("dictation", "privacy"),
        )
        assert service.privacy_settings["auto_clear_buffer"] is False
        assert get_cli_setting("dictation", "privacy")["auto_clear_buffer"] is False
        assert service.privacy_settings["local_only"] is True
        window.dictation_service = None
    saved_privacy = get_cli_setting("dictation", "privacy")
    assert saved_privacy["local_only"] is True
    assert saved_privacy["save_history"] is True


async def test_a_privacy_switch_reaches_the_service_before_it_is_saved(monkeypatch):
    monkeypatch.setattr(
        dictation_module, "DICTATION_SETTINGS_SAVE_DEBOUNCE_SECONDS", 3600
    )
    save_settings_to_cli_config({"dictation.privacy": {"local_only": False}})
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)

        async def flip(local_only: bool) -> None:
            window.query_one("#local-only-switch", Switch).value = local_only
            await _until(
                pilot, lambda: window.settings["privacy"]["local_only"] is local_only
            )

        await flip(True)
        assert get_cli_setting("dictation", "privacy")["local_only"] is False
        assert await window._initialize_service(), window.initialization_error
        service = window.dictation_service
        assert service.privacy_settings["local_only"] is True

        # A service already built follows the switch as well.
        for local_only in (False, True):
            await flip(local_only)
            assert service.privacy_settings["local_only"] is local_only

        window._save_settings()
        await flip(False)
        assert window._privacy_to_apply()["local_only"] is False
        # While the save itself runs, the file still holds the old value.
        window._settings_in_flight = window._settings_snapshot()
        assert window._privacy_to_apply()["local_only"] is False
        window._settings_in_flight = {}
        assert "local_only" not in window._privacy_to_apply()
        window.dictation_service = None


async def test_a_protection_the_view_shows_as_on_is_applied():
    save_settings_to_cli_config({"dictation.privacy": {"local_only": True}})
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        save_settings_to_cli_config({"dictation.privacy": {"local_only": False}})
        assert await window._initialize_service(), window.initialization_error
        service = window.dictation_service
        assert service.privacy_settings["local_only"] is True
        window.dictation_service = None
    assert get_cli_setting("dictation", "privacy")["local_only"] is False


async def test_an_engine_saved_by_a_dialog_over_the_screen_is_kept():
    """The real screen, app and config file: the view wrote its older provider
    back over the one the setup wizard had just saved."""
    save_settings_to_cli_config({"dictation": {"provider": "parakeet-onnx"}})
    app = _build_test_app()
    async with app.run_test(size=(200, 60)) as pilot:
        screen = STTSScreen(app)
        await app.push_screen(screen)
        await pilot.pause()
        next(
            row
            for row in screen.query(Button)
            if getattr(row, "lab_view_key", None) == "dictation"
        ).press()
        await _until(
            pilot,
            lambda: any(
                not view._settings_are_mounting
                for view in screen.query(ImprovedDictationWindow)
            ),
        )
        window = screen.query_one(ImprovedDictationWindow)
        select = screen.query_one("#provider-select", Select)
        await _until(pilot, lambda: select.value == "parakeet-onnx")

        await app.push_screen(ModalScreen())
        await pilot.pause()
        save_settings_to_cli_config({"dictation": {"provider": "faster-whisper"}})
        await app.pop_screen()
        await _until(pilot, lambda: select.value == "faster-whisper")

        window.query_one("#punctuation-switch", Switch).toggle()
        await _until(pilot, lambda: window.settings["punctuation"] is False)
    assert get_cli_setting("dictation", "provider") == "faster-whisper"
    assert get_cli_setting("dictation", "punctuation") is False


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
        assert await window._initialize_service()
        assert await window._initialize_service()
        assert [s.kwargs["transcription_model"] for s in direct] == ["base"]
        select.value = "parakeet-onnx"
        await pilot.pause()
        assert await window._initialize_service()
        # Never the Whisper name: the installed model for the view's language.
        assert [s.kwargs["transcription_model"] for s in from_app] == [
            PARAKEET_V3_MODEL
        ]
        assert asked == ["en"]
        assert window.dictation_service is from_app[0]
        window.dictation_service = None


@pytest.fixture
def built(saved, monkeypatch):
    """Services the view builds: on the app's executor, or on its own."""

    class _Service:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def update_privacy_settings(self, _settings) -> None: ...

        def set_buffer_duration(self, _ms) -> None: ...

        def start_dictation(self, **_callbacks) -> bool:
            return False

    services = SimpleNamespace(app=[], own=[], installed=("parakeet-onnx", "faster-whisper"))
    monkeypatch.setattr(
        dictation_module,
        "LazyLiveDictationService",
        lambda **kwargs: services.own.append(kwargs) or _Service(**kwargs),
    )
    services.from_app = lambda **kwargs: (
        services.app.append(kwargs) or _Service(**kwargs)
    )
    monkeypatch.setattr(
        console_voice_input, "installed_local_providers", lambda: services.installed
    )
    # Console's own reads, from the same settings.
    monkeypatch.setattr(
        console_voice_input,
        "get_cli_setting",
        lambda section, key, default=None: saved.get(f"{section}.{key}", default),
    )
    saved["transcription.default_provider"] = "faster-whisper"
    return services


@pytest.mark.parametrize(
    ("models", "language", "provider", "model"),
    [
        ((), "en", "faster-whisper", "base"),
        ((PARAKEET_V2_MODEL,), "en", "parakeet-onnx", None),
        ((PARAKEET_V3_MODEL,), "en", "parakeet-onnx", PARAKEET_V3_MODEL),
        ((PARAKEET_V2_MODEL,), "fr", "faster-whisper", "base"),
    ],
)
@pytest.mark.parametrize(
    ("pick", "local_only"), [("auto", True), ("auto", False), ("openai-whisper", True)]
)
async def test_auto_is_the_engine_console_would_use(
    saved, built, monkeypatch, models, language, provider, model, pick, local_only
):
    """It was the first installed one: Parakeet with no executor, or no model."""
    monkeypatch.setattr(
        console_voice_input,
        "_parakeet_source_ready",
        lambda asked: (asked or PARAKEET_V2_MODEL) in models,
    )
    saved["dictation.provider"] = pick
    saved["dictation.language"] = language
    saved["dictation.privacy.local_only"] = local_only
    async with _Host().run_test() as pilot:
        pilot.app._create_console_dictation_service = built.from_app
        window, _select = await _ready(pilot)
        assert await window._initialize_service(), window.initialization_error
        window.dictation_service = None
    [service] = built.app + built.own
    assert (service["transcription_provider"], service["transcription_model"]) == (
        provider,
        model,
    )
    assert bool(built.app) is (provider == "parakeet-onnx")
    assert service["language"] == language


async def test_privacy_mode_turned_on_later_replaces_a_cloud_engine(saved, built):
    saved["dictation.provider"] = "openai-whisper"
    saved["dictation.privacy.local_only"] = False
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        assert await window._initialize_service()
        assert await window._initialize_service()
        window.query_one("#local-only-switch", Switch).toggle()
        await _until(pilot, lambda: window.settings["privacy"]["local_only"])
        assert await window._initialize_service()
        window.dictation_service = None
    assert [service["transcription_provider"] for service in built.own] == [
        "openai-whisper",
        "faster-whisper",
    ]


@pytest.mark.parametrize(
    ("language", "shown"),
    [("en_US", "en"), ("pl", "pl"), ("auto", "auto"), ("[/]", "[/]")],
)
async def test_any_saved_language_opens_the_view_and_is_kept(saved, language, shown):
    saved["dictation.language"] = language
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        select = window.query_one("#language-select", Select)
        assert select.value == shown
        select.expanded = True  # draws every option, "[/]" too
        await pilot.pause()
        select.expanded = False
        window.query_one("#punctuation-switch", Switch).toggle()
        await _until(pilot, lambda: window.settings["punctuation"] is False)
        assert (await window._engine_to_run())[2] == language
    assert saved["writes"] == [{"dictation": {"punctuation": False}}]


async def test_a_picked_language_is_used_and_saved(saved, built):
    """The selector did nothing at all."""
    saved["dictation.provider"] = "faster-whisper"
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        assert await window._initialize_service()
        window.query_one("#language-select", Select).value = "de"
        await _until(pilot, lambda: window.settings["language"] == "de")
        assert await window._initialize_service()
        window.dictation_service = None
    assert [service["language"] for service in built.own] == ["en", "de"]
    assert saved["writes"] == [{"dictation": {"language": "de"}}]


async def test_a_new_device_leaves_the_controls_and_unsaved_edits_alone(saved):
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        window.query_one("#punctuation-switch", Switch).toggle()
        await _until(pilot, lambda: window.settings["punctuation"] is False)
        # The file was changed elsewhere; the switch still shows it as on.
        saved["dictation.privacy.local_only"] = False
        window._on_troubleshooting_complete(True)
        assert window.query_one("#local-only-switch", Switch).value is True
        assert window._privacy_to_apply()["local_only"] is True
    assert saved["writes"] == [{"dictation": {"punctuation": False}}]


@pytest.mark.parametrize(
    ("configured", "default_model", "model"),
    [
        ("faster-whisper", "large-v3", "large-v3"),
        ("", "large-v3", "large-v3"),
        ("faster-whisper", None, "base"),
        # The default belongs to the engine it was set for.
        ("remote-whisper", "whisper-1", "base"),
        # Another engine's model, left behind when the engine was changed.
        ("faster-whisper", "nemo-parakeet-tdt-0.6b-v3", "base"),
        ("", "mlx-community/parakeet-tdt-0.6b-v2", "base"),
        ("faster-whisper", "whisper-1", "base"),
    ],
)
async def test_auto_runs_the_configured_whisper_model(
    saved, built, configured, default_model, model
):
    """Auto swapped it for `base`, which Console announces and this view did not."""
    built.installed = ("faster-whisper",)
    saved["transcription.default_provider"] = configured
    saved["transcription.default_model"] = default_model
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        assert await window._initialize_service(), window.initialization_error
        window.dictation_service = None
    [service] = built.own
    assert service["transcription_provider"] == "faster-whisper"
    assert service["transcription_model"] == model


@pytest.fixture
def slow_choice(built, monkeypatch):
    """Looking for Parakeet takes until `release`; `threads` says where it ran."""
    looking = SimpleNamespace(
        entered=threading.Event(), release=threading.Event(), threads=[]
    )

    def ready(_model):
        looking.threads.append(threading.get_ident())
        looking.entered.set()
        assert looking.release.wait(20)
        return False

    monkeypatch.setattr(console_voice_input, "_parakeet_source_ready", ready)
    yield looking
    looking.release.set()


async def test_start_chooses_the_engine_off_the_ui_thread(built, slow_choice):
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        window.action_toggle_dictation()
        await _until(pilot, slow_choice.entered.is_set)
        # The loop still turns while the disk is read.
        assert threading.get_ident() not in slow_choice.threads
        assert "Initializing" in str(
            window.query_one("#status-container Static", Static).render()
        )
        assert built.own == []
        slow_choice.release.set()
        await _until(pilot, lambda: built.own)
        window.dictation_service = None


@pytest.mark.parametrize(
    ("change", "provider", "language"),
    [
        ({"provider": "faster-whisper", "language": "fr"}, "faster-whisper", "fr"),
        ({"local_only": True}, "faster-whisper", "en"),
    ],
)
async def test_a_setting_changed_while_the_engine_is_chosen_counts(
    built, slow_choice, monkeypatch, change, provider, language
):
    """The capture used the settings from before, privacy mode included."""
    built.installed = ("faster-whisper",)
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        privacy = {"local_only": False}
        monkeypatch.setattr(window, "_privacy_to_apply", lambda: dict(privacy))
        window.settings["provider"] = "remote-whisper"
        choose = window._choose_engine

        def slow(*inputs):
            slow_choice.entered.set()
            assert slow_choice.release.wait(20)
            return choose(*inputs)

        monkeypatch.setattr(window, "_choose_engine", slow)
        starting = asyncio.ensure_future(window._initialize_service())
        await _until(pilot, slow_choice.entered.is_set)
        privacy["local_only"] = change.get("local_only", False)
        window.settings.update({k: v for k, v in change.items() if k != "local_only"})
        slow_choice.release.set()
        assert await starting, window.initialization_error
        window.dictation_service = None
    [service] = built.own
    assert service["transcription_provider"] == provider
    assert service["language"] == language


async def test_a_second_press_before_the_microphone_opens_cancels(built, slow_choice):
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        window.action_toggle_dictation()
        await _until(pilot, slow_choice.entered.is_set)
        starting = window._start_worker
        window.action_toggle_dictation()
        slow_choice.release.set()
        await _until(pilot, lambda: starting.is_finished)
        await pilot.pause()
        assert built.own == []
        assert not window.is_dictating
        assert "stopped" in str(
            window.query_one("#status-container Static", Static).render()
        )
        window.action_toggle_dictation()  # and the next press starts again
        await _until(pilot, lambda: built.own)
        window.dictation_service = None


async def test_a_view_removed_while_its_engine_is_chosen_never_opens_the_microphone(
    built, monkeypatch
):
    """Its controls are gone by then, and looking for them ended the app."""
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        opened: list[bool] = []

        async def removed_meanwhile() -> bool:
            window.dictation_service = SimpleNamespace(
                start_dictation=lambda **_: opened.append(True)
            )
            await window.query("*").remove()
            window._pruning = True
            window._show_status("Dictation service ready", "success")
            return True

        monkeypatch.setattr(window, "_initialize_service", removed_meanwhile)
        await window._start_dictation()
        window._pruning = False
        window.dictation_service = None
    assert opened == []


async def test_leaving_while_the_engine_is_chosen_builds_nothing(built, slow_choice):
    async with _Host().run_test() as pilot:
        window, _select = await _ready(pilot)
        starting = asyncio.ensure_future(window._initialize_service())
        await _until(pilot, slow_choice.entered.is_set)
        window.cleanup()
        slow_choice.release.set()
        assert await starting is False
    assert built.own == []
