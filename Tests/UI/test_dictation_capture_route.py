"""Lab policy changes must reach the actual capture service before Start."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from textual.widgets import Select, Static, Switch

from Tests.private_profile import private_profile_test
from Tests.UI.test_dictation_settings_debounce import _DictationHarness, _mounted_window
from Tests.UI.test_dictation_view_retirement import _Recorder, _until
from tldw_chatbook.Audio import dictation_service_lazy as audio
from tldw_chatbook.UI import Dictation_Window_Improved as ui
from tldw_chatbook.Utils import local_stt_providers


@pytest.fixture
async def routes(monkeypatch):
    """Exercise real lifecycle code with a silent recorder and no network."""
    services, dispatched = [], []

    def build(**request):
        recorder = _Recorder()
        backend = SimpleNamespace(
            create_streaming_transcriber=lambda **kwargs: None,
            transcribe_buffer=lambda **kwargs: dispatched.append(kwargs),
        )
        service = audio.LazyLiveDictationService(
            **request,
            recorder_factory=lambda **kwargs: recorder,
            transcription_service_factory=lambda: backend,
        )
        services.append((service, recorder))
        return service

    monkeypatch.setattr(ui, "LazyLiveDictationService", build)
    monkeypatch.setattr(
        local_stt_providers, "installed_local_providers", lambda: ["faster-whisper"]
    )
    yield services, dispatched
    for service, recorder in services:
        assert not recorder.is_recording
        if service.processing_thread is not None:
            await asyncio.to_thread(service.processing_thread.join, 2)
            assert not service.processing_thread.is_alive()


@private_profile_test
async def test_route_change_retires_remote_and_checks_local_before_restart(
    monkeypatch, routes, request
):
    services, dispatched = routes
    original = audio.get_cli_setting
    monkeypatch.setattr(
        audio,
        "get_cli_setting",
        lambda key, default: True
        if key == "transcription.remote_whisper.enabled"
        else original(key, default),
    )
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        policy = view.query_one("#local-only-switch", Switch)
        provider = view.query_one("#provider-select", Select)
        language = view.query_one("#language-select", Select)
        assert policy.value and not services
        policy.value = False
        await _until(lambda: not view.settings["privacy"]["local_only"])
        assert provider.value == "auto"
        provider.value = "remote-whisper"
        await _until(lambda: view.settings["provider"] == "remote-whisper")
        assert not services
        view.action_toggle_dictation()
        remote, previous = services[0]
        assert previous.is_recording
        assert view._get_privacy_status_text() == "Remote audio"
        remote.transcript_segments = [{"text": "retained words"}]
        remote.on_final_transcript("retained words")
        stale_state = remote.on_state_change
        policy.value = True
        await _until(lambda: view.settings["privacy"]["local_only"])
        stale_state(audio.DictationState.LISTENING)
        assert view.dictation_state == audio.DictationState.IDLE
        assert not previous.is_recording
        assert not view.is_dictating
        assert view.transcript_text == "retained words"
        assert view._get_privacy_status_text() == "Unverified"
        assert provider.value == "auto"
        assert not view.query_one("#privacy-status").has_class("privacy-enabled")
        remote._process_audio_buffer(bytes(32000))
        assert dispatched == []
        language.value = "es"
        provider.value = "faster-whisper"
        await _until(
            lambda: view.settings["language"] == "es"
            and view.settings["provider"] == "faster-whisper"
        )
        assert view._settings_snapshot()["dictation"]["language"] == "es"
        assert view._settings_snapshot()["dictation"]["provider"] == "faster-whisper"
        assert len(services) == 1
        view.action_toggle_dictation()
        local, current = services[-1]
        assert current.is_recording and local.privacy_settings["local_only"]
        assert view._get_privacy_status_text() == "Local audio"
        local._process_audio_buffer(bytes(32000))
        assert [(call["provider"], call["language"]) for call in dispatched] == [
            ("faster-whisper", "es")
        ]
        language.value = "fr"
        await _until(lambda: view.settings["language"] == "fr")
        assert not current.is_recording
        assert not view.is_dictating


@pytest.mark.parametrize(
    "failure", ["language", "provider", "policy", "remote-disabled", "unavailable"]
)
@private_profile_test
async def test_unconfirmed_routes_never_open_the_recorder(
    monkeypatch, routes, failure, request
):
    services, dispatched = routes
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        if failure == "remote-disabled":
            view.query_one("#local-only-switch", Switch).value = False
            await _until(lambda: not view.settings["privacy"]["local_only"])
            view.query_one("#provider-select", Select).value = "remote-whisper"
            await _until(lambda: view.settings["provider"] == "remote-whisper")
        elif failure == "unavailable":
            monkeypatch.setattr(
                local_stt_providers, "installed_local_providers", lambda: []
            )
        else:
            view.query_one("#provider-select", Select).value = "faster-whisper"
            await _until(lambda: view.settings["provider"] == "faster-whisper")
        await pilot.pause()
        assert view._initialize_service()
        service, recorder = services[0]
        if failure == "language":
            service.language = "fr"
        elif failure == "provider":
            service.transcription_provider = "remote-whisper"
        elif failure == "policy":
            service.privacy_settings["local_only"] = False
        view.action_toggle_dictation()
        await pilot.pause()
        assert service._audio_service is None and not recorder.is_recording
        assert not dispatched
        assert not view.is_dictating
        assert view._get_privacy_status_text() == "Unverified"
        assert "Capture blocked" in str(
            view.query_one("#status-container Static", Static).content
        )


@private_profile_test
async def test_late_setup_cannot_open_mic_after_route_edit(
    monkeypatch, routes, request
):
    services, dispatched = routes
    entered = threading.Event()
    release = threading.Event()
    original = audio.LazyLiveDictationService.confirm_capture_route

    def slow_check(service, **kwargs):
        entered.set()
        assert release.wait(60)
        return original(service, **kwargs)

    monkeypatch.setattr(
        audio.LazyLiveDictationService,
        "needs_transcription_setup",
        property(lambda self: True),
    )
    monkeypatch.setattr(
        audio.LazyLiveDictationService, "confirm_capture_route", slow_check
    )
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        try:
            view.action_toggle_dictation()
            assert await asyncio.to_thread(entered.wait, 20)
            assert view._checking_route and not view.is_dictating
            view.query_one("#language-select", Select).value = "es"
            await _until(lambda: view.settings["language"] == "es")
        finally:
            release.set()
        await view.workers.wait_for_complete()
        assert not view._checking_route
        assert services[0][0]._audio_service is None
        assert not dispatched
        view.action_toggle_dictation()
        await view.workers.wait_for_complete()
        assert view.is_dictating
        assert services[-1][0].language == "es"
