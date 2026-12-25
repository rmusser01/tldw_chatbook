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
        lambda key, default: (
            True
            if key == "transcription.remote_whisper.enabled"
            else original(key, default)
        ),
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
            lambda: (
                view.settings["language"] == "es"
                and view.settings["provider"] == "faster-whisper"
            )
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
        assert "Capture blocked" in _status(view)
        reason = {
            "remote-disabled": "Remote Whisper is turned off",
            "unavailable": "No local engine",
        }.get(failure, "does not match these settings")
        assert reason in _status(view)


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


def _status(view) -> str:
    return str(view.query_one("#status-container Static", Static).content)


@private_profile_test
async def test_troubleshooting_during_the_route_check_leaves_start_usable(
    monkeypatch, routes, request
):
    """Apply once discarded the service the check was waiting on, for good."""
    services, _ = routes
    release = threading.Event()
    entered = threading.Event()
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
        start = view.query_one("#dictation-toggle-btn")
        try:
            view.action_toggle_dictation()
            assert await asyncio.to_thread(entered.wait, 20)
            assert start.disabled
            view._on_troubleshooting_complete(True)
            assert not start.disabled and not view._checking_route
        finally:
            release.set()
        await view.workers.wait_for_complete()
        assert not view.is_dictating and services[0][0]._audio_service is None
        view.action_toggle_dictation()
        await view.workers.wait_for_complete()
        assert view.is_dictating


@private_profile_test
async def test_troubleshooting_keeps_the_visible_selection(
    monkeypatch, routes, request
):
    """A saved obsolete engine must not come back behind the controls."""
    original = ui.get_cli_setting
    monkeypatch.setattr(
        ui,
        "get_cli_setting",
        lambda key, default=None: (
            "openai-whisper" if key == "dictation.provider" else original(key, default)
        ),
    )
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        assert view.settings["provider"] == "auto"
        view._on_troubleshooting_complete(True)
        await pilot.pause()
        view.action_toggle_dictation()
        assert view.is_dictating, _status(view)


@private_profile_test
async def test_a_failed_microphone_is_not_blamed_on_the_engine_next_time(
    monkeypatch, routes, request
):
    services, _ = routes
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        monkeypatch.setattr(_Recorder, "start_recording", lambda self, callback: False)
        for _ in range(2):
            view.action_toggle_dictation()
            await pilot.pause()
            assert "Failed to start dictation" in _status(view)
            assert "check your microphone" in _status(view)
            assert not view.is_dictating
        assert len(services) == 2


@private_profile_test
async def test_restart_says_it_replaces_the_transcript(routes, request):
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        view._show_requested_route()
        await pilot.pause()
        assert "replaces this transcript" not in _status(view)
        view.transcript_text = "first paragraph"
        view.query_one("#language-select", Select).value = "es"
        await _until(lambda: view.settings["language"] == "es")
        await pilot.pause()
        assert "replaces this transcript" in _status(view)
        status = view.query_one("#status-container Static", Static)
        assert status.region.height <= 2


def _default_service(monkeypatch, installed, **request):
    """A service on the default backend, with that backend replaced."""
    monkeypatch.setattr(
        local_stt_providers, "installed_local_providers", lambda: installed
    )
    sent = []
    service = audio.LazyLiveDictationService(
        recorder_factory=lambda **kwargs: _Recorder(), **request
    )
    service._transcription_service = SimpleNamespace(
        create_streaming_transcriber=lambda **kwargs: None,
        transcribe_buffer=lambda **kwargs: sent.append(kwargs),
    )
    return service, sent


@pytest.mark.parametrize(
    "installed, language, expected",
    [
        (("parakeet-onnx",), "en", None),
        (("parakeet-onnx", "faster-whisper"), "en", "faster-whisper"),
        (("parakeet-mlx", "faster-whisper"), "en", "parakeet-mlx"),
        (("parakeet-mlx", "faster-whisper"), "es", "faster-whisper"),
        (("parakeet-mlx",), "es", "parakeet-mlx"),
        # A 7B download that ignores the language is no better for Spanish.
        (("parakeet-mlx", "qwen2audio"), "es", "parakeet-mlx"),
    ],
)
@pytest.mark.bootstrap_profile
def test_auto_picks_an_engine_that_can_serve_live_dictation(
    monkeypatch, installed, language, expected
):
    """Parakeet ONNX needs an executor Lab dictation does not own."""
    service, _ = _default_service(
        monkeypatch, installed, transcription_provider="auto", language=language
    )
    assert (
        service.confirm_capture_route(
            provider="auto", language=language, local_only=True
        )
        == expected
    )


@pytest.mark.bootstrap_profile
def test_remote_request_uses_the_confirmed_language_and_remote_model(monkeypatch):
    """File-ingestion defaults must not replace what the screen promised."""
    original = audio.get_cli_setting
    values = {
        "transcription.remote_whisper.enabled": True,
        "transcription.remote_whisper.model": "whisper-1",
        "transcription.default_model": "base",
        "transcription.default_source_language": "en",
    }
    monkeypatch.setattr(
        audio,
        "get_cli_setting",
        lambda key, default=None: values.get(key, original(key, default)),
    )
    service, sent = _default_service(
        monkeypatch, (), transcription_provider="remote-whisper", language="es"
    )
    service.update_privacy_settings({"local_only": False}, persist=False)
    assert (
        service.confirm_capture_route(
            provider="remote-whisper", language="es", local_only=False
        )
        == "remote-whisper"
    )
    service._process_audio_buffer(bytes(3200))
    (call,) = sent
    assert (call["model"], call["language"], call["source_lang"]) == (
        "whisper-1",
        "es",
        "es",
    )


@pytest.mark.bootstrap_profile
async def test_ctrl_p_reaches_the_app_unless_dictation_can_pause():
    """The footer promises Ctrl+P opens the palette on this page too."""

    class PaletteApp(_DictationHarness):
        # As in TldwCli: an ordinary app binding, not Textual's priority one.
        COMMAND_PALETTE_BINDING = "f12"
        BINDINGS = [("ctrl+p", "command_palette", "Palette")]

    async with PaletteApp().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        app, opened, paused = pilot.app, [], []
        app.action_command_palette = lambda: opened.append(True)
        view.action_pause_dictation = lambda: paused.append(True)
        view.query_one("#transcript-display").focus()
        await pilot.press("ctrl+p")
        assert (opened, paused) == ([True], [])
        view.is_dictating = True
        await pilot.press("ctrl+p")
        assert (opened, paused) == ([True], [True])
        view.is_dictating = False


@pytest.mark.bootstrap_profile
async def test_leaving_during_the_route_check_neither_records_nor_crashes(
    monkeypatch, routes
):
    """The check finishes after its page is gone; it must touch nothing."""
    services, _ = routes
    entered, release = threading.Event(), threading.Event()

    def confirm(self, **kwargs):
        entered.set()
        release.wait(5)
        return "faster-whisper"

    monkeypatch.setattr(
        audio.LazyLiveDictationService, "confirm_capture_route", confirm
    )
    monkeypatch.setattr(
        audio.LazyLiveDictationService, "needs_transcription_setup", True
    )
    app = _DictationHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        view.action_toggle_dictation()
        await _until(entered.is_set)
        await view.query("*").remove()
        release.set()
        await app.workers.wait_for_complete()
        assert not view.is_dictating
        assert not any(recorder.is_recording for _, recorder in services)


@pytest.mark.bootstrap_profile
async def test_status_text_from_an_engine_is_shown_literally():
    """A server error such as `[/v1/audio]` is not markup."""
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        for level in ("error", "success", "info"):
            view._show_status("404 at [/v1/audio]", level)
            await pilot.pause()
            assert _status(view) == "404 at [/v1/audio]"


def _loud(value: int = 9000) -> bytes:
    return value.to_bytes(2, "little", signed=True) * 320


@private_profile_test
async def test_pause_ignores_the_microphone_until_resume(routes, request):
    """Pause once changed only the label: speech kept being transcribed."""
    services, dispatched = routes
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        view.query_one("#provider-select", Select).value = "faster-whisper"
        await _until(lambda: view.settings["provider"] == "faster-whisper")
        view.action_toggle_dictation()
        ((service, recorder),) = services
        recorder.callback(_loud())
        before = service.captured_bytes
        assert before and service.get_audio_level() > 0

        view.action_pause_dictation()
        await _until(lambda: "Paused" in _status(view))
        recorder.callback(_loud(9001))
        assert service.captured_bytes == before
        assert service.get_audio_level() == 0

        view.action_pause_dictation()
        await _until(lambda: "Listening" in _status(view))
        recorder.callback(_loud(9002))
        assert service.captured_bytes == 2 * before

        # Stop from Pause: a recorder may flush its tail while it closes.
        view.action_pause_dictation()
        stop = recorder.stop_recording

        def flushing_stop():
            recorder.callback(_loud(9003))
            return stop()

        recorder.stop_recording = flushing_stop
        await _until(lambda: service.processing_queue.empty())
        view.action_toggle_dictation()
        assert not recorder.is_recording and not view.is_dictating
        heard = b"".join(call["audio_data"] for call in dispatched)
        assert _loud() in heard and _loud(9002) in heard
        assert _loud(9001) not in heard and _loud(9003) not in heard

        # The next recording must not inherit the pause.
        view.action_toggle_dictation()
        service, recorder = services[-1]
        recorder.callback(_loud())
        assert service.captured_bytes
        view.action_toggle_dictation()


@private_profile_test
async def test_a_failed_segment_leaves_pause_and_stop_working(routes, request):
    """One failure once left the microphone open after Stop, transcript lost."""
    services, dispatched = routes
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        view.query_one("#provider-select", Select).value = "faster-whisper"
        await _until(lambda: view.settings["provider"] == "faster-whisper")
        view.action_toggle_dictation()
        ((service, recorder),) = services
        await _until(lambda: view.is_dictating)
        service.transcript_segments.append({"text": "kept words"})

        def broken(**kwargs):
            raise RuntimeError(
                "segment failed (url: /v1/audio?key=SECRET http://me:SECRET@host/x)\n"
                + "<p>page</p>" * 200
            )

        service._transcription_service.transcribe_buffer = broken

        def fail():
            service._process_audio_buffer(_loud())

        fail()
        await _until(lambda: "segment failed" in _status(view))
        assert _status(view).startswith("Listening")  # The route stays visible.
        assert "SECRET" not in _status(view) and "page" not in _status(view)
        status = view.query_one("#status-container Static", Static)
        await _until(lambda: 0 < status.region.height <= 4)
        before = service.captured_bytes
        view.action_pause_dictation()
        await _until(lambda: "Paused" in _status(view))
        recorder.callback(_loud(9001))
        assert service.captured_bytes == before

        fail()  # A segment from before the pause can still fail during it.
        await _until(lambda: "segment failed" in _status(view))
        assert _status(view).startswith("Paused")
        view.action_pause_dictation()
        await _until(lambda: "Listening" in _status(view))
        recorder.callback(_loud(9002))
        assert service.captured_bytes > before

        # The words after the last pause fail while Stop waits for them.
        view.action_toggle_dictation()
        assert not recorder.is_recording and not view.is_dictating
        assert "kept words" in view.transcript_text
        assert service.state == audio.DictationState.IDLE
        await pilot.pause()
        assert "last speech was not transcribed: segment failed" in _status(view)
        assert "Start replaces this transcript" in _status(view)
        assert "SECRET" not in _status(view)


@private_profile_test
async def test_stop_reports_errors_the_window_had_not_shown(routes, request):
    """Stop retires queued callbacks, so it must say what they would have said."""
    services, _ = routes
    async with _DictationHarness().run_test(size=(80, 24)) as pilot:
        view = await _mounted_window(pilot)
        view.query_one("#provider-select", Select).value = "faster-whisper"
        await _until(lambda: view.settings["provider"] == "faster-whisper")

        def broken(**kwargs):
            raise RuntimeError("segment failed")

        async def begin():
            view.action_toggle_dictation()
            service, recorder = services[-1]
            await _until(lambda: view.is_dictating)
            service._transcription_service.transcribe_buffer = broken
            return service, recorder

        # Failed on the processing thread, but the UI has not caught up yet.
        service, _ = await begin()
        late = threading.Thread(target=service._process_audio_buffer, args=(_loud(),))
        late.start()
        late.join()
        view.action_toggle_dictation()
        await pilot.pause()
        assert "segment failed" in _status(view)

        # The next recording starts clean, and Troubleshoot keeps the message.
        _, recorder = await begin()
        await pilot.pause()
        assert "segment failed" not in _status(view)
        recorder.callback(_loud())
        view._on_troubleshooting_complete(True)
        await pilot.pause()
        assert "Audio settings updated" in _status(view)
        assert "segment failed" in _status(view)
        # Said once: a later visit did not stop anything.
        view._on_troubleshooting_complete(True)
        await pilot.pause()
        assert _status(view) == "Audio settings updated."

        # A recording that loses nothing must not inherit the last failure.
        service, recorder = await begin()
        service._transcription_service.transcribe_buffer = lambda **kwargs: None
        recorder.callback(_loud())
        view.action_toggle_dictation()
        await pilot.pause()
        assert "not transcribed" not in _status(view)

        # Too slow: Stop gives up, then the engine fails after all.
        service, recorder = await begin()
        gate = threading.Event()

        def slow(**kwargs):
            gate.wait(20)
            raise RuntimeError("late failure")

        service._transcription_service.transcribe_buffer = slow
        service.stop_join_timeout_seconds = 0.3
        recorder.callback(_loud())
        try:
            view.action_toggle_dictation()
            await pilot.pause()
            assert "last words are missing" in _status(view)
        finally:
            gate.set()
        await asyncio.to_thread(service.processing_thread.join, 5)
        # A late failure must not leave a stopped service in its error state.
        assert service.state == audio.DictationState.IDLE


@pytest.mark.parametrize(
    "message, shown",
    [
        ("Server said no.", "Server said no"),
        ("refused http://host/KEY now", "refused … now"),
        ("refused http://me:KEY@host/v1?key=KEY", "refused …"),
        ("bad header api_key=KEY", "bad header …"),
        ("failed\n<p>page</p>", "failed"),
        ("/models/whisper.bin", "no reason given"),
        ("", "no reason given"),
        pytest.param("word " * 40, ("word " * 40)[:79] + "…", id="long"),
        # An unbroken line froze the UI thread, with the microphone open.
        pytest.param("x" * 200_000, "x" * 79 + "…", id="unbroken"),
    ],
)
@pytest.mark.bootstrap_profile
def test_an_engine_error_is_shown_short_and_without_addresses(message, shown):
    assert ui._short_reason(RuntimeError(message)) == shown


@pytest.mark.bootstrap_profile
def test_a_blocked_route_says_the_last_recording_is_still_finishing(monkeypatch):
    service, _ = _default_service(monkeypatch, ["faster-whisper"], language="en")
    release = threading.Event()
    service.processing_thread = threading.Thread(target=release.wait)
    service.processing_thread.start()
    try:
        assert not service.confirm_capture_route(
            provider="auto", language="en", local_only=True
        )
        assert "still being transcribed" in service.route_block_reason
    finally:
        release.set()
        service.processing_thread.join()


@pytest.mark.bootstrap_profile
def test_canary_is_told_not_to_translate_dictation(monkeypatch):
    """`transcription.default_target_language` is meant for file ingestion."""
    service, sent = _default_service(
        monkeypatch, ["canary"], transcription_provider="canary", language="es"
    )
    assert service.confirm_capture_route(
        provider="canary", language="es", local_only=True
    )
    service._process_audio_buffer(bytes(3200))
    (call,) = sent
    assert (call["source_lang"], call["target_lang"]) == ("es", "es")


@private_profile_test
async def test_remote_status_names_the_host_but_no_url_secrets(monkeypatch, request):
    original = ui.get_cli_setting
    remote = {"api_endpoint": "https://user:pw@stt.example.com/v1/SECRET?key=SECRET"}
    monkeypatch.setattr(
        ui,
        "get_cli_setting",
        lambda key, default=None: (
            remote if key == "transcription.remote_whisper" else original(key, default)
        ),
    )
    async with _DictationHarness().run_test(size=(120, 40)) as pilot:
        view = await _mounted_window(pilot)
        view.query_one("#local-only-switch", Switch).value = False
        await _until(lambda: not view.settings["privacy"]["local_only"])
        view.query_one("#provider-select", Select).value = "remote-whisper"
        await _until(lambda: "sends audio to stt.example.com" in _status(view))
        assert "SECRET" not in _status(view) and "pw" not in _status(view)
