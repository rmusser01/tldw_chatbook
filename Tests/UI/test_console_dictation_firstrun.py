"""The first dictation on a fresh machine, and what it is allowed to say.

A live capture reported "Dictation failed: No audio was captured from the
microphone." after delivering 81 chunks / 51,840 bytes at peak amplitude 188.
The microphone was the only part of the stack that worked: `transcribe_buffer`
had spent 155s downloading a 1.4 GB model, the user let go, the service's
thread join expired, and an empty transcript came back looking exactly like a
dead microphone.

This module covers the two halves of that: the model is now loaded during
`preparing` (with the UI saying so), and an empty transcript is attributed to
the component that actually produced nothing.

Fakes only -- nothing here loads a model, downloads anything, or opens a device.
(The real download path inside a running app is
`Tests/Chat/test_console_voice_warmup_in_app.py`.)
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from textual.app import App
from textual.content import Content
from textual.widgets import Button, Static

from rich.cells import cell_len

from Tests.UI.hands_free_consent_support import accept_hands_free_consent
from Tests.UI.test_console_dictation import (
    _mounted_console,
    _ready_host,
    _wait_for_mic_label,
)
from Tests.UI.test_console_dictation_streaming import _patch_availability
from Tests.UI.test_console_native_chat_flow import _sync_console_control_bar_now
from tldw_chatbook.Chat import console_voice_input as voice_module
from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import ConsoleTTSDestination
from tldw_chatbook.UI.Console_Modules import dictation as dictation_module
from tldw_chatbook.UI.Console_Modules import hands_free as hands_free_module
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

#: These tests mount the real ChatScreen (Tests/conftest.py keeps the
#: collection-time profile for them; the per-test redirect fails admission).
pytestmark = pytest.mark.bootstrap_profile


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class _Transcriber:
    """Stands in for `TranscriptionService`, recording every warm-up."""

    def __init__(self, *, error: Exception | None = None, gate=None) -> None:
        self.buffer_calls: list[dict] = []
        self.entered = threading.Event()
        self._error = error
        self._gate = gate

    def transcribe_buffer(
        self,
        audio_data,
        sample_rate,
        channels=1,
        sample_width=2,
        provider=None,
        model=None,
        language=None,
        **kwargs,
    ):
        self.buffer_calls.append({"provider": provider, "model": model})
        self.entered.set()
        if self._gate is not None:
            self._gate.wait(timeout=10)
        if self._error is not None:
            raise self._error
        return {"text": ""}


class _WarmableDictationService:
    """`LazyLiveDictationService`-shaped fake, warm-up property included.

    `transcription_service` is a real property on the class because that is
    what the controller checks before warming anything.
    """

    def __init__(
        self,
        *,
        transcriber: _Transcriber | None = None,
        stop_result=None,
        build_error: Exception | None = None,
    ) -> None:
        self.transcriber = transcriber or _Transcriber()
        self.stop_result = stop_result
        self.build_error = build_error
        self.calls: list[str] = []
        self.on_partial = None
        self.on_final = None
        self.on_error = None
        self.release_calls = 0
        self._audio_service = SimpleNamespace(stop_recording=self._record_release)

    def _record_release(self) -> None:
        self.release_calls += 1

    @property
    def transcription_service(self):
        # `LazyLiveDictationService` raises `TranscriptionInitializationError`
        # from this property when the models are genuinely absent.
        if self.build_error is not None:
            raise self.build_error
        return self.transcriber

    def start_dictation(
        self,
        *,
        on_partial_transcript,
        on_final_transcript,
        on_state_change,
        on_error,
        on_segment_transcribing=None,
        on_speech_resumed=None,
        on_segment_no_final=None,
        save_audio: bool = False,
    ) -> bool:
        self.calls.append("start_dictation")
        self.on_partial = on_partial_transcript
        self.on_final = on_final_transcript
        self.on_error = on_error
        self.on_segment_transcribing = on_segment_transcribing
        self.on_speech_resumed = on_speech_resumed
        self.on_segment_no_final = on_segment_no_final
        return True

    def stop_dictation(self):
        self.calls.append("stop_dictation")
        return self.stop_result

    def emit_final(self, text: str) -> None:
        assert self.on_final is not None, "start_dictation() has not run yet"
        self.on_final(text)


def _stop_result(*, captured_bytes: int, transcription_complete: bool = True):
    """A `DictationResult`-shaped report from a finished capture."""
    return SimpleNamespace(
        transcript="",
        segments=[],
        duration=1.0,
        captured_bytes=captured_bytes,
        transcription_complete=transcription_complete,
    )


def _painted(widget) -> str:
    """Return the text the widget actually paints on its first (only) row.

    Not `str(widget.renderable)`: that is the pre-truncation string, and a chip
    is 42 cells wide and one row high. Asserting on `renderable` passed happily
    while the visible line ended mid-sentence on "…(first run may" -- the third
    time on this branch a test has believed `renderable` over the terminal.
    """
    return widget.render_line(0).text.rstrip()


def _session(service) -> dictation_module.ConsoleStreamingDictationSession:
    """A real streaming session (and real controller) over a fake service."""
    return dictation_module.ConsoleStreamingDictationSession(
        on_event=lambda _session, _event: None,
        service_factory=lambda **_kwargs: service,
    )


def _install_session(monkeypatch, service) -> list:
    """Patch the screen's factory so real session + real controller are used."""
    sessions: list = []

    def factory(self):
        session = dictation_module.ConsoleStreamingDictationSession(
            on_event=self._emit_console_dictation_event,
            service_factory=lambda **_kwargs: service,
        )
        sessions.append(session)
        return session

    monkeypatch.setattr(
        dictation_module.ConsoleDictationController,
        "_create_console_dictation_session",
        factory,
    )
    return sessions


@pytest.fixture(autouse=True)
def _forget_warmed_models():
    """Every test starts as if no model had ever been warmed in this process."""
    voice_module.reset_model_warmup_state()
    yield
    voice_module.reset_model_warmup_state()


def test_cancel_during_first_controller_construction_prevents_capture(monkeypatch):
    _patch_availability(monkeypatch)
    monkeypatch.setattr(voice_module, "warm_before_capture_enabled", lambda: False)
    service = _WarmableDictationService()
    session = _session(service)
    session_lock = session._lock
    controller_type = voice_module.ConsoleVoiceInputController
    original_init, original_start = controller_type.__init__, controller_type.start
    constructing = threading.Event()
    release_constructor = threading.Event()
    cancel_reached_controller = threading.Event()
    cancel_returned = threading.Event()
    controllers = []
    start_failures = []

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread() is canceller:
                cancel_reached_controller.set()
            return session_lock.__enter__()

        def __exit__(self, *args):
            return session_lock.__exit__(*args)

    def construct(controller, **kwargs):
        original_init(controller, **kwargs)
        controllers.append(controller)
        if len(controllers) == 1:
            constructing.set()
            assert release_constructor.wait(5)
        else:
            # Before the fix Cancel could enter a second constructor directly.
            cancel_reached_controller.set()

    def start_after_cancel(controller, **kwargs):
        assert cancel_returned.wait(5)
        return original_start(controller, **kwargs)

    def start():
        try:
            session.start()
        except RuntimeError as error:
            start_failures.append(str(error))

    def cancel():
        session.discard()
        cancel_returned.set()

    starter = threading.Thread(target=start, daemon=True)
    canceller = threading.Thread(target=cancel, daemon=True)
    monkeypatch.setattr(session, "_lock", ObservedLock())
    monkeypatch.setattr(controller_type, "__init__", construct)
    monkeypatch.setattr(controller_type, "start", start_after_cancel)

    starter.start()
    try:
        assert constructing.wait(5)
        canceller.start()
        assert cancel_reached_controller.wait(5)
        release_constructor.set()
        assert cancel_returned.wait(5)
        starter.join(5)
        assert not starter.is_alive()
        assert "start_dictation" not in service.calls
        assert len(controllers) == 1
        assert start_failures == ["Microphone dictation could not be started."]
    finally:
        release_constructor.set()
        cancel_returned.set()
        starter.join(5)
        if canceller.ident is not None:
            canceller.join(5)
        if not starter.is_alive() and not canceller.is_alive():
            for controller in controllers:
                controller.abandon()


# --------------------------------------------------------------------------
# Fix 2: three empty-transcript causes, three different sentences
# --------------------------------------------------------------------------


def test_no_bytes_captured_is_reported_as_a_microphone_problem(monkeypatch):
    """The only case where blaming the microphone is correct."""
    _patch_availability(monkeypatch)
    service = _WarmableDictationService(
        stop_result=_stop_result(captured_bytes=0),
    )
    session = _session(service)

    session.start()
    with pytest.raises(RuntimeError) as excinfo:
        session.stop_and_transcribe()

    assert str(excinfo.value) == voice_module.NO_CAPTURE_MESSAGE


def test_bytes_captured_but_no_text_is_reported_as_no_speech(monkeypatch):
    """Identical event stream to the case above -- only the byte count differs.

    That is the point: the transcript alone cannot tell these apart, which is
    why the recorder's own byte count has to be consulted.
    """
    _patch_availability(monkeypatch)
    service = _WarmableDictationService(
        stop_result=_stop_result(captured_bytes=51_840),
    )
    session = _session(service)

    session.start()
    with pytest.raises(RuntimeError) as excinfo:
        session.stop_and_transcribe()

    assert str(excinfo.value) == voice_module.NO_SPEECH_MESSAGE
    assert "microphone" not in str(excinfo.value).lower()


def test_an_unfinished_transcription_never_claims_the_microphone_was_silent(
    monkeypatch,
):
    """The exact live-capture failure, end to end at the session boundary."""
    _patch_availability(monkeypatch)
    service = _WarmableDictationService(
        stop_result=_stop_result(captured_bytes=51_840, transcription_complete=False),
    )
    session = _session(service)

    session.start()
    with pytest.raises(RuntimeError) as excinfo:
        session.stop_and_transcribe()

    message = str(excinfo.value)
    assert voice_module.TRANSCRIPTION_INCOMPLETE_REASON in message
    assert voice_module.TRANSCRIPTION_INCOMPLETE_REMEDY in message
    assert "microphone" not in message.lower()
    assert message != voice_module.NO_CAPTURE_MESSAGE
    assert message != voice_module.NO_SPEECH_MESSAGE


def test_the_three_empty_capture_messages_are_all_different(monkeypatch):
    """A regression that collapses any two of them back together must fail."""
    _patch_availability(monkeypatch)
    messages = []
    for stop_result in (
        _stop_result(captured_bytes=0),
        _stop_result(captured_bytes=51_840),
        _stop_result(captured_bytes=51_840, transcription_complete=False),
    ):
        session = _session(_WarmableDictationService(stop_result=stop_result))
        session.start()
        with pytest.raises(RuntimeError) as excinfo:
            session.stop_and_transcribe()
        messages.append(str(excinfo.value))
        # One preparation at a time (da28a28595): the next session's press is
        # refused until this one's daemon releases admission (TASK-33621.197).
        assert session._controller._model_preparation.done.wait(3)

    assert len(set(messages)) == 3


def test_an_unfinished_transcription_still_returns_whatever_did_land(monkeypatch):
    """Partial results beat an error: the user keeps the words they got."""
    _patch_availability(monkeypatch)
    service = _WarmableDictationService(
        stop_result=_stop_result(captured_bytes=51_840, transcription_complete=False),
    )
    session = _session(service)

    session.start()
    service.emit_final("the part that made it")

    assert session.stop_and_transcribe() == "the part that made it"


def test_a_service_reporting_nothing_falls_back_to_the_recognizer_flag(monkeypatch):
    """Older/fake services report no byte count; behaviour must not regress."""
    _patch_availability(monkeypatch)

    silent = _session(_WarmableDictationService(stop_result=None))
    silent.start()
    with pytest.raises(RuntimeError) as silent_error:
        silent.stop_and_transcribe()
    # One preparation at a time (da28a28595): the next session's press is
    # refused until this one's daemon releases admission (TASK-33621.197).
    assert silent._controller._model_preparation.done.wait(3)

    heard = _WarmableDictationService(stop_result=None)
    heard_session = _session(heard)
    heard_session.start()
    heard.emit_final("   ")  # proves the recognizer ran; text is empty
    with pytest.raises(RuntimeError) as heard_error:
        heard_session.stop_and_transcribe()

    assert str(silent_error.value) == voice_module.NO_CAPTURE_MESSAGE
    assert str(heard_error.value) == voice_module.NO_SPEECH_MESSAGE


# --------------------------------------------------------------------------
# Fix 1: the model is prepared in `preparing`, visibly
# --------------------------------------------------------------------------


def test_the_model_is_warmed_before_capture_starts_at_the_session_boundary(
    monkeypatch,
):
    _patch_availability(monkeypatch)
    service = _WarmableDictationService()

    _session(service).start()

    assert service.transcriber.buffer_calls, "the model was never warmed"
    assert service.calls == ["start_dictation"]


def test_retired_session_keeps_preparation_in_maintenance(monkeypatch):
    _patch_availability(monkeypatch)
    gate = threading.Event()
    service = _WarmableDictationService(transcriber=_Transcriber(gate=gate))
    session = _session(service)
    errors = []

    def start():
        try:
            session.start()
        except RuntimeError as error:
            errors.append(type(error).__name__)

    worker = threading.Thread(target=start, daemon=True)
    worker.start()
    try:
        assert service.transcriber.entered.wait(5)
        session.discard()
        worker.join(2)
        assert not worker.is_alive(), "logical Cancel joined native preparation"
        assert not session.maintenance_ready
        newer_service = _WarmableDictationService()
        with pytest.raises(RuntimeError, match="still finishing"):
            _session(newer_service).start()
        assert newer_service.transcriber.buffer_calls == []
    finally:
        gate.set()
        assert session._controller._model_preparation.done.wait(3)
    assert session.maintenance_ready
    assert service.calls == []
    assert errors == ["RuntimeError"]


async def _wait_for_painted(chip, pilot, expected: str, timeout: float = 4.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and expected not in _painted(chip):
        await pilot.pause(0.01)
    return _painted(chip)


@pytest.mark.asyncio
async def test_screen_teardown_retains_preparation_without_joining(monkeypatch):
    gate = threading.Event()
    service = _WarmableDictationService(transcriber=_Transcriber(gate=gate))
    _patch_availability(monkeypatch)
    sessions = _install_session(monkeypatch, service)
    _, host = _ready_host()
    try:
        async with host.run_test(size=(140, 42)) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)
            await pilot.click("#console-dictation")
            await _wait_for_painted(chip, pilot, "speech model")
            assert service.transcriber.entered.is_set()
            old = sessions[-1]
            await console._dictation.teardown()
            assert not gate.is_set()
            assert not old.maintenance_ready
            replacement_service = _WarmableDictationService()
            with pytest.raises(RuntimeError, match="still finishing"):
                _session(replacement_service).start()
            assert replacement_service.transcriber.buffer_calls == []
            assert service.calls == []
        assert not old.maintenance_ready, "screen exit joined or forgot native work"
    finally:
        gate.set()
        if sessions:
            assert sessions[-1]._controller._model_preparation.done.wait(3)


@pytest.mark.asyncio
async def test_a_slow_first_run_shows_the_preparing_message_not_a_frozen_button(
    monkeypatch,
):
    """Minutes of nothing is a hang; minutes with an explanation is a download."""
    gate = threading.Event()
    transcriber = _Transcriber(gate=gate)
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    app, host = _ready_host()
    notify = Mock()
    app.notify = notify

    try:
        async with host.run_test(size=(140, 42)) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)

            await pilot.click("#console-dictation")
            # TASK-33621.191: the chip settles on "Loading speech model…". The
            # first poll of a quiet load repaints the first-run copy with it
            # (da28a28595), and the User Guide documents that copy for current
            # adapters (console/attachments-images-voice.md, "First run"); the
            # first-run explanation rides in the toast checked below. Waiting
            # for any "speech model" text read the chip inside that ~50 ms.
            painted = await _wait_for_painted(
                chip, pilot, voice_module.WARMUP_MESSAGE
            )

            # The warm-up is provably still blocked...
            assert transcriber.entered.is_set()
            assert service.calls == [], "capture opened before the model was ready"
            # ...and the user is being told why, in text that actually paints.
            assert painted == f"◐ {voice_module.WARMUP_MESSAGE}"
            # Not cut off mid-sentence: the painted line ends where the string
            # ends, and the chip is one row so there is no second line.
            assert painted.endswith("…")
            assert _painted(chip) == painted

            # The duration warning is too long for a 42-cell chip, so it must
            # reach the user somewhere else.
            details = [
                str(call.args[0])
                for call in notify.call_args_list
                if "minutes" in str(call.args[0])
            ]
            assert len(details) == 1
            assert "recorded" in details[0]

            # The button is pressable, so the download is escapable, and
            # TASK-33626.1 labels it with what a press does.
            mic = composer.query_one("#console-dictation", Button)
            assert str(mic.label) == "Cancel"
            assert mic.disabled is False
            assert "cancel" in str(mic.tooltip).lower()

            gate.set()
            await _wait_for_mic_label(composer, pilot, "Dictating")
            assert service.calls == ["start_dictation"]
    finally:
        gate.set()


@pytest.mark.asyncio
async def test_an_unrelated_ui_refresh_cannot_wipe_the_preparing_message(monkeypatch):
    """Every control-bar refresh calls `sync_dictation_state("starting")`.

    Changing a provider, collapsing a rail, most action-state refreshes: any of
    them used to rewrite the chip back to "◐ Preparing microphone…" in the
    middle of the multi-minute window this message exists for -- and that
    replacement is also false, since nothing is preparing a microphone.
    """
    gate = threading.Event()
    transcriber = _Transcriber(gate=gate)
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    _, host = _ready_host()

    try:
        async with host.run_test(size=(140, 42)) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)

            await pilot.click("#console-dictation")
            # TASK-33621.191: snapshot the settled copy, not the first-run copy
            # the warm-up's own first poll replaces (~50 ms, da28a28595);
            # otherwise that scheduled repaint, not the refresh, changes it.
            before = await _wait_for_painted(
                chip, pilot, voice_module.WARMUP_MESSAGE
            )
            assert before == f"◐ {voice_module.WARMUP_MESSAGE}"

            await _sync_console_control_bar_now(console)
            await pilot.pause()

            assert _painted(chip) == before
            assert "microphone" not in _painted(chip).lower()
            assert service.calls == [], "the warm-up finished too early to test this"

            gate.set()
            await _wait_for_mic_label(composer, pilot, "Dictating")
            # And once recording really starts, the stale notice is gone.
            assert "speech model" not in _painted(chip)
    finally:
        gate.set()


@pytest.mark.asyncio
async def test_cancelling_a_long_first_run_returns_to_idle_without_an_error(
    monkeypatch,
):
    """A user who gets bored of a download needs a way out that is not quitting."""
    gate = threading.Event()
    transcriber = _Transcriber(gate=gate)
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    app, host = _ready_host()
    notify = Mock()
    app.notify = notify

    try:
        async with host.run_test(size=(140, 42)) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)
            composer.load_draft("keep this draft")

            await pilot.click("#console-dictation")
            await _wait_for_painted(chip, pilot, "speech model")
            assert transcriber.entered.is_set()

            # Pressing the mic again while it is preparing cancels. Textual's
            # Button swallows a click while its own `-active` effect class is
            # still set (0.2s), so let that clear or the press silently does
            # nothing while `pilot.click` still reports success.
            await pilot.pause(0.5)
            assert await pilot.click("#console-dictation")
            await _wait_for_mic_label(composer, pilot, "Dictate")

            assert console._console_dictation_state == "idle"
            assert console._console_dictation_session is None
            assert _painted(chip) == ""
            assert composer.draft_text() == "keep this draft"

            # A deliberate cancel is not a failure.
            errors = [
                call
                for call in notify.call_args_list
                if call.kwargs.get("severity") == "error"
            ]
            assert errors == []
            assert any(
                "cancel" in str(call.args[0]).lower() for call in notify.call_args_list
            )
            assert any(
                "background" in str(call.args[0]).lower()
                and "quit" in str(call.args[0]).lower()
                for call in notify.call_args_list
            ), "Cancel must disclose retained preparation and how to end it"

            # Releasing the model load afterwards must not resurrect anything.
            gate.set()
            for _ in range(10):
                await pilot.pause(0.02)
            assert console._console_dictation_state == "idle"
            assert [
                call
                for call in notify.call_args_list
                if call.kwargs.get("severity") == "error"
            ] == []
    finally:
        gate.set()


#: The raw error a real first run produced (TASK-33621.21): parakeet-mlx hid a
#: failed fetch behind a local-path fallback.
_RAW_LOAD_ERROR = (
    "Failed to load model: [Errno 2] No such file or directory: "
    "'mlx-community/parakeet-tdt-0.6b-v2/config.json'"
)


def _assert_plain_failure_toast(text: str) -> None:
    lowered = text.lower()
    assert lowered.startswith("dictation failed:")
    assert "speech model" in lowered
    assert "try again" in lowered
    assert "errno" not in lowered
    assert "config.json" not in lowered
    assert "/" not in text, text
    assert "may be slow" not in lowered
    assert "microphone" not in lowered
    # The Hands-free entry shows this same toast: it names no one button.
    assert "press dictate" not in lowered
    assert "settings ▸ speech & tts" in lowered


async def _wait_for_notices(notify, pilot, count: int, timeout: float = 4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        errors = [
            call
            for call in notify.call_args_list
            if call.kwargs.get("severity") == "error"
        ]
        if len(errors) >= count:
            return errors
        await pilot.pause(0.01)
    return [
        call for call in notify.call_args_list if call.kwargs.get("severity") == "error"
    ]


@pytest.mark.asyncio
async def test_a_failed_model_load_ends_preparing_with_one_plain_error(monkeypatch):
    """TASK-33621.21: the live run said "may be slow", then hung forever.

    A load that fails ends `starting` at once with one plain error naming the
    speech model and the retry, no capture is opened, the chip clears and the
    mic reads Dictate again. Pressing it again (the retry) behaves the same.
    """
    transcriber = _Transcriber(error=RuntimeError(_RAW_LOAD_ERROR))
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    app, host = _ready_host()
    notify = Mock()
    app.notify = notify

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        chip = composer.query_one("#console-voice-status", Static)
        composer.load_draft("keep this draft")

        for press in (1, 2):
            if press == 2:
                await pilot.pause(0.5)  # let Button's 0.2 s -active class clear
            assert await pilot.click("#console-dictation")
            errors = await _wait_for_notices(notify, pilot, press)
            await _wait_for_mic_label(composer, pilot, "Dictate")

            assert len(errors) == press, notify.call_args_list
            _assert_plain_failure_toast(str(errors[-1].args[0]))
            assert service.calls == [], "capture opened after a failed model load"
            assert console._console_dictation_state == "idle"
            assert _painted(chip) == ""
            assert len(transcriber.buffer_calls) == press

        assert str(errors[0].args[0]) == str(errors[1].args[0])
        # Live at 80x24, a fast failure landed while the first-run detail
        # toast was still up; the two do not fit in 24 rows, so the failure
        # was cut off until the detail expired and gone about 1 s later. It
        # must stay up well past the detail.
        details = [
            call for call in notify.call_args_list if "minutes" in str(call.args[0])
        ]
        assert details, "the first-run detail never showed"
        detail_seconds = details[0].kwargs.get("timeout") or App.NOTIFICATION_TIMEOUT
        error_seconds = errors[-1].kwargs.get("timeout") or App.NOTIFICATION_TIMEOUT
        assert error_seconds >= detail_seconds + 5
        warnings = [
            call
            for call in notify.call_args_list
            if call.kwargs.get("severity") == "warning"
        ]
        assert warnings == [], "a failed load must not also warn that it went ahead"
        assert composer.draft_text() == "keep this draft"


def _painted_toast(call) -> str:
    """The text a toast paints for one `notify` call, honouring its markup flag."""
    message = str(call.args[0])
    if call.kwargs.get("markup", True) is False:
        return message
    return Content.from_markup(message).plain


@pytest.mark.asyncio
async def test_a_failure_toast_paints_its_remedy_exactly(monkeypatch):
    """The failure toast is plain text, never markup (TASK-33621.21).

    Read as markup, the missing-microphone remedy's "[speech_recording]" was
    taken for a style tag and dropped, so the toast told the user to run an
    install that adds no microphone support; an error carrying "[/]" would
    not render at all.
    """
    _patch_availability(
        monkeypatch,
        availability=voice_module.Availability(
            ok=False,
            kind="missing-capture",
            reason=voice_module.CAPTURE_REASON,
            remedy=voice_module.CAPTURE_REMEDY,
        ),
    )
    _install_session(monkeypatch, _WarmableDictationService())
    app, host = _ready_host()
    notify = Mock()
    app.notify = notify

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        assert await pilot.click("#console-dictation")
        errors = await _wait_for_notices(notify, pilot, 1)
        await _wait_for_mic_label(composer, pilot, "Dictate")

    assert len(errors) == 1, notify.call_args_list
    painted = _painted_toast(errors[0])
    assert "pip install 'tldw_chatbook[speech_recording]'" in painted


class _GrowingDownload:
    active = True
    """The Hugging Face cache probe, reporting a download that keeps landing."""

    def __init__(self, step: int) -> None:
        self._step = step
        self._reads = 0

    def downloaded_bytes(self) -> int:
        self._reads += 1
        return (self._reads - 1) * self._step


@pytest.mark.asyncio
async def test_a_running_download_shows_its_size_in_the_chip(monkeypatch):
    """AC#1's other branch: a download that is really running says so."""
    gate = threading.Event()
    transcriber = _Transcriber(gate=gate)
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    monkeypatch.setattr(
        voice_module,
        "download_progress_probe",
        lambda: _GrowingDownload(47_000_000),
        raising=False,
    )
    monkeypatch.setattr(
        voice_module.ConsoleVoiceInputController,
        "WARMUP_PROGRESS_POLL_SECONDS",
        0.05,
        raising=False,
    )
    _, host = _ready_host()

    try:
        async with host.run_test(size=(140, 42)) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)

            await pilot.click("#console-dictation")
            painted = await _wait_for_painted(chip, pilot, "MB")

            assert painted.startswith("◐ Downloading speech model… ")
            assert painted.endswith(" MB"), painted
            assert service.calls == [], "capture opened before the model was ready"

            gate.set()
            await _wait_for_mic_label(composer, pilot, "Dictating")
            assert "Downloading" not in _painted(chip)
    finally:
        gate.set()


def _painted_cells(screen, widget) -> str:
    """Every row the compositor paints inside ``widget``'s region, cell-exact."""
    strips = screen._compositor.render_strips()
    rows = []
    for y in range(widget.region.y, widget.region.bottom):
        cells: list[str] = []
        for segment in strips[y]:
            for glyph in segment.text:
                cells.append(glyph)
                if cell_len(glyph) == 2:
                    cells.append("")
        rows.append("".join(cells[widget.region.x : widget.region.right]))
    return "\n".join(rows)


@pytest.mark.parametrize("size", [(80, 24), (235, 52)], ids=["80x24", "235x52"])
@pytest.mark.asyncio
async def test_preparing_mic_paints_cancel_whole_at_both_sizes(monkeypatch, size):
    """AC#4: while the model prepares, the visible label says a press cancels."""
    gate = threading.Event()
    transcriber = _Transcriber(gate=gate)
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    _, host = _ready_host()

    try:
        async with host.run_test(size=size) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)

            expected = "Stop" if size[0] <= 104 else "Cancel"
            await pilot.click("#console-dictation")
            await _wait_for_painted(chip, pilot, "speech model")
            mic = await _wait_for_mic_label(composer, pilot, expected)
            await pilot.pause()

            assert mic.region.width > 0 and mic.region.height > 0
            assert expected in _painted_cells(console, mic), _painted_cells(
                console, mic
            )
    finally:
        gate.set()


#: TASK-33621.21 AC#1 (owner decision, 2026-11-20). Pinned literally so a
#: build without the note fails on the missing note, not on an import.
_STILL_PREPARING = "Still preparing… or Cancel"


@pytest.mark.parametrize("ending", ["cancel", "ready"])
@pytest.mark.parametrize("size", [(80, 24), (235, 52)], ids=["80x24", "235x52"])
@pytest.mark.asyncio
async def test_a_long_preparation_paints_still_preparing_until_it_ends(
    monkeypatch, size, ending
):
    """AC#1: after N quiet minutes the chip says so; Cancel and success clear it.

    Current adapters show no download progress (ADR-284), so nothing bounds a
    quiet native load. The note is the owner's answer: it tells the user the
    attempt is still going and how to leave it, without failing anything. It
    must paint whole beside a whole Cancel at the smallest supported size, and
    Cancel must behave exactly as it does without the note.
    """
    gate = threading.Event()
    transcriber = _Transcriber(gate=gate)
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    controller_type = voice_module.ConsoleVoiceInputController
    monkeypatch.setattr(
        controller_type, "WARMUP_PROGRESS_POLL_SECONDS", 0.05, raising=False
    )
    monkeypatch.setattr(
        controller_type, "WARMUP_STILL_PREPARING_SECONDS", 0.3, raising=False
    )
    app, host = _ready_host()
    notify = Mock()
    app.notify = notify

    def errors():
        return [
            call
            for call in notify.call_args_list
            if call.kwargs.get("severity") == "error"
        ]

    try:
        async with host.run_test(size=size) as pilot:
            console = await _mounted_console(host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            chip = composer.query_one("#console-voice-status", Static)

            await pilot.click("#console-dictation")
            # The whole note, not its prefix: the first frame with the new text
            # can still be clipped to the old chip width until it re-lays out.
            painted = await _wait_for_painted(chip, pilot, _STILL_PREPARING)
            await pilot.pause()

            assert painted == f"◐ {_STILL_PREPARING}", painted
            assert _STILL_PREPARING in _painted_cells(console, chip)
            mic = composer.query_one("#console-dictation", Button)
            assert "Cancel" in _painted_cells(console, mic), _painted_cells(
                console, mic
            )
            # A note, not a failure: still waiting, nothing recorded.
            assert transcriber.entered.is_set()
            assert service.calls == []
            assert console._console_dictation_state == "starting"
            assert errors() == []

            if ending == "cancel":
                await pilot.pause(0.5)  # let Button's 0.2 s -active class clear
                assert await pilot.click("#console-dictation")
                await _wait_for_mic_label(composer, pilot, "Dictate")
                assert console._console_dictation_state == "idle"
                assert _painted(chip) == ""
                assert any(
                    "cancel" in str(call.args[0]).lower()
                    for call in notify.call_args_list
                )
                assert any(
                    "background" in str(call.args[0]).lower()
                    and "quit" in str(call.args[0]).lower()
                    for call in notify.call_args_list
                ), "Cancel lost its retained-preparation disclosure"
                gate.set()
                for _ in range(10):
                    await pilot.pause(0.02)
                assert console._console_dictation_state == "idle"
                assert service.calls == []
            else:
                gate.set()
                await _wait_for_mic_label(composer, pilot, "Dictating")
                assert service.calls == ["start_dictation"]
                assert "Still preparing" not in _painted(chip)
            assert errors() == []
    finally:
        gate.set()


_TTS_DESTINATION = ConsoleTTSDestination(
    fingerprint="sha256:" + "c" * 64,
    provider_label="Test Voice Cloud",
    sanitized_destination="https://voice.example",
    charges_may_apply=True,
)


def _install_tts_destination(app) -> None:
    class _Handler:
        async def resolve_console_speech_destination(self, *_args, **_kwargs):
            return _TTS_DESTINATION

    async def _ensure_tts_handler():
        return _Handler()

    app._ensure_tts_handler = _ensure_tts_handler


@pytest.mark.asyncio
async def test_a_failed_model_load_in_hands_free_leaves_both_controls_usable(
    monkeypatch,
):
    """Hands-free's first capture fails to load: the loop ends, nothing hangs."""
    transcriber = _Transcriber(error=RuntimeError(_RAW_LOAD_ERROR))
    service = _WarmableDictationService(transcriber=transcriber)
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    monkeypatch.setattr(hands_free_module, "speculative_voice_qualified", lambda: False)
    app, host = _ready_host()
    _install_tts_destination(app)
    notify = Mock()
    app.notify = notify

    async with host.run_test(size=(160, 48)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        chip = composer.query_one("#console-voice-status", Static)

        console._hands_free.request_console_hands_free_toggle()
        await accept_hands_free_consent(host, pilot)
        errors = await _wait_for_notices(notify, pilot, 1)
        await _wait_for_mic_label(composer, pilot, "Dictate")
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and console._console_hands_free is not None:
            await pilot.pause(0.02)

        assert len(errors) == 1, notify.call_args_list
        _assert_plain_failure_toast(str(errors[0].args[0]))
        assert console._console_hands_free is None, "Hands-free stayed on"
        assert console._console_dictation_state == "idle"
        assert service.calls == []
        assert _painted(chip) == ""
        popover = console.query_one("#console-voice-popover")
        assert not popover.hands_free_active
        assert await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.05)
        hf_btn = popover.query_one("#console-voice-popover-hands-free")
        assert "Hands-free: Off" in _painted_cells(console, hf_btn)


@pytest.mark.asyncio
async def test_a_transcriber_that_cannot_be_built_blocks_the_capture(monkeypatch):
    """Models genuinely absent stays fatal -- and is never a microphone claim."""
    service = _WarmableDictationService(
        build_error=RuntimeError("models are not installed")
    )
    _patch_availability(monkeypatch)
    _install_session(monkeypatch, service)
    app, host = _ready_host()
    notify = Mock()
    app.notify = notify

    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep this draft")

        await pilot.click("#console-dictation")
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and not notify.call_args_list:
            await pilot.pause(0.01)
        await _wait_for_mic_label(composer, pilot, "Dictate")

        messages = [str(call.args[0]) for call in notify.call_args_list]
        assert len(messages) == 1
        _assert_plain_failure_toast(messages[0])
        # TASK-33621.21: the raw cause is logged, not shown.
        assert "models are not installed" not in messages[0]
        assert notify.call_args_list[0].kwargs.get("severity") == "error"

        # No capture was ever opened, and the draft is untouched.
        assert service.calls == []
        assert composer.draft_text() == "keep this draft"
        assert console._console_dictation_state == "idle"
