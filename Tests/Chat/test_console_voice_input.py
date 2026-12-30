"""Console voice dictation controller tests."""

from __future__ import annotations

import gc
import queue
import subprocess
import sys
import threading
import time
import weakref
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat import console_voice_input as cvi

pytestmark = pytest.mark.unit


# The in-process `test_probe_does_not_import_transcription_service` below only
# proves `console_voice_input.probe()` stays cheap, and it runs inside a test
# session that has already imported an unpredictable pile of other modules --
# a real leak elsewhere could hide behind something pytest itself dragged in
# first. This script runs in a *clean* interpreter and imports the actual
# screen module Console mounts, so it also covers the path this file's other
# test does not: `chat_screen`'s own imports (`from ...Chat import
# console_voice_input`, `default_service_factory`, etc.) never reaching into
# `tldw_chatbook.Audio` at module scope.
_IMPORT_COST_GUARD_SCRIPT = """
import sys

import tldw_chatbook.UI.Screens.chat_screen  # noqa: F401

banned_exact = {"tldw_chatbook.Audio", "torch"}
banned_prefixes = ("tldw_chatbook.Audio.", "torch.")

leaked = []
for name in sys.modules:
    if name in banned_exact or any(name.startswith(p) for p in banned_prefixes):
        leaked.append(name)
        continue
    if name.endswith("transcription_service"):
        leaked.append(name)
        continue
    if name == "faster_whisper" or name.startswith("faster_whisper."):
        leaked.append(name)
        continue
    if name == "nemo" or name.startswith("nemo."):
        leaked.append(name)
        continue
    if name == "parakeet_mlx" or name.startswith("parakeet_mlx."):
        leaked.append(name)
        continue

print(chr(10).join(sorted(leaked)))
"""


def test_screen_import_does_not_load_transcription_stack():
    """Mounting the Console screen must never pull in the heavy STT stack.

    `tldw_chatbook.Audio` (the package) chains to `transcription_service`,
    which imports `faster_whisper` and `nemo.collections.asr` at module
    scope -- seconds of startup cost for anyone with those extras installed.
    Runs in a subprocess so the result reflects only what importing the
    screen actually triggers, not whatever this test session happened to
    import first.
    """
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_COST_GUARD_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, (
        f"import of tldw_chatbook.UI.Screens.chat_screen failed:\n{result.stderr}"
    )
    leaked = [line for line in result.stdout.splitlines() if line.strip()]
    assert leaked == [], (
        f"heavy transcription modules leaked into sys.modules: {leaked}\n"
        f"stderr:\n{result.stderr}"
    )


def test_probe_reports_missing_capture(monkeypatch):
    """No pyaudio and no sounddevice means no microphone backend."""
    monkeypatch.setattr(cvi, "capture_available", lambda: False)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))

    availability = cvi.probe()

    assert availability.ok is False
    assert availability.kind == "missing-capture"
    assert "speech_recording" in availability.remedy


def test_probe_reports_missing_provider(monkeypatch):
    """Capture present but no transcription provider is a different remedy."""
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ())

    availability = cvi.probe()

    assert availability.ok is False
    assert availability.kind == "missing-provider"
    assert "transcription_faster_whisper" in availability.remedy
    assert "speech_recording" not in availability.remedy


def test_probe_ok_when_both_present(monkeypatch):
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))

    availability = cvi.probe()

    assert availability.ok is True
    assert availability.kind == "ok"


def test_probe_does_not_import_transcription_service():
    """Probing must stay cheap: no faster-whisper, no NeMo, no torch."""
    heavy = "tldw_chatbook.Local_Ingestion.transcription_service"
    original_module = sys.modules.pop(heavy, None)

    try:
        cvi.probe()
        assert heavy not in sys.modules
    finally:
        sys.modules.pop(heavy, None)
        if original_module is not None:
            sys.modules[heavy] = original_module


def test_capture_available_true_with_only_one_backend_installed(monkeypatch):
    """any(), not all(): a single resolvable backend is enough.

    Drives the real `capture_available()`/`_module_installed()` by patching
    the `importlib.util.find_spec` seam, rather than patching
    `capture_available` itself, so an `any()` -> `all()` mutation would fail
    this test. NumPy is also resolved here because `capture_available()`
    unconditionally requires it (`CAPTURE_REQUIRED_MODULES`); pyaudio is
    deliberately left unresolved so this still proves any(), not all(), over
    `CAPTURE_MODULES` specifically.
    """

    def fake_find_spec(name, *args, **kwargs):
        return object() if name in {"sounddevice", "numpy"} else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert cvi.capture_available() is True


def test_capture_available_false_with_no_backend_installed(monkeypatch):
    """Neither pyaudio nor sounddevice resolves -> no capture backend."""
    monkeypatch.setattr(cvi.importlib.util, "find_spec", lambda name, *a, **k: None)

    assert cvi.capture_available() is False


def test_capture_available_false_when_numpy_missing_even_with_backend_present(
    monkeypatch,
):
    """A resolvable capture backend is not enough on its own.

    `AudioRecordingService.__init__` raises `AudioRecordingError` when NumPy
    is absent (`Audio/recording_service.py:127`), regardless of which backend
    was chosen. Without this check, `probe()` would report OK and the Mic
    button would light up for a start that deterministically fails.
    """

    def fake_find_spec(name, *args, **kwargs):
        return object() if name == "pyaudio" else None  # numpy stays unresolved

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert cvi.capture_available() is False


def test_capture_available_true_when_backend_and_numpy_both_present(monkeypatch):
    """Positive case, pinned so the NumPy check can't pass vacuously.

    Only "pyaudio" and "numpy" resolve here (everything else, including
    "sounddevice", stays unresolved), proving both are genuinely consulted
    rather than the fake happening to resolve everything.
    """

    def fake_find_spec(name, *args, **kwargs):
        return object() if name in {"pyaudio", "numpy"} else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert cvi.capture_available() is True


def test_probe_reports_missing_capture_when_numpy_missing(monkeypatch):
    """`probe()` must route a numpy-less machine through the same
    "missing-capture" outcome as a machine with no backend at all -- the
    underlying failure (`AudioRecordingService` refuses to construct) is
    identical either way.
    """

    def fake_find_spec(name, *args, **kwargs):
        return object() if name == "sounddevice" else None  # numpy stays unresolved

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    availability = cvi.probe()

    assert availability.ok is False
    assert availability.kind == "missing-capture"


def test_installed_local_providers_returns_subset_in_declared_order(monkeypatch):
    """Only installed providers are returned, in LOCAL_PROVIDER_MODULES order.

    `faster_whisper` is deliberately excluded from `installed` so the result
    is a proper subset. The two that remain (`parakeet-mlx`,
    `lightning-whisper-mlx`) are alphabetically out of order relative to each
    other, so a stray `sorted()` in the implementation would also fail this
    test. Patches `find_spec` directly so a real, potentially
    machine-installed `parakeet_mlx` cannot leak into the result. Both
    remaining providers are Apple-Silicon only, so `sys.platform` is pinned
    to darwin rather than trusting whatever this machine happens to be.
    """
    installed = {"parakeet_mlx", "lightning_whisper_mlx"}

    def fake_find_spec(name, *args, **kwargs):
        return object() if name in installed else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(cvi.sys, "platform", "darwin")

    assert cvi.installed_local_providers() == ("parakeet-mlx", "lightning-whisper-mlx")


def test_installed_local_providers_includes_parakeet_onnx_when_present(monkeypatch):
    """parakeet-onnx is the provider the shipping one-shot dictation used --
    the worst omission this task fixes. Cross-platform: no darwin gate.
    """

    def fake_find_spec(name, *args, **kwargs):
        return object() if name == "onnx_asr" else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert cvi.installed_local_providers() == ("parakeet-onnx",)


def test_installed_local_providers_excludes_parakeet_onnx_when_absent(monkeypatch):
    monkeypatch.setattr(cvi.importlib.util, "find_spec", lambda name, *a, **k: None)

    assert "parakeet-onnx" not in cvi.installed_local_providers()


@pytest.mark.parametrize(
    ("provider", "module_name"),
    [
        ("faster-whisper", "faster_whisper"),
        ("parakeet", "nemo"),
        ("canary", "nemo"),
    ],
)
def test_installed_local_providers_detects_cross_platform_providers(
    monkeypatch, provider, module_name
):
    """Providers with no darwin gate are detected purely by find_spec."""

    def fake_find_spec(name, *args, **kwargs):
        return object() if name == module_name else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert provider in cvi.installed_local_providers()


def test_parakeet_and_canary_both_come_from_nemo(monkeypatch):
    """A single NeMo install makes both NeMo-backed providers available."""

    def fake_find_spec(name, *args, **kwargs):
        return object() if name == "nemo" else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    installed = cvi.installed_local_providers()
    assert "parakeet" in installed
    assert "canary" in installed


def test_qwen2audio_requires_both_torch_and_transformers(monkeypatch):
    def fake_find_spec(name, *args, **kwargs):
        return object() if name in {"torch", "transformers"} else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert "qwen2audio" in cvi.installed_local_providers()


@pytest.mark.parametrize("present_module", ["torch", "transformers"])
def test_qwen2audio_unavailable_with_only_one_of_two_modules(
    monkeypatch, present_module
):
    """Present with only one of the two required modules -> not available."""

    def fake_find_spec(name, *args, **kwargs):
        return object() if name == present_module else None

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert "qwen2audio" not in cvi.installed_local_providers()


@pytest.mark.parametrize(
    ("provider", "module_name"),
    [
        ("parakeet-mlx", "parakeet_mlx"),
        ("lightning-whisper-mlx", "lightning_whisper_mlx"),
    ],
)
def test_mlx_providers_require_darwin_even_if_module_resolves(
    monkeypatch, provider, module_name
):
    """A force-installed MLX package on a non-darwin platform must not be
    reported as usable -- it would light up the button and then fail at
    capture time.
    """
    monkeypatch.setattr(
        cvi.importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == module_name else None,
    )
    monkeypatch.setattr(cvi.sys, "platform", "linux")

    assert provider not in cvi.installed_local_providers()


@pytest.mark.parametrize(
    ("provider", "module_name"),
    [
        ("parakeet-mlx", "parakeet_mlx"),
        ("lightning-whisper-mlx", "lightning_whisper_mlx"),
    ],
)
def test_mlx_providers_available_on_darwin_when_module_resolves(
    monkeypatch, provider, module_name
):
    monkeypatch.setattr(
        cvi.importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == module_name else None,
    )
    monkeypatch.setattr(cvi.sys, "platform", "darwin")

    assert provider in cvi.installed_local_providers()


def test_remote_whisper_is_never_returned(monkeypatch):
    """Always-available in the service, but privacy-mode-incompatible here:
    including it would let resolve() hand it back and have the service
    silently swap it out later -- the exact bug this module exists to
    prevent.
    """
    monkeypatch.setattr(cvi.importlib.util, "find_spec", lambda name, *a, **k: object())
    monkeypatch.setattr(cvi.sys, "platform", "darwin")

    assert "remote-whisper" not in cvi.installed_local_providers()


@pytest.mark.parametrize("exc", [ImportError, ValueError])
def test_module_installed_returns_false_when_find_spec_raises(monkeypatch, exc):
    """A broken namespace package raises rather than returning None from
    `find_spec`; `_module_installed` must swallow that and report False
    instead of propagating.
    """

    def fake_find_spec(name, *args, **kwargs):
        raise exc("broken namespace package")

    monkeypatch.setattr(cvi.importlib.util, "find_spec", fake_find_spec)

    assert cvi._module_installed("broken.namespace.package") is False


def _stub_settings(monkeypatch, values: dict[str, object]) -> None:
    """Route console_voice_input's config reads through a dict."""

    def fake_get(section, key=None, default=None):
        if key is not None and not isinstance(key, str):
            default = key
            key = None
        lookup = section if key is None else f"{section}.{key}"
        return values.get(lookup, default)

    monkeypatch.setattr(cvi, "get_cli_setting", fake_get)


def test_resolve_keeps_configured_provider_when_installed(monkeypatch):
    """The configured provider must NOT be at index 0.

    With `configured` first, deleting the entire honor-configured branch and
    always taking `installed[0]` would still pass -- the fallback happens to
    produce the same answer. Ordering it second is what makes this test
    detect that deletion.
    """
    monkeypatch.setattr(
        cvi, "installed_local_providers", lambda: ("parakeet-mlx", "faster-whisper")
    )
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "transcription.default_model": "base",
            # Deliberately not "en": DEFAULT_LANGUAGE is also "en", so an "en"
            # stub can't tell a correct `default_language` read apart from a
            # mutated `language` read silently falling back to the default.
            "transcription.default_language": "fr",
        },
    )

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "faster-whisper"
    assert effective.model == "base"
    assert effective.language == "fr"
    assert effective.was_overridden is False


def test_resolve_flags_override_instead_of_swapping_silently(monkeypatch):
    """A configured provider that is not installed is replaced, and it shows."""
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "parakeet-mlx"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "faster-whisper"
    assert effective.configured_provider == "parakeet-mlx"
    assert effective.was_overridden is True


def test_resolve_never_returns_an_uninstalled_provider(monkeypatch):
    """This is the guard against the service's parakeet-mlx rewrite."""
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(
        monkeypatch, {"transcription.default_provider": "lightning-whisper-mlx"}
    )

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider in cvi.installed_local_providers()


def test_resolve_fallback_prefers_the_first_declared_provider(monkeypatch):
    """With several installed and none configured, declaration order decides.

    This pins that `resolve()` consumes `installed_local_providers()`'s order
    as a preference rather than sorting it. A single-element `installed` tuple
    cannot detect `sorted(installed)[0]`, and the elements here are not
    alphabetical, so a stray `sorted()` would also be caught. `parakeet-onnx`
    leads the order but is passed over without a model to load (TASK-45163).
    """
    monkeypatch.setattr(cvi, "_parakeet_source_ready", lambda model: False)
    monkeypatch.setattr(
        cvi,
        "installed_local_providers",
        lambda: (
            "parakeet-onnx",
            "parakeet-mlx",
            "faster-whisper",
            "lightning-whisper-mlx",
        ),
    )
    _stub_settings(monkeypatch, {"transcription.default_provider": "qwen2audio"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-mlx"
    assert effective.was_overridden is True


def test_resolve_honours_a_configured_parakeet_onnx(monkeypatch):
    """The regression this task fixes: `parakeet-onnx` is the provider the
    shipping one-shot dictation used, so a user with it configured and
    installed must get it back verbatim, not overridden to whatever used to
    be `installed[0]`.
    """
    monkeypatch.setattr(
        cvi,
        "installed_local_providers",
        lambda: ("parakeet-onnx", "faster-whisper"),
    )
    _stub_settings(monkeypatch, {"transcription.default_provider": "parakeet-onnx"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    assert effective.was_overridden is False


def test_resolve_reads_the_real_config_key_names(monkeypatch):
    """Guards the exact bug this task shipped once already.

    [transcription] uses default_provider (config.py:3333), and the raw TOML
    section STTSettings lands under STT_settings (config.py:1548). Reading
    "provider" or "STTSettings" silently yields the default, so `configured`
    is always "" and resolve() degrades to always-fallback.
    """
    monkeypatch.setattr(
        cvi, "installed_local_providers", lambda: ("parakeet-mlx", "faster-whisper")
    )
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.configured_provider == "faster-whisper"
    assert effective.was_overridden is False


def test_resolve_falls_back_to_stt_settings_section_name(monkeypatch):
    """Pins the STT_settings key name specifically, not just default_provider.

    `test_resolve_reads_the_real_config_key_names` always stubs
    `transcription.default_provider`, so the `or get_cli_setting("STT_settings", ...)`
    fallback branch is never reached there and a `STT_settings` -> `STTSettings`
    mutation would pass unnoticed. This test leaves `transcription.default_provider`
    unset so only the fallback section name can produce the expected result.
    """
    monkeypatch.setattr(
        cvi, "installed_local_providers", lambda: ("parakeet-mlx", "faster-whisper")
    )
    _stub_settings(monkeypatch, {"STT_settings.default_stt_provider": "faster-whisper"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.configured_provider == "faster-whisper"
    assert effective.provider == "faster-whisper"
    assert effective.was_overridden is False


def test_resolve_returns_none_when_nothing_installed(monkeypatch):
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ())
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    assert cvi.resolve() is None


class FakeDictationService:
    """Stands in for LazyLiveDictationService, recording how it was built."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.start_result = True
        self.start_error: Exception | None = None
        self._callbacks: dict[str, object] = {}

    def start_dictation(self, **callbacks):
        if self.start_error is not None:
            raise self.start_error
        self._callbacks = callbacks
        self.started = True
        return self.start_result

    def stop_dictation(self):
        self.stopped = True
        return None

    # -- test drivers -------------------------------------------------
    def emit_partial(self, text):
        self._callbacks["on_partial_transcript"](text)

    def emit_final(self, text):
        self._callbacks["on_final_transcript"](text)

    def emit_error(self, error):
        self._callbacks["on_error"](error)

    def emit_segment_transcribing(self, done: bool = False):
        self._callbacks["on_segment_transcribing"](done)

    def emit_speech_resumed(self):
        self._callbacks["on_speech_resumed"]()

    def emit_segment_no_final(self):
        self._callbacks["on_segment_no_final"]()


class FakeAudioService:
    """Stands in for LazyLiveDictationService._audio_service.

    `abandon()` reaches for this private attribute on purpose: it is the
    teardown path that releases the microphone without going through
    `stop_dictation()`'s 2s thread join. `use_vad` mirrors the real
    `AudioRecordingService` attribute `_maybe_report_vad_unavailable` reads;
    it defaults to `True` (VAD came up fine) so every existing caller that
    does not care about it gets today's non-degraded behaviour.
    """

    def __init__(self, raise_on_stop: Exception | None = None, use_vad: bool = True):
        self.stop_called = False
        self._raise_on_stop = raise_on_stop
        self.use_vad = use_vad

    def stop_recording(self):
        self.stop_called = True
        if self._raise_on_stop is not None:
            raise self._raise_on_stop


def _controller(monkeypatch, service=None, spawn=None):
    """Build a controller with a fake service.

    `spawn` defaults to running the thunk inline, which is what makes the
    state machine testable without an event loop. Pass a deferring spawn to
    freeze the controller mid-`preparing`.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    monkeypatch.setattr(
        cvi,
        "_faster_whisper_model_is_local",
        lambda _model: True,
        raising=False,
    )
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = service or FakeDictationService()

    def _service_factory(**kwargs):
        # Same identity every call (so the test's `service` reference stays
        # valid across `start()`), but record the kwargs the controller
        # actually built it with -- a bare `lambda **kwargs: service` would
        # silently drop them and `service.kwargs` would stay `{}` forever.
        service.kwargs = kwargs
        return service

    events = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append,
        spawn=spawn or (lambda thunk: thunk()),
        service_factory=_service_factory,
    )
    return controller, events, service


def test_start_transitions_preparing_then_listening(monkeypatch):
    controller, events, _ = _controller(monkeypatch)

    controller.start()

    states = [e.state for e in events if isinstance(e, cvi.VoiceStateChanged)]
    assert states == [cvi.STATE_PREPARING, cvi.STATE_LISTENING]
    assert controller.is_active is True


def test_second_start_while_listening_is_a_no_op(monkeypatch):
    """Rejected by our own state, not left to the service's lock."""
    controller, events, _ = _controller(monkeypatch)
    controller.start()
    assert controller.state == cvi.STATE_LISTENING
    events.clear()

    controller.start()

    assert events == []


def test_start_while_still_preparing_is_a_no_op(monkeypatch):
    """The preparing window is real once `spawn` is a worker, so cover it.

    A deferring spawn captures the thunk instead of running it, which is the
    only way to observe the controller mid-`preparing`. With the inline spawn
    used elsewhere, `start()` has already reached `listening` on return.
    """
    pending = []
    controller, events, _ = _controller(monkeypatch, spawn=pending.append)

    controller.start()
    assert controller.state == cvi.STATE_PREPARING
    events.clear()

    controller.start()

    assert events == []
    assert len(pending) == 1  # the second start never queued more work


def test_stop_returns_to_idle(monkeypatch):
    controller, events, service = _controller(monkeypatch)
    controller.start()
    events.clear()

    controller.stop()

    states = [e.state for e in events if isinstance(e, cvi.VoiceStateChanged)]
    assert states == [cvi.STATE_FINISHING, cvi.STATE_IDLE]
    assert service.stopped is True
    assert controller.is_active is False


def test_stop_from_idle_is_a_no_op(monkeypatch):
    controller, events, _ = _controller(monkeypatch)

    controller.stop()

    assert events == []


def test_failed_start_returns_to_idle_not_stuck_on_preparing(monkeypatch):
    service = FakeDictationService()
    service.start_error = RuntimeError("no input device")
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "no input device" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE


def test_service_built_with_commands_and_audio_saving_off(monkeypatch):
    """V2 behaviour must not leak into V1, and no audio is retained."""
    controller, _, service = _controller(monkeypatch)

    controller.start()

    assert service.kwargs["enable_commands"] is False
    assert controller.save_audio_requested is False


def test_transcript_callbacks_survive_a_foreign_thread(monkeypatch):
    """Callbacks arrive on the service's worker thread; nothing may block."""
    controller, events, service = _controller(monkeypatch)
    controller.start()
    events.clear()

    thread = threading.Thread(target=lambda: service.emit_final("hello there"))
    thread.start()
    thread.join(timeout=5)

    finals = [e for e in events if isinstance(e, cvi.VoiceFinal)]
    assert [e.text for e in finals] == ["hello there"]


def test_unavailable_start_emits_remedy(monkeypatch):
    controller, events, _ = _controller(monkeypatch)
    monkeypatch.setattr(cvi, "capture_available", lambda: False)

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "speech_recording" in failures[0].remedy
    assert controller.state == cvi.STATE_IDLE


def test_provider_override_is_announced_once(monkeypatch):
    controller, events, _ = _controller(monkeypatch)
    _stub_settings(monkeypatch, {"transcription.default_provider": "parakeet-mlx"})

    controller.start()
    controller.stop()
    controller.start()

    overrides = [e for e in events if isinstance(e, cvi.VoiceProviderOverridden)]
    assert len(overrides) == 1
    assert overrides[0].effective == "faster-whisper"


def test_model_default_is_announced_once(monkeypatch):
    """Review finding L1: the fast default displacing a differing
    configured `transcription.default_model` gets a once-per-controller
    advisory, mirroring `test_provider_override_is_announced_once` exactly.
    """
    controller, events, _ = _controller(monkeypatch)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "transcription.default_model": "distil-large-v3",
        },
    )

    controller.start()
    controller.stop()
    controller.start()

    defaults = [e for e in events if isinstance(e, cvi.VoiceDictationModelDefaulted)]
    assert len(defaults) == 1
    assert defaults[0].configured == "distil-large-v3"
    assert defaults[0].effective == cvi.DICTATION_FAST_MODEL_DEFAULT


def test_model_default_is_not_announced_with_nothing_configured_to_displace(
    monkeypatch,
):
    """No `transcription.default_model` configured means there is nothing
    the fast default "displaced" -- a bare default winning over an equally
    unconfigured slot needs no advisory.
    """
    controller, events, _ = _controller(monkeypatch)
    # `_controller()`'s own settings leave `transcription.default_model` unset.

    controller.start()

    defaults = [e for e in events if isinstance(e, cvi.VoiceDictationModelDefaulted)]
    assert defaults == []


def test_model_default_is_not_announced_for_an_explicit_dictation_model_override(
    monkeypatch,
):
    """An explicit `dictation.model` is the user's own deliberate choice --
    no advisory needed, even though `transcription.default_model` differs.
    """
    controller, events, _ = _controller(monkeypatch)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "transcription.default_model": "distil-large-v3",
            "dictation.model": "tiny",
        },
    )

    controller.start()

    defaults = [e for e in events if isinstance(e, cvi.VoiceDictationModelDefaulted)]
    assert defaults == []


def test_model_default_is_not_announced_for_a_non_fast_provider(monkeypatch):
    """Only the `DICTATION_FAST_MODEL_PROVIDER` branch can displace anything;
    every other provider keeps reading `transcription.default_model` as-is.
    """
    controller, events, _ = _controller(monkeypatch, spawn=lambda thunk: thunk())
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("parakeet-mlx",))
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "parakeet-mlx",
            "transcription.default_model": "v2",
        },
    )

    controller.start()

    defaults = [e for e in events if isinstance(e, cvi.VoiceDictationModelDefaulted)]
    assert defaults == []


def test_vad_unavailable_is_announced_once_across_captures(monkeypatch):
    """Mirrors `test_provider_override_is_announced_once` exactly.

    `_maybe_report_vad_unavailable` reads `service._audio_service.use_vad`
    the same defensive way `_release()` reads `_audio_service` itself; a
    recorder that came up with `use_vad=False` means commands cannot finalize
    mid-capture this session, which must be surfaced once, not once per
    capture.
    """
    service = FakeDictationService()
    service._audio_service = FakeAudioService(use_vad=False)
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()
    controller.stop()
    controller.start()

    unavailable = [e for e in events if isinstance(e, cvi.VoiceVadUnavailable)]
    assert len(unavailable) == 1


def test_vad_available_never_announces_unavailable(monkeypatch):
    """The common case: VAD came up fine, so nothing degraded is reported."""
    service = FakeDictationService()
    service._audio_service = FakeAudioService(use_vad=True)
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()
    controller.stop()
    controller.start()

    assert [e for e in events if isinstance(e, cvi.VoiceVadUnavailable)] == []


# -- Fix round 1: wedge-proofing (probe/resolve crash, throwing emit, --------
# -- abandon()/`_begin()` race) ----------------------------------------------


def test_start_returns_to_idle_when_probe_raises(monkeypatch):
    """A probe()/resolve() crash -- e.g. a corrupt config -- must not wedge
    the state machine in `preparing` forever: every later start() would
    no-op (state != idle) and every stop() would no-op (state != listening).
    """
    controller, events, _ = _controller(monkeypatch)

    def boom():
        raise RuntimeError("config read blew up")

    monkeypatch.setattr(cvi, "probe", boom)

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "config read blew up" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE


def test_fail_leaves_state_idle_even_if_emit_raises(monkeypatch):
    """A throwing `emit` (plausible: a Textual `post_message` racing widget
    teardown) must not leave the internal state wedged, even though the
    `VoiceFailed` event itself is lost when that emit throws.

    Only `VoiceFailed` raises here, not every event: the earlier
    `VoiceStateChanged(preparing)` emit in `start()` must go through
    normally, so this isolates `_fail()`'s own mutate-before-notify ordering
    rather than the (out of scope) question of a globally-raising `emit`.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: False)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))

    def emit_raising_on_failure(event):
        if isinstance(event, cvi.VoiceFailed):
            raise RuntimeError("widget torn down")

    controller = cvi.ConsoleVoiceInputController(
        emit=emit_raising_on_failure,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: FakeDictationService(**kwargs),
    )

    with pytest.raises(RuntimeError):
        controller.start()

    assert controller.state == cvi.STATE_IDLE


def test_fail_emits_voicefailed_before_voicestatechanged_idle(monkeypatch):
    """Event order is load-bearing: a later task defers a pending "send"
    until it observes `VoiceStateChanged(idle)`, and clears that pending
    flag on `VoiceFailed`. Reversing the order would send the user's message
    on a failed dictation.
    """
    service = FakeDictationService()
    service.start_error = RuntimeError("no input device")
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()

    failed_index = next(
        i for i, e in enumerate(events) if isinstance(e, cvi.VoiceFailed)
    )
    idle_index = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, cvi.VoiceStateChanged) and e.state == cvi.STATE_IDLE
    )
    assert failed_index < idle_index


def test_abandon_while_idle_is_a_no_op(monkeypatch):
    controller, events, _ = _controller(monkeypatch)

    controller.abandon()  # must not raise

    assert controller.state == cvi.STATE_IDLE
    assert events == []


def test_abandon_while_listening_releases_without_stop_dictation(monkeypatch):
    """The 2s thread join inside stop_dictation() is exactly what abandon()
    exists to avoid at teardown."""
    service = FakeDictationService()
    audio = FakeAudioService()
    service._audio_service = audio
    controller, events, _ = _controller(monkeypatch, service)
    controller.start()
    assert controller.state == cvi.STATE_LISTENING

    controller.abandon()

    assert controller.state == cvi.STATE_IDLE
    assert service.stopped is False
    assert audio.stop_called is True
    assert controller.is_active is False


def test_abandon_mid_preparing_releases_service_built_after_abandon(monkeypatch):
    """Guards the race: user quits while the model is still loading.

    `abandon()` runs before the deferred `_begin()` thunk (the captured
    `spawn` call) has executed, so `controller._service` is still None at
    that point -- a naive `abandon()` sees nothing to release. The in-flight
    `_begin()` must still notice, after it finishes building/starting the
    service, that the controller was abandoned meanwhile, and release the
    microphone instead of transitioning to `listening`.
    """
    pending = []
    audio = FakeAudioService()
    service = FakeDictationService()
    service._audio_service = audio
    controller, events, _ = _controller(
        monkeypatch, service=service, spawn=pending.append
    )

    controller.start()
    assert controller.state == cvi.STATE_PREPARING
    assert len(pending) == 1

    controller.abandon()
    assert controller.state == cvi.STATE_IDLE

    # Simulate the factory/start_dictation() call finishing after abandon().
    pending[0]()

    assert controller.state == cvi.STATE_IDLE
    assert controller.is_active is False
    assert audio.stop_called is True


def test_abandon_swallows_a_raising_release(monkeypatch):
    """Teardown must never raise, even if the audio backend's own
    stop_recording() raises."""
    service = FakeDictationService()
    service._audio_service = FakeAudioService(raise_on_stop=RuntimeError("device gone"))
    controller, events, _ = _controller(monkeypatch, service)
    controller.start()
    assert controller.state == cvi.STATE_LISTENING

    controller.abandon()  # must not raise

    assert controller.state == cvi.STATE_IDLE


def test_release_stops_the_real_processing_thread(monkeypatch):
    """`_release()` must stop the `DictationProcessor` daemon thread, not
    just the microphone.

    `LazyLiveDictationService._processing_loop` only ever gets told to exit
    via `stop_processing.set()`, which today only happens inside
    `stop_dictation()`'s blocking 2s-join path -- exactly what `_release()`
    exists to skip. Without setting the event here, the thread (and the
    service instance it holds a bound-method reference to) survives every
    abandoned or mid-session-failed capture forever. Drives a *real*
    `_processing_loop` thread (no fakes for the loop itself) so a fix that
    merely no-ops instead of actually stopping it would be caught.

    Args:
        monkeypatch: pytest's monkeypatch fixture; passed through to
            `_controller()` to stub capture availability, the installed
            local-provider list, and settings.
    """
    from tldw_chatbook.Audio.dictation_service_lazy import LazyLiveDictationService

    service = LazyLiveDictationService.__new__(LazyLiveDictationService)
    service._audio_service = FakeAudioService()
    service.state_lock = threading.Lock()
    service.stop_processing = threading.Event()
    service.processing_queue = queue.Queue()
    service.buffer_lock = threading.Lock()
    service.audio_buffer = []
    service.buffer_duration_ms = 500
    service.last_speech_time = 0
    service.privacy_settings = {"auto_clear_buffer": True, "save_history": False}
    service.processing_thread = threading.Thread(
        target=service._processing_loop, daemon=True, name="DictationProcessor"
    )
    service.processing_thread.start()
    assert service.processing_thread.is_alive()

    controller, _events, _ = _controller(monkeypatch)
    controller._release(service)  # must not join, must not raise

    service.processing_thread.join(timeout=2.0)
    assert not service.processing_thread.is_alive()


# -- Fix round 2: cascading double-VoiceFailed, ghost-listening race, --------
# -- abandon-then-start, unguarded override-emit/spawn -----------------------


def test_probe_failure_does_not_cascade_into_a_second_voicefailed(monkeypatch):
    """`_fail()`'s own second emit (`VoiceStateChanged(idle)`) raising must
    not be caught by the outer probe/resolve guard in `start()` and re-fire
    `_fail()` with the plumbing exception's message instead of the real,
    original unavailability reason.

    Reproduces the exact scenario Finding 2 exists for -- an `emit` that
    raises partway through `_fail()`'s two calls -- one level up, at the
    call site that wraps `probe()`/`resolve()`.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: False)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))

    recorded = []

    def emit_raising_on_third_event(event):
        recorded.append(event)
        if len(recorded) == 3:  # VoiceStateChanged(idle), _fail()'s 2nd emit
            raise RuntimeError("widget torn down mid-delivery")

    controller = cvi.ConsoleVoiceInputController(
        emit=emit_raising_on_third_event,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: FakeDictationService(**kwargs),
    )

    with pytest.raises(RuntimeError):
        controller.start()

    failures = [e for e in recorded if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert failures[0].reason == cvi.CAPTURE_REASON


def test_fail_emits_voicefailed_before_voicestatechanged_idle_after_restructure(
    monkeypatch,
):
    """Re-confirms the Finding 2 invariant survives the try/except
    restructuring done for NEW BREAKAGE 1: state mutated first, then
    VoiceFailed, then VoiceStateChanged(idle)."""
    service = FakeDictationService()
    service.start_error = RuntimeError("no input device")
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()

    failed_index = next(
        i for i, e in enumerate(events) if isinstance(e, cvi.VoiceFailed)
    )
    idle_index = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, cvi.VoiceStateChanged) and e.state == cvi.STATE_IDLE
    )
    assert failed_index < idle_index
    assert controller.state == cvi.STATE_IDLE


def test_start_returns_to_idle_when_spawn_raises(monkeypatch):
    """A raising spawn() (e.g. a Textual run_worker() call itself failing)
    must not wedge `preparing` forever, same as a probe()/resolve() crash."""

    def raising_spawn(thunk):
        raise RuntimeError("worker pool exhausted")

    controller, events, _ = _controller(monkeypatch, spawn=raising_spawn)

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "worker pool exhausted" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE


def test_ghost_listening_race_is_closed_by_the_atomic_recheck(monkeypatch):
    """Reproduces the narrow gap between claiming the service (locked, in
    `_begin()`) and transitioning to `listening` (originally unlocked): if
    `abandon()` lands in that exact gap, the in-flight `_begin()` must not
    stomp the state back to `listening` with the microphone already
    released. `_enter_listening()` is the seam: it is invoked only after the
    service is claimed, so patching it to run `abandon()` first simulates
    `abandon()` firing on the UI thread at the worst possible instant.
    """
    audio = FakeAudioService()
    service = FakeDictationService()
    service._audio_service = audio
    controller, events, _ = _controller(monkeypatch, service=service)

    real_enter_listening = controller._enter_listening

    def enter_listening_after_concurrent_abandon():
        controller.abandon()
        real_enter_listening()

    monkeypatch.setattr(
        controller, "_enter_listening", enter_listening_after_concurrent_abandon
    )

    controller.start()

    assert controller.state == cvi.STATE_IDLE
    assert controller.is_active is False
    assert controller._service is None
    assert audio.stop_called is True


def test_start_after_abandon_never_constructs_a_service(monkeypatch):
    """`abandon()` is a one-way, terminal latch: once torn down, a later
    `start()` on the same controller must not engage the microphone at all,
    even briefly -- not construct a service, not call start_dictation(), not
    emit anything.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    def factory_must_not_be_called(**kwargs):
        raise AssertionError("service_factory must not be called after abandon()")

    events = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append,
        spawn=lambda thunk: thunk(),
        service_factory=factory_must_not_be_called,
    )
    controller.abandon()
    events.clear()

    controller.start()

    assert events == []
    assert controller.state == cvi.STATE_IDLE
    assert controller.is_active is False


# -- Fix round 3: N1's cascade recurring inside _begin() (via the S4 fix's --
# -- try/except around an inline spawn), plus zero coverage of the --------
# -- not-started path that let it slip past four targeted tests -----------


def test_begin_when_start_dictation_returns_false(monkeypatch):
    """`_begin()`'s `if not started:` branch had ZERO test coverage before
    this round -- exactly how the round-2 mutation checks and four targeted
    tests missed the cascade this round fixes. Plain coverage, no raising
    emit involved.
    """
    service = FakeDictationService()
    service.start_result = False
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert failures[0].reason == "Could not start the microphone."
    assert controller.state == cvi.STATE_IDLE
    assert controller._service is None


def test_begin_not_started_failure_does_not_cascade_into_a_second_voicefailed(
    monkeypatch,
):
    """The S4 fix (wrapping `self._spawn(...)` in `start()`) reintroduced the
    N1 cascade one call frame deeper: with the default inline `spawn`, that
    try transitively covers all of `_begin()`, so `_begin()`'s own `_fail()`
    call (for a `start_dictation()` that returns `False`) had its raising
    emit re-caught by `start()`'s guard and re-fired as a second, mislabeled
    `VoiceFailed` describing the plumbing exception instead of the real
    cause. `_begin()` is now a thread boundary that swallows anything raised
    inside it, so `start()` must not raise at all here.
    """
    service = FakeDictationService()
    service.start_result = False

    recorded = []

    def emit_raising_on_third_event(event):
        recorded.append(event)
        if len(recorded) == 3:  # VoiceStateChanged(idle), _fail()'s 2nd emit
            raise RuntimeError("widget torn down mid-delivery")

    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    controller = cvi.ConsoleVoiceInputController(
        emit=emit_raising_on_third_event,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )

    controller.start()  # must NOT raise: _begin() is a thread boundary

    failures = [e for e in recorded if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert failures[0].reason == "Could not start the microphone."
    assert controller.state == cvi.STATE_IDLE


def test_begin_not_started_stays_quiet_when_abandoned_in_the_gap(monkeypatch):
    """SECONDARY fix: if `abandon()` lands between `_begin()` claiming the
    service and its `if not started:` check, the controller is already idle
    and torn down; `_begin()` must not pile a spurious
    `VoiceFailed`/`VoiceStateChanged(idle)` pair on top of that.
    `_fail_not_started()` is the seam -- patching it to run `abandon()`
    before delegating simulates `abandon()` landing at exactly that instant,
    the same technique used for the round-2 ghost-listening race test.
    """
    service = FakeDictationService()
    service.start_result = False
    controller, events, _ = _controller(monkeypatch, service)

    real_fail_not_started = controller._fail_not_started

    def fail_not_started_after_concurrent_abandon():
        controller.abandon()
        real_fail_not_started()

    monkeypatch.setattr(
        controller, "_fail_not_started", fail_not_started_after_concurrent_abandon
    )

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert failures == []
    assert controller.state == cvi.STATE_IDLE


# -- Fix round 4: the real service's synchronous on_error contract (one -----
# -- failure, two VoiceFailed events), and the stop() path never getting ----
# -- the hardening the start() path did ------------------------------------


class NotifyingFakeDictationService(FakeDictationService):
    """Mirrors `LazyLiveDictationService.start_dictation()`'s real contract.

    All three of its failure branches call `self._notify_error(e)`
    **synchronously, before returning** and then `return False` rather than
    raising: `dictation_service_lazy.py` lines 285-290 (audio/transcription
    init failure), 323-329 (`start_recording()` returned `False`) and 332-335
    (catch-all). `_notify_error()` (702-714) wraps the `on_error(...)` call in
    its own log-only try/except, so an exception escaping the controller's
    callback is swallowed there -- it never turns into a raise out of
    `start_dictation()`.

    `FakeDictationService` models the *raising* shape instead, which is why
    the double-`VoiceFailed` this class reproduces went unnoticed.
    """

    def __init__(self, error: Exception | None, shield_callback: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.start_result = False
        self.sync_error = error
        # `_notify_error()` shields itself from a raising `on_error`. A
        # service that does not is the only way our callback's own failure
        # can reach `_run_begin()`'s `try`, so it is worth covering.
        self.shield_callback = shield_callback

    def start_dictation(self, **callbacks):
        self._callbacks = callbacks
        if self.sync_error is not None:
            if not self.shield_callback:
                callbacks["on_error"](self.sync_error)
            else:
                try:
                    callbacks["on_error"](self.sync_error)
                except Exception:  # noqa: BLE001 - mirrors _notify_error()'s log-only catch
                    pass
        return self.start_result


class LockAuditingController(cvi.ConsoleVoiceInputController):
    """Records whether `_state_lock` was held on each `_service` touch.

    `self._service` is read-and-cleared from a worker thread (`_run_finish`)
    and from the UI thread (`abandon`), so every touch has to happen under
    `_state_lock`. A plain instance attribute offers no seam to observe that,
    hence the property. `_state_lock` does not exist yet when the base
    `__init__` makes its first assignment, which is why the recorder tolerates
    its absence.
    """

    def __init__(self, **kwargs):
        self.service_touches: list[bool] = []
        self._service_value = None
        super().__init__(**kwargs)

    def _lock_held(self) -> bool:
        lock = self.__dict__.get("_state_lock")
        return bool(lock.locked()) if lock is not None else True

    @property
    def _service(self):
        self.service_touches.append(self._lock_held())
        return self._service_value

    @_service.setter
    def _service(self, value):
        self.service_touches.append(self._lock_held())
        self._service_value = value


def test_synchronous_on_error_is_the_only_failure_reported(monkeypatch):
    """One real failure must produce exactly one `VoiceFailed`, carrying the
    real cause.

    Against the *real* dependency this needs no exception and no race: the
    service reports through `on_error` synchronously and then returns `False`,
    so the controller's `on_error` fires `_fail(real cause)` and the
    `if not started:` path then fired `_fail("Could not start the
    microphone.")` on top. The generic one arrived **last**, so a UI showing
    the latest failure buried the actionable diagnostic.
    """
    service = NotifyingFakeDictationService(RuntimeError("no input device"))
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "no input device" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE
    assert controller._service is None
    # The load-bearing ordering still holds on this path too.
    failed_index = next(
        i for i, e in enumerate(events) if isinstance(e, cvi.VoiceFailed)
    )
    idle_index = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, cvi.VoiceStateChanged) and e.state == cvi.STATE_IDLE
    )
    assert failed_index < idle_index


def test_not_started_fallback_is_per_attempt_not_per_instance(monkeypatch):
    """A failed attempt must not silence the next one.

    Attempt 1 reports the real cause through `on_error`, which sets the
    suppression latch. Attempt 2 fails the other way -- `start_dictation()`
    just returns `False`, with no `on_error` at all -- so the generic fallback
    is the only report available and must still be emitted.
    """
    service = NotifyingFakeDictationService(RuntimeError("no input device"))
    controller, events, _ = _controller(monkeypatch, service)

    controller.start()
    assert controller.state == cvi.STATE_IDLE
    events.clear()

    service.sync_error = None  # this time the service reports nothing at all
    controller.start()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert failures[0].reason == "Could not start the microphone."
    assert controller.state == cvi.STATE_IDLE


def test_synchronous_on_error_does_not_cascade_through_run_begin(monkeypatch):
    """The last place a `_fail()` still sits transitively inside a `try`.

    `on_error` is invoked from *inside* `start_dictation()`, which
    `_run_begin()` wraps -- so if our callback's own `_fail()` emit raises and
    the service does not shield the callback, `_run_begin()`'s `except` would
    catch it and fire a second `VoiceFailed` carrying the plumbing message.
    The same per-attempt latch closes it: the real cause has already been
    reported, so the fallback stays quiet.
    """
    service = NotifyingFakeDictationService(
        RuntimeError("no input device"), shield_callback=False
    )

    recorded = []

    def emit_raising_on_idle(event):
        recorded.append(event)
        if isinstance(event, cvi.VoiceStateChanged) and event.state == cvi.STATE_IDLE:
            raise RuntimeError("widget torn down mid-delivery")

    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    controller = cvi.ConsoleVoiceInputController(
        emit=emit_raising_on_idle,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )

    controller.start()  # must NOT raise: _begin() is a thread boundary

    failures = [e for e in recorded if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "no input device" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE


def test_stop_returns_to_idle_when_spawn_raises(monkeypatch):
    """`stop()` never got `start()`'s wedge guard: a `spawn()` that fails to
    schedule left `finishing` set forever, with `is_active` true and nothing
    else able to unwind it. The microphone must not be left recording behind
    the resulting idle state either.
    """
    calls = {"n": 0}

    def spawn(thunk):
        calls["n"] += 1
        if calls["n"] == 1:
            thunk()  # start()'s _begin() runs inline, reaching `listening`
            return
        raise RuntimeError("worker pool exhausted")

    audio = FakeAudioService()
    service = FakeDictationService()
    service._audio_service = audio
    controller, events, _ = _controller(monkeypatch, service=service, spawn=spawn)
    controller.start()
    assert controller.state == cvi.STATE_LISTENING
    events.clear()

    controller.stop()

    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "worker pool exhausted" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE
    assert controller.is_active is False
    assert audio.stop_called is True
    assert controller._service is None


def test_stop_does_not_wedge_finishing_when_the_finishing_emit_raises(monkeypatch):
    """The other half of the same wedge: the `VoiceStateChanged(finishing)`
    emit itself raising (a Textual `post_message` racing widget teardown).
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    recorded = []

    def emit_raising_on_finishing(event):
        recorded.append(event)
        if (
            isinstance(event, cvi.VoiceStateChanged)
            and event.state == cvi.STATE_FINISHING
        ):
            raise RuntimeError("widget torn down")

    service = FakeDictationService()
    controller = cvi.ConsoleVoiceInputController(
        emit=emit_raising_on_finishing,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )
    controller.start()
    assert controller.state == cvi.STATE_LISTENING

    controller.stop()

    assert controller.state == cvi.STATE_IDLE
    assert controller.is_active is False
    failures = [e for e in recorded if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "widget torn down" in failures[0].reason


def test_finish_failure_does_not_cascade_into_a_second_voicefailed(monkeypatch):
    """`stop()`'s new guard must not re-absorb `_finish()`'s own `_fail()`.

    The exact trap that recurred three times: with the default inline `spawn`,
    the guard around `self._spawn(self._finish)` transitively covers all of
    `_finish()`, so `_fail()`'s second emit raising would be caught there and
    re-fired as a second `VoiceFailed` carrying the plumbing message instead
    of the real cause. `_finish()` is an exception boundary, so `stop()` must
    not raise and must report exactly once.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    recorded = []

    def emit_raising_on_idle(event):
        recorded.append(event)
        if isinstance(event, cvi.VoiceStateChanged) and event.state == cvi.STATE_IDLE:
            raise RuntimeError("widget torn down mid-delivery")

    def stop_dictation_boom():
        raise RuntimeError("device gone")

    service = FakeDictationService()
    controller = cvi.ConsoleVoiceInputController(
        emit=emit_raising_on_idle,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )
    controller.start()
    assert controller.state == cvi.STATE_LISTENING
    monkeypatch.setattr(service, "stop_dictation", stop_dictation_boom)
    recorded.clear()

    controller.stop()  # must NOT raise: _finish() is a thread boundary

    failures = [e for e in recorded if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1
    assert "device gone" in failures[0].reason
    assert controller.state == cvi.STATE_IDLE


def test_stale_finish_after_abandon_does_not_emit_a_spurious_idle(monkeypatch):
    """`_run_finish()` must re-check abandonment before announcing `idle`.

    Freeze `_finish()` mid-flight (deferring spawn), tear the controller down
    with `abandon()`, then let the stale thunk run: it must not emit a state
    change for a controller that is already torn down -- a later task treats
    `VoiceStateChanged(idle)` as the trigger to send a deferred message. It
    must also not call `stop_dictation()` on the service `abandon()` already
    released, which would land in `_run_finish()`'s `except` and report a
    spurious failure after teardown.
    """
    pending = []
    defer = {"on": False}

    def spawn(thunk):
        if defer["on"]:
            pending.append(thunk)
        else:
            thunk()

    audio = FakeAudioService()
    service = FakeDictationService()
    service._audio_service = audio
    controller, events, _ = _controller(monkeypatch, service=service, spawn=spawn)

    controller.start()
    assert controller.state == cvi.STATE_LISTENING

    defer["on"] = True
    controller.stop()
    assert controller.state == cvi.STATE_FINISHING
    assert len(pending) == 1

    controller.abandon()
    assert controller.state == cvi.STATE_IDLE
    assert audio.stop_called is True
    events.clear()

    pending[0]()  # the frozen _finish() thunk finally runs, after teardown

    assert events == []
    assert controller.state == cvi.STATE_IDLE
    assert service.stopped is False  # abandon() had already taken the service


def test_finish_claims_the_service_under_the_state_lock(monkeypatch):
    """The read-and-clear of `self._service` in the stop path must be locked.

    Every other touch of that attribute is serialized against `abandon()`;
    `_finish()`'s was not, so a UI-thread `abandon()` during teardown could
    come away with the same service (double release) or leave `_run_finish()`
    calling `stop_dictation()` on one already released.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()
    events = []
    controller = LockAuditingController(
        emit=events.append,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )
    controller.start()
    assert controller.state == cvi.STATE_LISTENING
    controller.service_touches.clear()

    controller.stop()

    assert controller.service_touches  # the claim really happened...
    assert all(controller.service_touches)  # ...and every touch held the lock
    assert service.stopped is True
    assert controller.state == cvi.STATE_IDLE


# -- Fix round 5: the dependency's stop_dictation() never released capture, --
# -- and the controller trusted it anyway ------------------------------------


def test_stop_releases_capture_even_if_the_service_forgets(monkeypatch):
    """The Console does not trust the dependency to release the microphone.

    LazyLiveDictationService.stop_dictation() historically returned without
    stopping capture, so the controller verifies it independently.
    """
    released = []

    class ForgetfulService:
        def __init__(self, **kwargs):
            self._audio_service = type(
                "R", (), {"stop_recording": lambda s: released.append("stopped")}
            )()

        def start_dictation(self, **callbacks):
            return True

        def stop_dictation(self):
            return None  # deliberately does NOT release capture

    controller, events, _ = _controller(monkeypatch, service=ForgetfulService())
    controller.start()
    controller.stop()

    assert released == ["stopped"]
    assert controller.state == cvi.STATE_IDLE


def test_mid_session_error_releases_capture(monkeypatch):
    """An error while listening must not leave a live recorder behind idle.

    Without this, a retry claims a second service and orphans the first --
    two simultaneously live recorders.
    """
    released = []

    class ErroringService:
        def __init__(self, **kwargs):
            self._audio_service = type(
                "R", (), {"stop_recording": lambda s: released.append("stopped")}
            )()
            self._on_error = None

        def start_dictation(self, **callbacks):
            self._on_error = callbacks["on_error"]
            return True

        def stop_dictation(self):
            return None

    service = ErroringService()
    controller, events, _ = _controller(monkeypatch, service=service)
    controller.start()
    released.clear()

    service._on_error(RuntimeError("transcription model missing"))

    assert released == ["stopped"]
    assert controller.state == cvi.STATE_IDLE


# --------------------------------------------------------------------------
# Model preparation happens in `preparing`, before the microphone opens
#
# The defect this locks in against, measured on a live capture: the model load
# happened lazily on the *first audio chunk*, so a fresh machine spent 155s
# downloading 1.4 GB while the user was already speaking, and then lost the
# whole capture to the stop-side thread join. The microphone was flawless; the
# message blamed it anyway.
# --------------------------------------------------------------------------


class _WarmableService:
    """A dictation service exposing a `transcription_service`, like the real one.

    The property lives on the *class* (as it does on
    `LazyLiveDictationService`), because that is what `warmup_target()` checks
    before touching anything.
    """

    def __init__(self, transcriber=None, gate=None, build_error=None, **kwargs):
        self.kwargs = kwargs
        self.calls: list[str] = []
        self.started = False
        self.start_result = True
        self._transcriber = transcriber if transcriber is not None else _Transcriber()
        self._gate = gate
        self._build_error = build_error
        self._audio_service = type("R", (), {"stop_recording": lambda s: None})()

    @property
    def transcription_service(self):
        self.calls.append("build-transcriber")
        if self._build_error is not None:
            raise self._build_error
        if self._gate is not None:
            self._gate.wait(timeout=5)
        return self._transcriber

    def start_dictation(self, **callbacks):
        self.calls.append("start_dictation")
        self.started = True
        return self.start_result

    def stop_dictation(self):
        return None


class _WaitingHandle:
    waiting_for_executor = True


class _DeferredWarmableService(_WarmableService):
    """Parakeet service that reserves shared execution instead of warming."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.capture_generation = None
        self.uses_deferred_dictation = False

    def reserve_deferred_dictation(self, capture_generation):
        self.calls.append("reserve_deferred_dictation")
        self.capture_generation = capture_generation
        self.uses_deferred_dictation = True
        return _WaitingHandle()


class _Transcriber:
    """Records the warm-up transcription the controller performs."""

    def __init__(self, error=None, gate=None, entered=None):
        self.buffer_calls: list[dict] = []
        self._error = error
        self._gate = gate
        self.entered = entered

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
        self.buffer_calls.append(
            {
                "audio_data": audio_data,
                "sample_rate": sample_rate,
                "channels": channels,
                "sample_width": sample_width,
                "provider": provider,
                "model": model,
                "language": language,
                "provider_kwargs": kwargs,
            }
        )
        if self.entered is not None:
            self.entered.set()
        if self._gate is not None:
            self._gate.wait(timeout=5)
        if self._error is not None:
            raise self._error
        return {"text": ""}


@pytest.fixture(autouse=True)
def _forget_warmed_models():
    """Each test starts as if nothing had ever been warmed in this process."""
    cvi.reset_model_warmup_state()
    yield
    cvi.reset_model_warmup_state()


def test_the_model_is_warmed_before_the_microphone_opens(monkeypatch):
    """Order is the whole fix: warm, *then* start capturing."""
    service = _WarmableService()
    controller, _events, _ = _controller(monkeypatch, service=service)

    controller.start()

    assert service.calls == ["build-transcriber", "start_dictation"]
    assert len(service._transcriber.buffer_calls) == 1
    assert controller.state == cvi.STATE_LISTENING


def test_deferred_parakeet_reserves_before_warmup_and_opens_while_busy(monkeypatch):
    service = _DeferredWarmableService()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start(capture_generation=17)

    assert service.calls == ["reserve_deferred_dictation", "start_dictation"]
    assert service.capture_generation == 17
    assert service._transcriber.buffer_calls == []
    assert service.started is True
    busy = [event for event in events if isinstance(event, cvi.VoiceLocalSTTBusy)]
    assert busy == [
        cvi.VoiceLocalSTTBusy("Local transcription busy — dictation will run next.")
    ]


def test_faster_whisper_still_warms_when_service_has_no_deferred_reservation(
    monkeypatch,
):
    service = _DeferredWarmableService()
    controller, _events, _ = _controller(monkeypatch, service=service)

    controller.start(capture_generation=18)

    assert service.calls == ["build-transcriber", "start_dictation"]
    assert len(service._transcriber.buffer_calls) == 1


def test_the_warm_up_uses_the_resolved_provider_model_and_language(monkeypatch):
    """A warm-up against a different model warms the wrong cache entry."""
    service = _WarmableService()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="faster-whisper",
            model="distil-large-v3",
            language="fr",
            configured_provider="faster-whisper",
            was_overridden=False,
        ),
    )
    controller, _events, _ = _controller(monkeypatch, service=service)

    controller.start()

    call = service._transcriber.buffer_calls[0]
    assert call["provider"] == "faster-whisper"
    assert call["model"] == "distil-large-v3"
    assert call["language"] == "fr"
    # Silence, at the capture's own PCM format -- never real microphone audio.
    assert set(call["audio_data"]) == {0}
    assert call["sample_rate"] == cvi.WARMUP_SAMPLE_RATE
    assert call["sample_width"] == cvi.WARMUP_SAMPLE_WIDTH


def test_the_warm_up_targets_the_service_own_transcriber(monkeypatch):
    """`_model_cache` is per instance; warming a throwaway helps nothing.

    The object warmed must be the identical one `_process_audio_buffer()` will
    reach for, or every press still pays a full model load on its first chunk.
    """
    transcriber = _Transcriber()
    service = _WarmableService(transcriber=transcriber)
    controller, _events, _ = _controller(monkeypatch, service=service)

    controller.start()

    assert service.transcription_service is transcriber
    assert transcriber.buffer_calls, "the service's own transcriber was never warmed"


def test_a_slow_warm_announces_itself_before_it_blocks(monkeypatch):
    """Minutes of silence with no explanation is indistinguishable from a hang."""
    gate = threading.Event()
    entered = threading.Event()
    transcriber = _Transcriber(gate=gate, entered=entered)
    service = _WarmableService(transcriber=transcriber)
    controller, events, _ = _controller(
        monkeypatch,
        service=service,
        spawn=lambda thunk: threading.Thread(target=thunk, daemon=True).start(),
    )

    controller.start()
    assert entered.wait(timeout=5), "the warm-up never ran"

    # The notice is already out while the warm-up is still blocked.
    preparing = [e for e in events if isinstance(e, cvi.VoiceModelPreparing)]
    assert len(preparing) == 1
    assert preparing[0].first_run is True
    assert "speech model" in preparing[0].message.lower()
    assert service.started is False, "capture started before the model was ready"

    gate.set()


def test_the_first_run_message_differs_from_later_presses(monkeypatch):
    """A first-run download warrants different copy from a 1s disk load."""
    service = _WarmableService()
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start()
    controller.stop()
    first = [e for e in events if isinstance(e, cvi.VoiceModelPreparing)][0]
    # One preparation at a time: the next press is refused until the first
    # attempt's daemon releases admission (da28a28595), so wait for that
    # release, the product's own event, before pressing again (TASK-33621.197).
    assert controller._model_preparation.done.wait(5), "native disposal did not finish"

    events.clear()
    controller.start()
    second = [e for e in events if isinstance(e, cvi.VoiceModelPreparing)][0]
    assert controller._model_preparation.done.wait(5)

    assert first.first_run is True
    assert second.first_run is False
    assert first.message != second.message
    assert first.message == cvi.WARMUP_MESSAGE_FIRST_RUN
    assert second.message == cvi.WARMUP_MESSAGE
    # The duration warning is the whole reason a separate first-run string
    # exists, and it does not fit in the chip -- so it rides in `detail`.
    assert "minutes" in first.detail
    assert second.detail == ""


@pytest.mark.parametrize("message", [cvi.WARMUP_MESSAGE_FIRST_RUN, cvi.WARMUP_MESSAGE])
def test_every_preparing_message_fits_the_one_row_chip(message):
    """The chip is 42 cells and one row; longer copy is cut mid-sentence.

    An earlier draft ended on "…(first run may" and lost the duration warning
    entirely. The "◐ " prefix the screen adds counts against the budget.
    """
    assert len(f"◐ {message}") <= cvi.WARMUP_MESSAGE_MAX_CELLS


def test_the_first_run_detail_says_what_the_chip_cannot(monkeypatch):
    """It is only worth splitting if the long half carries the real warning."""
    assert "minutes" in cvi.WARMUP_DETAIL_FIRST_RUN
    assert "recorded" in cvi.WARMUP_DETAIL_FIRST_RUN
    # And it is genuinely too long for the chip -- otherwise merge them.
    assert len(cvi.WARMUP_DETAIL_FIRST_RUN) > cvi.WARMUP_MESSAGE_MAX_CELLS


#: What a real first-run failure looked like (TASK-33621.21): parakeet-mlx
#: swallowed the fetch error and retried the repo id as a local path.
_RAW_LOAD_ERROR = (
    "Failed to load model: [Errno 2] No such file or directory: "
    "'mlx-community/parakeet-tdt-0.6b-v2/config.json'"
)


def _failure_text(events) -> str:
    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1, failures
    return f"{failures[0].reason} {failures[0].remedy}"


def _assert_plain_model_failure(text: str) -> None:
    """One plain sentence about the model, a next step, nothing from the log."""
    lowered = text.lower()
    assert "speech model" in lowered
    assert "try again" in lowered
    assert "nothing was recorded" in lowered
    # Raw diagnostics belong in the log, never in the toast.
    assert "errno" not in lowered
    assert "/" not in text, text
    assert "config.json" not in lowered
    # The capture is not going ahead, so nothing may say it is.
    assert "may be slow" not in lowered
    assert "microphone" not in lowered
    # Hands-free reaches this same failure, so the retry names no one button,
    # and a cause the network does not explain (a bad model name, a corrupt
    # cache) gets a pointer to the control that picks the engine. TASK-45163:
    # that is `dictation.provider` in config.toml -- no Settings panel edits
    # it, so the old "Settings ▸ Speech & TTS" pointer led nowhere.
    assert "press dictate" not in lowered
    assert "dictation.provider in config.toml" in lowered
    assert "speech & tts" not in lowered


def test_a_failed_model_load_is_fatal_and_never_opens_the_microphone(monkeypatch):
    """TASK-33621.21: a warm-up that cannot load the model ends the attempt.

    The warm-up transcribes silence through the transcriber the capture will
    use. When that load fails, recording anyway records into a transcriber
    that already failed -- the live defect: a "may be slow" warning, then a
    streaming load that hung forever. Every press re-warms on a fresh service,
    so this costs one press, not dictation.
    """
    transcriber = _Transcriber(error=RuntimeError(_RAW_LOAD_ERROR))
    service = _WarmableService(transcriber=transcriber)
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start()

    _assert_plain_model_failure(_failure_text(events))
    assert service.started is False, "capture started after a failed model load"
    assert controller.state == cvi.STATE_IDLE
    kinds = [
        type(e).__name__
        for e in events
        if isinstance(e, (cvi.VoiceFailed, cvi.VoiceStateChanged))
    ]
    assert kinds[-2:] == ["VoiceFailed", "VoiceStateChanged"]


def test_a_second_press_after_a_failed_load_fails_the_same_way(monkeypatch):
    """A fresh press after actual disposal can retry (TASK-33621.21 AC#3)."""
    transcriber = _Transcriber(error=RuntimeError(_RAW_LOAD_ERROR))
    service = _WarmableService(transcriber=transcriber)
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start()
    first = _failure_text(events)
    assert controller._model_preparation.done.wait(2), "native disposal did not finish"
    events.clear()
    controller.start()
    second = _failure_text(events)
    assert controller._model_preparation.done.wait(2)

    assert first == second
    assert len(transcriber.buffer_calls) == 2, "the second press never re-warmed"
    assert service.started is False


class _ScriptedProgress:
    """Stands in for an attributed active HTTP artifact's byte counter."""

    def __init__(self, values, then=None):
        self.active = True
        self._values = list(values)
        self._then = then
        self.reads = 0

    def downloaded_bytes(self) -> int:
        self.reads += 1
        if self._values:
            return self._values.pop(0)
        return self._then if self._then is not None else 0


def _threaded_controller(monkeypatch, service, *, stall_seconds, progress):
    monkeypatch.setattr(
        cvi, "model_prepare_stall_seconds", lambda: stall_seconds, raising=False
    )
    monkeypatch.setattr(cvi, "download_progress_probe", lambda: progress, raising=False)
    monkeypatch.setattr(
        cvi.ConsoleVoiceInputController,
        "WARMUP_PROGRESS_POLL_SECONDS",
        0.05,
        raising=False,
    )
    return _controller(
        monkeypatch,
        service=service,
        spawn=lambda thunk: threading.Thread(target=thunk, daemon=True).start(),
    )


@pytest.mark.bootstrap_profile
def test_opaque_loading_is_not_a_download_stall(monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    service = _WarmableService(transcriber=_Transcriber(gate=gate, entered=entered))
    progress = _ScriptedProgress([0])
    progress.active = False
    controller, events, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=0.05, progress=progress
    )
    try:
        controller.start()
        assert entered.wait(5)
        time.sleep(0.2)
        assert controller.state == cvi.STATE_PREPARING
        assert not any(isinstance(e, cvi.VoiceFailed) for e in events)
    finally:
        controller.abandon()
        gate.set()
        time.sleep(0.1)


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("late_error", [None, RuntimeError("late private failure")])
@pytest.mark.parametrize("ending", ["cancel", "timeout"])
def test_cancel_retains_physical_work_across_controller_replacement(
    monkeypatch, late_error, ending
):
    gate, entered = threading.Event(), threading.Event()
    first = _WarmableService(
        transcriber=_Transcriber(gate=gate, entered=entered, error=late_error)
    )
    controller, events, _ = _threaded_controller(
        monkeypatch,
        first,
        stall_seconds=0.1,
        progress=_ScriptedProgress([0]) if ending == "timeout" else None,
    )
    second = _WarmableService()
    try:
        controller.start()
        assert entered.wait(5)
        if ending == "cancel":
            controller.abandon()
        else:
            assert _wait_for_state(controller, cvi.STATE_IDLE, 3) == cvi.STATE_IDLE
        assert not controller.maintenance_ready
        replacement, newer_events, _ = _controller(monkeypatch, service=second)
        replacement.start()
        assert (
            second._transcriber.buffer_calls == []
        ), "retry overlapped retained native work"
        assert second.started is False
        assert "still finishing" in _failure_text(newer_events)
        frozen = list(events)
    finally:
        gate.set()
        time.sleep(0.2)
    assert events == frozen
    assert first.started is False
    retry, _, _ = _controller(monkeypatch, service=_WarmableService())
    retry.start()
    assert retry.state == cvi.STATE_LISTENING
    retry.abandon()


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_abandoned_cleanup_retains_admission_until_disposal(monkeypatch, cleanup_fails):
    # A failed cleanup intentionally holds this process's admission until exit;
    # give this terminal control its own admission owner.
    monkeypatch.setattr(cvi, "_MODEL_PREPARATION_ADMISSION", threading.Lock())
    monkeypatch.setattr(cvi, "_ACTIVE_MODEL_PREPARATION", None)
    gate, entered = threading.Event(), threading.Event()
    cleaning, dispose, disposed = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    cleanup_threads = []

    class ResourceTranscriber(_Transcriber):
        def cleanup(self):
            cleanup_threads.append(threading.current_thread())
            cleaning.set()
            assert dispose.wait(5)
            if cleanup_fails:
                raise RuntimeError("private cleanup detail")
            disposed.set()

    service = _WarmableService(
        transcriber=ResourceTranscriber(gate=gate, entered=entered)
    )
    controller, _, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=1, progress=None
    )
    try:
        controller.start()
        assert entered.wait(5)
        controller.abandon()
        gate.set()
        assert cleaning.wait(5)
        assert cleanup_threads == [
            controller._model_preparation.thread
        ], "cleanup escaped the retained daemon"
        assert not controller.maintenance_ready
        replacement_service = _WarmableService()
        replacement, _, _ = _controller(monkeypatch, service=replacement_service)
        replacement.start()
        assert replacement_service._transcriber.buffer_calls == []
        dispose.set()
        work = controller._model_preparation
        work.thread.join(3)
        assert not work.thread.is_alive()
        assert controller.maintenance_ready is not cleanup_fails
        retry_service = _WarmableService()
        retry, notices, _ = _controller(monkeypatch, service=retry_service)
        retry.start()
        if cleanup_fails:
            assert retry_service._transcriber.buffer_calls == []
            assert "restart" in _failure_text(notices)
            assert not disposed.is_set()
        else:
            assert disposed.is_set()
            assert work.released and work.transcriber is None
            assert retry.state == cvi.STATE_LISTENING
            retry.abandon()
    finally:
        gate.set()
        dispose.set()


@pytest.mark.bootstrap_profile
def test_completed_artifact_does_not_time_out_native_loading(monkeypatch, tmp_path):
    from tldw_chatbook.Utils.model_download_guard import HubDownloadProgress

    target = tmp_path / "speech.incomplete"
    target.write_bytes(b"")
    progress = HubDownloadProgress(artifacts=(target,))
    gate, entered = threading.Event(), threading.Event()
    service = _WarmableService(transcriber=_Transcriber(gate=gate, entered=entered))
    controller, events, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=0.15, progress=progress
    )
    try:
        controller.start()
        assert entered.wait(5)
        target.write_bytes(b"downloaded")
        target.rename(target.with_suffix(""))
        time.sleep(0.35)
        assert controller.state == cvi.STATE_PREPARING
        assert any(
            isinstance(e, cvi.VoiceModelPreparing) and e.message == cvi.WARMUP_MESSAGE
            for e in events
        )
    finally:
        controller.abandon()
        gate.set()
        assert controller._model_preparation.done.wait(3)


@pytest.mark.bootstrap_profile
def test_cancel_after_native_return_retires_without_waiting_for_handoff(monkeypatch):
    returned, handoff = threading.Event(), threading.Event()
    original = cvi.ConsoleVoiceInputController._run_warmup_off_the_executor
    cleanup, releases = [], []

    class ResourceTranscriber(_Transcriber):
        def cleanup(self):
            cleanup.append(threading.current_thread())

    def delayed_result(self, *args):
        result = original(self, *args)
        returned.set()
        assert handoff.wait(5)
        return result

    monkeypatch.setattr(
        cvi.ConsoleVoiceInputController, "_run_warmup_off_the_executor", delayed_result
    )
    service = _WarmableService(transcriber=ResourceTranscriber())
    service.abandon = lambda: releases.append("released")
    controller, events, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=1, progress=None
    )
    try:
        controller.start()
        assert returned.wait(5)
        work = controller._model_preparation
        controller.abandon()
        frozen = list(events)
        assert work.done.wait(3), "Cancel left the daemon waiting for the caller"
        assert cleanup == [work.thread]
        assert releases == ["released"]
        handoff.set()
        time.sleep(0.1)
        assert service.started is False
        assert events == frozen
        assert releases == ["released"], "late logical return disposed twice"
    finally:
        handoff.set()


@pytest.mark.bootstrap_profile
def test_cancel_after_preparation_acceptance_never_enters_capture(monkeypatch):
    prepared, resume, caller_done = (threading.Event() for _ in range(3))
    cleanup = []
    original = cvi.ConsoleVoiceInputController._prepare_speech_model

    class ResourceTranscriber(_Transcriber):
        def cleanup(self):
            cleanup.append(threading.current_thread())

    def paused(self, *args):
        result = original(self, *args)
        prepared.set()
        assert resume.wait(5)
        return result

    def spawn(thunk):
        def run():
            try:
                thunk()
            finally:
                caller_done.set()

        threading.Thread(target=run, daemon=True).start()

    monkeypatch.setattr(
        cvi.ConsoleVoiceInputController, "_prepare_speech_model", paused
    )
    service = _WarmableService(transcriber=ResourceTranscriber())
    controller, events, _ = _controller(monkeypatch, service=service, spawn=spawn)
    try:
        controller.start()
        assert prepared.wait(5)
        controller.abandon()
        frozen = list(events)
        assert not caller_done.is_set(), "Cancel waited for the paused caller"
    finally:
        resume.set()
        assert caller_done.wait(3)
    assert not service.started, "retired prepared service entered capture"
    work = controller._model_preparation
    assert work.done.wait(3)
    assert cleanup == [work.thread]
    assert events == frozen


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("boundary", ["audio", "streaming"])
def test_real_service_rechecks_retirement_after_blocking_initialization(
    monkeypatch, boundary
):
    from Tests.Audio.test_dictation_lazy_transcription import (
        _build_service,
        _FakeRecorder,
        _FakeTranscriptionService,
    )

    entered, resume, caller_done = (threading.Event() for _ in range(3))
    mic_entries, cleanup = [], []

    class Transcriber(_FakeTranscriptionService):
        def create_streaming_transcriber(self, **kwargs):
            if boundary == "streaming":
                entered.set()
                assert resume.wait(5)
            return super().create_streaming_transcriber(**kwargs)

        def cleanup(self):
            cleanup.append(threading.current_thread())

    class Recorder(_FakeRecorder):
        def start_recording(self, callback):
            mic_entries.append("entered")
            return super().start_recording(callback)

    recorder = Recorder()
    service = _build_service(monkeypatch, Transcriber(), recorder=recorder)
    if boundary == "audio":

        def build_recorder(**kwargs):
            entered.set()
            assert resume.wait(5)
            return recorder

        service._audio_service = None
        service._recorder_factory = build_recorder

    def spawn(thunk):
        def run():
            try:
                thunk()
            finally:
                caller_done.set()

        threading.Thread(target=run, daemon=True).start()

    controller, events, _ = _controller(monkeypatch, service=service, spawn=spawn)
    try:
        controller.start()
        assert entered.wait(5)
        controller.abandon()
        frozen = list(events)
        assert caller_done.wait(1), "logical retirement joined service initialization"
    finally:
        resume.set()
        assert caller_done.wait(3)
    work = controller._model_preparation
    assert work.done.wait(3)
    assert mic_entries == []
    assert cleanup == [work.thread]
    assert events == frozen


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_warmup_opt_out_cannot_bypass_retained_preparation(monkeypatch, cleanup_fails):
    monkeypatch.setattr(cvi, "_MODEL_PREPARATION_ADMISSION", threading.Lock())
    monkeypatch.setattr(cvi, "_ACTIVE_MODEL_PREPARATION", None)
    monkeypatch.setattr(cvi, "warm_before_capture_enabled", lambda: True)
    gate, entered = threading.Event(), threading.Event()

    class ResourceTranscriber(_Transcriber):
        def cleanup(self):
            if cleanup_fails:
                raise RuntimeError("private cleanup detail")

    service = _WarmableService(
        transcriber=ResourceTranscriber(gate=gate, entered=entered)
    )
    controller, _, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=1, progress=None
    )
    try:
        controller.start()
        assert entered.wait(5)
        controller.abandon()
        work = controller._model_preparation
        if cleanup_fails:
            gate.set()
            work.thread.join(3)
            assert work.cleanup_failed
        monkeypatch.setattr(cvi, "warm_before_capture_enabled", lambda: False)
        retry_service = _WarmableService()
        retry, events, _ = _controller(monkeypatch, service=retry_service)
        retry.start()
        assert not retry_service.started, "opt-out bypassed retained physical ownership"
        assert retry_service._transcriber.buffer_calls == []
        assert ("restart" if cleanup_fails else "still finishing") in _failure_text(
            events
        )
    finally:
        gate.set()
        work.thread.join(3)
    if not cleanup_fails:
        assert work.done.is_set()
        available_service = _WarmableService()
        available, _, _ = _controller(monkeypatch, service=available_service)
        available.start()
        assert available_service.started
        available.abandon()


@pytest.mark.bootstrap_profile
def test_unrelated_download_cannot_keep_an_owned_artifact_alive(monkeypatch, tmp_path):
    from tldw_chatbook.Utils.model_download_guard import HubDownloadProgress

    target, other = tmp_path / "target.incomplete", tmp_path / "other.incomplete"
    target.write_bytes(b"")
    progress = HubDownloadProgress(artifacts=(target,))
    gate, entered = threading.Event(), threading.Event()
    service = _WarmableService(transcriber=_Transcriber(gate=gate, entered=entered))
    controller, events, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=0.15, progress=progress
    )
    try:
        controller.start()
        assert entered.wait(5)
        for count in range(30):
            other.write_bytes(b"x" * (count + 1))
            if controller.state == cvi.STATE_IDLE:
                break
            time.sleep(0.02)
        assert controller.state == cvi.STATE_IDLE
        assert "no download progress" in _failure_text(events)
        assert progress.downloaded_bytes() == 0
    finally:
        gate.set()
        assert controller._model_preparation.done.wait(3)


def _wait_for_state(controller, state, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and controller.state != state:
        time.sleep(0.02)
    return controller.state


@pytest.mark.bootstrap_profile
def test_retired_admitted_capture_keeps_model_until_processor_finishes(monkeypatch):
    from Tests.Audio.test_dictation_lazy_transcription import (
        _build_service,
        _FakeRecorder,
        _FakeTranscriptionService,
    )

    admitted, finish_start, stopped = (threading.Event() for _ in range(3))
    processing, finish_processor, processor_done = (threading.Event() for _ in range(3))
    disposed, caller_done = threading.Event(), threading.Event()
    cleanup_threads = []

    class Transcriber(_FakeTranscriptionService):
        def cleanup(self):
            cleanup_threads.append(threading.current_thread())
            disposed.set()

    class Recorder(_FakeRecorder):
        def start_recording(self, callback):
            admitted.set()
            assert finish_start.wait(5)
            return super().start_recording(callback)

        def stop_recording(self):
            result = super().stop_recording()
            stopped.set()
            return result

    service = _build_service(monkeypatch, Transcriber(), recorder=Recorder())

    def process():
        processing.set()
        assert finish_processor.wait(5)
        processor_done.set()

    monkeypatch.setattr(service, "_processing_loop", process)

    def spawn(thunk):
        def run():
            try:
                thunk()
            finally:
                caller_done.set()

        threading.Thread(target=run, daemon=True).start()

    controller, events, _ = _controller(monkeypatch, service=service, spawn=spawn)
    try:
        controller.start()
        assert admitted.wait(3) and processing.wait(3)
        controller.abandon()
        frozen = list(events)
        assert caller_done.wait(1), "Cancel joined the admitted device call"
        work = controller._model_preparation
        finish_start.set()
        assert stopped.wait(3)
        assert not disposed.is_set(), "model disposed while capture processor was live"
        assert not controller.maintenance_ready
        replacement = _WarmableService()
        retry, _, _ = _controller(monkeypatch, service=replacement)
        retry.start()
        assert not replacement.started
    finally:
        finish_start.set()
        finish_processor.set()
    assert processor_done.wait(3)
    assert work.done.wait(3)
    assert disposed.is_set() and cleanup_threads == [work.thread]
    assert events == frozen


def test_a_load_that_stops_making_progress_fails_within_the_bound(monkeypatch):
    """An attributed active HTTP download has an inactivity bound.

    The live hang was a load blocked on a lock forever, with a 0-byte
    `.incomplete` beside it. This scripted observer attests that the artifact
    belongs to this attempt. Its inactivity ends with a plain error and the
    microphone stays closed even if the stuck call finishes later. Opaque
    provider/native loading is deliberately outside this deadline.
    """
    gate = threading.Event()
    entered = threading.Event()
    transcriber = _Transcriber(gate=gate, entered=entered)
    service = _WarmableService(transcriber=transcriber)
    controller, events, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=0.3, progress=_ScriptedProgress([0])
    )

    try:
        controller.start()
        assert entered.wait(timeout=5), "the warm-up never ran"
        state = _wait_for_state(controller, cvi.STATE_IDLE, timeout=3.0)

        assert state == cvi.STATE_IDLE, "preparing outlived the stall bound"
        text = _failure_text(events)
        _assert_plain_model_failure(text)
        # Say what the attributed observer measured; unknown caches and
        # post-download loading cannot earn this download-stall outcome.
        assert "no download progress" in text.lower()
        assert "background preparation may still be finishing" in text.lower()
        assert service.started is False
    finally:
        gate.set()
    # The stuck load finishing afterwards must not resurrect the capture.
    time.sleep(0.2)
    assert service.started is False
    assert controller.state == cvi.STATE_IDLE


def test_a_download_that_keeps_growing_is_shown_and_never_cut_off(monkeypatch):
    """A real download outlasts the stall bound as long as bytes keep landing.

    Each growth resets the stall clock and repaints the chip with the bytes
    downloaded so far; the capture starts once the load completes.
    """
    gate = threading.Event()
    entered = threading.Event()
    transcriber = _Transcriber(gate=gate, entered=entered)
    service = _WarmableService(transcriber=transcriber)
    growth = [0] + [n * 40_000_000 for n in range(1, 30)]
    controller, events, _ = _threaded_controller(
        monkeypatch,
        service,
        stall_seconds=0.3,
        progress=_ScriptedProgress(growth, then=growth[-1]),
    )

    try:
        controller.start()
        assert entered.wait(timeout=5), "the warm-up never ran"
        # Well past the 0.3 s bound, but the download is still growing.
        time.sleep(0.9)
        assert controller.state == cvi.STATE_PREPARING
        assert [e for e in events if isinstance(e, cvi.VoiceFailed)] == []
    finally:
        gate.set()
    state = _wait_for_state(controller, cvi.STATE_LISTENING, timeout=3.0)

    assert state == cvi.STATE_LISTENING
    assert service.started is True
    progress = [
        e.message
        for e in events
        if isinstance(e, cvi.VoiceModelPreparing) and "MB" in e.message
    ]
    assert progress, "the running download was never shown"
    assert progress[0].startswith("Downloading speech model")
    assert all(
        len(f"◐ {message}") <= cvi.WARMUP_MESSAGE_MAX_CELLS for message in progress
    )
    # Repainted only when the shown size changes, not on every poll.
    assert len(progress) == len(set(progress))


def test_a_pause_inside_a_download_restarts_the_stall_clock(monkeypatch):
    """Growth resets the clock: a pause is measured from the last growth.

    A real download stalls briefly (a slow mirror, a reconnect). Here the
    first burst alone outlasts the bound and the pause after it does not, so
    a clock that kept counting from the start of the load would end a
    healthy download in that pause. The previous test cannot tell: every one
    of its polls grows.
    """
    gate = threading.Event()
    entered = threading.Event()
    transcriber = _Transcriber(gate=gate, entered=entered)
    service = _WarmableService(transcriber=transcriber)
    step = 40_000_000
    # One baseline read, a burst of at least 0.6 s (twelve 0.05 s polls),
    # a three-poll pause, then a second burst that outlives the test.
    first_burst = [n * step for n in range(1, 13)]
    pause = [first_burst[-1]] * 3
    second_burst = [first_burst[-1] + n * step for n in range(1, 200)]
    script = [0, *first_burst, *pause, *second_burst]
    progress = _ScriptedProgress(script, then=second_burst[-1])
    controller, events, _ = _threaded_controller(
        monkeypatch, service, stall_seconds=0.6, progress=progress
    )
    past_the_pause = 1 + len(first_burst) + len(pause) + 4

    try:
        controller.start()
        assert entered.wait(timeout=5), "the warm-up never ran"
        deadline = time.monotonic() + 5
        while progress.reads < past_the_pause and time.monotonic() < deadline:
            if controller.state != cvi.STATE_PREPARING:
                break
            time.sleep(0.02)

        assert [e for e in events if isinstance(e, cvi.VoiceFailed)] == [], (
            "a pause shorter than the bound ended a download that was growing"
        )
        assert controller.state == cvi.STATE_PREPARING
        assert progress.reads >= past_the_pause
    finally:
        gate.set()
    assert _wait_for_state(controller, cvi.STATE_LISTENING, timeout=3.0) == (
        cvi.STATE_LISTENING
    )
    assert service.started is True


#: TASK-33621.21 AC#1 (owner decision, 2026-11-20): the copy a long quiet
#: preparation ends up showing. Pinned literally, not via the module constant,
#: so a build without the note fails on the missing note, not on an import.
_STILL_PREPARING = "Still preparing… or Cancel"


def _still_preparing_notes(events) -> list:
    return [
        e
        for e in events
        if isinstance(e, cvi.VoiceModelPreparing) and e.message == _STILL_PREPARING
    ]


def _wait_for_note(events, timeout: float) -> list:
    deadline = time.monotonic() + timeout
    while not _still_preparing_notes(events) and time.monotonic() < deadline:
        time.sleep(0.02)
    return _still_preparing_notes(events)


def _quiet_controller(monkeypatch, service, *, notice_seconds, progress=None):
    """A threaded controller whose still-preparing note fires after `notice_seconds`."""
    monkeypatch.setattr(
        cvi.ConsoleVoiceInputController,
        "WARMUP_STILL_PREPARING_SECONDS",
        notice_seconds,
        raising=False,
    )
    return _threaded_controller(
        monkeypatch, service, stall_seconds=0.3, progress=progress
    )


def test_a_long_quiet_load_says_it_is_still_preparing_and_keeps_waiting(monkeypatch):
    """TASK-33621.21 AC#1: after N, a note -- the attempt does not fail.

    Current adapters show no download progress (ADR-284), so the chip reads
    "Loading speech model…" for as long as the native load runs and nothing
    bounds it. After `WARMUP_STILL_PREPARING_SECONDS` the chip says the load is
    still going and names the way out. The attempt keeps waiting: no failure,
    no capture yet, and the capture starts once the load returns.
    """
    gate, entered = threading.Event(), threading.Event()
    service = _WarmableService(transcriber=_Transcriber(gate=gate, entered=entered))
    controller, events, _ = _quiet_controller(monkeypatch, service, notice_seconds=0.4)

    try:
        started = time.monotonic()
        controller.start()
        assert entered.wait(timeout=5), "the warm-up never ran"
        time.sleep(0.1)
        assert _still_preparing_notes(events) == [], "the note came before N"

        notes = _wait_for_note(events, timeout=3.0)

        assert notes, "a long quiet load never said it was still preparing"
        assert time.monotonic() - started >= 0.4
        assert len(f"◐ {_STILL_PREPARING}") <= cvi.WARMUP_MESSAGE_MAX_CELLS
        # Several more progress checks: shown once, not re-emitted every poll.
        time.sleep(0.25)
        assert len(_still_preparing_notes(events)) == 1
        assert controller.state == cvi.STATE_PREPARING
        assert [e for e in events if isinstance(e, cvi.VoiceFailed)] == []
        assert service.started is False
    finally:
        gate.set()
    assert _wait_for_state(controller, cvi.STATE_LISTENING, timeout=3.0) == (
        cvi.STATE_LISTENING
    )
    assert service.started is True


def test_the_still_preparing_clock_restarts_when_visible_progress_ends(monkeypatch):
    """The note never covers a download that is visibly landing bytes.

    An attributed download shows its size while it grows, past N. When it
    stops being observable (the artifact completed, native loading follows),
    the quiet time is counted from then, so the note comes N after the bytes
    stopped -- not at once because the attempt is already older than N.
    """
    gate, entered = threading.Event(), threading.Event()
    service = _WarmableService(transcriber=_Transcriber(gate=gate, entered=entered))
    growth = [0] + [n * 40_000_000 for n in range(1, 18)]
    progress = _ScriptedProgress(growth, then=growth[-1])
    controller, events, _ = _quiet_controller(
        monkeypatch, service, notice_seconds=0.4, progress=progress
    )

    try:
        controller.start()
        assert entered.wait(timeout=5), "the warm-up never ran"
        # 0.6 s of growth: longer than N, so a clock from the start would fire.
        time.sleep(0.6)
        assert controller.state == cvi.STATE_PREPARING
        assert _still_preparing_notes(events) == [], "the note covered a download"
        assert any(
            isinstance(e, cvi.VoiceModelPreparing) and "MB" in e.message
            for e in events
        ), "the growing download was never shown"
        progress.active = False
        quiet_from = time.monotonic()

        notes = _wait_for_note(events, timeout=3.0)

        assert notes, "the quiet load after the download never got the note"
        assert time.monotonic() - quiet_from >= 0.35
        assert [e for e in events if isinstance(e, cvi.VoiceFailed)] == []
    finally:
        gate.set()
    assert _wait_for_state(controller, cvi.STATE_LISTENING, timeout=3.0) == (
        cvi.STATE_LISTENING
    )


@pytest.mark.parametrize("raw", [0, -5, "soon", float("nan"), float("inf"), None])
def test_an_invalid_stall_bound_falls_back_to_the_default(monkeypatch, raw):
    settings = {}
    if raw is not None:
        settings["dictation.model_prepare_stall_seconds"] = raw
    _stub_settings(monkeypatch, settings)

    assert cvi.model_prepare_stall_seconds() == cvi.DEFAULT_MODEL_PREPARE_STALL_SECONDS


def test_a_configured_stall_bound_is_used(monkeypatch):
    _stub_settings(monkeypatch, {"dictation.model_prepare_stall_seconds": "300"})

    assert cvi.model_prepare_stall_seconds() == 300.0


def test_a_transcriber_that_cannot_be_built_is_a_fatal_model_problem(monkeypatch):
    """`LazyLiveDictationService.transcription_service` raises on missing models.

    This half stays fatal: models genuinely absent is strong evidence, and
    opening a microphone against a transcriber that cannot exist would record
    into a void -- the original defect.
    """
    service = _WarmableService(build_error=RuntimeError("models are not installed"))
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start()

    text = _failure_text(events)
    _assert_plain_model_failure(text)
    assert "models are not installed" not in text
    assert service.started is False
    assert controller.state == cvi.STATE_IDLE


def test_a_fatal_warm_up_failure_still_ends_idle_with_failed_first(monkeypatch):
    """The ordering invariant the UI's deferred send depends on."""
    service = _WarmableService(build_error=RuntimeError("boom"))
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start()

    kinds = [
        type(e).__name__
        for e in events
        if isinstance(e, (cvi.VoiceFailed, cvi.VoiceStateChanged))
    ]
    assert kinds[-2:] == ["VoiceFailed", "VoiceStateChanged"]
    assert events[-1].state == cvi.STATE_IDLE
    assert controller.state == cvi.STATE_IDLE


def test_warming_can_be_turned_off_entirely(monkeypatch):
    """`dictation.warm_model_before_capture = false` is the escape hatch."""
    service = _WarmableService()
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "dictation.warm_model_before_capture": False,
        },
    )
    events = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )

    controller.start()

    assert service._transcriber.buffer_calls == []
    assert service.calls == ["start_dictation"]
    assert [e for e in events if isinstance(e, cvi.VoiceModelPreparing)] == []
    assert controller.state == cvi.STATE_LISTENING


@pytest.mark.parametrize("value", [True, "true", "yes", 1, None])
def test_warming_stays_on_for_anything_but_an_explicit_off(monkeypatch, value):
    """Default and truthy values must all warm; only an explicit off disables."""
    service = _WarmableService()
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    settings = {"transcription.default_provider": "faster-whisper"}
    if value is not None:
        settings["dictation.warm_model_before_capture"] = value
    _stub_settings(monkeypatch, settings)
    controller = cvi.ConsoleVoiceInputController(
        emit=lambda _e: None,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )

    controller.start()

    assert service._transcriber.buffer_calls, "warm-up was skipped"


def test_the_warm_up_never_blocks_the_calling_thread_to_the_end(monkeypatch):
    """The load runs on a daemon thread so quitting mid-download can exit.

    `_run_begin` runs on the default asyncio executor, and `asyncio.run()`
    joins that executor at shutdown -- a 155s download directly on it means a
    dead terminal until it finishes. Abandoning must release this frame while
    the load is still running.
    """
    gate = threading.Event()
    entered = threading.Event()
    transcriber = _Transcriber(gate=gate, entered=entered)
    service = _WarmableService(transcriber=transcriber)
    controller, _events, _ = _controller(
        monkeypatch,
        service=service,
        spawn=lambda thunk: threading.Thread(target=thunk, daemon=True).start(),
    )
    warm_threads_before = {t.name for t in threading.enumerate()}

    controller.start()
    assert entered.wait(timeout=5)

    # The load is on a *daemon* thread, so the interpreter can exit past it.
    warm_threads = [
        t
        for t in threading.enumerate()
        if t.name not in warm_threads_before and "Warmup" in t.name
    ]
    assert warm_threads, "the warm-up did not get its own thread"
    assert all(t.daemon for t in warm_threads)

    controller.abandon()
    # Abandon returns while the load is still blocked -- that is the point.
    assert not gate.is_set()
    gate.set()


def test_a_failed_warm_up_is_still_a_first_run_next_time(monkeypatch):
    """Only a model that actually loaded may downgrade the first-run message."""
    transcriber = _Transcriber(error=RuntimeError("boom"))
    service = _WarmableService(transcriber=transcriber)
    controller, events, _ = _controller(monkeypatch, service=service)

    controller.start()
    controller.stop()
    # One preparation at a time: the next press is refused until the first
    # attempt's daemon releases admission (da28a28595), so wait for that
    # release, the product's own event, before pressing again (TASK-33621.197).
    assert controller._model_preparation.done.wait(2), "native disposal did not finish"
    events.clear()
    controller.start()

    preparing = [e for e in events if isinstance(e, cvi.VoiceModelPreparing)]
    assert preparing and preparing[0].first_run is True


def test_a_service_without_a_transcriber_is_warmed_silently(monkeypatch):
    """Services that expose no transcriber (fakes) must still start normally."""
    controller, events, service = _controller(monkeypatch)

    controller.start()

    assert service.started is True
    assert [e for e in events if isinstance(e, cvi.VoiceModelPreparing)] == []
    assert controller.state == cvi.STATE_LISTENING


def test_abandon_during_a_long_warm_up_never_opens_the_microphone(monkeypatch):
    """A minutes-long first run gives unmount plenty of room to land."""
    gate = threading.Event()
    entered = threading.Event()
    transcriber = _Transcriber(gate=gate, entered=entered)
    service = _WarmableService(transcriber=transcriber)
    controller, _events, _ = _controller(
        monkeypatch,
        service=service,
        spawn=lambda thunk: threading.Thread(target=thunk, daemon=True).start(),
    )

    controller.start()
    assert entered.wait(timeout=5)
    controller.abandon()
    gate.set()

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and controller.state != cvi.STATE_IDLE:
        time.sleep(0.01)
    time.sleep(0.1)

    assert service.started is False
    assert controller.state == cvi.STATE_IDLE


def test_a_raising_preparing_emit_does_not_abort_the_start(monkeypatch):
    """Progress copy is cosmetic; a plumbing error in it must not cost the capture."""
    service = _WarmableService()
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    def emit(event):
        if isinstance(event, cvi.VoiceModelPreparing):
            raise RuntimeError("chip exploded")

    controller = cvi.ConsoleVoiceInputController(
        emit=emit,
        spawn=lambda thunk: thunk(),
        service_factory=lambda **kwargs: service,
    )

    controller.start()

    assert service.started is True
    assert controller.state == cvi.STATE_LISTENING


# --------------------------------------------------------------------------
# The stop-side outcome the caller needs to tell three failures apart
# --------------------------------------------------------------------------


class _ReportingService(_WarmableService):
    """Returns a `DictationResult`-shaped object from `stop_dictation()`."""

    def __init__(self, result=None, **kwargs):
        super().__init__(**kwargs)
        self._result = result

    def stop_dictation(self):
        return self._result


def test_capture_outcome_defaults_to_unknown_when_nothing_is_reported(monkeypatch):
    controller, _events, _ = _controller(monkeypatch, service=_WarmableService())

    controller.start()
    controller.stop()

    outcome = controller.last_capture_outcome
    assert outcome.captured_bytes is None
    assert outcome.transcription_complete is True


def test_capture_outcome_carries_the_services_byte_count_and_completion(monkeypatch):
    from types import SimpleNamespace

    service = _ReportingService(
        result=SimpleNamespace(captured_bytes=51840, transcription_complete=False)
    )
    controller, _events, _ = _controller(monkeypatch, service=service)

    controller.start()
    controller.stop()

    outcome = controller.last_capture_outcome
    assert outcome.captured_bytes == 51840
    assert outcome.transcription_complete is False


def test_capture_outcome_is_reset_by_the_next_start(monkeypatch):
    """A stale "did not finish" must not condemn the following capture."""
    from types import SimpleNamespace

    service = _ReportingService(
        result=SimpleNamespace(captured_bytes=10, transcription_complete=False)
    )
    controller, _events, _ = _controller(monkeypatch, service=service)
    controller.start()
    controller.stop()
    assert controller.last_capture_outcome.transcription_complete is False

    controller.start()

    assert controller.last_capture_outcome.transcription_complete is True
    assert controller.last_capture_outcome.captured_bytes is None


def test_a_raising_stop_dictation_still_releases_the_microphone(monkeypatch):
    """The claimed service must not be orphaned when `stop_dictation()` throws.

    `_run_finish()` claims the service before stopping it, so nothing else will
    ever release it. `Thread.join(timeout=nan)` -> ValueError is one real way
    to land here, and it used to leave a live recorder behind an idle machine.
    """
    released = []

    class _ThrowingStopService(_WarmableService):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._audio_service = type(
                "R", (), {"stop_recording": lambda s: released.append("stopped")}
            )()

        def stop_dictation(self):
            raise ValueError("timeout must be a non-negative number")

    controller, events, service = _controller(
        monkeypatch, service=_ThrowingStopService()
    )
    controller.start()
    # Until model preparation finishes, `_release` only defers the release to
    # the preparation thread; under load that thread can still be running.
    assert controller._model_preparation.done.wait(5), "model preparation hung"
    released.clear()
    events.clear()

    controller.stop()

    assert released == ["stopped"]
    assert controller.state == cvi.STATE_IDLE
    failures = [e for e in events if isinstance(e, cvi.VoiceFailed)]
    assert len(failures) == 1


class _RetryTranscriber(_Transcriber):
    def __init__(self, texts):
        super().__init__()
        self._texts = list(texts)

    def transcribe_buffer(self, *args, **kwargs):
        super().transcribe_buffer(*args, **kwargs)
        return {"text": self._texts.pop(0)}


class _RetryableStopService(_DeferredWarmableService):
    def __init__(self, failure, transcriber, **kwargs):
        super().__init__(transcriber=transcriber, **kwargs)
        self._failure = failure

    def stop_dictation(self):
        raise self._failure


def _retryable_stop_service():
    from tldw_chatbook.STT.contracts import BufferAudioSource
    from tldw_chatbook.STT.dispatch_coordinator import (
        RetryableDictationBuffer,
        RetryableDictationFailure,
    )

    retry_buffer = RetryableDictationBuffer(
        BufferAudioSource(b"\x01\x00\x02\x00\x03\x00\x04\x00", 16_000, 1, 2),
        (2, 4),
    )
    transcriber = _RetryTranscriber(["failed segment", "pending segment"])
    return _RetryableStopService(
        RetryableDictationFailure(retry_buffer),
        transcriber,
    ), transcriber


def test_retryable_parakeet_failure_exposes_one_bounded_faster_whisper_retry(
    monkeypatch,
):
    service, transcriber = _retryable_stop_service()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, events, _ = _controller(monkeypatch, service=service)
    controller.start(capture_generation=19)
    events.clear()

    controller.stop()

    failures = [event for event in events if isinstance(event, cvi.VoiceFailed)]
    assert failures == [
        cvi.VoiceFailed(
            reason="Parakeet transcription failed.",
            retry_available=True,
        )
    ]
    assert controller.retry_available is True
    assert transcriber.buffer_calls == []

    transcript = controller.retry_with_faster_whisper()

    assert transcript == "failed segment pending segment"
    assert [call["audio_data"] for call in transcriber.buffer_calls] == [
        b"\x01\x00\x02\x00",
        b"\x03\x00\x04\x00",
    ]
    assert all(
        call["provider"] == "faster-whisper" for call in transcriber.buffer_calls
    )
    assert all(call["model"] == "base" for call in transcriber.buffer_calls)
    assert all(
        call["provider_kwargs"] == {"local_files_only": True}
        for call in transcriber.buffer_calls
    )
    assert controller.retry_available is False


def test_retry_preserves_logical_segment_texts_for_the_console_adapter(monkeypatch):
    service, transcriber = _retryable_stop_service()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, _events, _ = _controller(monkeypatch, service=service)
    controller.start(capture_generation=32)
    controller.stop()

    texts = controller.retry_segments_with_faster_whisper()

    assert texts == ("failed segment", "pending segment")
    assert [call["audio_data"] for call in transcriber.buffer_calls] == [
        b"\x01\x00\x02\x00",
        b"\x03\x00\x04\x00",
    ]
    assert controller.retry_available is False


def test_retry_closure_does_not_retain_the_finished_dictation_service(monkeypatch):
    service, transcriber = _retryable_stop_service()
    service.language = "fr"
    service_box = [service]
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    monkeypatch.setattr(
        cvi,
        "_faster_whisper_model_is_local",
        lambda _model: True,
        raising=False,
    )
    _stub_settings(monkeypatch, {"transcription.default_provider": "parakeet-onnx"})

    def _service_factory(**kwargs):
        built = service_box.pop()
        built.kwargs = kwargs
        return built

    controller = cvi.ConsoleVoiceInputController(
        emit=lambda _event: None,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="fr",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller.start(capture_generation=29)
    controller.stop()
    service_ref = weakref.ref(service)

    del service
    gc.collect()

    assert service_ref() is None
    assert controller.retry_with_faster_whisper() == "failed segment pending segment"
    assert all(call["language"] == "fr" for call in transcriber.buffer_calls)


def test_retry_execution_failure_is_fixed_and_sanitized(monkeypatch):
    service, transcriber = _retryable_stop_service()
    transcriber._error = RuntimeError("native failure at /private/models/secret.bin")
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, _events, _ = _controller(monkeypatch, service=service)
    controller.start(capture_generation=30)
    controller.stop()

    with pytest.raises(RuntimeError) as caught:
        controller.retry_with_faster_whisper()

    assert str(caught.value) == "Dictation retry failed."
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True
    assert "secret.bin" not in str(caught.value)
    assert controller.retry_available is False


def test_retry_is_not_offered_when_base_model_is_not_cached(monkeypatch):
    service, transcriber = _retryable_stop_service()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, events, _ = _controller(monkeypatch, service=service)
    monkeypatch.setattr(cvi, "_faster_whisper_model_is_local", lambda _model: False)
    controller.start(capture_generation=31)
    events.clear()

    controller.stop()

    failures = [event for event in events if isinstance(event, cvi.VoiceFailed)]
    assert failures == [
        cvi.VoiceFailed(
            reason="Parakeet transcription failed.",
            retry_available=False,
        )
    ]
    assert transcriber.buffer_calls == []
    assert controller.retry_available is False


def test_faster_whisper_cache_probe_resolves_without_network(monkeypatch):
    from tldw_chatbook.Utils import optional_deps

    calls = []
    dependency_requests = []

    def _download_model(model, **kwargs):
        calls.append((model, kwargs))
        return "/cached/faster-whisper-base"

    monkeypatch.setattr(
        optional_deps,
        "require_dependency",
        lambda module_name, feature_name: (
            dependency_requests.append((module_name, feature_name))
            or SimpleNamespace(download_model=_download_model)
        ),
    )
    probe = getattr(cvi, "_faster_whisper_model_is_local", None)

    assert callable(probe)
    assert probe("base") is True
    assert dependency_requests == [("faster_whisper", "transcription_faster_whisper")]
    assert calls == [("base", {"local_files_only": True})]


def test_retryable_failure_without_faster_whisper_is_not_offered(monkeypatch):
    service, _transcriber = _retryable_stop_service()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, events, _ = _controller(monkeypatch, service=service)
    controller.start(capture_generation=20)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("parakeet-onnx",))
    events.clear()

    controller.stop()

    failures = [event for event in events if isinstance(event, cvi.VoiceFailed)]
    assert failures == [
        cvi.VoiceFailed(
            reason="Parakeet transcription failed.",
            retry_available=False,
        )
    ]
    assert controller.retry_available is False


def test_a_later_start_clears_the_previous_capture_retry(monkeypatch):
    service, _transcriber = _retryable_stop_service()
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-onnx",
            model=None,
            language="en",
            configured_provider="parakeet-onnx",
            was_overridden=False,
        ),
    )
    controller, _events, _ = _controller(monkeypatch, service=service)
    controller.start(capture_generation=21)
    controller.stop()
    assert controller.retry_available is True

    controller.start(capture_generation=22)

    assert controller.retry_available is False


# --------------------------------------------------------------------------
# Spoken-command grammar: a finalized segment is either a command or text
# --------------------------------------------------------------------------


def test_console_comma_send_period_matches(monkeypatch):
    """Recognizers emit 'Console, send.' — punctuation must not block the match."""
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console, send.")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "send"


def test_trailing_words_fail_open_to_text(monkeypatch):
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console send button is broken")
    assert isinstance(result, cvi.VoiceFinal)
    assert result.text == "Console send button is broken"


def test_prefixed_typo_fails_open_to_text(monkeypatch):
    _stub_settings(monkeypatch, {})
    assert isinstance(cvi.classify_segment("console sned"), cvi.VoiceFinal)


def test_every_command_phrase_matches(monkeypatch):
    _stub_settings(monkeypatch, {})
    for phrase, name in cvi.COMMAND_PHRASES.items():
        result = cvi.classify_segment(f"Console, {phrase}!")
        assert isinstance(result, cvi.VoiceCommand) and result.name == name


def test_custom_prefix(monkeypatch):
    _stub_settings(monkeypatch, {"dictation.command_prefix": "hey app"})
    assert isinstance(cvi.classify_segment("Hey app, stop."), cvi.VoiceCommand)
    assert isinstance(cvi.classify_segment("Console, stop."), cvi.VoiceFinal)


def test_blank_prefix_falls_back_to_default(monkeypatch):
    _stub_settings(monkeypatch, {"dictation.command_prefix": "   "})
    assert isinstance(cvi.classify_segment("Console, stop."), cvi.VoiceCommand)


def test_plain_segments_are_untouched(monkeypatch):
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("hello world")
    assert isinstance(result, cvi.VoiceFinal) and result.text == "hello world"


def test_controller_emits_voice_command_for_command_segment(monkeypatch):
    """End-to-end through the controller's on_final seam."""
    controller, events, service = _controller(monkeypatch)
    controller.start()
    service.emit_final("Console, stop.")
    commands = [e for e in events if isinstance(e, cvi.VoiceCommand)]
    finals = [e for e in events if isinstance(e, cvi.VoiceFinal)]
    assert [c.name for c in commands] == ["stop"] and finals == []


def test_ellipsis_does_not_block_the_match(monkeypatch):
    """A hesitant "Console… send" must still match -- U+2026 is punctuation
    too, not just ASCII `string.punctuation`.
    """
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console… send")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "send"


def test_curly_quotes_do_not_block_the_match(monkeypatch):
    """Right single quote U+2019 is common recognizer output around emphasis."""
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console, ’send’")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "send"


def test_digits_survive_normalization_and_still_fail_open(monkeypatch):
    """Digits are not punctuation: normalization must not eat them, and the
    whole-segment rule must still reject the extra token.
    """
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console, send 2")
    assert isinstance(result, cvi.VoiceFinal)
    assert result.text == "Console, send 2"


# --------------------------------------------------------------------------
# `VoiceSegmentTranscribing`: fast-model default's companion feedback event.
# `_run_begin()` wires `on_segment_transcribing` the same way it wires
# `on_partial_transcript`/`on_final_transcript` -- bound to this attempt's
# `capture_generation` at wiring time, forwarded through `_emit_capture_event`.
# --------------------------------------------------------------------------


def test_segment_transcribing_is_emitted_with_the_capture_generation_token(
    monkeypatch,
):
    """Tagged the same way `on_partial_transcript`'s events are (Task 1's
    `capture_generation` parameter): a real token makes `_emit_capture_event`
    call `emit(event, generation)`, the two-arg form
    `ConsoleStreamingDictationSession._handle_event` expects.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()

    def _service_factory(**kwargs):
        service.kwargs = kwargs
        return service

    events: list[tuple] = []

    def _emit(event, *args):
        events.append((event, args[0] if args else None))

    controller = cvi.ConsoleVoiceInputController(
        emit=_emit,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )

    controller.start(capture_generation=7)
    events.clear()

    service.emit_segment_transcribing()  # done=False: "started"
    service.emit_segment_transcribing(done=True)  # "completed"

    assert len(events) == 2
    started_event, started_generation = events[0]
    done_event, done_generation = events[1]
    assert isinstance(started_event, cvi.VoiceSegmentTranscribing)
    assert started_event.done is False
    assert started_generation == 7
    assert isinstance(done_event, cvi.VoiceSegmentTranscribing)
    assert done_event.done is True
    assert done_generation == 7


def test_segment_transcribing_with_no_generation_tracking_uses_the_single_arg_emit(
    monkeypatch,
):
    """`capture_generation=None` (every caller except
    `ConsoleStreamingDictationSession`) means the plain single-arg emit
    contract every non-Console caller relies on -- see
    `_emit_capture_event`'s docstring. Using `events.append` directly as
    `emit` is the pin: `list.append` raises `TypeError` on a second
    positional argument, so this fails loudly if `generation` (`None`) were
    ever passed through anyway.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()

    def _service_factory(**kwargs):
        service.kwargs = kwargs
        return service

    events = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )

    controller.start()  # capture_generation defaults to None
    events.clear()

    service.emit_segment_transcribing()

    assert len(events) == 1
    assert isinstance(events[0], cvi.VoiceSegmentTranscribing)


# --------------------------------------------------------------------------
# `VoiceSpeechResumed`: fired from the service on the silence-to-speech
# transition. `_run_begin()` wires `on_speech_resumed` the same way it wires
# `on_segment_transcribing` -- bound to this attempt's `capture_generation`
# at wiring time, forwarded through `_emit_capture_event`.
# --------------------------------------------------------------------------


def test_speech_resumed_is_emitted_with_the_capture_generation_token(monkeypatch):
    """Tagged the same way `on_segment_transcribing`'s events are: a real
    token makes `_emit_capture_event` call `emit(event, generation)`, the
    two-arg form `ConsoleStreamingDictationSession._handle_event` expects.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()

    def _service_factory(**kwargs):
        service.kwargs = kwargs
        return service

    events: list[tuple] = []

    def _emit(event, *args):
        events.append((event, args[0] if args else None))

    controller = cvi.ConsoleVoiceInputController(
        emit=_emit,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )

    controller.start(capture_generation=7)
    events.clear()

    service.emit_speech_resumed()

    assert len(events) == 1
    event, generation = events[0]
    assert isinstance(event, cvi.VoiceSpeechResumed)
    assert generation == 7


def test_speech_resumed_with_no_generation_tracking_uses_the_single_arg_emit(
    monkeypatch,
):
    """`capture_generation=None` (every caller except
    `ConsoleStreamingDictationSession`) means the plain single-arg emit
    contract every non-Console caller relies on -- see
    `_emit_capture_event`'s docstring. Using `events.append` directly as
    `emit` is the pin: `list.append` raises `TypeError` on a second
    positional argument, so this fails loudly if `generation` (`None`) were
    ever passed through anyway.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()

    def _service_factory(**kwargs):
        service.kwargs = kwargs
        return service

    events = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )

    controller.start()  # capture_generation defaults to None

    events.clear()

    service.emit_speech_resumed()

    assert len(events) == 1
    assert isinstance(events[0], cvi.VoiceSpeechResumed)


# --------------------------------------------------------------------------
# `VoiceSegmentNoFinal`: Qodo review (task-5 follow-up) -- fired from the
# service the instant a segment finishes transcribing to nothing, so the
# hands-free resume latch has something to consume for it. `_run_begin()`
# wires `on_segment_no_final` the same way it wires `on_speech_resumed` --
# bound to this attempt's `capture_generation` at wiring time, forwarded
# through `_emit_capture_event`.
# --------------------------------------------------------------------------


def test_segment_no_final_is_emitted_with_the_capture_generation_token(monkeypatch):
    """Tagged the same way `on_speech_resumed`'s events are: a real token
    makes `_emit_capture_event` call `emit(event, generation)`, the two-arg
    form `ConsoleStreamingDictationSession._handle_event` expects.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()

    def _service_factory(**kwargs):
        service.kwargs = kwargs
        return service

    events: list[tuple] = []

    def _emit(event, *args):
        events.append((event, args[0] if args else None))

    controller = cvi.ConsoleVoiceInputController(
        emit=_emit,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )

    controller.start(capture_generation=7)
    events.clear()

    service.emit_segment_no_final()

    assert len(events) == 1
    event, generation = events[0]
    assert isinstance(event, cvi.VoiceSegmentNoFinal)
    assert generation == 7


def test_segment_no_final_with_no_generation_tracking_uses_the_single_arg_emit(
    monkeypatch,
):
    """`capture_generation=None` (every caller except
    `ConsoleStreamingDictationSession`) means the plain single-arg emit
    contract every non-Console caller relies on -- see
    `_emit_capture_event`'s docstring. Using `events.append` directly as
    `emit` is the pin: `list.append` raises `TypeError` on a second
    positional argument, so this fails loudly if `generation` (`None`) were
    ever passed through anyway.
    """
    monkeypatch.setattr(cvi, "capture_available", lambda: True)
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    service = FakeDictationService()

    def _service_factory(**kwargs):
        service.kwargs = kwargs
        return service

    events = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append,
        spawn=lambda thunk: thunk(),
        service_factory=_service_factory,
    )

    controller.start()  # capture_generation defaults to None

    events.clear()

    service.emit_segment_no_final()

    assert len(events) == 1
    assert isinstance(events[0], cvi.VoiceSegmentNoFinal)


def test_the_observed_dot_mishear_fires_stop(monkeypatch):
    """parakeet-mlx live 2026-07-31: spoken 'stop' transcribed as 'dot'."""
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console dot.")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "stop"


def test_the_observed_consoles_prefix_mishear_fires_the_command(monkeypatch):
    """parakeet-mlx live 2026-07-31: 'console' transcribed as 'consoles'."""
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Consoles. Stop.")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "stop"


def test_mishear_aliases_stay_whole_segment_only(monkeypatch):
    """'dot' inside prose must never fire; the alias is whole-segment like
    the real grammar."""
    _stub_settings(monkeypatch, {})
    assert isinstance(
        cvi.classify_segment("Console dot the i and cross the t"), cvi.VoiceFinal
    )
    assert isinstance(cvi.classify_segment("dot"), cvi.VoiceFinal)


def test_mishear_prefix_aliases_do_not_apply_to_a_custom_prefix(monkeypatch):
    """'consoles' is a mis-hear of the DEFAULT prefix; a user who configured
    their own prefix gets no silent extra wake words."""
    _stub_settings(monkeypatch, {"dictation.command_prefix": "jarvis"})
    assert isinstance(cvi.classify_segment("Consoles. Stop."), cvi.VoiceFinal)
    result = cvi.classify_segment("Jarvis, dot.")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "stop"


def test_punctuation_normalizes_to_a_space_not_deletion(monkeypatch):
    """parakeet ITN writes 'Console.com' with no spaces; deletion glued it
    into 'consolecom', unmatchable by any grammar or alias entry."""
    _stub_settings(monkeypatch, {})
    assert cvi.normalize_spoken("Console.com") == "console com"
    assert cvi.normalize_spoken("Console, send.") == "console send"


def test_the_observed_console_dot_com_mishear_fires_stop(monkeypatch):
    """parakeet-mlx live 2026-07-31 (app run): spoken 'console stop' surfaced
    in the draft as 'Console.com'."""
    _stub_settings(monkeypatch, {})
    result = cvi.classify_segment("Console.com")
    assert isinstance(result, cvi.VoiceCommand) and result.name == "stop"


@pytest.mark.parametrize(
    "raw", ["nan", "inf", "-inf", float("nan"), float("inf"), float("-inf")]
)
def test_handsfree_send_delay_rejects_non_finite_values(monkeypatch, raw):
    """PR #2638 Qodo #5: IEEE non-finite values sail through a plain
    `value <= 0` check (NaN compares False to everything) and would arm a
    countdown that never expires (inf) or collapses (NaN). They must fall
    back to the default like any other invalid value."""
    _stub_settings(monkeypatch, {"dictation.handsfree_send_delay_seconds": raw})
    assert cvi.handsfree_send_delay_seconds() == cvi.DEFAULT_HANDSFREE_SEND_DELAY_SECONDS


# --- task-32804.8: config-path threading (gate-free) ------------------------
# The Speech & TTS panel loads config ONCE and passes it to these readers so a
# first-open draft build makes one storage-admission pass, not ~9. The
# `config=` path must resolve from the mapping (no `get_cli_setting`) and stay
# equivalent to the live read; `config=None` must stay byte-identical.


def test_realtime_read_config_path_does_not_touch_get_cli_setting(monkeypatch):
    def _boom(*a, **k):  # any live read is a bug when config is supplied
        raise AssertionError("get_cli_setting called on the config path")

    monkeypatch.setattr(cvi, "get_cli_setting", _boom)
    cfg = {"realtime": {"enabled": True, "provider": "openai"}}
    assert cvi._realtime_read("realtime", "enabled", False, config=cfg) is True
    # dotted section resolves the same as one-level nesting
    dcfg = {"dictation": {"acoustic_barge_in": True}}
    assert (
        cvi._realtime_read("dictation.acoustic_barge_in", default=False, config=dcfg)
        is True
    )
    # missing key/section -> default, still no live read
    assert cvi._realtime_read("realtime", "voice", "x", config={}) == "x"
    assert cvi._realtime_read("realtime", "voice", "x", config=cfg) == "x"


def test_realtime_read_config_none_delegates_to_get_cli_setting(monkeypatch):
    _stub_settings(monkeypatch, {"realtime.enabled": True})
    assert cvi._realtime_read("realtime", "enabled", False) is True
    assert cvi._realtime_read("realtime", "enabled", False, config=None) is True


def test_readers_config_path_matches_live_and_defaults(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("get_cli_setting called on the config path")

    monkeypatch.setattr(cvi, "get_cli_setting", _boom)
    cfg = {
        "realtime": {
            "enabled": True,
            "provider": "openai",
            "turn_detection": "server_vad",
        },
        "dictation": {"acoustic_barge_in": True, "handsfree_engine": "realtime"},
    }
    assert cvi.realtime_enabled(config=cfg) is True
    assert cvi.realtime_provider(config=cfg) == "openai"
    assert cvi.realtime_turn_detection(config=cfg) == "server_vad"
    assert cvi.acoustic_barge_in_enabled(config=cfg) is True
    assert cvi.handsfree_engine(config=cfg) == "realtime"
    # empty config -> documented defaults, no live read
    assert cvi.realtime_enabled(config={}) is False
    assert cvi.acoustic_barge_in_enabled(config={}) is False
    assert cvi.realtime_turn_detection(config={}) == cvi.DEFAULT_REALTIME_TURN_DETECTION
