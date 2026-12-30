"""Console dictation prefers an installed Parakeet over the shipped default.

TASK-45163. A fresh Windows/Linux config writes
`transcription.default_provider = "faster-whisper"`, and installing Parakeet
from Lab ▸ Models or the Library import rail never changes it, so a user with
Parakeet installed had Whisper downloaded on the first dictation press. These
tests pin the owner's rule (2026-12-04): `dictation.provider` first, then an
installed Parakeet while the configured provider is unset or still
`faster-whisper`, then the configured provider, then the first installed one.

Separate file from `test_console_voice_input.py` for the reason
`test_console_voice_dictation_model.py`'s docstring gives.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat import console_voice_input as cvi
from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
    PARAKEET_V2_MODEL,
    PARAKEET_V3_MODEL,
)
import tldw_chatbook.STT.parakeet_sources as parakeet_sources

pytestmark = pytest.mark.unit

BOTH = ("parakeet-onnx", "faster-whisper")


def _stub_settings(monkeypatch, values: dict[str, object]) -> None:
    """Route console_voice_input's config reads through a dict."""

    def fake_get(section, key=None, default=None):
        if key is not None and not isinstance(key, str):
            default = key
            key = None
        lookup = section if key is None else f"{section}.{key}"
        return values.get(lookup, default)

    monkeypatch.setattr(cvi, "get_cli_setting", fake_get)


def _installed(monkeypatch, providers: tuple[str, ...]) -> None:
    monkeypatch.setattr(cvi, "installed_local_providers", lambda: providers)


def _source_ready(monkeypatch, ready: bool) -> list[str | None]:
    calls: list[str | None] = []

    def fake(model):
        calls.append(model)
        return ready

    monkeypatch.setattr(cvi, "_parakeet_source_ready", fake)
    return calls


@pytest.mark.parametrize("configured", ["faster-whisper", ""])
def test_installed_parakeet_replaces_the_shipped_default(monkeypatch, configured):
    _installed(monkeypatch, BOTH)
    _stub_settings(monkeypatch, {"transcription.default_provider": configured})
    _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    # The Parakeet path loads its own default; never a Whisper size.
    assert effective.model is None
    assert effective.was_overridden is False


def test_the_shipped_default_reads_through_stt_settings_too(monkeypatch):
    """`transcription.default_provider` unset falls back to STT_settings."""
    _installed(monkeypatch, BOTH)
    _stub_settings(monkeypatch, {"STT_settings.default_stt_provider": "faster-whisper"})
    _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    assert effective.configured_provider == "faster-whisper"
    assert effective.was_overridden is False


def test_without_a_parakeet_model_the_default_stays_faster_whisper(monkeypatch):
    _installed(monkeypatch, BOTH)
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})
    _source_ready(monkeypatch, False)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "faster-whisper"
    assert effective.model == cvi.DICTATION_FAST_MODEL_DEFAULT
    assert effective.was_overridden is False


def test_without_the_runtime_the_parakeet_stack_is_never_consulted(monkeypatch):
    """No `onnx_asr`: no probe, so no Parakeet-stack import on this path."""
    _installed(monkeypatch, ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "faster-whisper"})

    def must_not_run(model):
        raise AssertionError("probed Parakeet without the runtime")

    monkeypatch.setattr(cvi, "_parakeet_source_ready", must_not_run)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "faster-whisper"


@pytest.mark.parametrize("configured", ["qwen2audio", "canary", "parakeet"])
def test_any_other_installed_provider_still_wins(monkeypatch, configured):
    _installed(monkeypatch, ("parakeet-onnx", "faster-whisper", configured))
    _stub_settings(monkeypatch, {"transcription.default_provider": configured})
    calls = _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == configured
    assert effective.was_overridden is False
    assert calls == []


def test_dictation_provider_forces_faster_whisper_over_installed_parakeet(monkeypatch):
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "dictation.provider": "faster-whisper",
        },
    )
    calls = _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "faster-whisper"
    assert effective.model == cvi.DICTATION_FAST_MODEL_DEFAULT
    assert effective.was_overridden is False
    assert calls == []


def test_dictation_provider_beats_a_configured_provider(monkeypatch):
    _installed(monkeypatch, ("parakeet-onnx", "faster-whisper", "qwen2audio"))
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "qwen2audio",
            "dictation.provider": " parakeet-onnx ",
        },
    )

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    assert effective.was_overridden is False


@pytest.mark.parametrize(
    "value",
    ["auto", "", "   ", "openai-whisper", "google-speech", "parakeet-mlx", 3],
)
def test_unusable_dictation_provider_values_are_ignored(monkeypatch, value):
    """auto/blank mean no choice; cloud, uninstalled or non-string are ignored."""
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "dictation.provider": value,
        },
    )
    _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    assert effective.was_overridden is False


def test_a_legacy_dictation_provider_id_is_normalized(monkeypatch):
    _installed(monkeypatch, ("faster-whisper", "lightning-whisper-mlx"))
    _stub_settings(monkeypatch, {"dictation.provider": "lightning-whisper"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "lightning-whisper-mlx"


def test_an_uninstalled_configured_provider_is_still_a_reported_substitution(
    monkeypatch,
):
    """Only the last-resort fallback sets was_overridden (unchanged behaviour)."""
    _installed(monkeypatch, ("faster-whisper",))
    _stub_settings(monkeypatch, {"transcription.default_provider": "qwen2audio"})

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "faster-whisper"
    assert effective.configured_provider == "qwen2audio"
    assert effective.was_overridden is True


def test_a_parakeet_dictation_model_is_passed_to_the_probe_and_kept(monkeypatch):
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "dictation.model": PARAKEET_V3_MODEL,
        },
    )
    calls = _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert calls == [PARAKEET_V3_MODEL]
    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    assert effective.model == PARAKEET_V3_MODEL


def _write_declared_files(folder, key) -> None:
    """Sparse files with the published names and sizes (nothing reads them)."""
    for declared in parakeet_sources.parakeet_descriptor(
        key.model_id, key.precision
    ).files:
        path = folder / declared.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(declared.size_bytes)


def test_end_to_end_a_saved_lab_models_folder_switches_dictation_to_parakeet(
    monkeypatch, tmp_path
):
    """The reported case, through the real probe: no seam patched but config.

    A Lab ▸ Models "Use from disk" folder is recorded only in
    `transcription.parakeet_external_sources`; `default_provider` keeps the
    shipped `faster-whisper`. Before TASK-45163 this resolved faster-whisper
    `base`, which the first press downloads.
    """
    monkeypatch.setattr(parakeet_sources, "managed_vad_ready", lambda: True)
    _write_declared_files(tmp_path, parakeet_sources.ParakeetSourceKey.V2_INT8)
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "transcription.default_model": "base",
            "transcription.parakeet_external_sources": {
                "v2_int8": {
                    "model_id": PARAKEET_V2_MODEL,
                    "precision": "int8",
                    "directory": str(tmp_path),
                    "preferred_source": "external",
                }
            },
        },
    )

    effective = cvi.resolve()

    assert effective is not None
    assert effective.provider == "parakeet-onnx"
    assert effective.model is None
    assert effective.was_overridden is False


# --- language ----------------------------------------------------------------


def _installed_models(monkeypatch, *models: str) -> None:
    monkeypatch.setattr(cvi, "_parakeet_source_ready", lambda model: model in models)


@pytest.mark.parametrize(
    ("language", "installed", "provider", "model"),
    [
        ("en", (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL), "parakeet-onnx", None),
        ("EN-us", (PARAKEET_V2_MODEL,), "parakeet-onnx", None),
        ("en_US.UTF-8", (PARAKEET_V2_MODEL,), "parakeet-onnx", None),
        ("German", (PARAKEET_V3_MODEL,), "parakeet-onnx", PARAKEET_V3_MODEL),
        # v3 reads English too: it alone must not mean a Whisper download.
        ("en", (PARAKEET_V3_MODEL,), "parakeet-onnx", PARAKEET_V3_MODEL),
        # v2 writes English whatever is spoken, so it never serves these.
        ("es", (PARAKEET_V2_MODEL,), "faster-whisper", "base"),
        ("es", (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL), "parakeet-onnx", PARAKEET_V3_MODEL),
        ("ja", (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL), "faster-whisper", "base"),
        ("auto", (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL), "faster-whisper", "base"),
    ],
)
def test_parakeet_is_preferred_only_for_a_language_it_reads(
    monkeypatch, language, installed, provider, model
):
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": "faster-whisper",
            "transcription.default_language": language,
        },
    )
    _installed_models(monkeypatch, *installed)

    effective = cvi.resolve()

    assert effective is not None
    assert (effective.provider, effective.model) == (provider, model)
    assert effective.language == language


@pytest.mark.parametrize("key", ["dictation.provider", "transcription.default_provider"])
def test_naming_parakeet_loads_the_installed_model_for_the_language(monkeypatch, key):
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch, {key: "parakeet-onnx", "transcription.default_language": "de"}
    )
    _installed_models(monkeypatch, PARAKEET_V2_MODEL, PARAKEET_V3_MODEL)

    effective = cvi.resolve()

    assert effective is not None
    assert (effective.provider, effective.model) == ("parakeet-onnx", PARAKEET_V3_MODEL)


@pytest.mark.parametrize(
    ("language", "installed", "model"),
    [
        # No Parakeet model reads these, but the user named the engine: asking
        # for the v2 that is not installed can only fail.
        ("auto", (PARAKEET_V3_MODEL,), PARAKEET_V3_MODEL),
        ("ja", (PARAKEET_V3_MODEL,), PARAKEET_V3_MODEL),
        ("auto", (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL), PARAKEET_V3_MODEL),
        # None is the engine's own default, v2.
        ("auto", (PARAKEET_V2_MODEL,), None),
        ("de", (PARAKEET_V2_MODEL,), None),
        ("en", (PARAKEET_V2_MODEL, PARAKEET_V3_MODEL), None),
        ("auto", (), None),
    ],
)
def test_naming_parakeet_never_asks_for_a_model_that_is_missing(
    monkeypatch, language, installed, model
):
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch,
        {
            "dictation.provider": "parakeet-onnx",
            "transcription.default_language": language,
        },
    )
    _installed_models(monkeypatch, *installed)

    effective = cvi.resolve()

    assert effective is not None
    assert (effective.provider, effective.model) == ("parakeet-onnx", model)


# --- `dictation.model` belongs to one engine ---------------------------------


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("parakeet-onnx", "base", None),
        ("parakeet-onnx", "mlx-community/parakeet-tdt-0.6b-v2", None),
        ("faster-whisper", PARAKEET_V2_MODEL, "base"),
        ("faster-whisper", "large-v3", "large-v3"),
        ("faster-whisper", "Systran/faster-distil-whisper-large-v3", "Systran/faster-distil-whisper-large-v3"),
        # A folder of the user's own is trusted, whatever it is called.
        ("faster-whisper", "C:\\models\\parakeet", "C:\\models\\parakeet"),
    ],
)
def test_another_engines_model_is_ignored(monkeypatch, provider, model, expected):
    _installed(monkeypatch, BOTH)
    _stub_settings(
        monkeypatch, {"dictation.provider": provider, "dictation.model": model}
    )
    _source_ready(monkeypatch, True)

    effective = cvi.resolve()

    assert effective is not None
    assert (effective.provider, effective.model) == (provider, expected)


# --- callers that cannot run Parakeet ONNX -----------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("explicit", [None, "parakeet-onnx"])
def test_a_meeting_keeps_an_engine_its_own_facade_can_run(monkeypatch, explicit):
    """The real config seam and facade: Parakeet there fails every segment."""
    from tldw_chatbook.Audio import meeting_owner

    _installed(monkeypatch, BOTH)
    values: dict[str, object] = {"transcription.default_provider": "faster-whisper"}
    if explicit:
        values["dictation.provider"] = explicit
    _stub_settings(monkeypatch, values)
    _source_ready(monkeypatch, True)
    assert cvi.resolve().provider == "parakeet-onnx"

    config = meeting_owner.resolve_effective_config()

    assert (config.provider, config.model) == ("faster-whisper", "base")
    facade = meeting_owner._default_facade_factory()
    heard: list[str] = []
    monkeypatch.setattr(
        facade._bridge,
        "transcribe_buffer_legacy",
        lambda *args, **kwargs: heard.append(args[4]) or {"text": "hi"},
    )
    result = facade.transcribe_buffer(
        b"\0\0", 16_000, provider=config.provider, model=config.model
    )
    assert (heard, result) == (["faster-whisper"], {"text": "hi"})


def test_the_configured_resolver_never_probes_for_parakeet(monkeypatch):
    """The voice-process factory calls it on the UI loop."""
    _installed(monkeypatch, BOTH)
    _stub_settings(monkeypatch, {"transcription.default_provider": "parakeet-onnx"})
    calls = _source_ready(monkeypatch, True)

    effective = cvi.resolve_configured()

    assert effective is not None
    assert (effective.provider, effective.model) == ("parakeet-onnx", None)
    assert calls == []


def test_the_default_parakeet_model_is_the_one_the_loader_uses():
    assert cvi.PARAKEET_ONNX_DEFAULT_MODEL == PARAKEET_V2_MODEL


# --- `_parakeet_source_ready`: the real probe wiring -----------------------


def _record_probe(
    monkeypatch, answer: bool
) -> list[parakeet_sources.ParakeetSourceKey]:
    keys: list[parakeet_sources.ParakeetSourceKey] = []

    def fake(key, *, read_setting, active_managed=None):
        keys.append(key)
        # The probe must read config through cvi's own seam.
        assert read_setting is cvi.get_cli_setting
        return answer

    monkeypatch.setattr(parakeet_sources, "parakeet_source_available", fake)
    return keys


def test_the_probe_asks_for_v2_at_the_configured_precision(monkeypatch):
    _stub_settings(monkeypatch, {"transcription.default_precision": " F32 "})
    keys = _record_probe(monkeypatch, True)

    assert cvi._parakeet_source_ready(None) is True
    assert keys == [parakeet_sources.ParakeetSourceKey.V2_F32]


def test_the_probe_defaults_to_v2_int8(monkeypatch):
    _stub_settings(monkeypatch, {})
    keys = _record_probe(monkeypatch, False)

    assert cvi._parakeet_source_ready(None) is False
    assert keys == [parakeet_sources.ParakeetSourceKey.V2_INT8]
    assert keys[0].model_id == PARAKEET_V2_MODEL


@pytest.mark.parametrize("model", ["base", "distil-large-v3", "small.en"])
def test_a_whisper_dictation_model_keeps_faster_whisper(monkeypatch, model):
    """A Whisper name has no Parakeet root, so it is never handed to Parakeet."""
    _stub_settings(monkeypatch, {})
    keys = _record_probe(monkeypatch, True)

    assert cvi._parakeet_source_ready(model) is False
    assert keys == []


def test_an_unknown_precision_is_not_ready(monkeypatch):
    _stub_settings(monkeypatch, {"transcription.default_precision": "fp16"})
    keys = _record_probe(monkeypatch, True)

    assert cvi._parakeet_source_ready(None) is False
    assert keys == []


def test_a_probe_fault_is_logged_and_reads_as_not_ready(monkeypatch):
    _stub_settings(monkeypatch, {})

    def broken(key, *, read_setting, active_managed=None):
        raise RuntimeError("store exploded")

    monkeypatch.setattr(parakeet_sources, "parakeet_source_available", broken)

    assert cvi._parakeet_source_ready(None) is False


def test_the_warmup_remedies_name_a_real_control():
    """Settings has no dictation engine control; Speech Recognition does."""
    for copy in (cvi.WARMUP_REMEDY, cvi.WARMUP_STALLED_REMEDY):
        assert "Speech & TTS" not in copy
        assert "Lab ▸ Speech ▸ Speech Recognition" in copy
        assert "dictation.provider" in copy


# --- an engine that is not on this computer ----------------------------------


@pytest.mark.parametrize("configured", ["remote-whisper", "canary"])
@pytest.mark.parametrize(
    ("language", "models", "provider", "model"),
    [
        ("en", (), "faster-whisper", "base"),
        ("en", (PARAKEET_V2_MODEL,), "parakeet-onnx", None),
        ("de", (PARAKEET_V3_MODEL,), "parakeet-onnx", PARAKEET_V3_MODEL),
        ("auto", (PARAKEET_V3_MODEL,), "faster-whisper", "base"),
    ],
)
def test_parakeet_stands_in_only_with_a_model_for_the_language(
    monkeypatch, configured, language, models, provider, model
):
    """Heading the list was enough: Parakeet with nothing to load, every press."""
    _installed(monkeypatch, BOTH)
    _installed_models(monkeypatch, *models)
    _stub_settings(
        monkeypatch,
        {
            "transcription.default_provider": configured,
            "transcription.default_language": language,
        },
    )
    for effective in (cvi.resolve(), cvi.resolve_automatic(language)):
        assert effective is not None
        assert (effective.provider, effective.model) == (provider, model)
        assert effective.was_overridden is True


def test_a_caller_that_cannot_run_parakeet_gets_another_engine(monkeypatch):
    """Meetings and process-based hands-free, with a cloud default."""
    _stub_settings(monkeypatch, {"transcription.default_provider": "remote-whisper"})
    calls = _source_ready(monkeypatch, True)
    for installed, provider in ((BOTH, "faster-whisper"), (BOTH[:1], BOTH[0])):
        _installed(monkeypatch, installed)
        effective = cvi.resolve_configured()
        assert effective is not None
        assert effective.provider == provider
    assert calls == []  # it runs on the UI loop
