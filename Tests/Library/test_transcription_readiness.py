"""Download-free selected-backend checks before Library queue creation."""

import sys
from types import SimpleNamespace

import pytest

from tldw_chatbook.Library.transcription_readiness import (
    TranscriptionReadinessError,
    check_transcription_readiness,
)


def _runtime(**attributes):
    return SimpleNamespace(**attributes)


@pytest.mark.parametrize(
    "provider,module,extra",
    [
        ("default", "faster_whisper", "transcription_faster_whisper"),
        ("faster-whisper", "faster_whisper", "transcription_faster_whisper"),
        ("parakeet-onnx", "onnx_asr", "transcription_parakeet_onnx"),
        ("transcribe-cpp", "transcribe_cpp", "transcription_transcribe_cpp"),
    ],
)
def test_missing_selected_package_names_its_install_remedy(provider, module, extra):
    def missing(name):
        assert name == module
        raise ModuleNotFoundError(name)

    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": provider}, import_module=missing
        )
    assert caught.value.reason == "package_missing"
    assert extra in str(caught.value)
    assert "Python environment" in str(caught.value)


@pytest.mark.parametrize("vocabulary", ["vocabulary.json", "vocabulary.txt"])
def test_whisper_checks_exact_selected_cache_without_downloading(tmp_path, vocabulary):
    calls = []
    model = tmp_path / "cached"
    model.mkdir()
    (model / "model.bin").write_bytes(b"weights")
    (model / "config.json").write_text("{}")
    (model / "tokenizer.json").write_text("{}")
    (model / vocabulary).write_text("[]")

    def cached(name, *, local_files_only):
        calls.append((name, local_files_only))
        return str(model)

    def importer(name):
        assert name in {"faster_whisper", "faster_whisper.utils"}
        return _runtime(download_model=cached)

    check_transcription_readiness(
        {"transcription_provider": "faster-whisper", "transcription_model": "small.en"},
        import_module=importer,
    )
    assert calls == [("small.en", True)]


@pytest.mark.parametrize(
    "absent", ["cache", "model.bin", "config.json", "tokenizer.json", "vocabulary.json"]
)
def test_whisper_missing_or_incomplete_cache_has_model_remedy(tmp_path, absent):
    for filename in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"):
        if filename != absent:
            (tmp_path / filename).write_text("test")

    def cached(*args, **kwargs):
        if absent == "cache":
            raise FileNotFoundError("/private/cache/token")
        return str(tmp_path)

    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": "faster-whisper", "transcription_model": "base"},
            import_module=lambda name: _runtime(download_model=cached),
        )
    assert caught.value.reason == "model_missing"
    assert "base" in str(caught.value)
    assert "download" in str(caught.value).lower()
    assert str(tmp_path) not in str(caught.value)
    assert "/private" not in str(caught.value)


def test_parakeet_uses_exact_language_precision_and_source_service():
    calls = []
    service = _runtime(resolve=lambda key, **kwargs: calls.append((key, kwargs)))
    check_transcription_readiness(
        {
            "transcription_provider": "parakeet-onnx",
            "language": "de",
            "transcription_precision": "f32",
        },
        import_module=lambda name: _runtime(),
        parakeet_source_service=service,
    )
    assert calls[0][0].value == "v3_f32"


def test_external_parakeet_preserves_existing_folder_and_vad_consent_flow():
    def unexpected(*args, **kwargs):
        raise AssertionError(
            "external verification belongs to its existing consent flow"
        )

    check_transcription_readiness(
        {
            "transcription_provider": "parakeet-onnx",
            "transcription_model_dir": "/private/model",
        },
        import_module=lambda name: _runtime(),
        parakeet_source_service=_runtime(resolve=unexpected),
    )


def test_missing_parakeet_bundle_is_not_called_incompatible():
    def missing(*args, **kwargs):
        raise FileNotFoundError("/private/not-installed")

    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": "parakeet-onnx"},
            import_module=lambda name: _runtime(),
            parakeet_source_service=_runtime(resolve=missing),
        )
    assert caught.value.reason == "model_missing"
    assert "Install" in str(caught.value)
    assert "Parakeet" in str(caught.value)
    assert "/private" not in str(caught.value)


def test_missing_managed_vad_names_vad_instead_of_the_asr_model():
    from tldw_chatbook.STT.parakeet_sources import (
        ParakeetSourceError,
        ParakeetSourceErrorCode,
    )

    def missing(*args, **kwargs):
        raise ParakeetSourceError(ParakeetSourceErrorCode.VAD_UNAVAILABLE)

    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": "parakeet-onnx"},
            import_module=lambda name: _runtime(),
            parakeet_source_service=_runtime(resolve=missing),
        )
    assert caught.value.reason == "vad_missing"
    assert "Silero VAD" in str(caught.value)
    assert "Install" in str(caught.value)


def test_transcribe_cpp_requires_a_selected_gguf_before_queueing():
    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": "transcribe-cpp"},
            import_module=lambda name: _runtime(),
        )
    assert caught.value.reason == "model_missing"
    assert "GGUF" in str(caught.value)


def test_dispatch_classifies_absent_parakeet_files_as_missing_model():
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin
    from tldw_chatbook.STT.contracts import TranscriptionFailureCode

    code, _ = LibraryIngestQueueMixin._classify_local_stt_dispatch_error(
        "parakeet-onnx", FileNotFoundError("/private/missing")
    )
    assert code is TranscriptionFailureCode.MODEL_NOT_INSTALLED


@pytest.mark.parametrize("provider", ["parakeet-onnx", "transcribe-cpp"])
def test_closed_translate_checkbox_does_not_change_selected_route(provider):
    # The form retains checkbox values when their provider gate closes.
    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": provider, "translate_to_english": True},
            import_module=lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)),
        )
    assert caught.value.reason == "package_missing"


def test_explicit_translation_target_wins_over_checkbox():
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import BatchSTTRoutingError

    with pytest.raises(BatchSTTRoutingError, match="only supports target en"):
        check_transcription_readiness(
            {
                "transcription_provider": "faster-whisper",
                "translate_to_english": True,
                "translation_target_language": "de",
            },
            import_module=lambda name: _runtime(),
        )


def test_whisper_accepts_model_directory_with_shell_punctuation(tmp_path):
    root = tmp_path / "Whisper;custom"
    root.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"):
        (root / name).write_text("test")
    check_transcription_readiness(
        {"transcription_provider": "default"},
        default_model=str(root),
        import_module=lambda name: _runtime(),
    )


@pytest.mark.parametrize(
    "model", ["distil-large-v3", "deepdml/faster-whisper-large-v3-turbo-ct2"]
)
def test_missing_configured_whisper_catalog_model_names_exact_download(model):
    def missing(*args, **kwargs):
        raise FileNotFoundError("/private/cache")

    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": "default"},
            default_model=model,
            import_module=lambda name: _runtime(download_model=missing),
        )
    assert caught.value.reason == "model_missing"
    assert f"download_model('{model}')" in str(caught.value)
    assert "/private" not in str(caught.value)


def test_missing_custom_whisper_path_is_not_echoed_in_remedy(tmp_path):
    model = str(tmp_path / "private-model")

    def missing(*args, **kwargs):
        raise FileNotFoundError(model)

    with pytest.raises(TranscriptionReadinessError) as caught:
        check_transcription_readiness(
            {"transcription_provider": "default"},
            default_model=model,
            import_module=lambda name: _runtime(download_model=missing),
        )
    assert caught.value.reason == "model_missing"
    assert model not in str(caught.value)


@pytest.mark.parametrize("saved_model", [None, "distil-large-v3", "org/custom-whisper"])
def test_auto_uses_fresh_base_without_rewriting_saved_model(
    tmp_path, monkeypatch, saved_model
):
    from Tests.Backup_Recovery.config_test_support import select_config_source
    from tldw_chatbook.Local_Ingestion import transcription_service
    from tldw_chatbook.UI.Screens import library_screen

    path = tmp_path / "config.toml"
    original = None
    if saved_model is not None:
        original = f'[transcription]\ndefault_model = "{saved_model}"\ndevice = "cpu"\n'.encode()
        path.write_bytes(original)
    source = select_config_source(
        monkeypatch, path, transcription_service.__dict__, library_screen.__dict__
    )
    backend = transcription_service._LegacyTranscriptionBackend()
    expected = saved_model or "base"
    assert backend.config["default_model"] == expected
    assert source.get_cli_setting("transcription.default_model", "base") == expected
    payload = library_screen._read_library_ingest_options_from_config()
    assert payload["transcription_default_model"] == expected
    from types import SimpleNamespace
    from tldw_chatbook.UI.Library_Modules.library_ingest_state import LibraryIngestState
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin

    form = _transcription_preview({"transcription_provider": "default"}, expected).form
    form.analyze = False
    form.chunk = False
    registry = LibraryIngestJobRegistry()
    owner = SimpleNamespace(
        _ingest_state=LibraryIngestState(form=form),
        _media_state=SimpleNamespace(analyze_running=False),
        _library_ingest_registry=lambda: registry,
        app_instance=SimpleNamespace(media_db=object()),
    )
    library_screen.LibraryScreen._load_library_ingest_options_from_config(owner)
    assert owner._transcription_default_model == expected
    state = library_screen.LibraryScreen._build_library_ingest_state(owner)
    label = expected if saved_model != "org/custom-whisper" else "custom model"
    assert f"Faster Whisper · {label} (Auto)" in state.commit_summary_line

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    job = registry.submit(
        source_path=str(audio),
        detected_type="audio",
        chunk_enabled=False,
        perform_analysis=False,
        ingest_options={
            "audio_video": {
                "transcription_provider": "default",
                "transcription_model": "large-v3",
            }
        },
    )
    options = LibraryIngestQueueMixin._ingest_job_options(
        SimpleNamespace(media_db=None), job
    )
    observed = []

    def transcribe_native(path, model, *args, **kwargs):
        observed.append(model)
        return {"text": "probe", "segments": []}

    monkeypatch.setattr(transcription_service, "FASTER_WHISPER_AVAILABLE", True)
    monkeypatch.setattr(backend, "_transcribe_with_faster_whisper", transcribe_native)
    backend.transcribe(
        str(audio),
        provider=options["transcription_provider"],
        model=options["transcription_model"],
        language="en",
        batch_route_resolved=True,
    )
    assert observed == [expected]
    if original is not None:
        assert path.read_bytes() == original
    else:
        import tomllib

        assert (
            tomllib.loads(path.read_text(encoding="utf-8"))["transcription"][
                "default_model"
            ]
            == "base"
        )


def _transcription_preview(
    options, default_model="base", *, group="audio_video", server=False
):
    from tldw_chatbook.Library.ingest_types import PreflightResult
    from tldw_chatbook.Library.library_ingest_state import (
        LibraryIngestFormState,
        build_library_ingest_state,
    )

    path = "clip.mp4" if group == "audio_video" else "notes.txt"
    form = LibraryIngestFormState(path=path, type_options={"audio_video": options})
    form.preflight = PreflightResult(
        type_groups={group: [path]},
        warnings=[],
        errors=[],
        total_files=1,
        total_size=1,
        truncated=False,
    )
    return build_library_ingest_state(
        (),
        form=form,
        transcription_default_model=default_model,
        ingest_backend="server" if server else "local",
        runtime_source="server" if server else "local",
        server_ingest_available=server,
        transcribe_cpp_configured=True,
    )


@pytest.mark.parametrize(
    "options,default_model,expected",
    [
        (
            {"transcription_provider": "default", "transcription_model": "large-v3"},
            "base",
            "Faster Whisper · base (Auto)",
        ),
        (
            {"transcription_provider": "default", "transcription_model": "base"},
            "distil-large-v3",
            "Faster Whisper · distil-large-v3 (Auto)",
        ),
        (
            {
                "transcription_provider": "faster-whisper",
                "transcription_model": "small.en",
            },
            "distil-large-v3",
            "Faster Whisper · small.en",
        ),
        (
            {
                "transcription_provider": "faster-whisper",
                "model": "large-v3",
                "transcription_model": "base",
            },
            "base",
            "Faster Whisper · large-v3",
        ),
        (
            {"transcription_provider": "parakeet-onnx", "language": "en"},
            "base",
            "Parakeet ONNX · nemo-parakeet-tdt-0.6b-v2 · INT8",
        ),
        (
            {
                "transcription_provider": "parakeet-onnx",
                "language": "de",
                "transcription_precision": "f32",
            },
            "base",
            "Parakeet ONNX · nemo-parakeet-tdt-0.6b-v3 · F32",
        ),
        (
            {"transcription_provider": "transcribe-cpp"},
            "base",
            "transcribe.cpp · configured GGUF",
        ),
    ],
)
def test_import_summary_names_the_effective_transcription_model(
    options, default_model, expected
):
    state = _transcription_preview(options, default_model)
    assert f"Transcription: {expected}" in state.commit_summary_line


@pytest.mark.parametrize("group,server", [("generic", False), ("audio_video", True)])
def test_local_transcription_preview_is_absent_for_other_import_targets(group, server):
    state = _transcription_preview(
        {"transcription_provider": "default"}, group=group, server=server
    )
    assert "Transcription:" not in state.commit_summary_line


def test_custom_transcription_model_preview_does_not_expose_path_or_markup():
    state = _transcription_preview(
        {"transcription_provider": "default"}, "/private/[red]weights/model"
    )
    assert "Faster Whisper · custom model (Auto)" in state.commit_summary_line
    assert "/private" not in state.commit_summary_line
    assert "[red]" not in state.commit_summary_line


def test_selected_unavailable_server_backend_does_not_advertise_local_model():
    from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state

    form = _transcription_preview({"transcription_provider": "default"}).form
    state = build_library_ingest_state(
        (), form=form, ingest_backend="server", server_ingest_available=False
    )
    assert "Transcription:" not in state.commit_summary_line


def test_direct_local_preview_does_not_claim_a_missing_gguf_is_configured():
    from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state

    form = _transcription_preview({"transcription_provider": "transcribe-cpp"}).form
    state = build_library_ingest_state((), form=form, transcribe_cpp_configured=False)
    assert "transcribe.cpp · choose a GGUF model" in state.commit_summary_line
    assert "configured GGUF" not in state.commit_summary_line


def _mlx_check(monkeypatch, model, *, installed=True, managed=None, cached=()):
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.STT import speech_model_artifacts
    from tldw_chatbook.Utils import local_stt_providers

    monkeypatch.setattr(
        local_stt_providers, "provider_installed", lambda provider: installed
    )
    monkeypatch.setattr(
        speech_model_artifacts, "active_managed_speech_dir", lambda *a, **k: managed
    )
    # A stand-in module: the light CI environment has no huggingface_hub.
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            try_to_load_from_cache=lambda repo, name: (
                f"/cache/{name}" if name in cached else None
            )
        ),
    )

    def never(name):
        raise AssertionError(f"readiness must not import {name}")

    readiness.check_transcription_readiness(
        {"transcription_provider": "parakeet-mlx", "parakeet_mlx_model": model},
        import_module=never,
    )


def test_parakeet_mlx_accepts_managed_cached_and_local_models(monkeypatch, tmp_path):
    repo = "mlx-community/parakeet-tdt-0.6b-v2"
    files = ("config.json", "model.safetensors")
    for name in files:
        (tmp_path / name).write_text("{}")

    _mlx_check(monkeypatch, repo, managed=tmp_path)
    _mlx_check(monkeypatch, repo, cached=files)
    _mlx_check(monkeypatch, str(tmp_path))


@pytest.mark.parametrize(
    "case, reason",
    [
        ({"installed": False}, "package_missing"),
        ({}, "model_missing"),
        ({"cached": ("config.json",)}, "model_missing"),
    ],
)
def test_parakeet_mlx_names_what_is_missing_without_downloading(
    monkeypatch, case, reason
):
    with pytest.raises(TranscriptionReadinessError) as caught:
        _mlx_check(monkeypatch, "mlx-community/parakeet-tdt-0.6b-v2", **case)
    assert caught.value.reason == reason
    assert "Faster Whisper" in str(caught.value)


def test_without_the_hub_library_no_cached_parakeet_mlx_copy_is_found(
    monkeypatch, tmp_path
):
    from tldw_chatbook.STT import speech_model_artifacts

    monkeypatch.setattr(
        speech_model_artifacts, "active_managed_speech_dir", lambda *a, **k: None
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    assert speech_model_artifacts.local_parakeet_mlx_dir("someone/model") is None
    assert speech_model_artifacts.local_parakeet_mlx_dir(str(tmp_path)) is None


def test_a_queued_parakeet_mlx_job_never_downloads_a_missing_model(monkeypatch):
    """Jobs queued outside the form, or after the model was deleted, still check."""
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.Local_Ingestion import transcription_service
    from tldw_chatbook.Local_Ingestion.audio_processing import LocalAudioProcessor

    checked = []

    def missing(model):
        checked.append(model)
        raise TranscriptionReadinessError("model_missing", "not downloaded")

    def never(*args, **kwargs):
        raise AssertionError("the transcription service must not be reached")

    monkeypatch.setattr(readiness, "check_parakeet_mlx", missing, raising=False)
    monkeypatch.setattr(transcription_service, "TranscriptionService", never)

    with pytest.raises(TranscriptionReadinessError, match="not downloaded"):
        LocalAudioProcessor(None)._transcribe_audio(
            "clip.wav",
            provider="parakeet-mlx",
            model="mlx-community/parakeet-tdt-0.6b-v2",
            local_files_only=True,
        )
    assert checked == ["mlx-community/parakeet-tdt-0.6b-v2"]


MLX_V2 = "mlx-community/parakeet-tdt-0.6b-v2"


@pytest.mark.parametrize("model", [3, ["x"], "", "   ", None])
def test_an_unusable_parakeet_model_setting_falls_back_to_the_default(
    monkeypatch, model
):
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.Library.library_ingest_state import _transcription_summary_line

    config = {
        "transcription.default_provider": "parakeet-mlx",
        "transcription.parakeet_model": model,
    }
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda key, default=None: config.get(key, default),
    )
    auto = readiness.configured_auto_transcription()
    assert auto["parakeet_mlx_model"] == MLX_V2
    line = _transcription_summary_line({}, "base", gguf_configured=False, auto=auto)
    assert "Parakeet MLX" in line


@pytest.mark.parametrize("reason", ["package_missing", "model_missing"])
def test_auto_falls_back_to_faster_whisper_and_says_so(monkeypatch, reason):
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.Library.library_ingest_state import _transcription_summary_line

    def missing(model):
        raise TranscriptionReadinessError(reason, "not ready")

    auto = {"default_provider": "parakeet-mlx", "parakeet_mlx_model": MLX_V2}
    monkeypatch.setattr(readiness, "check_parakeet_mlx", missing)
    checked = readiness.check_auto_transcription(auto)
    owner = SimpleNamespace(
        _transcription_auto=checked, _transcription_default_model="base"
    )

    frozen = readiness.freeze_audio_options(owner, {})
    assert (frozen["transcription_provider"], frozen["model"]) == (
        "faster-whisper",
        "base",
    )
    line = _transcription_summary_line({}, "base", gguf_configured=False, auto=checked)
    assert "Faster Whisper · base" in line
    assert "Parakeet MLX is not set up" in line

    # Installed meanwhile: the next pre-check returns to the configured engine.
    monkeypatch.setattr(readiness, "check_parakeet_mlx", lambda model: None)
    owner._transcription_auto = readiness.check_auto_transcription(checked)
    frozen = readiness.freeze_audio_options(owner, {})
    assert frozen["transcription_provider"] == "parakeet-mlx"


def _transcription_config(monkeypatch, **settings):
    config = {f"transcription.{key}": value for key, value in settings.items()}

    def read(section, *rest):
        # get_cli_setting takes ("section.key", default) or (section, key, default).
        key, default = rest if len(rest) == 2 else (None, *rest)
        return config.get(f"{section}.{key}" if key else section, default)

    monkeypatch.setattr("tldw_chatbook.config.get_cli_setting", read)
    return read


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        (MLX_V2, "base"),
        ("nemo-parakeet-tdt-0.6b-v2", "base"),
        ("nvidia/canary-1b-flash", "base"),
        ("Qwen2-Audio-7B-Instruct", "base"),
        (" large-v3 ", "large-v3"),
        ("org/whisper-canary-calls", "org/whisper-canary-calls"),
        ("", "base"),
        (None, "base"),
        (3, "base"),
    ],
)
def test_the_faster_whisper_fallback_never_gets_another_engines_model(
    monkeypatch, saved, expected
):
    """The first-run wizard saves the chosen engine's own model as the default."""
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.UI.Screens import library_screen

    read = _transcription_config(
        monkeypatch, default_provider="parakeet-mlx", default_model=saved
    )
    monkeypatch.setattr(library_screen, "get_cli_setting", read)
    monkeypatch.setattr(
        readiness, "check_parakeet_mlx", lambda model: (_ for _ in ()).throw(OSError())
    )

    captured = library_screen._read_library_ingest_options_from_config()
    owner = SimpleNamespace(
        _transcription_auto=readiness.check_auto_transcription(
            captured["transcription_auto"]
        ),
        _transcription_default_model=captured["transcription_default_model"],
    )
    for frozen in (
        readiness.freeze_audio_options(owner, {}),
        readiness.freeze_queued_options({}),
        readiness.freeze_queued_options({"language": "de"}),
    ):
        assert (frozen["transcription_provider"], frozen["model"]) == (
            "faster-whisper",
            expected,
        )


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        ({"transcription_provider": "parakeet-mlx", "model": "base"}, "large-v3"),
        ({"transcription_provider": "faster-whisper", "model": "small.en"}, "small.en"),
        ({}, "large-v3"),
    ],
)
def test_retry_with_faster_whisper_uses_the_configured_model(
    monkeypatch, tmp_path, job, expected
):
    """The model field is greyed out for other engines: its value is no choice."""
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry

    _transcription_config(monkeypatch, default_model="large-v3")
    registry = LibraryIngestJobRegistry()
    failed = registry.submit(
        source_path=str(tmp_path / "clip.wav"), ingest_options={"audio_video": job}
    )
    registry.mark_failed(failed.job_id, error="model failed")
    app = SimpleNamespace(library_ingest_jobs=registry, media_db=None)

    retried = LibraryIngestQueueMixin.retry_library_ingest_job(
        app, failed.job_id, transcription_provider="faster-whisper"
    )

    options = retried.ingest_options["audio_video"]
    assert options["transcription_provider"] == "faster-whisper"
    assert options["model"] == expected


@pytest.mark.parametrize("saved", ["Parakeet-MLX", " parakeet-mlx "])
def test_the_configured_engine_name_ignores_case_and_spaces(monkeypatch, saved):
    from tldw_chatbook.Library import transcription_readiness as readiness

    _transcription_config(monkeypatch, default_provider=saved)
    auto = readiness.configured_auto_transcription()
    assert auto["default_provider"] == "parakeet-mlx"


def test_a_paused_model_store_means_parakeet_mlx_is_not_ready(monkeypatch):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Library import transcription_readiness as readiness

    def paused(model):
        raise RecoveryRequired("storage_locally_paused")

    monkeypatch.setattr(readiness, "check_parakeet_mlx", paused)
    auto = {"default_provider": "parakeet-mlx", "parakeet_mlx_model": MLX_V2}
    assert readiness.check_auto_transcription(auto)["parakeet_mlx_ready"] is False


def test_auto_engines_other_than_parakeet_mlx_are_not_probed(monkeypatch):
    from tldw_chatbook.Library import transcription_readiness as readiness

    def never(model):
        raise AssertionError("must not be checked")

    monkeypatch.setattr(readiness, "check_parakeet_mlx", never)
    auto = {"default_provider": "parakeet-onnx", "parakeet_mlx_model": MLX_V2}
    assert readiness.check_auto_transcription(auto) == auto
    assert readiness.check_auto_transcription({}) == {}


@pytest.mark.parametrize(
    ("model", "lab_has_it"),
    [
        (MLX_V2, True),
        ("mlx-community/parakeet-tdt-0.6b-v3", False),
        ("/missing/folder", False),
    ],
)
def test_the_install_advice_names_lab_only_for_models_lab_offers(
    monkeypatch, model, lab_has_it
):
    with pytest.raises(TranscriptionReadinessError) as caught:
        _mlx_check(monkeypatch, model)
    message = str(caught.value)
    assert ("Lab > Models" in message) is lab_has_it
    assert ("Hugging Face cache" in message) is not lab_has_it
    assert "/missing/folder" not in message


def _processor_with_fake_service(monkeypatch, error=None):
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.Local_Ingestion import transcription_service
    from tldw_chatbook.Local_Ingestion.audio_processing import LocalAudioProcessor

    class Service:
        config = {}

        def transcribe(self, audio_path, **kwargs):
            if error is not None:
                raise error
            return {
                "text": "hello",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
                "model": kwargs["model"],
                "precision": "bf16",
                "language": "en",
                "duration": 1.0,
            }

        def cleanup(self):
            pass

    monkeypatch.setattr(readiness, "check_parakeet_mlx", lambda model: None)
    monkeypatch.setattr(transcription_service, "TranscriptionService", Service)
    return LocalAudioProcessor(None)


def test_a_local_model_folder_is_saved_without_its_path(monkeypatch, tmp_path):
    """The whole recording used to be transcribed and then refused."""
    processor = _processor_with_fake_service(monkeypatch)
    result = processor._transcribe_audio(
        "clip.wav",
        provider="parakeet-mlx",
        model=str(tmp_path),
        language="en",
        local_files_only=True,
        attempt_id="attempt-1",
    )
    assert result["transcription_model"] == "custom model"
    assert result["transcription_provenance"]["model_id"] == "custom model"


@pytest.mark.parametrize("provider", ["parakeet-mlx", "faster-whisper"])
def test_a_failed_parakeet_mlx_import_offers_faster_whisper(
    monkeypatch, tmp_path, provider
):
    from tldw_chatbook.Library import library_ingest_state as state_module
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
    from tldw_chatbook.Local_Ingestion import local_file_ingestion
    from tldw_chatbook.Local_Ingestion.ingest_parse_worker import run_parse_job
    from tldw_chatbook.Widgets.Library import library_ingest_canvas as canvas

    processor = _processor_with_fake_service(
        monkeypatch, error=RuntimeError("weights are broken")
    )
    monkeypatch.setattr(
        local_file_ingestion,
        "_ensure_local_audio_processor",
        lambda: lambda *args, **kwargs: processor,
    )
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    failure = run_parse_job(
        str(audio),
        {
            "transcription_provider": provider,
            "transcription_model": MLX_V2,
            "transcription_local_files_only": True,
        },
    )
    assert not failure["ok"]
    assert "weights are broken" in failure["error"]

    registry = LibraryIngestJobRegistry()
    job = registry.submit(source_path=str(audio), detected_type="audio")
    registry.mark_parsing(job.job_id)
    registry.mark_failed(
        job.job_id,
        error=failure["error"],
        permanent=failure["permanent"],
        error_detail=failure["error_detail"],
    )
    state = state_module.build_library_ingest_state(
        registry.jobs(), form=state_module.LibraryIngestFormState()
    )
    row = next(row for row in state.queue_rows if row.job_id == job.job_id)
    actions = canvas._stt_recovery_actions(row)
    buttons = canvas.LibraryIngestQueuePanel._row_action_buttons(
        SimpleNamespace(), row, actions
    )
    labels = [str(button.label) for button in buttons]
    assert ("Retry with faster-whisper" in labels) is (provider == "parakeet-mlx")
    assert "Retry" in labels


def test_the_summary_says_when_the_vad_filter_changed_the_engine():
    from tldw_chatbook.Library.library_ingest_state import _transcription_summary_line

    auto = {"default_provider": "parakeet-mlx", "parakeet_mlx_model": MLX_V2}
    line = _transcription_summary_line(
        {"vad_filter": True}, "base", gguf_configured=False, auto=auto
    )
    assert "Faster Whisper · base" in line
    assert "Parakeet MLX has no VAD filter" in line


@pytest.mark.parametrize("blank_model", ["", "   "])
def test_blank_parakeet_mlx_model_does_not_match_cwd_or_v3(
    monkeypatch, tmp_path, blank_model
):
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import _is_parakeet_v3
    from tldw_chatbook.STT import speech_model_artifacts

    (tmp_path / "config.json").write_text('{"joint": {"vocabulary": [0] * 5000}}')
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        speech_model_artifacts, "active_managed_speech_dir", lambda *a, **k: None
    )

    assert speech_model_artifacts.local_parakeet_mlx_dir(blank_model) is None
    assert _is_parakeet_v3(blank_model) is False
