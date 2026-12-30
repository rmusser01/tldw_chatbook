"""Tests for the dependency-free batch speech-to-text routing policy."""

from dataclasses import FrozenInstanceError

import pytest

from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
    PARAKEET_V2_MODEL,
    PARAKEET_V3_MODEL,
    BatchSTTRoutingError,
    resolve_batch_stt_route,
)


def test_default_english_uses_faster_whisper_while_promotion_gate_is_closed() -> None:
    route = resolve_batch_stt_route(provider="default", language="en")

    assert route.provider == "faster-whisper"
    assert route.reason == "parakeet_promotion_gate_closed"
    assert route.precision == "int8"
    assert route.local_files_only is True


@pytest.mark.parametrize(
    ("language", "target_language", "provider", "model"),
    [
        ("en", None, "parakeet-onnx", PARAKEET_V2_MODEL),
        ("de", None, "parakeet-onnx", PARAKEET_V3_MODEL),
        ("auto", None, "faster-whisper", None),
        ("ja", None, "faster-whisper", None),
        ("en", "en", "faster-whisper", None),
        ("en_US", None, "parakeet-onnx", PARAKEET_V2_MODEL),
        ("de_DE.UTF-8", None, "parakeet-onnx", PARAKEET_V3_MODEL),
    ],
)
def test_enabled_default_routes_by_language_and_task(
    language: str,
    target_language: str | None,
    provider: str,
    model: str | None,
) -> None:
    route = resolve_batch_stt_route(
        provider="default",
        language=language,
        target_language=target_language,
        parakeet_defaults_enabled=True,
    )

    assert route.provider == provider
    assert route.model == model


@pytest.mark.parametrize("language", [None, "", "en", "EN"])
def test_exact_parakeet_defaults_english_inputs_to_v2(language: str | None) -> None:
    route = resolve_batch_stt_route(provider="parakeet-onnx", language=language)

    assert route.provider == "parakeet-onnx"
    assert route.model == PARAKEET_V2_MODEL
    assert route.requested_language == "en"


@pytest.mark.parametrize("language", ["de", "es", "fr", "uk"])
def test_exact_parakeet_routes_supported_non_english_to_v3(language: str) -> None:
    route = resolve_batch_stt_route(provider="parakeet-onnx", language=language)

    assert route.model == PARAKEET_V3_MODEL
    assert route.requested_language == language


@pytest.mark.parametrize("language", ["en", "de"])
def test_exact_parakeet_accepts_explicit_f32(language: str) -> None:
    route = resolve_batch_stt_route(
        provider="parakeet-onnx",
        language=language,
        precision="F32",
    )

    assert route.precision == "f32"


@pytest.mark.parametrize("precision", ["fp16", "q4", 32])
def test_exact_parakeet_rejects_unknown_precision(precision: object) -> None:
    with pytest.raises(BatchSTTRoutingError, match="precision"):
        resolve_batch_stt_route(
            provider="parakeet-onnx",
            language="en",
            precision=precision,
        )


def test_stale_parakeet_precision_does_not_change_faster_whisper_route() -> None:
    route = resolve_batch_stt_route(
        provider="default",
        language="en",
        precision="f32",
    )

    assert route.provider == "faster-whisper"
    assert route.precision == "int8"


@pytest.mark.parametrize(
    ("language", "target_language"),
    [("auto", None), ("ja", None)],
)
def test_exact_parakeet_rejects_unsupported_or_translation_requests(
    language: str,
    target_language: str | None,
) -> None:
    with pytest.raises(BatchSTTRoutingError, match="Retry with faster-whisper"):
        resolve_batch_stt_route(
            provider="parakeet-onnx",
            language=language,
            target_language=target_language,
        )


def test_exact_parakeet_non_english_translation_error_explains_retry_limit() -> None:
    with pytest.raises(BatchSTTRoutingError) as exc_info:
        resolve_batch_stt_route(
            provider="parakeet-onnx",
            language="en",
            target_language="fr",
        )

    assert "Retry with faster-whisper" in str(exc_info.value)
    assert "target en" in str(exc_info.value)


def test_exact_faster_whisper_retains_requested_language_and_task() -> None:
    route = resolve_batch_stt_route(
        provider="faster-whisper",
        language="ja",
        target_language="en",
    )

    assert route.provider == "faster-whisper"
    assert route.requested_language == "ja"
    assert route.target_language == "en"


@pytest.mark.parametrize("language", [None, "", "en", "DE", "auto"])
def test_transcribe_cpp_is_an_exact_manual_only_route(language: str | None) -> None:
    route = resolve_batch_stt_route(provider="transcribe-cpp", language=language)

    assert route.requested_provider == "transcribe-cpp"
    assert route.provider == "transcribe-cpp"
    assert route.model is None
    assert route.requested_language == (language or "en").strip().lower() or "en"
    assert route.precision == "native"
    assert route.local_files_only is True
    assert route.reason == "explicit_transcribe_cpp"


def test_transcribe_cpp_rejects_translation_without_fallback() -> None:
    with pytest.raises(BatchSTTRoutingError, match="does not support translation"):
        resolve_batch_stt_route(
            provider="transcribe-cpp",
            language="de",
            target_language="en",
        )


@pytest.mark.parametrize(
    ("provider", "parakeet_defaults_enabled"),
    [
        ("default", False),
        ("default", True),
        ("faster-whisper", False),
    ],
)
def test_faster_whisper_routes_reject_non_english_translation_targets(
    provider: str,
    parakeet_defaults_enabled: bool,
) -> None:
    with pytest.raises(BatchSTTRoutingError, match="target en"):
        resolve_batch_stt_route(
            provider=provider,
            language="de",
            target_language="fr",
            parakeet_defaults_enabled=parakeet_defaults_enabled,
        )


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"provider": 7, "language": "en"}, "provider"),
        ({"provider": "default", "language": ["en"]}, "language"),
        (
            {
                "provider": "faster-whisper",
                "language": "en",
                "target_language": {"code": "en"},
            },
            "target_language",
        ),
    ],
)
def test_malformed_persisted_route_fields_raise_routing_error(
    arguments: dict[str, object],
    field: str,
) -> None:
    with pytest.raises(BatchSTTRoutingError, match=field):
        resolve_batch_stt_route(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "provider",
    [
        "parakeet",
        "faster",
        "faster-whisper-large",
        "",
        " PARAKEET-ONNX ",
        "Faster-Whisper",
    ],
)
def test_unknown_providers_are_rejected_without_prefix_matching(provider: str) -> None:
    with pytest.raises(BatchSTTRoutingError):
        resolve_batch_stt_route(provider=provider, language="en")


def test_language_codes_are_normalized_and_missing_language_defaults_to_english() -> (
    None
):
    route = resolve_batch_stt_route(
        provider="parakeet-onnx",
        language=" DE ",
    )
    missing = resolve_batch_stt_route(provider="faster-whisper", language=None)

    assert route.requested_language == "de"
    assert missing.requested_language == "en"


@pytest.mark.parametrize(
    ("provider", "language", "target_language", "parakeet_defaults_enabled"),
    [
        ("default", "en", None, False),
        ("default", "en", None, True),
        ("default", "de", None, True),
        ("default", "auto", None, True),
        ("default", "en", "en", True),
        ("parakeet-onnx", "en", None, False),
        ("parakeet-onnx", "de", None, False),
        ("faster-whisper", "ja", "en", False),
    ],
)
def test_successful_routes_are_local_int8(
    provider: str,
    language: str,
    target_language: str | None,
    parakeet_defaults_enabled: bool,
) -> None:
    route = resolve_batch_stt_route(
        provider=provider,
        language=language,
        target_language=target_language,
        parakeet_defaults_enabled=parakeet_defaults_enabled,
    )

    assert route.precision == "int8"
    assert route.local_files_only is True


def test_routes_are_immutable() -> None:
    route = resolve_batch_stt_route(provider="faster-whisper", language="en")

    with pytest.raises(FrozenInstanceError):
        setattr(route, "provider", "parakeet-onnx")
