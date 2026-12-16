"""Kokoro mixes reach the engine as one blended style, never as layered audio."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from tldw_chatbook.TTS import kokoro_voice_mix_store
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.backends.kokoro import KOKORO_VOICE_MAP, KokoroTTSBackend
from tldw_chatbook.TTS.kokoro_voice_mix import KOKORO_MIX_VOICES, MixTerm
from tldw_chatbook.TTS.kokoro_voice_mix_store import MixStore, SavedMix
from tldw_chatbook.TTS.legacy_request_builder import build_legacy_speech_request

SHAPE = (510, 1, 256)
# Distinct constant style per voice, so a blend's value names its weights.
STYLE_VALUES = {voice: float(i + 1) for i, voice in enumerate(KOKORO_MIX_VOICES)}
SAVED = SavedMix(
    "0a1b2c3d4e5f",
    "Duet",
    (MixTerm("af_nicole", 1.0), MixTerm("af_aoede", 0.2)),
    1.0,
    deleted=True,
    legacy_key="Duet",
)


def expected_style(*terms):
    peak = max(w for _, w in terms)
    weights = [(v, w / peak) for v, w in terms]
    mean = sum(w * STYLE_VALUES[v] for v, w in weights) / sum(w for _, w in weights)
    return np.full(SHAPE, mean, np.float32)


@pytest.fixture(autouse=True)
def mix_store(monkeypatch):
    """Never read the profile's mixes file; tests set the store they need."""
    store = SimpleNamespace(value=MixStore())
    monkeypatch.setattr(kokoro_voice_mix_store, "load_mix_store", lambda *_: store.value)
    return store


@pytest.fixture
def onnx(tmp_path):
    styles = {v: np.full(SHAPE, k, np.float32) for v, k in STYLE_VALUES.items()}
    calls, style_calls = [], []

    async def create_stream(text, **kwargs):
        calls.append(kwargs)
        yield np.zeros(240, np.float32), 24000

    def get_voice_style(voice_id):
        style_calls.append(voice_id)
        return styles[voice_id]

    backend = KokoroTTSBackend(
        {
            "KOKORO_USE_ONNX": True,
            "KOKORO_MODEL_PATH": str(tmp_path / "model.onnx"),
            "KOKORO_VOICES_JSON_PATH": str(tmp_path / "voices.bin"),
        }
    )
    # kokoro-onnx's loaded voice file (an NpzFile mapping) is ``Kokoro.voices``.
    backend.kokoro_instance = SimpleNamespace(
        create_stream=create_stream, get_voice_style=get_voice_style, voices=styles
    )
    backend.model_loaded = True
    return SimpleNamespace(backend=backend, calls=calls, style_calls=style_calls, styles=styles)


async def speak(backend, voice=None, *, request=None, **extra):
    request = request or OpenAISpeechRequest(
        input="Hello there.", model="kokoro", voice=voice, response_format="pcm", **extra
    )
    try:
        return b"".join([chunk async for chunk in backend.generate_speech_stream(request)])
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_recipe_reaches_onnx_as_blended_float32_array(onnx):
    await speak(onnx.backend, "af_nicole+af_aoede(0.2)")
    (kwargs,) = onnx.calls
    voice = kwargs["voice"]
    assert isinstance(voice, np.ndarray)
    assert voice.dtype == np.float32
    assert voice.shape == SHAPE
    np.testing.assert_allclose(
        voice, expected_style(("af_nicole", 1.0), ("af_aoede", 0.2)), rtol=1e-6
    )
    assert kwargs["lang"] == "en-us"


@pytest.mark.asyncio
async def test_plain_voice_reaches_onnx_as_string(onnx):
    await speak(onnx.backend, "af_heart")
    assert onnx.calls[0]["voice"] == "af_heart"
    assert onnx.style_calls == []


@pytest.mark.asyncio
async def test_plain_alias_still_maps(onnx):
    await speak(onnx.backend, "nova")
    assert onnx.calls[0]["voice"] == KOKORO_VOICE_MAP["nova"] == "bf_emma"
    assert onnx.calls[0]["lang"] == "en-gb"


@pytest.mark.asyncio
async def test_single_voice_mix_speaks_plain_voice(onnx):
    await speak(onnx.backend, "mix:starter-ben")
    assert onnx.calls[0]["voice"] == "am_echo"
    assert onnx.style_calls == []


@pytest.mark.asyncio
async def test_starter_mix_resolves(onnx):
    await speak(onnx.backend, "mix:starter-emily")
    (kwargs,) = onnx.calls
    np.testing.assert_allclose(
        kwargs["voice"], expected_style(("bf_lily", 1.0), ("af_nicole", 0.3)), rtol=1e-6
    )
    assert kwargs["lang"] == "en-gb"


@pytest.mark.asyncio
async def test_saved_and_deleted_mix_resolve(onnx, mix_store):
    mix_store.value = MixStore((SAVED,))
    await speak(onnx.backend, SAVED.voice_id)
    np.testing.assert_allclose(
        onnx.calls[0]["voice"], expected_style(("af_nicole", 1.0), ("af_aoede", 0.2)), rtol=1e-6
    )


@pytest.mark.asyncio
async def test_blend_alias_resolves(onnx, mix_store):
    mix_store.value = MixStore((SAVED,))
    await speak(onnx.backend, "blend:duet")
    np.testing.assert_allclose(
        onnx.calls[0]["voice"], expected_style(("af_nicole", 1.0), ("af_aoede", 0.2)), rtol=1e-6
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["mix:nope", "af_bella(-1)", "af_bella+af_bella"])
async def test_unresolvable_voice_is_request_invalid_without_fallback(onnx, voice):
    with pytest.raises(TTSOperationError) as caught:
        await speak(onnx.backend, voice)
    assert caught.value.code == "request_invalid"
    assert caught.value.retryable is False
    assert caught.value.operation_id == "kokoro_voice"
    assert onnx.calls == []


@pytest.mark.asyncio
async def test_onnx_missing_voice_is_clear_error(onnx):
    del onnx.styles["af_aoede"]
    with pytest.raises(TTSOperationError) as caught:
        await speak(onnx.backend, "af_nicole+af_aoede(0.2)")
    assert caught.value.code == "request_invalid"
    assert caught.value.retryable is False
    assert "af_aoede" in str(caught.value)
    assert onnx.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["mix:starter-ben", "am_echo"])
async def test_single_voice_missing_from_voice_file_is_request_invalid(onnx, voice):
    del onnx.styles["am_echo"]
    with pytest.raises(TTSOperationError) as caught:
        await speak(onnx.backend, voice)
    assert caught.value.code == "request_invalid"
    assert caught.value.retryable is False
    assert caught.value.operation_id == "kokoro_voice"
    assert "am_echo" in str(caught.value)
    assert onnx.calls == []


@pytest.mark.asyncio
async def test_mix_voice_survives_legacy_request_lowercasing(onnx, mix_store):
    mix_store.value = MixStore((SAVED,))
    request, _ = build_legacy_speech_request(
        provider_id="kokoro",
        model_id="kokoro",
        voice=SAVED.voice_id.upper(),
        text="hi",
        response_format="pcm",
        speed=1.0,
    )
    await speak(onnx.backend, request=request)
    np.testing.assert_allclose(
        onnx.calls[0]["voice"], expected_style(("af_nicole", 1.0), ("af_aoede", 0.2)), rtol=1e-6
    )


@pytest.mark.asyncio
async def test_language_param_wins_over_base_voice(onnx):
    await speak(onnx.backend, "bf_lily+af_nicole(0.3)", extra_params={"language": "es"})
    assert onnx.calls[0]["lang"] == "es"


@pytest.fixture
def pytorch(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    packs = {"af_nicole": torch.full(SHAPE, 1.0), "af_aoede": torch.full(SHAPE, 3.0)}
    used, loaded = [], []

    def generate(_model, _text, voice, **_kwargs):
        used.append(voice)
        return np.zeros(24, np.float32), "phonemes"

    def load_voice_pack(voice_id):
        loaded.append(voice_id)
        return packs[voice_id]

    backend = KokoroTTSBackend(
        {
            "KOKORO_USE_ONNX": False,
            "KOKORO_MODEL_PATH": str(tmp_path / "model.pth"),
            "KOKORO_VOICES_JSON_PATH": str(tmp_path / "voices.bin"),
            "KOKORO_VOICE_DIR_PT": str(tmp_path),
        }
    )
    backend.model_loaded = True
    backend.kokoro_model_pt = object()
    backend._kokoro_pt_modules = {"generate": generate}
    download = AsyncMock()
    monkeypatch.setattr(backend, "_download_voice_if_needed", download)
    monkeypatch.setattr(backend, "_load_voice_pack", load_voice_pack)
    return SimpleNamespace(
        torch=torch, backend=backend, packs=packs, used=used, loaded=loaded, download=download
    )


@pytest.mark.asyncio
async def test_pytorch_blends_packs(pytorch):
    torch = pytorch.torch
    await speak(pytorch.backend, "af_nicole+af_aoede(0.2)")
    (pack,) = pytorch.used
    assert torch.allclose(pack, torch.full(SHAPE, (1.0 + 0.2 * 3.0) / 1.2))


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["mix:nope", "af_nicole+af_nicole"])
async def test_pytorch_unresolvable_voice_is_request_invalid_before_any_io(pytorch, voice):
    with pytest.raises(TTSOperationError) as caught:
        await speak(pytorch.backend, voice)
    assert caught.value.code == "request_invalid"
    assert caught.value.retryable is False
    assert caught.value.operation_id == "kokoro_voice"
    pytorch.download.assert_not_awaited()
    assert pytorch.loaded == []
    assert pytorch.used == []


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["af_bella:0.5,af_sky:0.5", "af_bella:1"])
async def test_pytorch_old_voice_weight_text_is_request_invalid_before_any_io(
    pytorch, monkeypatch, voice
):
    """The removed ``voice:weight,...`` grammar fails as on ONNX, before any I/O."""
    model_download = AsyncMock()
    monkeypatch.setattr(pytorch.backend, "_download_model_if_needed", model_download)
    pytorch.backend.kokoro_model_pt = None  # so a model download would come next
    with pytest.raises(TTSOperationError) as caught:
        await speak(pytorch.backend, voice)
    assert caught.value.code == "request_invalid"
    assert caught.value.retryable is False
    assert caught.value.operation_id == "kokoro_voice"
    assert f"Kokoro voice '{voice}' is not a voice ID" in str(caught.value)
    model_download.assert_not_awaited()
    pytorch.download.assert_not_awaited()
    assert pytorch.loaded == []
    assert pytorch.used == []


@pytest.mark.asyncio
async def test_pytorch_mismatched_pack_shapes_fail_instead_of_broadcasting(pytorch):
    pytorch.packs["af_aoede"] = pytorch.torch.full((510, 256), 3.0)
    with pytest.raises(TTSOperationError) as caught:
        await speak(pytorch.backend, "af_nicole+af_aoede(0.2)")
    assert caught.value.code == "configuration_invalid"
    assert caught.value.retryable is False
    assert "af_nicole" in str(caught.value) and "af_aoede" in str(caught.value)
    assert pytorch.used == []


def test_pytorch_generate_takes_only_voice_packs():
    """Mixing lives in the backend (blend_styles); generate never parses or blends."""
    pytest.importorskip("torch")
    from tldw_chatbook.TTS import kokoro_pytorch

    assert not hasattr(kokoro_pytorch, "parse_voice_mix")
    assert not hasattr(kokoro_pytorch, "mix_voices")


@pytest.mark.asyncio
async def test_old_mixing_paths_are_gone(onnx):
    assert not hasattr(KokoroTTSBackend, "_generate_mixed_voice")
    assert not hasattr(KokoroTTSBackend, "_parse_voice_config")
    # Not parsed as a mix: the whole literal is one unknown plain voice.
    with pytest.raises(TTSOperationError) as caught:
        await speak(onnx.backend, "af_bella:0.5,af_sky:0.5")
    assert caught.value.code == "request_invalid"
    assert "'af_bella:0.5,af_sky:0.5' is not in the installed voice file" in str(caught.value)
    assert onnx.calls == []
    assert onnx.style_calls == []

