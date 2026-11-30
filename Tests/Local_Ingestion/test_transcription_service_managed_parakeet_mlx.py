"""TASK-33621.110.1: parakeet-mlx loads a managed install from the managed store.

The file, buffer and stream load sites of the legacy transcription backend
share one loader. With an exact pinned model installed in the managed store
it reads ``config.json`` and ``model.safetensors`` from that directory
through the library's own local branch (``from_config`` -> ``load_weights``
-> dtype cast) and never reaches the Hugging Face hub; every hub entry point
is a tripwire and a temporary ``HF_HUB_CACHE`` must stay empty. With no
managed install the loader keeps today's ``from_pretrained`` call.

Library boundary: when the real ``parakeet_mlx`` is importable (Apple
Silicon dev venvs), these tests build a tiny real model with the real
``from_config``, save its weights with the real ``save_weights``, install
those bytes and check that the loaded parameters are exactly the installed
weights. Elsewhere (Linux CI has no parakeet-mlx) a fake stands in at the
library boundary only: ``parakeet_mlx.utils.from_config``, the model's
``load_weights``/``parameters``/``update`` and ``mlx.utils`` tree helpers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tldw_chatbook.Local_Ingestion import transcription_service as ts
from tldw_chatbook.Model_Artifacts.leases import (
    ArtifactLeaseTimeoutError,
    ArtifactOperationLease,
    LeaseMode,
)
from tldw_chatbook.Model_Artifacts.service import ArtifactFile, ModelArtifactService
from tldw_chatbook.STT import speech_model_artifacts as speech

pytestmark = pytest.mark.unit

DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
SMALL_MODEL = "mlx-community/parakeet-tdt_ctc-110m"


# TLDW_TEST_PARAKEET_MLX_BOUNDARY=fake runs the CI (boundary-fake) path on a
# Mac that has the real library.
def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:  # a spec-less stub another test left in sys.modules
        return importlib.machinery.PathFinder.find_spec(name) is not None


REAL_LIBRARY = (
    os.environ.get("TLDW_TEST_PARAKEET_MLX_BOUNDARY") != "fake"
    and sys.platform == "darwin"
    and _installed("parakeet_mlx")
    and _installed("mlx")
)

# A tiny but complete ParakeetTDT config the real ``from_config`` accepts.
TINY_CONFIG = {
    "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
    "model_defaults": {"tdt_durations": [0, 1, 2]},
    "preprocessor": {
        "sample_rate": 16000,
        "normalize": "per_feature",
        "window_size": 0.025,
        "window_stride": 0.01,
        "window": "hann",
        "features": 16,
        "n_fft": 512,
        "dither": 0.0,
    },
    "encoder": {
        "feat_in": 16,
        "n_layers": 1,
        "d_model": 16,
        "n_heads": 2,
        "ff_expansion_factor": 1,
        "subsampling_factor": 8,
        "self_attention_model": "rel_pos",
        "subsampling": "dw_striding",
        "conv_kernel_size": 3,
        "subsampling_conv_channels": 4,
        "pos_emb_max_len": 64,
        "use_bias": False,
    },
    "decoder": {
        "blank_as_pad": True,
        "vocab_size": 4,
        "prednet": {"pred_hidden": 8, "pred_rnn_layers": 1},
    },
    "joint": {
        "num_classes": 4,
        "vocabulary": ["▁a", "▁b", "c", "d"],
        "jointnet": {
            "joint_hidden": 8,
            "activation": "relu",
            "encoder_hidden": 16,
            "pred_hidden": 8,
        },
        "num_extra_outputs": 3,
    },
    "decoding": {
        "model_type": "tdt",
        "durations": [0, 1, 2],
        "greedy": {"max_symbols": 10},
    },
}


# ---------------------------------------------------------------------------
# Library boundary: the real library when installed, else a boundary fake.
# ---------------------------------------------------------------------------


class _FakeArray:
    def __init__(self, payload: bytes, dtype: object = "float32") -> None:
        self.payload = payload
        self.dtype = dtype

    def astype(self, dtype: object) -> "_FakeArray":
        return _FakeArray(self.payload, dtype)


class _FakeParakeetModel:
    """Stands in for ``BaseParakeet`` at the library boundary only."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.weights_path: str | None = None
        self._params: dict[str, _FakeArray] = {"weight": _FakeArray(b"random-init")}

    def load_weights(self, path: str) -> None:
        self.weights_path = str(path)
        self._params = {"weight": _FakeArray(Path(path).read_bytes())}

    def parameters(self) -> dict[str, _FakeArray]:
        return self._params

    def update(self, tree: dict[str, _FakeArray]) -> None:
        self._params = dict(tree)

    def transcribe(self, path, **_kwargs):
        return SimpleNamespace(text="fake transcript", sentences=[])


def _install_fake_library(monkeypatch: pytest.MonkeyPatch) -> None:
    mlx = ModuleType("mlx")
    mlx.__path__ = []
    core = ModuleType("mlx.core")
    core.float32, core.float16, core.bfloat16 = "float32", "float16", "bfloat16"
    core.eval = lambda *_trees: None
    utils = ModuleType("mlx.utils")
    utils.tree_flatten = lambda tree: list(tree.items())
    utils.tree_unflatten = lambda items: dict(items)
    mlx.core, mlx.utils = core, utils
    parakeet = ModuleType("parakeet_mlx")
    parakeet.__path__ = []
    parakeet_utils = ModuleType("parakeet_mlx.utils")
    parakeet_utils.from_config = _FakeParakeetModel
    parakeet.utils = parakeet_utils
    for name, module in {
        "mlx": mlx,
        "mlx.core": core,
        "mlx.utils": utils,
        "parakeet_mlx": parakeet,
        "parakeet_mlx.utils": parakeet_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


@dataclasses.dataclass
class _Boundary:
    real: bool
    payloads: dict[str, bytes]

    def bfloat16(self) -> object:
        return sys.modules["mlx.core"].bfloat16

    def assert_loaded_from(self, model: object, directory: Path) -> None:
        """The resident model carries exactly the installed weights."""

        weights = directory / "model.safetensors"
        if not self.real:
            assert isinstance(model, _FakeParakeetModel)
            assert model.config == TINY_CONFIG
            assert model.weights_path == str(weights)
            assert {
                key: (value.payload, value.dtype)
                for key, value in model.parameters().items()
            } == {"weight": (weights.read_bytes(), "bfloat16")}
            return
        import mlx.core as mx
        import numpy as np
        from mlx.utils import tree_flatten
        from parakeet_mlx import ParakeetTDT

        assert isinstance(model, ParakeetTDT)
        stored = mx.load(str(weights))
        loaded = dict(tree_flatten(model.parameters()))
        assert set(loaded) == set(stored)
        for key, value in loaded.items():
            assert value.dtype == mx.bfloat16
            expected = stored[key].astype(mx.bfloat16).astype(mx.float32)
            assert np.array_equal(
                np.array(value.astype(mx.float32)), np.array(expected)
            )


@pytest.fixture
def boundary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Boundary:
    config_bytes = json.dumps(TINY_CONFIG).encode("utf-8")
    if not REAL_LIBRARY:
        _install_fake_library(monkeypatch)
        return _Boundary(
            False,
            {"config.json": config_bytes, "model.safetensors": b"fake-safetensors"},
        )
    # Other files in this suite leave spec-less ``parakeet_mlx`` stubs in
    # sys.modules for the whole worker; this test needs the real package.
    for name in [n for n in sys.modules if n.split(".")[0] == "parakeet_mlx"]:
        if getattr(sys.modules[name], "__spec__", None) is None:
            monkeypatch.delitem(sys.modules, name)
    from parakeet_mlx.utils import from_config

    weights = tmp_path / "tiny-weights" / "model.safetensors"
    weights.parent.mkdir()
    from_config(TINY_CONFIG).save_weights(str(weights))
    return _Boundary(
        True,
        {"config.json": config_bytes, "model.safetensors": weights.read_bytes()},
    )


# ---------------------------------------------------------------------------
# Managed store, pins and hub tripwires.
# ---------------------------------------------------------------------------


def _tiny_pins(
    monkeypatch: pytest.MonkeyPatch, payloads: dict[str, bytes], *models: str
) -> dict[str, speech.SpeechModelPin]:
    files = tuple(
        ArtifactFile(name, len(body), hashlib.sha256(body).hexdigest())
        for name, body in payloads.items()
    )
    pins = tuple(
        dataclasses.replace(pin, files=files) if pin.model_id in models else pin
        for pin in speech._PINS
    )
    monkeypatch.setattr(speech, "_PINS", pins)
    return {pin.model_id: pin for pin in pins if pin.model_id in models}


def _install(
    core: ModelArtifactService,
    tmp_path: Path,
    pin: speech.SpeechModelPin,
    payloads: dict[str, bytes],
) -> Path:
    source = tmp_path / f"source-{pin.artifact_id}"
    source.mkdir()
    for name, body in payloads.items():
        (source / name).write_bytes(body)
    reference = core.install(speech.speech_model_descriptor(pin), source)
    core.activate(reference)
    return core.artifact_path(reference)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModelArtifactService:
    """The managed store the loader's default resolver reads."""

    root = tmp_path / "managed"
    monkeypatch.setattr(speech, "managed_model_artifact_root", lambda: root)
    return ModelArtifactService(root)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Every hub entry point raises; the hub cache must stay empty."""

    cache = tmp_path / "hf-hub-cache"
    cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    calls: list[str] = []

    def tripwire(name: str):
        def _raise(*_args, **_kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must not be reached for a managed model")

        return _raise

    monkeypatch.setattr(ts, "parakeet_from_pretrained", tripwire("from_pretrained"))
    if importlib.util.find_spec("huggingface_hub") is not None:
        import huggingface_hub
        import huggingface_hub.constants as constants

        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
        for name in ("hf_hub_download", "snapshot_download"):
            monkeypatch.setattr(huggingface_hub, name, tripwire(name))
    if REAL_LIBRARY:
        import parakeet_mlx
        import parakeet_mlx.utils

        monkeypatch.setattr(
            parakeet_mlx, "from_pretrained", tripwire("from_pretrained")
        )
        monkeypatch.setattr(
            parakeet_mlx.utils, "from_pretrained", tripwire("from_pretrained")
        )
        monkeypatch.setattr(
            parakeet_mlx.utils, "hf_hub_download", tripwire("hf_hub_download")
        )
    state = SimpleNamespace(calls=calls, cache=cache)
    yield state
    assert sorted(path.name for path in cache.rglob("*")) == []


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ts, "get_cli_setting", lambda _key, default=None: default)
    monkeypatch.setattr(ts, "PARAKEET_MLX_AVAILABLE", True)
    service = ts._LegacyTranscriptionBackend()
    yield service
    service.cleanup()


def _wav(path: Path, seconds: float = 0.5) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def _drive(site: str, backend, model: str | None, tmp_path: Path) -> object:
    """Run one load site and return the resident model it left behind."""

    if site == "file":
        result = backend._transcribe_with_parakeet_mlx(
            str(_wav(tmp_path / "clip.wav")), model=model
        )
        assert result["provider"] == "parakeet-mlx"
    elif site == "buffer":
        result = backend._transcribe_buffer_with_parakeet_mlx(
            b"\x00\x00" * 8000, 16000, 1, 2, model, "en"
        )
        assert result["provider"] == "parakeet-mlx"
    else:
        transcriber = backend.create_streaming_transcriber(
            provider="parakeet-mlx", model=model
        )
        assert transcriber is not None
        assert transcriber.model is backend._parakeet_mlx_model
    return backend._parakeet_mlx_model


def _exclusive(core: ModelArtifactService, pin: speech.SpeechModelPin):
    return ArtifactOperationLease(
        core.locks_path,
        speech.speech_model_reference(pin).lease_key(),
        LeaseMode.EXCLUSIVE,
        timeout_seconds=0,
    )


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("site", ["file", "buffer", "stream"])
def test_a_managed_install_loads_from_the_managed_directory_without_the_hub(
    site, boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    installed = _install(store, tmp_path, pin, boundary.payloads)

    model = _drive(site, backend, DEFAULT_MODEL, tmp_path)

    assert hub.calls == []
    boundary.assert_loaded_from(model, installed)


@pytest.mark.parametrize("site", ["file", "buffer", "stream"])
@pytest.mark.parametrize(
    "model", [DEFAULT_MODEL, "someone/custom-parakeet"], ids=["pinned", "off-manifest"]
)
def test_without_a_managed_install_the_library_download_is_unchanged(
    site, model, boundary, store, backend, tmp_path, monkeypatch
) -> None:
    calls: list[tuple[str, object]] = []
    legacy_model = SimpleNamespace(
        transcribe=lambda _path, **_kwargs: SimpleNamespace(text="", sentences=[])
    )

    def from_pretrained(name, *, dtype):
        calls.append((name, dtype))
        return legacy_model

    def local_branch(*_args, **_kwargs):
        raise AssertionError("an unmanaged model must not take the local branch")

    monkeypatch.setattr(ts, "parakeet_from_pretrained", from_pretrained)
    monkeypatch.setattr(sys.modules["parakeet_mlx.utils"], "from_config", local_branch)

    resident = _drive(site, backend, model, tmp_path)

    assert calls == [(model, boundary.bfloat16())]
    assert resident is legacy_model
    assert backend._parakeet_mlx_lease is None


def test_a_resident_managed_model_holds_its_lease_until_cleanup(
    boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)
    probe = _exclusive(store, pin)
    probe.acquire()
    probe.release()

    _drive("stream", backend, DEFAULT_MODEL, tmp_path)

    with pytest.raises(ArtifactLeaseTimeoutError):
        _exclusive(store, pin).acquire()
    backend.cleanup()
    released = _exclusive(store, pin)
    released.acquire()
    released.release()
    assert backend._parakeet_mlx_model is None


def test_replacing_a_resident_managed_model_releases_the_old_lease(
    boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    pins = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL, SMALL_MODEL)
    for pin in pins.values():
        _install(store, tmp_path, pin, boundary.payloads)

    _drive("stream", backend, DEFAULT_MODEL, tmp_path)
    _drive("stream", backend, SMALL_MODEL, tmp_path)

    old = _exclusive(store, pins[DEFAULT_MODEL])
    old.acquire()
    old.release()
    with pytest.raises(ArtifactLeaseTimeoutError):
        _exclusive(store, pins[SMALL_MODEL]).acquire()


def test_a_parent_supplied_directory_loads_without_resolving_or_leasing(
    boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    """The hands-free child loads the path its parent resolved and leased."""

    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    installed = _install(store, tmp_path, pin, boundary.payloads)

    def no_resolution(*_args, **_kwargs):
        raise AssertionError("the child must not resolve its own managed store")

    monkeypatch.setattr(speech, "active_managed_speech_dir", no_resolution)
    monkeypatch.setattr(speech, "lease_managed_speech_model", no_resolution)
    monkeypatch.setattr(speech, "managed_model_artifact_root", no_resolution)

    transcriber = backend.create_streaming_transcriber(
        provider="parakeet-mlx", model=None, managed_model_dir=str(installed)
    )

    assert transcriber is not None
    assert hub.calls == []
    boundary.assert_loaded_from(backend._parakeet_mlx_model, installed)
    # The parent owns the lease; the child takes none of its own.
    assert backend._parakeet_mlx_lease is None


def test_a_child_told_nothing_is_managed_never_resolves_and_keeps_the_download(
    boundary, store, backend, tmp_path, monkeypatch
) -> None:
    """``managed_model_dir=None`` from the child: no store lookup at all.

    Even with a copy installed where the default resolver would look, the
    child's loader must not resolve: in the real child that lookup would read
    whatever profile its environment points at, not the parent's.
    """

    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)

    def no_resolution(*_args, **_kwargs):
        raise AssertionError("the child must not resolve its own managed store")

    monkeypatch.setattr(speech, "lease_managed_speech_model", no_resolution)
    calls: list[str] = []
    legacy_model = SimpleNamespace(transcribe=lambda *_a, **_k: None)

    def from_pretrained(name, *, dtype):
        calls.append(name)
        return legacy_model

    monkeypatch.setattr(ts, "parakeet_from_pretrained", from_pretrained)

    transcriber = backend.create_streaming_transcriber(
        provider="parakeet-mlx", model=DEFAULT_MODEL, managed_model_dir=None
    )

    assert transcriber is not None
    assert calls == [DEFAULT_MODEL]
    assert backend._parakeet_mlx_lease is None


def test_the_facade_forwards_a_parent_supplied_directory(
    boundary, store, hub, tmp_path, monkeypatch
) -> None:
    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    installed = _install(store, tmp_path, pin, boundary.payloads)
    monkeypatch.setattr(ts, "get_cli_setting", lambda _key, default=None: default)
    monkeypatch.setattr(ts, "PARAKEET_MLX_AVAILABLE", True)
    # parakeet-onnx source records are irrelevant to parakeet-mlx streaming.
    facade = ts.TranscriptionService(parakeet_source_service=SimpleNamespace())
    try:
        transcriber = facade.create_streaming_transcriber(
            provider="parakeet-mlx", managed_model_dir=str(installed)
        )
        assert transcriber is not None
        boundary.assert_loaded_from(transcriber.model, installed)
    finally:
        facade.cleanup()
    assert hub.calls == []


# ---------------------------------------------------------------------------
# Lease release at the ownership boundaries (review I1, M1, M4).
# ---------------------------------------------------------------------------


def _storage_baseline():
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    with storage._lock:
        return set(storage._raw_operations), set(storage._live_leases)


def test_a_failed_load_releases_its_new_lease_and_keeps_the_resident_one(
    boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    pins = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL, SMALL_MODEL)
    for pin in pins.values():
        _install(store, tmp_path, pin, boundary.payloads)
    resident = _drive("stream", backend, DEFAULT_MODEL, tmp_path)

    def broken(*_args, **_kwargs):
        raise RuntimeError("corrupt config")

    monkeypatch.setattr(sys.modules["parakeet_mlx.utils"], "from_config", broken)
    with pytest.raises(RuntimeError, match="corrupt config") as caught:
        backend._load_parakeet_mlx(SMALL_MODEL, boundary.bfloat16())

    # ``caught`` keeps the failed frame (and any lease it forgot) alive, so
    # only an explicit release, not the finalizer, can free the new lease.
    released = _exclusive(store, pins[SMALL_MODEL])
    released.acquire()
    released.release()
    assert caught.value.__traceback__ is not None
    with pytest.raises(ArtifactLeaseTimeoutError):
        _exclusive(store, pins[DEFAULT_MODEL]).acquire()
    assert backend._parakeet_mlx_model is resident


def test_a_busy_installed_pin_fails_plainly_and_never_downloads(
    boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    """An installed pin never falls back to the hub when its lease is refused."""

    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)
    root = store.artifacts_path.parent
    monkeypatch.setattr(
        speech,
        "ModelArtifactService",
        lambda _root: ModelArtifactService(root, lease_timeout_seconds=0.05),
    )
    deleting = _exclusive(store, pin)
    deleting.acquire()
    try:
        with pytest.raises(ts.TranscriptionError, match="speech model is busy"):
            backend._transcribe_buffer_with_parakeet_mlx(
                b"\x00\x00" * 8000, 16000, 1, 2, DEFAULT_MODEL, "en"
            )
    finally:
        deleting.release()

    assert hub.calls == []
    assert backend._parakeet_mlx_lease is None


def test_a_dropped_backend_returns_its_lease_and_store_operation(
    boundary, store, hub, tmp_path, monkeypatch
) -> None:
    import gc

    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)
    monkeypatch.setattr(ts, "get_cli_setting", lambda _key, default=None: default)
    monkeypatch.setattr(ts, "PARAKEET_MLX_AVAILABLE", True)
    baseline = _storage_baseline()
    dropped = ts._LegacyTranscriptionBackend()
    _drive("stream", dropped, DEFAULT_MODEL, tmp_path)
    assert _storage_baseline() != baseline

    del dropped
    gc.collect()

    assert _storage_baseline() == baseline
    probe = _exclusive(store, pin)
    probe.acquire()
    probe.release()


def test_backup_pause_drops_resident_models_and_refuses_loads_until_resume(
    boundary, store, hub, backend, tmp_path, monkeypatch
) -> None:
    import asyncio
    import time

    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)
    participant = speech.resident_speech_models
    baseline = _storage_baseline()
    _drive("stream", backend, DEFAULT_MODEL, tmp_path)

    participant._maintenance_close_admission()
    try:
        assert asyncio.run(participant._maintenance_drain(time.monotonic() + 5))
        assert _storage_baseline() == baseline
        assert backend._parakeet_mlx_model is None
        with pytest.raises(ts.TranscriptionError, match="speech model is busy"):
            backend._transcribe_buffer_with_parakeet_mlx(
                b"\x00\x00" * 8000, 16000, 1, 2, DEFAULT_MODEL, "en"
            )
    finally:
        participant._maintenance_resume()

    _drive("stream", backend, DEFAULT_MODEL, tmp_path)
    with pytest.raises(ArtifactLeaseTimeoutError):
        _exclusive(store, pin).acquire()
    assert hub.calls == []


class _Recorder:
    """The microphone; never opens a device."""

    sample_rate = 16000
    channels = 1

    def __init__(self) -> None:
        self.is_recording = False

    def start_recording(self, callback) -> bool:
        self.is_recording = True
        return True

    def stop_recording(self) -> bytes:
        self.is_recording = False
        return b""


def _console_press(monkeypatch):
    """A real Console controller over the real dictation service and facade.

    Only the microphone is fake. Returns the controller, its events, and a
    function that waits for preparation to end.
    """

    import time

    from tldw_chatbook.Audio import dictation_service_lazy
    from tldw_chatbook.Chat import console_voice_input as cvi

    monkeypatch.setattr(ts, "get_cli_setting", lambda _key, default=None: default)
    monkeypatch.setattr(ts, "PARAKEET_MLX_AVAILABLE", True)

    def settings(section, key=None, default=None):
        if key is not None and not isinstance(key, str):
            default = key
        return default

    # The per-test profile refuses guarded config reads; use the defaults.
    monkeypatch.setattr(dictation_service_lazy, "get_cli_setting", settings)
    monkeypatch.setattr(cvi, "get_cli_setting", settings)
    monkeypatch.setattr(cvi, "probe", lambda: cvi.Availability(ok=True))
    monkeypatch.setattr(
        cvi,
        "resolve",
        lambda: cvi.EffectiveConfig(
            provider="parakeet-mlx",
            model=DEFAULT_MODEL,
            language="en",
            configured_provider="parakeet-mlx",
            was_overridden=False,
        ),
    )
    monkeypatch.setattr(cvi, "warm_before_capture_enabled", lambda: True)

    def build(**kwargs):
        service = dictation_service_lazy.LazyLiveDictationService(**kwargs)
        service._audio_service = _Recorder()
        service._transcription_service = ts.TranscriptionService(
            parakeet_source_service=SimpleNamespace()
        )
        return service

    events: list = []
    controller = cvi.ConsoleVoiceInputController(
        emit=events.append, spawn=lambda thunk: thunk(), service_factory=build
    )

    def settle() -> None:
        # Preparation (the warm-up load) runs on its own daemon thread.
        deadline = time.monotonic() + 30
        while controller.state == cvi.STATE_PREPARING and time.monotonic() < deadline:
            time.sleep(0.02)

    return cvi, controller, events, settle


def test_a_console_dictation_press_releases_the_managed_lease_when_it_stops(
    boundary, store, hub, tmp_path, monkeypatch
) -> None:
    """Real controller, dictation service and transcriber; only the mic is fake."""

    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)
    cvi, controller, events, settle = _console_press(monkeypatch)
    baseline = _storage_baseline()

    controller.start()
    settle()
    assert controller.state == cvi.STATE_LISTENING, events
    with pytest.raises(ArtifactLeaseTimeoutError):
        _exclusive(store, pin).acquire()

    controller.stop()

    assert controller.state == cvi.STATE_IDLE, events
    assert controller.maintenance_ready
    assert _storage_baseline() == baseline
    released = _exclusive(store, pin)
    released.acquire()
    released.release()
    assert hub.calls == []


def test_a_console_press_on_a_busy_installed_pin_says_so_and_never_downloads(
    boundary, store, hub, tmp_path, monkeypatch
) -> None:
    pin = _tiny_pins(monkeypatch, boundary.payloads, DEFAULT_MODEL)[DEFAULT_MODEL]
    _install(store, tmp_path, pin, boundary.payloads)
    root = store.artifacts_path.parent
    monkeypatch.setattr(
        speech,
        "ModelArtifactService",
        lambda _root: ModelArtifactService(root, lease_timeout_seconds=0.05),
    )
    cvi, controller, events, settle = _console_press(monkeypatch)
    deleting = _exclusive(store, pin)
    deleting.acquire()
    try:
        controller.start()
        settle()
    finally:
        deleting.release()

    failures = [event for event in events if isinstance(event, cvi.VoiceFailed)]
    assert [(event.reason, event.remedy) for event in failures] == [
        (speech.MANAGED_SPEECH_MODEL_BUSY, "Nothing was recorded.")
    ]
    assert controller.state == cvi.STATE_IDLE
    assert hub.calls == []
