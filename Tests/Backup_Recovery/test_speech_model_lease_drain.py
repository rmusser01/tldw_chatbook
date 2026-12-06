"""TASK-33621.110.1 review I1: managed speech-model leases never strand Backup.

A resident managed parakeet-mlx model holds its artifact lease (ADR-025), and
a held lease keeps a store operation open that Backup and Restore's local
pause waits on (``_LocalPause.drain``). Each case runs in a fresh child with
its own admitted profile, so leftovers from other tests in a shared worker
cannot make the real ``drain()`` pass or fail. The parakeet-mlx library is
faked at its boundary; the store, leases, loader, dictation controller,
dictation service and transcription facade are real.
"""

from __future__ import annotations

import os
import subprocess
import sys

_SETUP = r"""
from Tests.network_guard import install
install()
import dataclasses, hashlib, os, sys, time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from tldw_chatbook.Backup_Recovery import bootstrap, storage_admission as storage
from tldw_chatbook.Backup_Recovery.control_records import admission_authority, bind_profile
home = Path.home(); config = Path(os.environ['TLDW_CONFIG_PATH'])
data = home / 'data'; data.mkdir(mode=0o700)
control = bootstrap.default_bootstrap_root(); authority = admission_authority(control)
authority.register('speech-models', (data, config.parent))
bind_profile(control, config, ('speech-models',), control / 'admission')

class Array:
    def __init__(self, payload): self.payload = payload
    def astype(self, dtype): return self
class Model:
    def __init__(self, config): self.params = {'w': Array(b'')}
    def load_weights(self, path): self.params = {'w': Array(Path(path).read_bytes())}
    def parameters(self): return self.params
    def update(self, tree): self.params = dict(tree)
    def transcribe(self, path, **kwargs): return SimpleNamespace(text='', sentences=[])
mlx = ModuleType('mlx'); mlx.__path__ = []
core_module = ModuleType('mlx.core'); core_module.float32 = core_module.float16 = core_module.bfloat16 = 'dtype'
core_module.eval = lambda *trees: None
mlx_utils = ModuleType('mlx.utils'); mlx_utils.tree_flatten = lambda tree: list(tree.items())
mlx_utils.tree_unflatten = lambda items: dict(items)
parakeet = ModuleType('parakeet_mlx'); parakeet.__path__ = []
parakeet_utils = ModuleType('parakeet_mlx.utils'); parakeet_utils.from_config = Model
parakeet.from_pretrained = parakeet_utils.from_pretrained = None
def install_fake_library():
    # After the app's imports: their optional-dependency probes call
    # find_spec, which a spec-less stand-in would break.
    sys.modules.update({'mlx': mlx, 'mlx.core': core_module, 'mlx.utils': mlx_utils,
                        'parakeet_mlx': parakeet, 'parakeet_mlx.utils': parakeet_utils})

from tldw_chatbook.Model_Artifacts.service import ArtifactFile, ModelArtifactService
from tldw_chatbook.STT import speech_model_artifacts as speech
MODEL = 'mlx-community/parakeet-tdt-0.6b-v2'
payloads = {'config.json': b'{"target": "tiny"}', 'model.safetensors': b'tiny-weights'}
files = tuple(ArtifactFile(n, len(b), hashlib.sha256(b).hexdigest()) for n, b in payloads.items())
speech._PINS = tuple(dataclasses.replace(p, files=files) if p.model_id == MODEL else p for p in speech._PINS)
store_root = data / 'models' / 'managed'
core = ModelArtifactService(store_root)
source = home / 'pin-source'; source.mkdir(mode=0o700)
for name, body in payloads.items():
    (source / name).write_bytes(body)
core.activate(core.install(speech.speech_model_descriptor(speech.speech_model_pin('parakeet-mlx', MODEL)), source))
speech.managed_model_artifact_root = lambda: store_root

from tldw_chatbook.Local_Ingestion import transcription_service as ts
def hub(*args, **kwargs): raise AssertionError('the hub must not be reached')
ts.parakeet_from_pretrained = hub
ts.PARAKEET_MLX_AVAILABLE = True
ts.get_cli_setting = lambda key, default=None: default

def drains(seconds):
    pause = storage._begin_local_pause()
    try:
        return pause.drain(time.monotonic() + seconds)
    finally:
        pause.resume()

assert drains(1.0), 'the fresh profile must drain before anything is loaded'
"""


def _child(tmp_path, code):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    config_dir = home / "selected-config"
    config_dir.mkdir(mode=0o700)
    config = config_dir / "config.toml"
    config.write_text(
        f'[general]\nusers_name="default_user"\n[paths]\ndata_dir="{home / "data"}"\n'
    )
    config.chmod(0o600)
    env = dict(
        os.environ,
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / "xdg-config"),
        XDG_DATA_HOME=str(home / "xdg-data"),
        TLDW_CONFIG_PATH=str(config),
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-c", _SETUP + code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DRAINED-OK" in result.stdout, result.stdout + result.stderr


def test_backup_drains_after_a_console_dictation_press(tmp_path):
    """Press and stop through the real Console controller, then a real drain."""
    _child(
        tmp_path,
        r"""
from tldw_chatbook.Audio import dictation_service_lazy
from tldw_chatbook.Chat import console_voice_input as cvi
install_fake_library()
def settings(section, key=None, default=None):
    if key is not None and not isinstance(key, str):
        default = key
    return default
dictation_service_lazy.get_cli_setting = settings
cvi.get_cli_setting = settings
cvi.probe = lambda: cvi.Availability(ok=True)
cvi.resolve = lambda: cvi.EffectiveConfig(provider='parakeet-mlx', model=MODEL,
    language='en', configured_provider='parakeet-mlx', was_overridden=False)
cvi.warm_before_capture_enabled = lambda: True
class Recorder:
    sample_rate = 16000; channels = 1; is_recording = False
    def start_recording(self, callback): self.is_recording = True; return True
    def stop_recording(self): self.is_recording = False; return b''
def build(**kwargs):
    service = dictation_service_lazy.LazyLiveDictationService(**kwargs)
    service._audio_service = Recorder()
    service._transcription_service = ts.TranscriptionService(parakeet_source_service=SimpleNamespace())
    return service
events = []
controller = cvi.ConsoleVoiceInputController(emit=events.append, spawn=lambda thunk: thunk(), service_factory=build)
controller.start()
deadline = time.monotonic() + 60
while controller.state == cvi.STATE_PREPARING and time.monotonic() < deadline:
    time.sleep(0.02)
assert controller.state == cvi.STATE_LISTENING, events
assert not drains(0.2), 'the resident model must hold its lease while listening'
controller.stop()
assert controller.state == cvi.STATE_IDLE, events
assert drains(2.0), (storage._raw_operations, storage._live_leases)
print('DRAINED-OK')
""",
    )


def test_backup_drains_while_another_holder_keeps_a_model_resident(tmp_path):
    """A holder that keeps the model loaded is unloaded by the pause participant."""
    _child(
        tmp_path,
        r"""
import asyncio
install_fake_library()
backend = ts._LegacyTranscriptionBackend()
assert backend.create_streaming_transcriber(provider='parakeet-mlx', model=MODEL) is not None
assert not drains(0.2), 'the resident model must hold its lease'
participant = speech.resident_speech_models
participant._maintenance_close_admission()
try:
    assert asyncio.run(participant._maintenance_drain(time.monotonic() + 5))
    assert drains(2.0), (storage._raw_operations, storage._live_leases)
finally:
    participant._maintenance_resume()
assert backend.create_streaming_transcriber(provider='parakeet-mlx', model=MODEL) is not None
assert not drains(0.2), 'the next load leases again after resume'
backend.cleanup()
assert drains(2.0)
print('DRAINED-OK')
""",
    )


def test_a_load_inside_the_storage_pause_reports_the_busy_model(tmp_path):
    """Review round 2 N1: no raw ``storage_locally_paused`` reaches a load.

    A holder no producer fences (a Meeting, a Dictation window) can load
    after the participant drained, while Backup holds the storage pause. The
    store refuses its reads then; that is a busy model, never a raw code and
    never a hub download.
    """
    _child(
        tmp_path,
        r"""
install_fake_library()
participant = speech.resident_speech_models
participant._maintenance_close_admission()
pause = storage._begin_local_pause()
try:
    assert pause.drain(time.monotonic() + 2.0)
    try:
        speech.lease_managed_speech_model('parakeet-mlx', MODEL)
    except speech.ManagedSpeechModelBusy:
        pass
    else:
        raise AssertionError('a load inside the storage pause must report busy')
    backend = ts._LegacyTranscriptionBackend()
    try:
        backend._transcribe_buffer_with_parakeet_mlx(b'\x00\x00' * 8000, 16000, 1, 2, MODEL, 'en')
    except ts.TranscriptionError as error:
        assert speech.MANAGED_SPEECH_MODEL_BUSY in str(error), str(error)
    else:
        raise AssertionError('the buffer load must fail plainly inside the pause')
    assert backend._parakeet_mlx_lease is None
finally:
    pause.resume()
    participant._maintenance_resume()
print('DRAINED-OK')
""",
    )
