"""TASK-33621.110.1: the hands-free voice child loads the parent's managed model.

The voice process is started with ``child_environment()``: it receives
``HF_HOME`` but not the profile's config or data paths, so it cannot find the
profile's managed store itself. The parent (``ConsoleVoiceProcess``)
resolves and leases the managed directory before it spawns the child, sends
its absolute path in the bootstrap record, and keeps the lease until the
child tree is confirmed gone. The child hands the path down to the model
process, whose loader uses it directly.
"""

from __future__ import annotations

import asyncio
import io
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Audio import parakeet_voice_worker as worker
from tldw_chatbook.Audio.voice_process_protocol import (
    ProtocolError,
    Record,
    encode_record,
    read_record,
)
from tldw_chatbook.Chat import console_voice_process as console


def _bootstrap(provider: str = "parakeet-mlx") -> Record:
    return console.bootstrap_record(
        generation=7,
        request_id="a" * 32,
        stt_provider=provider,
        stt_model=None,
        language="en",
        response_eagerness_ms=700,
        aec_enabled=True,
        vad_aggressiveness=2,
        vad_preroll_ms=300,
    )


def _with_model_dir(value: object) -> Record:
    return Record({**_bootstrap().header, "stt_model_dir": value})


def test_bootstrap_carries_an_absolute_model_directory_over_the_wire(
    tmp_path: Path,
) -> None:
    directory = str(tmp_path.resolve() / "managed" / "parakeet")
    decoded = read_record(
        io.BytesIO(encode_record(_with_model_dir(directory), "parent_to_child")).read,
        "parent_to_child",
    )

    assert decoded.header["stt_model_dir"] == directory
    # Omitting it stays valid: every other provider and unmanaged models.
    encode_record(_bootstrap(), "parent_to_child")


@pytest.mark.parametrize(
    "value",
    ["relative/dir", "/managed/../escape", "/managed/\x00nul", "", 7, "/" + "a" * 1100],
)
def test_bootstrap_refuses_a_malformed_model_directory(value: object) -> None:
    with pytest.raises(ProtocolError):
        encode_record(_with_model_dir(value), "parent_to_child")


def test_model_process_receives_the_directory_for_its_loader(
    tmp_path: Path,
) -> None:
    directory = str(tmp_path.resolve())
    owner = worker.LocalVoiceSttProcess(
        provider="parakeet-mlx", model=None, language="en", model_dir=directory
    )
    assert owner._runtime_factory.keywords["model_dir"] == directory

    with pytest.raises(ValueError, match="local_stt_settings_invalid"):
        worker.LocalVoiceSttProcess(
            provider="parakeet-mlx", model=None, language="en", model_dir="relative"
        )


@pytest.mark.parametrize("managed", [True, False], ids=["managed", "unmanaged"])
def test_model_process_runtime_asks_the_service_for_that_directory(
    managed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child always tells its loader what the parent resolved.

    With nothing managed the key is still present (as None), so the loader
    keeps the library download without resolving a store this process's
    environment cannot see.
    """
    from tldw_chatbook.Local_Ingestion import transcription_service

    requests: list[dict] = []

    class _Service:
        config: dict = {}

        def create_streaming_transcriber(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(model=object())

        def cleanup(self) -> None:
            pass

    monkeypatch.setattr(transcription_service, "TranscriptionService", _Service)
    directory = str(tmp_path.resolve()) if managed else None

    runtime = worker._load_runtime(
        None, "en", provider="parakeet-mlx", model_dir=directory
    )
    runtime.close()

    assert [request["managed_model_dir"] for request in requests] == [directory]


def test_production_session_hands_the_bootstrap_directory_to_the_model_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Audio import voice_process_entry

    constructed: list[dict] = []

    class _Stop(Exception):
        pass

    def _record(**kwargs):
        constructed.append(kwargs)
        raise _Stop

    monkeypatch.setattr(worker, "LocalVoiceSttProcess", _record)
    directory = str(tmp_path.resolve())
    session = voice_process_entry._ProductionSession(_with_model_dir(directory))

    with pytest.raises(_Stop):
        asyncio.run(session.prepare())

    assert [item.get("model_dir") for item in constructed] == [directory]


# ---------------------------------------------------------------------------
# Parent side: resolve, lease, send, and keep the lease until the child is gone.
# ---------------------------------------------------------------------------


class _Lease:
    def __init__(
        self, path: Path, model_id: str = "mlx-community/pinned-model"
    ) -> None:
        self.path = path
        self.model_id = model_id
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _fake_popen(marker: Path):
    def launch(args, **kwargs):
        assert args == [sys.executable, "-m", "tldw_chatbook.Audio.voice_process_entry"]
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "Tests.Audio.fakes.voice_process_child",
                "normal",
                str(marker),
            ],
            **kwargs,
        )

    return launch


def _resolved(path: Path) -> Path:
    """The lease path the parent sends must be absolute and resolved."""

    return path.resolve()


async def _ready() -> bool:
    return True


async def _reap(owner) -> None:
    try:
        await asyncio.wait_for(owner.close(), 12)
    finally:
        process = owner.process
        if process is not None:
            # Windows has no process groups (the child is not a session there).
            kill_group = getattr(os, "killpg", None)
            try:
                if kill_group is not None:
                    kill_group(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            await asyncio.to_thread(process.wait, 2)


@pytest.mark.asyncio
async def test_parent_sends_its_leased_directory_and_releases_after_the_child_exits(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "events"
    lease = _Lease(_resolved(tmp_path) / "managed-model")
    asked: list[tuple[str, str | None]] = []

    def resolve(provider, model):
        asked.append((provider, model))
        return lease

    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(), popen=_fake_popen(marker), speech_model_lease=resolve
    )
    try:
        await asyncio.wait_for(
            owner.enter(_bootstrap(), preflight=_ready, current=lambda: True), 8
        )
        assert asked == [("parakeet-mlx", None)]
        received = marker.read_text().splitlines()
        assert f"stt_model_dir={lease.path}" in received
        # The label names the files the child loads (bootstrap had None).
        assert f"stt_model={lease.model_id}" in received
        assert lease.closed == 0
        # Backup waits for a live session instead of pulling its model.
        assert owner.release_idle_managed_speech_model(0) == (
            console.HANDS_FREE_SPEECH_MODEL_IN_USE
        )
        evidence = await asyncio.wait_for(owner.close(), 10)
        assert evidence.child_exited and evidence.tree_absent
        assert lease.closed == 1
        assert owner.release_idle_managed_speech_model(0) is None
    finally:
        await _reap(owner)
    assert lease.closed == 1


@pytest.mark.asyncio
async def test_parent_sends_no_directory_when_nothing_is_managed(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "events"
    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(),
        popen=_fake_popen(marker),
        speech_model_lease=lambda _provider, _model: None,
    )
    try:
        await asyncio.wait_for(
            owner.enter(_bootstrap(), preflight=_ready, current=lambda: True), 8
        )
        assert not any(
            line.startswith("stt_model_dir=")
            for line in marker.read_text().splitlines()
        )
    finally:
        await _reap(owner)


@pytest.mark.asyncio
async def test_a_failed_launch_releases_the_lease_it_took(tmp_path: Path) -> None:
    lease = _Lease(_resolved(tmp_path))

    def failed_launch(*_args, **_kwargs):
        raise OSError("private startup detail")

    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(),
        popen=failed_launch,
        speech_model_lease=lambda _provider, _model: lease,
    )
    with pytest.raises(console.VoiceProcessError):
        await owner.enter(_bootstrap(), preflight=_ready, current=lambda: True)
    await owner.close()

    assert lease.closed == 1


@pytest.mark.asyncio
async def test_a_busy_installed_pin_tells_hands_free_the_model_is_busy(
    tmp_path: Path,
) -> None:
    """Hands-free names the busy model, not "Speculative voice could not start"."""

    from tldw_chatbook.Chat.console_voice_preflight import (
        VoicePreparationError,
        voice_failure_message,
    )
    from tldw_chatbook.STT import speech_model_artifacts as speech

    launched: list[object] = []

    def busy(_provider, _model):
        raise speech.ManagedSpeechModelBusy()

    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(),
        popen=lambda *args, **_kwargs: launched.append(args),
        speech_model_lease=busy,
    )
    with pytest.raises(VoicePreparationError) as caught:
        await owner.enter(_bootstrap(), preflight=_ready, current=lambda: True)
    await owner.close()

    # hands_free.py shows voice_failure_message() only for this exact type.
    assert type(caught.value) is VoicePreparationError
    assert caught.value.category == "speech_model_busy"
    assert voice_failure_message(caught.value.category, startup=True) == (
        "Hands-free could not start. " + speech.MANAGED_SPEECH_MODEL_BUSY
    )
    assert launched == []


def _sleeping_child() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


@pytest.mark.asyncio
async def test_reaping_a_child_works_without_process_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cleanup helper runs where ``os.killpg`` does not exist (Windows)."""

    process = _sleeping_child()

    class _Owner:
        def __init__(self) -> None:
            self.process = process

        async def close(self) -> None:
            return None

    monkeypatch.delattr(os, "killpg", raising=False)
    try:
        await _reap(_Owner())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(5)
    assert process.returncode is not None


@pytest.mark.asyncio
async def test_the_hands_free_parent_is_a_busy_holder_while_it_leases(
    tmp_path: Path,
) -> None:
    """Registered before leasing: a Backup drain in between waits for it.

    The lease function runs while the parent is taking its lease, exactly
    when a drain could otherwise miss this session.
    """

    from tldw_chatbook.STT import speech_model_artifacts as speech

    lease = _Lease(_resolved(tmp_path))
    seen: list[tuple[bool, str | None]] = []
    owners: list[console.ConsoleVoiceProcess] = []

    def leasing(_provider, _model):
        owner = owners[0]
        seen.append(
            (
                owner in speech.resident_speech_models._holders,
                owner.release_idle_managed_speech_model(0),
            )
        )
        return lease

    def failed_launch(*_args, **_kwargs):
        raise OSError("no child for this test")

    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(), popen=failed_launch, speech_model_lease=leasing
    )
    owners.append(owner)
    with pytest.raises(console.VoiceProcessError):
        await owner.enter(_bootstrap(), preflight=_ready, current=lambda: True)
    await owner.close()

    assert seen == [(True, console.HANDS_FREE_SPEECH_MODEL_IN_USE)]
    assert lease.closed == 1
    assert owner.release_idle_managed_speech_model(0) is None


def test_the_busy_notice_outside_startup_keeps_the_draft_preserved_prefix() -> None:
    from tldw_chatbook.Chat.console_voice_preflight import voice_failure_message
    from tldw_chatbook.STT import speech_model_artifacts as speech

    assert voice_failure_message("speech_model_busy") == (
        "No reply started; your transcript was preserved in the draft. "
        + speech.MANAGED_SPEECH_MODEL_BUSY
    )


def test_a_child_not_confirmed_gone_keeps_the_lease(tmp_path: Path) -> None:
    owner = console.ConsoleVoiceProcess(console.DeviceLease())
    lease = _Lease(tmp_path.resolve())
    owner._speech_model_lease_held = lease

    owner._settle_speech_model_lease(child_gone=False)
    assert lease.closed == 0
    owner._settle_speech_model_lease(child_gone=True)
    owner._settle_speech_model_lease(child_gone=True)
    assert lease.closed == 1


def test_default_parent_resolution_leases_only_managed_parakeet_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.STT import speech_model_artifacts as speech

    requests: list[tuple[str, str]] = []
    lease = _Lease(tmp_path.resolve())

    def lease_managed(provider, model, *, service=None):
        requests.append((provider, model))
        return lease

    monkeypatch.setattr(speech, "lease_managed_speech_model", lease_managed)
    monkeypatch.setattr(
        speech, "configured_speech_model", lambda provider, model: model or "pinned/x"
    )

    assert console._lease_voice_speech_model("faster-whisper", None) is None
    assert console._lease_voice_speech_model("parakeet-mlx", None) is lease
    assert console._lease_voice_speech_model("parakeet-mlx", "named/model") is lease
    assert requests == [("parakeet-mlx", "pinned/x"), ("parakeet-mlx", "named/model")]


@pytest.mark.asyncio
async def test_failed_lease_close_finishes_teardown_and_keeps_lease_held(
    tmp_path: Path,
) -> None:
    class _FailingLease(_Lease):
        def close(self) -> None:
            raise OSError("unlock failed")

    retired: list[bool] = []
    device_lease = console.DeviceLease()
    owner = console.ConsoleVoiceProcess(device_lease)
    owner._on_retired = lambda: retired.append(True)
    bad = _FailingLease(tmp_path.resolve())
    owner._speech_model_lease_held = bad

    evidence = await owner._close()
    assert evidence.resources_outcome is console.AttemptCleanupOutcome.CLEAN
    assert retired == [True]
    assert owner._speech_model_lease_held is bad
    assert owner.release_idle_managed_speech_model(0) == console.HANDS_FREE_SPEECH_MODEL_IN_USE


@pytest.mark.asyncio
async def test_stale_stop_keeps_lease_held_when_close_fails(tmp_path: Path) -> None:
    class _FailingLease(_Lease):
        def close(self) -> None:
            raise OSError("unlock failed")

    bad = _FailingLease(tmp_path.resolve())
    owners: list[console.ConsoleVoiceProcess] = []

    def leasing(_provider, _model):
        owners[0]._stop.set()
        return bad

    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(), speech_model_lease=leasing
    )
    owners.append(owner)
    with pytest.raises(console.VoiceProcessError, match="stale"):
        await owner.enter(_bootstrap(), preflight=_ready, current=lambda: True)
    assert owner._speech_model_lease_held is bad
    assert owner.release_idle_managed_speech_model(0) == console.HANDS_FREE_SPEECH_MODEL_IN_USE


@pytest.mark.asyncio
async def test_close_waits_for_inflight_speech_model_lease_and_closes_it(
    tmp_path: Path,
) -> None:
    import threading

    lease = _Lease(_resolved(tmp_path) / "managed-model")
    entered = asyncio.Event()
    finish = threading.Event()
    loop = asyncio.get_running_loop()

    def slow_lease(_provider, _model):
        loop.call_soon_threadsafe(entered.set)
        assert finish.wait(3)
        return lease

    owner = console.ConsoleVoiceProcess(
        console.DeviceLease(), speech_model_lease=slow_lease
    )
    enter_task = asyncio.create_task(
        owner.enter(_bootstrap(), preflight=_ready, current=lambda: True)
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert owner.release_idle_managed_speech_model(0) == (
            console.HANDS_FREE_SPEECH_MODEL_IN_USE
        )
        close_task = asyncio.create_task(owner.close())
        await asyncio.sleep(0.05)
        assert not close_task.done()
        finish.set()
        evidence = await asyncio.wait_for(close_task, 3)
        assert evidence.confirmed is True
        assert lease.closed == 1
        assert owner.release_idle_managed_speech_model(0) is None
    finally:
        finish.set()
        await asyncio.gather(enter_task, return_exceptions=True)
