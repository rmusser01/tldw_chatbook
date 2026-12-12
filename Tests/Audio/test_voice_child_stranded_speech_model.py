"""TASK-43700: hands-free that ended unconfirmed does not claim to be running.

When teardown cannot confirm the voice child gone, the parent keeps the
managed speech model's lease for the life of the process. Backup then refuses
with the holder's reason, and "Hands-free voice is running" would send the
user to wait for something that has already ended: only a restart frees it.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Chat import console_voice_process as console
from tldw_chatbook.STT.speech_model_artifacts import ResidentSpeechModels


class _Lease:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


@pytest.mark.asyncio
async def test_teardown_that_never_confirms_the_child_gone_reports_restart(
    tmp_path: Path,
) -> None:
    owner = console.ConsoleVoiceProcess(console.DeviceLease())
    lease = _Lease(tmp_path)
    owner._speech_model_lease_held = lease
    # Held while the session runs.
    assert owner.release_idle_managed_speech_model(0) == (
        console.HANDS_FREE_SPEECH_MODEL_IN_USE
    )
    # A spawn was dispatched but no child was ever observed: not confirmed gone.
    owner._spawn_dispatched.set()

    evidence = await owner._close()

    assert not evidence.confirmed
    assert lease.closed == 0 and owner._speech_model_lease_held is lease
    assert owner.release_idle_managed_speech_model(0) == (
        console.HANDS_FREE_SPEECH_MODEL_STRANDED
    )
    assert "Restart Chatbook" in console.HANDS_FREE_SPEECH_MODEL_STRANDED


@pytest.mark.asyncio
async def test_backup_refusal_carries_the_restart_copy_as_its_detail(
    tmp_path: Path,
) -> None:
    owner = console.ConsoleVoiceProcess(console.DeviceLease())
    owner._speech_model_lease_held = _Lease(tmp_path)
    owner._settle_speech_model_lease(child_gone=False)
    models = ResidentSpeechModels()
    models.register(owner)
    models._maintenance_close_admission()

    with pytest.raises(RecoveryRequired) as refused:
        await models._maintenance_drain(time.monotonic())

    assert refused.value.args == ("speech_model_in_use",)
    assert refused.value.detail == console.HANDS_FREE_SPEECH_MODEL_STRANDED
    assert models.refusal == console.HANDS_FREE_SPEECH_MODEL_STRANDED


def test_a_child_confirmed_gone_later_releases_the_lease_and_the_notice(
    tmp_path: Path,
) -> None:
    owner = console.ConsoleVoiceProcess(console.DeviceLease())
    lease = _Lease(tmp_path)
    owner._speech_model_lease_held = lease

    owner._settle_speech_model_lease(child_gone=False)
    assert owner.release_idle_managed_speech_model(0) == (
        console.HANDS_FREE_SPEECH_MODEL_STRANDED
    )
    owner._settle_speech_model_lease(child_gone=True)

    assert lease.closed == 1
    assert owner.release_idle_managed_speech_model(0) is None
