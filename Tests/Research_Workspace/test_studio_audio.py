"""Verify native speech owner receipts and strict route selection."""

import asyncio

import pytest


@pytest.mark.asyncio
async def test_server_audio_retries_a_known_job_and_reads_one_owned_native_artifact():
    from dataclasses import replace
    from Tests.Research_Workspace.test_server_studio import _ArtifactServer, SERVER, server_request
    from tldw_chatbook.Research_Workspace.server_studio import ServerStudioAdapter
    from tldw_chatbook.Research_Workspace.server_studio_audio import ServerStudioAudio
    from tldw_chatbook.Research_Workspace.studio_generation import StudioGeneratedOutput
    from tldw_chatbook.Research_Workspace.studio_models import (
        ResearchGenerationConfig,
        StudioSpeechChoice,
    )
    from tldw_chatbook.tldw_api.outputs_schemas import OutputDeleteResponse

    selected = StudioSpeechChoice("gateway:speaker", "reader", "voice-a", "mp3", True)

    class Speech(_ArtifactServer):
        def __init__(self):
            super().__init__()
            self.submissions = []
            self.polls = 0
            self.deleted = False

        async def get_tts_health(self, **kwargs):
            return {"status": "healthy"}

        async def list_tts_providers(self, **kwargs):
            return {
                "supports_explicit_backend": True,
                "providers": {
                    "gateway:speaker": {
                        "discovery": {"stale": False, "status": "fresh"},
                        "default_model": "reader",
                        "model_capabilities": {
                            "reader": {
                                "formats": ["wav", "mp3"],
                                "voices": ["voice-a"],
                                "supports_speed": True,
                            }
                        },
                    }
                },
            }

        async def list_audio_speech_job_artifacts(self, *, job_id, **kwargs):
            return {
                "job_id": job_id,
                "artifacts": []
                if job_id == 0 or self.deleted
                else [
                    {
                        "type": "tts_audio",
                        "output_id": 51,
                        "format": "mp3",
                        "download_url": "/api/v1/outputs/51/download",
                        "metadata": {
                            "provider": "gateway:speaker",
                            "model": "reader",
                            "voice": "voice-a",
                        },
                    }
                ],
            }

        async def create_audio_speech_job(self, *, request_data, **kwargs):
            self.submissions.append(request_data)
            return {"job_id": 17, "status": "queued"}

        async def get_audio_job(self, *, job_id, **kwargs):
            self.polls += 1
            if self.polls == 1:
                raise ConnectionError("temporary failed read")
            return {
                "id": job_id,
                "status": "completed",
                "job_type": "tts_longform",
                "uuid": "uuid",
            }

        async def delete_output(self, output_id):
            assert output_id == 51
            self.deleted = True
            return OutputDeleteResponse(success=True)

        async def update_workspace_artifact(self, workspace_id, artifact_id, payload):
            assert self.deleted and payload.status == "unlinked"
            return await super().update_workspace_artifact(workspace_id, artifact_id, payload)

    speech = Speech()
    owner = ServerStudioAudio(speech)
    assert selected in await owner.choices()
    request = replace(
        server_request(),
        output_kind="audio_summary",
        generation=ResearchGenerationConfig(speech=selected, speech_speed=1.1),
    )
    script = StudioGeneratedOutput(
        "complete", "The source describes a native plant. [S1]"
    )
    with pytest.raises(ConnectionError):
        await owner.prepare(request, script, asyncio.Event())
    result = await owner.prepare(request, script, asyncio.Event())
    assert result.native_owner == ("17:51", 1)
    [submission] = speech.submissions
    assert (submission.backend, submission.model, submission.voice) == (
        "gateway:speaker",
        "reader",
        "voice-a",
    )
    assert submission.allow_fallback is False
    assert "[S1]" not in submission.input
    assert (await owner.detail(SERVER, "17:51"))["output_id"] == 51
    studio = ServerStudioAdapter(lambda ref: speech)
    studio._audio = lambda client: owner
    output = await studio.save(request, replace(result, truncated=True))
    _, records = await studio.list_output_records(SERVER)
    assert records[output]["producer_metadata"]["research_truncated"] is True
    await studio.delete_output(output)
    assert speech.deleted and not (await studio.list_outputs(SERVER)).items


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["read-failed", "job-failed"])
async def test_server_audio_retry_works_from_a_rebuilt_screen(ending):
    """A new screen has a new owner. Retry must not repeat or lose the job."""
    from dataclasses import replace

    from Tests.Research_Workspace.test_server_studio import server_request
    from tldw_chatbook.Research_Workspace.server_studio import ServerStudioAdapter
    from tldw_chatbook.Research_Workspace.studio_generation import StudioGeneratedOutput
    from tldw_chatbook.Research_Workspace.studio_models import (
        ResearchGenerationConfig,
        StudioSpeechChoice,
    )

    selected = StudioSpeechChoice("gateway:speaker", "reader", "voice-a", "mp3", True)
    submissions = []

    class Speech:
        failing = True

        async def create_audio_speech_job(self, request_data):
            submissions.append(request_data.input)
            return {"job_id": 16 + len(submissions), "status": "queued"}

        async def get_audio_job(self, job_id):
            if self.failing and ending == "read-failed":
                raise ConnectionError("temporary failed read")
            status = "failed" if self.failing else "completed"
            return {"id": job_id, "status": status, "job_type": "tts_longform"}

        async def list_audio_speech_job_artifacts(self, job_id):
            return {
                "job_id": job_id,
                "artifacts": []
                if self.failing
                else [
                    {
                        "type": "tts_audio",
                        "output_id": 51,
                        "format": "mp3",
                        "download_url": "/api/v1/outputs/51/download",
                        "metadata": {
                            "provider": "gateway:speaker",
                            "model": "reader",
                            "voice": "voice-a",
                        },
                    }
                ],
            }

    speech = Speech()
    jobs = {}

    def rebuilt():
        owner = ServerStudioAdapter(lambda ref: speech, speech_jobs=jobs)
        audio = owner._audio(speech)

        async def choices(*_args, **_kwargs):
            return (selected,)

        audio.choices = choices
        return audio

    turn = replace(
        server_request(),
        output_kind="audio_summary",
        generation=ResearchGenerationConfig(speech=selected),
    )
    script = StudioGeneratedOutput("complete", "A native plant. [S1]")
    with pytest.raises((ConnectionError, ValueError)):
        await rebuilt().prepare(turn, script, asyncio.Event())
    speech.failing = False
    result = await rebuilt().prepare(turn, script, asyncio.Event())
    # A job that may still finish is followed. A failed one is submitted again.
    expected = 1 if ending == "read-failed" else 2
    assert len(submissions) == expected and len(set(submissions)) == 1
    assert result.native_owner == (f"{16 + expected}:51", 1)
