from dataclasses import replace
import asyncio
from types import SimpleNamespace

import json

import pytest
import pytest_asyncio

from Tests.Research_Workspace.test_studio_generation import _GenerationFixture, request
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chatbooks.local_chatbook_service import LocalChatbookService
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Research_Workspace.local_studio import (
    LocalStudioAdapter,
    StudioOutputConflict,
)
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService
from tldw_chatbook.Research_Workspace.local_adapter import LocalResearchWorkspaceAdapter
from tldw_chatbook.Research_Workspace.local_chat import LocalResearchChat
from tldw_chatbook.Research_Workspace.overlay_store import (
    ResearchPresentationOverlayStore,
)
from tldw_chatbook.Research_Workspace.studio_generation import (
    GeneratedFlashcard,
    GeneratedQuizQuestion,
    StudioCitation,
    StudioGeneratedOutput,
)
from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService
from tldw_chatbook.Study_Interop.local_quiz_service import LocalQuizService
from tldw_chatbook.Study_Interop.local_study_service import LocalStudyService
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def local_studio(tmp_path):
    registry_db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    canonical_db = CharactersRAGDB(tmp_path / "learning.sqlite", "research-studio")
    registry = LocalWorkspaceRegistryService(registry_db)
    registry.create_workspace(workspace_id="study", name="Reading group")
    study = LocalStudyService(canonical_db)
    quizzes = LocalQuizService(canonical_db)
    artifacts = LocalChatbookService(registry_path=tmp_path / "chatbooks.json")
    try:
        yield SimpleNamespace(
            adapter=LocalStudioAdapter(registry, artifacts, study, quizzes),
            registry=registry,
            artifacts=artifacts,
            study=study,
            quizzes=quizzes,
        )
    finally:
        canonical_db.close_connection()
        registry_db.close()


@pytest.mark.parametrize(
    "kind", ("summary", "report", "compare_sources", "flashcards", "quiz")
)
async def test_local_studio_saves_to_the_canonical_owner_and_retries_once(
    local_studio, kind
):
    turn = request(kind)
    body = "The observatory is at the northern station [S1]."
    citations = (StudioCitation("S1", turn.source_snapshot[0]),)
    if kind == "flashcards":
        output = StudioGeneratedOutput(
            "complete",
            cards=(
                GeneratedFlashcard(
                    front="Where?", back="North station", citations=["S1"]
                ),
            ),
            citations=citations,
        )
    elif kind == "quiz":
        output = StudioGeneratedOutput(
            "complete",
            questions=(
                GeneratedQuizQuestion(
                    question="Where?",
                    options=["North", "South"],
                    correct_index=0,
                    citations=["S1"],
                ),
            ),
            citations=citations,
        )
    else:
        output = StudioGeneratedOutput("complete", text=body, citations=citations)

    saved = await local_studio.adapter.save(turn, output)
    assert saved.status == "complete" and saved.owner_id
    assert await local_studio.adapter.save(turn, output) == saved
    assert (await local_studio.adapter.list_outputs(turn.workspace)).items == (saved,)
    [link] = local_studio.registry.list_workspace_memberships(
        turn.workspace.workspace_id
    )
    assert link.role == "output" and link.item_id == saved.owner_id
    provenance = link.metadata["research_generation"]
    assert provenance["output_kind"] == kind
    assert body not in repr(link.metadata)
    assert (await local_studio.adapter.resolve_output(saved))["id"] == saved.owner_id

    if kind == "flashcards":
        assert saved.owner_kind == "local_study_deck"
        [card] = local_studio.study.list_flashcards(deck_id=saved.owner_id)
        assert card["front"] == "Where?"
        extra = json.loads(card["metadata"])["extra"]
        assert json.loads(extra)["source_citations"][0]["marker"] == "S1"
    elif kind == "quiz":
        assert saved.owner_kind == "local_quiz"
        [question] = local_studio.quizzes.list_questions(
            saved.owner_id, include_answers=True
        )["items"]
        assert question["question_text"] == "Where?"
        assert question["source_citations"][0]["marker"] == "S1"
    else:
        assert saved.owner_kind == "local_chatbook"
        owner = await local_studio.artifacts.get_chatbook(saved.owner_id)
        assert owner["metadata"]["content"] == body
    await local_studio.adapter.delete(saved)
    assert await local_studio.adapter.resolve_output(saved) is None
    assert (
        local_studio.registry.list_workspace_memberships(turn.workspace.workspace_id)
        == ()
    )


async def test_local_chatbook_replacement_rejects_stale_owners_and_new_version_remains_independent(
    local_studio,
):
    turn = request()
    first = await local_studio.adapter.save(
        turn, StudioGeneratedOutput("complete", text="First report")
    )
    second = await local_studio.adapter.save(
        replace(turn, operation_id="replace-1"),
        StudioGeneratedOutput("complete", text="Replacement"),
        replace_output=first,
    )
    assert (
        second.owner_id == first.owner_id and second.owner_version > first.owner_version
    )
    with pytest.raises(StudioOutputConflict):
        await local_studio.adapter.delete(first)

    third = await local_studio.adapter.save(
        replace(turn, operation_id="version-2"),
        StudioGeneratedOutput("complete", text="New version"),
        supersedes=second,
    )
    assert third.owner_id != second.owner_id
    assert (await local_studio.adapter.resolve_output(second))["metadata"][
        "content"
    ] == "Replacement"
    assert await local_studio.adapter.export_output(third, "markdown") == b"New version"


class FinishedGenerator:
    """Return one paid result, and count how often it was asked for."""

    def __init__(self, text="Paid result"):
        self.text = text
        self.calls = 0

    async def generate(self, _request, *, on_chunk, cancel_event):
        self.calls += 1
        return StudioGeneratedOutput("complete", text=self.text)


@pytest.mark.parametrize(
    ("change", "role"),
    (
        ("edited", "replace_output"),
        ("deleted", "replace_output"),
        ("deleted", "supersedes"),
    ),
)
async def test_retry_saves_a_new_output_when_the_selected_one_changed(
    local_studio, monkeypatch, change, role
):
    owner, artifacts = local_studio.adapter, local_studio.artifacts
    turn = request()
    first = await owner.save(
        turn, StudioGeneratedOutput("complete", text="First output")
    )
    generator = FinishedGenerator()
    service = ResearchStudioService(generator, owner)
    later = replace(turn, operation_id="later")

    async def unavailable(*_args, **_kwargs):
        raise OSError("artifact storage is busy")

    with monkeypatch.context() as broken:
        broken.setattr(artifacts, "create_chatbook", unavailable)
        broken.setattr(artifacts, "update_chatbook", unavailable)
        with pytest.raises((OSError, RuntimeError)):
            await service.generate(
                later, lambda _chunk: None, asyncio.Event(), **{role: first}
            )
    if change == "edited":
        await owner.edit_output(first, "Edited elsewhere")
    else:
        await artifacts.delete_chatbook(
            first.owner_id, expected_revision=first.owner_version
        )

    saved = await service.retry(turn.workspace, "later")
    assert saved.owner_id != first.owner_id
    record = await owner.resolve_output(saved)
    assert record["metadata"]["content"] == "Paid result"
    if change == "edited":
        kept = await artifacts.get_chatbook(first.owner_id)
        assert kept["metadata"]["content"] == "Edited elsewhere"
    assert generator.calls == 1
    attempt = service.attempt(later)
    assert attempt.target_changed and not attempt.unsaved_result
    assert await service.retry(turn.workspace, "later") == saved


async def test_local_flashcard_child_failure_leaves_no_visible_partial_owner(
    local_studio, monkeypatch
):
    turn = request("flashcards")
    original = local_studio.study.create_flashcards_bulk

    def fail(cards):
        original(cards)
        raise RuntimeError("simulated child failure")

    monkeypatch.setattr(local_studio.study, "create_flashcards_bulk", fail)
    output = StudioGeneratedOutput(
        "complete", cards=(GeneratedFlashcard(front="Where?", back="North"),)
    )
    with pytest.raises(RuntimeError, match="output could not be saved"):
        await local_studio.adapter.save(turn, output)
    assert not local_studio.study.list_decks()
    assert (await local_studio.adapter.list_outputs(turn.workspace)).items == ()


async def test_local_chatbook_replace_retry_recovers_the_committed_owner_revision(
    local_studio, monkeypatch
):
    owner = local_studio.adapter
    turn = request()
    first = await owner.save(
        turn, StudioGeneratedOutput("complete", text="First output")
    )
    updated = replace(turn, operation_id="link-recovery")
    result = StudioGeneratedOutput("complete", text="New output")
    persist = local_studio.registry.upsert_membership_metadata
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("simulated membership write failure")
        return persist(*args, **kwargs)

    monkeypatch.setattr(local_studio.registry, "upsert_membership_metadata", fail_once)
    with pytest.raises(RuntimeError, match="needs recovery"):
        await owner.save(updated, result, replace_output=first)
    recovered = await owner.save(updated, result, replace_output=first)
    assert recovered.owner_id == first.owner_id
    assert recovered.owner_version == first.owner_version + 1
    assert (await owner.list_outputs(turn.workspace)).items == (recovered,)
    assert (await owner.resolve_output(recovered))["metadata"][
        "content"
    ] == "New output"


async def test_local_workspace_port_generates_from_real_selected_library_media(
    local_studio, tmp_path
):
    store = MediaDatabase(tmp_path / "library.sqlite", client_id="studio-port")
    body = "Rowan works from the northern observatory."
    recorded = []

    class Provider:
        async def resolve_for_send(self, selection):
            return SimpleNamespace(
                ready=True,
                provider=selection.provider,
                model=selection.explicit_model,
                resolved_destination=SimpleNamespace(
                    egress_class="on_device", endpoint_identity="fixture"
                ),
            )

        async def stream_chat(self, resolution, messages, *, signals):
            recorded.extend(messages)
            yield "The northern observatory is Rowan's station [S1]."

    async def unexpected_query(*_args):
        pytest.fail("A default Studio output should use selected excerpts")

    try:
        media_id, _, _ = store.add_media_with_keywords(
            title="Observatory log",
            media_type="document",
            content=body,
            chunks=[{"text": body, "start_char": 0, "end_char": len(body)}],
        )
        assert media_id is not None
        local_studio.registry.link_membership(
            "study", item_type="media", item_id=str(media_id)
        )
        database = local_studio.study.db
        provider = Provider()
        chat = LocalResearchChat(
            ChatPersistenceService(database),
            ChatConversationService(database),
            lambda: provider,
            unexpected_query,
            ResearchPresentationOverlayStore(tmp_path / "profile" / "overlay.json"),
        )
        port = LocalResearchWorkspaceAdapter(
            local_studio.registry,
            media_scope_service=MediaReadingScopeService(
                LocalMediaReadingService(store), None
            ),
            chat=chat,
            studio=local_studio.adapter,
        )
        default_request = request("summary")
        ref = default_request.workspace
        sources = await port.capture_chat_sources(ref)
        route = await port.resolve_chat_route(ref, "fixture", "model")
        turn = replace(default_request, source_snapshot=sources, processing_route=route)
        output = await port.generate_output(turn, lambda _chunk: None, asyncio.Event())
        assert output.status == "complete"
        assert body in repr(recorded)
        # The provider reads the real title, not "Library media 1".
        assert "Observatory log" in repr(recorded)
        assert (await port.list_outputs(ref)).items == (output,)
        owner = await port.resolve_output(output)
        assert owner["metadata"]["citations"][0]["catalog_item_id"] == str(media_id)
        assert owner["metadata"]["content"].endswith("[S1].")
    finally:
        store.close()


async def test_local_audio_summary_links_persisted_history_and_retries_only_the_link(
    local_studio, tmp_path, monkeypatch
):
    from tldw_chatbook import TTS
    from tldw_chatbook.Audio_Services_Interop.audio_services_scope_service import AudioServicesScopeService
    from tldw_chatbook.Audio_Services_Interop.local_audio_services_service import LocalAudioServicesService
    from tldw_chatbook.Research_Workspace.studio_models import ResearchGenerationConfig, StudioSpeechChoice
    from tldw_chatbook.Research_Workspace.studio_service import ResearchStudioService
    from tldw_chatbook.TTS.adapter_types import ProviderHealth, TTSAudioResponse, TTSModelInfo, TTSProviderCatalog

    choice = StudioSpeechChoice("audio_cpp", "narrator", "voice-a", "wav", True)
    calls = []

    class Runtime:
        def configuration_revision(self, provider):
            return 1

        def latest_native_capability_observation(self, provider):
            catalog = TTSProviderCatalog(
                provider, 1, ProviderHealth("available", True),
                (TTSModelInfo("narrator", "Narrator", "family", "tts", ("wav",), ("voice-a",), True),),
            )
            return SimpleNamespace(snapshot=SimpleNamespace(
                catalog=catalog, configuration_revision=1,
                voice_results={"narrator": SimpleNamespace(state="complete", voices=("voice-a",))},
            ))

        async def synthesize_exact(self, speech):
            calls.append(speech)

            async def audio():
                yield b"local speech"

            return TTSAudioResponse(
                provider_id="audio_cpp", model_id="narrator", audio_format="wav",
                content_type="audio/wav", byte_stream=audio(),
            ), SimpleNamespace(voice_id="voice-a")

    async def get_tts_service():
        return Runtime()

    monkeypatch.setattr(TTS, "get_tts_service", get_tts_service)
    history_path = tmp_path / "tts-history.json"

    def owner():
        audio = AudioServicesScopeService(
            local_service=LocalAudioServicesService(history_store_path=history_path)
        )
        return LocalStudioAdapter(local_studio.registry, local_studio.artifacts, None, None, audio=audio)

    adapter = owner()
    assert (await adapter.speech_choices()) == (choice,)
    assert await adapter.audio.preview(choice, 1.2) == b"local speech"
    assert len(calls) == 1 and "voice preview" in calls[0].text and calls[0].speed == 1.2
    assert not history_path.exists()
    calls.clear()

    # The real generator: a stubbed script once hid that it could not write one.
    script = _GenerationFixture()
    script.answer = "The observatory is at the station. [S1]"
    studio = ResearchStudioService(script.generator(), adapter)
    turn = replace(request("summary"), output_kind="audio_summary", generation=ResearchGenerationConfig(speech=choice))
    save_metadata = local_studio.registry.upsert_membership_metadata

    def lose_link(*args, **kwargs):
        raise OSError("workspace data temporarily unavailable")

    monkeypatch.setattr(local_studio.registry, "upsert_membership_metadata", lose_link)
    with pytest.raises(Exception, match="needs recovery"):
        await studio.generate(turn, lambda _: None, asyncio.Event())
    monkeypatch.setattr(local_studio.registry, "upsert_membership_metadata", save_metadata)

    saved = await studio.retry(turn.workspace, turn.operation_id)
    assert len(calls) == 1 and "[S1]" not in calls[0].text
    assert saved.owner_id == "1" and saved.owner_version == 1
    reopened = owner()
    assert (await reopened.list_outputs(turn.workspace)).items == (saved,)
    assert (await reopened.resolve_output(saved))["format"] == "wav"
    assert await reopened.export_output(saved, "wav") == b"local speech"
    await reopened.delete(saved)
    assert await reopened.resolve_output(saved) is None


@pytest.mark.parametrize("kind", ["flashcards", "quiz"])
@pytest.mark.parametrize("fails", [True, False])
async def test_study_inbox_entry_waits_for_the_committed_output(
    local_studio, monkeypatch, kind, fails
):
    sent = []

    class Inbox:
        def dispatch(self, **entry):
            sent.append(entry["title"])

    local_studio.study.configure_notification_dispatch(
        notification_dispatch_service=Inbox()
    )
    local_studio.quizzes.configure_notification_dispatch(
        notification_dispatch_service=Inbox()
    )
    if kind == "flashcards":
        owner, child = local_studio.study, "create_flashcards_bulk"
        result = StudioGeneratedOutput(
            "complete", cards=(GeneratedFlashcard(front="Where?", back="North"),)
        )
    else:
        owner, child = local_studio.quizzes, "create_question"
        result = StudioGeneratedOutput(
            "complete",
            questions=(
                GeneratedQuizQuestion(
                    question="Where?", options=["North", "South"], correct_index=0
                ),
            ),
        )
    if fails:

        def fail(*_args, **_kwargs):
            raise RuntimeError("simulated child failure")

        monkeypatch.setattr(owner, child, fail)
        with pytest.raises(RuntimeError):
            await local_studio.adapter.save(request(kind), result)
        assert sent == []
        return
    await local_studio.adapter.save(request(kind), result)
    created = "study deck" if kind == "flashcards" else "quiz"
    assert sent.count(f"Local {created} created") == 1


@pytest_asyncio.fixture
async def saved_audio(local_studio, tmp_path):
    """Save two real speech entries and link them as Studio outputs."""
    from tldw_chatbook.Audio_Services_Interop.audio_services_scope_service import (
        AudioServicesScopeService,
    )
    from tldw_chatbook.Audio_Services_Interop.local_audio_services_service import (
        LocalAudioServicesService,
    )
    from tldw_chatbook.Research_Workspace.studio_models import (
        ResearchGenerationConfig,
        StudioSpeechChoice,
    )

    async def speak(**_kwargs):
        return b"spoken bytes"

    path = tmp_path / "tts-history.json"
    service = LocalAudioServicesService(
        tts_audio_generator=speak, history_store_path=path
    )
    adapter = LocalStudioAdapter(
        local_studio.registry,
        local_studio.artifacts,
        None,
        None,
        audio=AudioServicesScopeService(local_service=service),
    )
    choice = StudioSpeechChoice("audio_cpp", "narrator", "voice-a", "wav", True)
    outputs = []
    for number in ("1", "2"):
        await service.create_audio_speech(
            {
                "model": "narrator",
                "voice": "voice-a",
                "input": f"Private script {number}",
                "response_format": "wav",
            }
        )
        turn = replace(
            request("summary"),
            operation_id=f"audio-{number}",
            output_kind="audio_summary",
            generation=ResearchGenerationConfig(
                title=f"Summary {number}", speech=choice
            ),
        )
        outputs.append(
            await adapter.save(
                turn,
                StudioGeneratedOutput(
                    "complete", f"Private script {number}", native_owner=(number, 1)
                ),
            )
        )
    return SimpleNamespace(adapter=adapter, service=service, path=path, outputs=outputs)


async def test_a_history_page_reads_the_speech_file_once_and_off_the_ui_loop(
    saved_audio, monkeypatch
):
    import threading

    from tldw_chatbook.Audio_Services_Interop.local_audio_services_service import (
        LocalAudioServicesService,
    )

    threads = []
    original = LocalAudioServicesService._read_history

    def read(self, **kwargs):
        threads.append(threading.current_thread())
        rows = original(self, **kwargs)
        assert not any(row.get("content_base64") for row in rows)
        return rows

    monkeypatch.setattr(LocalAudioServicesService, "_read_history", read)
    page, records = await saved_audio.adapter.list_output_records(
        saved_audio.outputs[0].workspace
    )
    assert {row.owner_id for row in page.items} == {"1", "2"}
    assert {row["title"] for row in records.values()} == {"Summary 1", "Summary 2"}
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


async def test_unreadable_speech_history_is_not_reported_as_missing(saved_audio):
    first, _ = saved_audio.outputs
    readable = saved_audio.path.read_bytes()
    saved_audio.path.write_text("{ broken")
    page, records = await saved_audio.adapter.list_output_records(first.workspace)
    assert len(page.items) == 2
    assert {row["owner_state"] for row in records.values()} == {"unreadable"}
    assert (await saved_audio.adapter.resolve_output(first))[
        "owner_state"
    ] == "unreadable"
    with pytest.raises(Exception, match="could not be read"):
        await saved_audio.adapter.unlink_missing(first)
    saved_audio.path.write_bytes(readable)
    assert (await saved_audio.adapter.list_outputs(first.workspace)).total == 2
    assert await saved_audio.adapter.export_output(first, "wav") == b"spoken bytes"


async def test_deleting_an_audio_summary_drops_its_script_and_audio(saved_audio):
    first, second = saved_audio.outputs
    await saved_audio.adapter.delete(first)
    stored = json.loads(saved_audio.path.read_text())
    rows = stored["items"] if isinstance(stored, dict) else stored
    gone, kept = rows
    assert (gone["id"], gone["deleted"]) == (1, True)
    assert "Private script 1" not in repr(gone)
    assert not {"content_base64", "text", "text_preview"} & set(gone)
    assert kept["text"] == "Private script 2" and kept["content_base64"]
    assert await saved_audio.adapter.export_output(second, "wav") == b"spoken bytes"


async def test_an_imported_artifact_edit_detects_a_conflicting_edit(local_studio):
    from tldw_chatbook.Chatbooks.local_chatbook_service import ChatbookRevisionConflict

    record = await local_studio.artifacts.create_chatbook(
        name="Imported report",
        metadata={
            "artifact_source": "research_import",
            "artifact_kind": "report",
            "artifact_revision": 1,
            "content": "Original",
        },
    )

    async def edit(text):
        return await local_studio.artifacts.update_chatbook(
            record["id"],
            metadata={**record["metadata"], "content": text},
            expected_revision=1,
        )

    await edit("First edit")
    with pytest.raises(ChatbookRevisionConflict):
        await edit("Conflicting edit")
    stored = await local_studio.artifacts.get_chatbook(record["id"])
    assert stored["metadata"]["content"] == "First edit"
