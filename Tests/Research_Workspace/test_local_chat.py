import asyncio
import json
import sqlite3
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from Tests.Chat.test_citation_trace_repository import _repository as citation_repository
from Tests.Research_Workspace.test_chat_models import LOCAL, SOURCE, turn
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import resolve_console_selection_core
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Provider_Contract import ChatAuthenticationError
from tldw_chatbook.RAG_Search import semantic_availability
from tldw_chatbook.Research_Workspace.chat_models import (
    ResearchChatSessionRequest,
    ResearchRetrievalSettings,
)
from tldw_chatbook.Research_Workspace.contracts import (
    QualifiedWorkspaceRef,
    RetrievalMode,
)
from tldw_chatbook.Research_Workspace.egress_consent import ResearchEgressConsentService
from tldw_chatbook.Research_Workspace.layout_state import ResearchPanePreferences
from tldw_chatbook.Research_Workspace.local_chat import LocalResearchChat, search_local
from tldw_chatbook.Research_Workspace.overlay_store import (
    ResearchPresentationOverlayStore,
)
from tldw_chatbook.Research_Workspace.studio_generation import (
    ResearchStudioGenerator,
    StudioEvidence,
)
from tldw_chatbook.Research_Workspace.studio_models import (
    ResearchGenerationConfig,
    ResearchStudioRequest,
)
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

pytestmark = pytest.mark.bootstrap_profile


class _Provider:
    def __init__(self):
        self.messages = []
        self.fail = False
        self.egress = "on_device"
        self.endpoint = "http://localhost:1234"

    async def resolve_for_send(self, selection):
        return SimpleNamespace(
            ready=True,
            provider=selection.provider,
            model=selection.explicit_model,
            resolved_destination=SimpleNamespace(
                egress_class=self.egress,
                endpoint_identity=self.endpoint,
            ),
        )

    async def stream_chat(self, _resolution, messages, *, signals):
        self.messages.append(messages)
        if self.fail:
            raise ValueError("fixture-private-failure")
        signals.record_usage_payload({"input_tokens": 12, "output_tokens": 4})
        yield "The study supports the result [S1]."


@pytest.fixture
def local_chat(tmp_path):
    db = CharactersRAGDB(tmp_path / "chat.sqlite", "research-test")
    workspace_db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    registry = LocalWorkspaceRegistryService(workspace_db)
    registry.create_workspace(workspace_id=LOCAL.workspace_id, name="Reading")
    registry.create_workspace(workspace_id="other", name="Other")
    provider = _Provider()
    overlay = ResearchPresentationOverlayStore(tmp_path / "research" / "overlay.json")
    searches = []

    async def search(request, scope):
        searches.append((request.effective_retrieval, scope))
        return [
            {
                "source": "media",
                "id": "42",
                "title": "Study",
                "content": "Selected study evidence",
                "score": 0.9,
                "metadata": {},
            },
            {
                "source": "media",
                "id": "999",
                "title": "Unselected",
                "content": "Unselected private text",
                "score": 1.0,
                "metadata": {},
            },
        ]

    async def sources(ref):
        return (SOURCE,) if ref == LOCAL else ()

    chat = LocalResearchChat(
        ChatPersistenceService(
            db,
            workspace_registry=registry,
            citation_repository=citation_repository(db),
        ),
        ChatConversationService(db),
        lambda: provider,
        search,
        overlay,
    )
    try:
        yield chat, db, registry, provider, overlay, searches, sources
    finally:
        db.close_connection()
        workspace_db.close()


@pytest.mark.parametrize("method", ["fts", "semantic", "hybrid"])
@pytest.mark.asyncio
async def test_local_workspace_chat_persists_exact_conversation_turn_and_evidence(
    local_chat, method
):
    chat, db, registry, provider, _, searches, _ = local_chat
    session = await chat.create_session(
        LOCAL, ResearchChatSessionRequest("Article discussion")
    )
    assert (
        db.get_conversation_by_id(session.conversation_id)["workspace_id"]
        == LOCAL.workspace_id
    )
    assert [
        m.item_id for m in registry.list_workspace_conversations(LOCAL.workspace_id)
    ] == [session.conversation_id]
    assert (await chat.list_sessions(LOCAL)).items == (session,)
    route = await chat.resolve_route("fixture", "model")
    source = replace(SOURCE, ready_modes=(method,))
    request = turn(
        conversation_id=session.conversation_id,
        mode="rag",
        processing_route=route,
        source_snapshot=(source,),
        retrieval=replace(turn().retrieval, mode=method),
    )
    chunks = []

    async def selected(_ref):
        return (source,)

    outcome = await chat.answer(request, chunks.append, asyncio.Event(), selected)
    assert outcome.status == "complete"
    assert outcome.retrieved
    [(used_mode, scope)] = searches
    assert used_mode.value == method
    assert scope.state == "scoped" and scope.allowlist == {"media": frozenset({"42"})}
    assert "Selected study evidence" in repr(provider.messages)
    assert "Unselected private text" not in repr(provider.messages)
    rows = await chat.load_messages(LOCAL, session.conversation_id)
    assert [row["content"] for row in rows] == [request.user_text, chunks[0]]
    assert rows[-1]["parent_message_id"] == rows[0]["id"]
    assert rows[-1]["assistant_generation_state"] == "complete"
    assert rows[-1]["usage_json"] is not None
    assert [citation.source for citation in outcome.citations] == [source]
    assert chat.persistence.citation_repository.active_owner_candidate_message_ids(
        [outcome.assistant_message_id]
    ) == {outcome.assistant_message_id}
    metadata = json.loads(rows[-1]["metadata_json"])["research_chat"]
    assert metadata["sources"][0]["catalog_item_version"] == SOURCE.catalog_item_version
    with pytest.raises(ValueError, match="workspace"):
        await chat.load_messages(
            QualifiedWorkspaceRef("local", "other"), session.conversation_id
        )


@pytest.mark.asyncio
async def test_remote_source_transfer_requires_exact_consent_and_failure_keeps_draft(
    local_chat,
):
    chat, db, _, provider, overlay, searches, sources = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    provider.egress = "public_network"
    provider.endpoint = "https://remote.example"
    request = turn(
        conversation_id=session.conversation_id,
        processing_route=await chat.resolve_route("fixture", "model"),
    )
    with pytest.raises(ValueError, match="consent"):
        await chat.answer(request, lambda _: None, asyncio.Event(), sources)
    assert searches == provider.messages == []

    consent = ResearchEgressConsentService()
    approved = consent.approve(consent.preflight(request), ())
    overlay.save(
        LOCAL,
        ResearchPanePreferences(),
        expected_revision=0,
        chat_egress_consents=approved,
        chat_draft=request.user_text,
    )
    provider.endpoint = "https://different.example"
    with pytest.raises(ValueError, match="route"):
        await chat.answer(request, lambda _: None, asyncio.Event(), sources)
    assert searches == provider.messages == []

    provider.endpoint = "https://remote.example"
    provider.fail = True
    outcome = await chat.answer(request, lambda _: None, asyncio.Event(), sources)
    assert outcome.status == "failed"
    assert db.get_messages_for_conversation(session.conversation_id) == []
    assert overlay.load(LOCAL).chat_draft == request.user_text


@pytest.mark.asyncio
@pytest.mark.parametrize("citations", [True, False])
async def test_local_chat_asks_for_source_markers_only_when_citations_are_on(
    local_chat, citations
):
    chat, _, _, provider, _, _, sources = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest("Markers"))
    request = turn(
        conversation_id=session.conversation_id,
        mode="rag",
        processing_route=await chat.resolve_route("fixture", "model"),
        source_snapshot=(SOURCE,),
        retrieval=replace(turn().retrieval, citations=citations),
    )
    await chat.answer(request, lambda _: None, asyncio.Event(), sources)
    prompt = str(provider.messages[0])
    assert "reference evidence" in prompt
    assert ("[S#]" in prompt) is citations


async def ask(local_chat, session, question="What is the finding?", **changes):
    """Answer one question, with the study selected unless ``changes`` says not."""
    chat, sources = local_chat[0], local_chat[-1]
    request = turn(
        conversation_id=session.conversation_id,
        user_text=question,
        processing_route=await chat.resolve_route("fixture", "model"),
        **changes,
    )
    outcome = await chat.answer(request, lambda _: None, asyncio.Event(), sources)
    return request, outcome


@pytest.mark.asyncio
async def test_follow_up_keeps_grounded_answers_only_for_an_approved_remote_route(
    local_chat,
):
    chat, _, _, provider, overlay, _, _ = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    await ask(local_chat, session)
    grounded = "The study supports the result [S1]."

    provider.egress, provider.endpoint = "public_network", "https://remote.example"
    follow_up = {"mode": "general", "source_snapshot": ()}
    _, outcome = await ask(local_chat, session, "Explain that", **follow_up)
    assert grounded not in str(provider.messages[-1])
    assert "were not sent" in outcome.notice

    # The provider is approved for this workspace: the same follow-up has its context.
    consent = ResearchEgressConsentService()
    grounded_turn = turn(processing_route=await chat.resolve_route("fixture", "model"))
    overlay.save(
        LOCAL,
        ResearchPanePreferences(),
        expected_revision=0,
        chat_egress_consents=consent.approve(consent.preflight(grounded_turn), ()),
    )
    _, outcome = await ask(local_chat, session, "Explain it again", **follow_up)
    # Once from the grounded answer, and once from the follow-up that repeated it.
    assert str(provider.messages[-1]).count(grounded) == 2
    assert outcome.notice == ""


@pytest.mark.asyncio
async def test_stored_citations_name_the_marker_and_the_source(local_chat):
    chat = local_chat[0]
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    await ask(local_chat, session)
    rows = await chat.load_messages(LOCAL, session.conversation_id)
    [citation] = json.loads(rows[-1]["metadata_json"])["research_chat"]["citations"]
    assert (citation["marker"], citation["title"]) == ("[S1]", "Study")


@pytest.mark.asyncio
async def test_retry_saves_a_finished_answer_instead_of_generating_it_again(
    local_chat, monkeypatch
):
    chat, db, _, provider, _, _, sources = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    stream = provider.stream_chat

    async def another_window_writes(*args, **kwargs):
        async for chunk in stream(*args, **kwargs):
            yield chunk
        chat.persistence.create_message(
            conversation_id=session.conversation_id, sender="user", content="Meanwhile"
        )

    monkeypatch.setattr(provider, "stream_chat", another_window_writes)
    request = turn(
        conversation_id=session.conversation_id,
        processing_route=await chat.resolve_route("fixture", "model"),
    )

    async def answer(request):
        return await chat.answer(request, lambda _: None, asyncio.Event(), sources)

    with pytest.raises(ValueError, match="Retry to add the finished answer"):
        await answer(request)
    outcome = await answer(request)
    rows = await chat.load_messages(LOCAL, session.conversation_id)
    assert [row["content"] for row in rows] == [
        "Meanwhile",
        request.user_text,
        "The study supports the result [S1].",
    ]
    assert rows[1]["parent_message_id"] == rows[0]["id"]
    assert outcome.assistant_message_id == rows[-1]["id"] and outcome.citations
    assert len(provider.messages) == 1

    # The saved answer is not reused for a later question.
    monkeypatch.setattr(provider, "stream_chat", stream)
    await answer(replace(request, turn_id="later"))
    assert len(provider.messages) == 2


@pytest.mark.asyncio
async def test_a_failed_answer_names_a_safe_cause(local_chat, monkeypatch):
    chat, _, _, provider, _, _, _ = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())

    async def rejected(*_args, **_kwargs):
        raise ChatAuthenticationError("fixture-private-key rejected", provider="openai")
        yield

    monkeypatch.setattr(provider, "stream_chat", rejected)
    _, outcome = await ask(local_chat, session)
    assert outcome.status == "failed"
    assert "authentication failed" in outcome.notice and "401" in outcome.notice
    assert "fixture-private-key" not in outcome.notice


@pytest.mark.asyncio
async def test_stop_is_honoured_while_sources_are_searched(local_chat):
    chat, _, _, provider, _, _, sources = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    searching, cancel = asyncio.Event(), asyncio.Event()

    async def stalled(_request, _scope):
        searching.set()
        await asyncio.Event().wait()

    chat.retrieve = stalled
    request = turn(
        conversation_id=session.conversation_id,
        processing_route=await chat.resolve_route("fixture", "model"),
    )
    answer = asyncio.create_task(chat.answer(request, lambda _: None, cancel, sources))
    await searching.wait()
    cancel.set()
    outcome = await asyncio.wait_for(answer, 5)
    assert outcome.status == "cancelled" and provider.messages == []


@pytest.mark.asyncio
async def test_vector_results_keep_a_heading_led_chunk_under_its_document_title(
    local_chat,
):
    chat = local_chat[0]
    chunks = {
        "media_42_chunk_0": "Abstract\nCoral reefs are in decline.",
        "media_42_chunk_1": "The decline was measured in 2019.",
    }
    results = [
        SimpleNamespace(
            id=chunk_id,
            score=0.9,
            document=text,
            metadata={
                "source_id": "42",
                "source_type": "media",
                "doc_title": "Reef\nsurvey",
            },
        )
        for chunk_id, text in chunks.items()
    ]

    class Vectors:
        async def search(self, **_kwargs):
            return results

    chat.retrieve = partial(search_local, SimpleNamespace(_rag_service=Vectors()))
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    source = replace(SOURCE, ready_modes=("semantic",))

    async def selected(_ref):
        return (source,)

    await ask(
        (*local_chat[:-1], selected),
        session,
        source_snapshot=(source,),
        retrieval=replace(turn().retrieval, mode="semantic"),
    )
    prompt = local_chat[3].messages[-1][0]["content"]
    assert all(text in prompt for text in chunks.values())
    assert prompt.count("Reef survey") == 2


@pytest.mark.asyncio
async def test_missing_embeddings_are_reported_instead_of_missing_evidence(
    local_chat, monkeypatch
):
    monkeypatch.setattr(
        semantic_availability, "embeddings_rag_deps_installed", lambda: False
    )
    chat = local_chat[0]
    chat.retrieve = partial(search_local, SimpleNamespace(_rag_service=None))
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    source = replace(SOURCE, ready_modes=("semantic",))

    async def selected(_ref):
        return (source,)

    changes = {
        "source_snapshot": (source,),
        "retrieval": replace(turn().retrieval, mode="semantic"),
    }
    fixture = (*local_chat[:-1], selected)
    with pytest.raises(ValueError, match="embeddings support is not installed"):
        await ask(fixture, session, mode="rag", **changes)
    # Auto answers without the sources, and says why.
    _, outcome = await ask(fixture, session, mode="auto", **changes)
    assert not outcome.retrieved and "embeddings support" in outcome.notice


@pytest.mark.asyncio
async def test_focused_studio_evidence_joins_the_matching_passages_of_a_source(
    local_chat, tmp_path
):
    chat = local_chat[0]
    media = MediaDatabase(tmp_path / "media.sqlite", client_id="studio-focus")
    filler = "Divers logged the temperature at every station. " * 60
    media_id, _, _ = media.add_media_with_keywords(
        title="Reef survey",
        media_type="document",
        content=f"{filler}Bleaching cost 47 percent.{filler}Bleaching slowed in 2021.",
        keywords=[],
    )
    chat.retrieve = partial(
        search_local, SimpleNamespace(media_db=media, chachanotes_db=None)
    )
    source = replace(SOURCE, catalog_item_id=str(media_id))
    request = SimpleNamespace(
        retrieval_sources=(source,),
        effective_retrieval=RetrievalMode.FTS,
        generation=SimpleNamespace(
            focus="How bad was the bleaching?", retrieval=turn().retrieval
        ),
    )
    [evidence] = await chat.focused_studio_evidence(request)
    media.close_connection()
    assert evidence.source == source and evidence.title == "Reef survey"
    assert "47 percent" in evidence.excerpt and "slowed in 2021" in evidence.excerpt


@pytest.mark.asyncio
@pytest.mark.parametrize("effective", ["fts", "hybrid"])
async def test_a_threshold_does_not_reject_results_that_have_no_similarity_score(
    local_chat, effective
):
    chat = local_chat[0]
    source = replace(SOURCE, ready_modes=(effective,))

    async def search(request, _scope):
        assert request.effective_retrieval.value == effective
        fused = {"source": "media", "id": "42", "title": "Study", "score": 1 / 61}
        return [{**fused, "content": "Selected study evidence", "metadata": {}}]

    async def selected(_ref):
        return (source,)

    chat.retrieve = search
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    _, outcome = await ask(
        (*local_chat[:-1], selected),
        session,
        source_snapshot=(source,),
        retrieval=replace(turn().retrieval, mode="hybrid", threshold=0.25),
    )
    assert outcome.retrieved
    assert "threshold was not used" in outcome.notice


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("copy", "shown"),
    [
        (
            "Provider blocked: llama.cpp server is not reachable at "
            "http://127.0.0.1:9099. Start llama.cpp or update Console provider settings.",
            "Provider blocked: llama.cpp server is not reachable at "
            "http://127.0.0.1:9099. Start llama.cpp or update Console provider settings.",
        ),
        (
            "Not reachable at http://reader:fixture-pass@127.0.0.1:9099/v1?key=fixture-key.",
            None,
        ),
        ("Rejected api_key=sk-proj-fixture0123456789abcdefghij", None),
        (
            "Not reachable at https://h.example/sk-proj-fixture0123456789abcdefghij.",
            None,
        ),
        ("Select a model before sending.", "Select a model before sending."),
        ("", "Select a ready provider and model"),
    ],
)
async def test_a_provider_that_is_not_ready_gives_its_reason_without_secrets(
    local_chat, monkeypatch, copy, shown
):
    chat, _, _, provider, _, _, _ = local_chat

    async def blocked(selection):
        return SimpleNamespace(
            ready=False, model=selection.explicit_model, visible_copy=copy
        )

    monkeypatch.setattr(provider, "resolve_for_send", blocked)
    with pytest.raises(ValueError) as refused:
        await chat.resolve_route("llama_cpp", "model")
    text = str(refused.value)
    assert not any(
        secret in text for secret in ("fixture-pass", "fixture-key", "sk-proj")
    )
    assert text.strip() and shown in {None, text}


def _gateway(provider: str, reason: str) -> ConsoleProviderGateway:
    """The Console gateway, over a llama.cpp server or an adapter that ends so."""
    final = {"choices": [{"delta": {}, "finish_reason": reason}], "usage": {}}
    lines = [
        f"data: {json.dumps(event)}\n\n"
        for event in ({"choices": [{"delta": {"content": "The finding is"}}]}, final)
    ]

    def respond(_request):
        return httpx.Response(200, text="".join(lines) + "data: [DONE]\n\n")

    return ConsoleProviderGateway(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        config_provider=lambda: {
            "api_settings": {
                "llama_cpp": {"api_url": "http://127.0.0.1:9099"},
                "groq": {"api_key": "fixture-key"},
            }
        },
        environ={},
        chat_api_call_fn=lambda **_: iter(lines),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["length", "stop"])
@pytest.mark.parametrize("provider", ["llama_cpp", "groq"])
async def test_an_answer_cut_at_the_token_limit_is_marked(local_chat, provider, reason):
    chat, db, *_, sources = local_chat
    gateway = _gateway(provider, reason)
    chat.get_gateway = lambda: gateway
    try:
        session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
        route = await chat.resolve_route(provider, "model")
        question = turn(
            conversation_id=session.conversation_id,
            mode="general",
            source_snapshot=(),
            processing_route=route,
        )
        outcome = await chat.answer(question, lambda _: None, asyncio.Event(), sources)

        async def evidence(_request):
            return (StudioEvidence(SOURCE, "Study", "Selected study evidence"),)

        report = ResearchStudioRequest(
            "output-1",
            LOCAL,
            "report",
            (SOURCE,),
            ResearchGenerationConfig(title="Report"),
            route,
            1,
        )
        consent = ResearchEgressConsentService()
        preflight = consent.preflight(report)

        async def approvals(_ref):
            return consent.approve(preflight, ()) if preflight else ()

        generator = ResearchStudioGenerator(
            sources, evidence, chat.stream_studio, approvals
        )
        output = await generator.generate(
            report,
            on_chunk=lambda _: None,
            cancel_event=asyncio.Event(),
        )
    finally:
        await gateway.aclose()
    cut = reason == "length"
    assert outcome.status == "complete" and outcome.truncated is cut
    assert ("cut off at the provider's token limit" in outcome.notice) is cut
    saved = db.get_messages_for_conversation(session.conversation_id)[-1]
    assert saved["content"] == "The finding is"
    assert json.loads(saved["metadata_json"])["research_chat"]["truncated"] is cut
    assert output.status == "complete" and output.truncated is cut
    assert output.text.startswith("The finding is")
    assert ("Max output tokens" in output.text) is cut


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "address", "endpoint_class", "key"),
    [
        ("custom-ep:gpu", "192.168.1.9:9090", "private_network", "Bearer entry-key"),
        ("llama_cpp", "127.0.0.1:8080", "on_device", "Bearer plain-key"),
    ],
)
async def test_chat_and_studio_send_to_the_checked_llama_cpp_address(
    local_chat, provider, address, endpoint_class, key
):
    chat, *_, sources = local_chat
    config = {
        "api_settings": {
            "llama_cpp": {"api_url": "http://127.0.0.1:8080", "api_key": "plain-key"}
        },
        "custom_endpoints": {
            "gpu": {
                "display_name": "GPU box",
                "family": "llama_cpp",
                "base_url": "http://192.168.1.9:9090",
                "api_key": "entry-key",
            }
        },
    }
    sent = []

    def respond(request):
        if request.method == "POST":
            sent.append((request.url.netloc.decode(), request.headers["Authorization"]))
        event = {"choices": [{"delta": {"content": "Done"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    gateway = ConsoleProviderGateway(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        config_provider=lambda: config,
        environ={},
    )
    chat.get_gateway = lambda: gateway
    chat.configured_base_url = lambda chosen: resolve_console_selection_core(
        ConsoleSessionSettings(provider=chosen), app_config=config
    ).base_url
    try:
        session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
        route = await chat.resolve_route(provider, "model")
        assert (route.provider, route.endpoint_class) == (provider, endpoint_class)
        question = turn(
            conversation_id=session.conversation_id,
            mode="general",
            source_snapshot=(),
            processing_route=route,
        )
        outcome = await chat.answer(question, lambda _: None, asyncio.Event(), sources)
        report = ResearchStudioRequest(
            "output-1",
            LOCAL,
            "report",
            (SOURCE,),
            ResearchGenerationConfig(title="Report"),
            route,
            1,
        )
        async for _ in chat.stream_studio(report, [{"role": "user", "content": "Go"}]):
            pass
    finally:
        await gateway.aclose()
    assert outcome.status == "complete"
    assert sent == [(address, key)] * 2


@pytest.mark.asyncio
async def test_an_answer_that_repeats_a_grounded_one_is_withheld_as_well(local_chat):
    chat, _, _, provider, *_ = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    without_sources = {"mode": "general", "source_snapshot": ()}
    await ask(local_chat, session)
    # Sources off, but the on-device model has the grounded answer to repeat.
    _, repeated = await ask(local_chat, session, "Repeat that", **without_sources)
    assert not repeated.retrieved
    branch = await chat.branch(
        LOCAL,
        session.conversation_id,
        (await chat.load_messages(LOCAL, session.conversation_id))[-1],
    )

    provider.egress, provider.endpoint = "public_network", "https://remote.example"
    for conversation in (session, branch):
        _, outcome = await ask(local_chat, conversation, "Why?", **without_sources)
        assert "The study supports" not in str(provider.messages[-1])
        assert "were not sent" in outcome.notice
        # Nothing from the sources reached that turn, so the next one may read it.
        _, outcome = await ask(local_chat, conversation, "And now?", **without_sources)
        assert str(provider.messages[-1]).count("The study supports") == 1


@pytest.mark.parametrize(
    "metadata",
    [None, "{}", "broken", '{"research_chat": {"retrieved": false}}'],
    ids=["none", "synced", "broken", "saved-before-the-flag"],
)
def test_an_answer_that_does_not_say_what_it_used_is_withheld(metadata):
    history = [{"role": "assistant", "content": "Maybe", "metadata_json": metadata}]
    messages, withheld, included = LocalResearchChat._provider_history(
        turn(), history, share_evidence=False
    )
    assert messages == [] and withheld and not included

    # A question without the mark is the person's own text.
    history = [{"role": "user", "content": "Mine", "metadata_json": metadata}]
    messages, withheld, included = LocalResearchChat._provider_history(
        turn(), history, share_evidence=False
    )
    assert [row["content"] for row in messages] == ["Mine"]
    assert not withheld and not included


async def _with_agent_request(local_chat):
    """A chat with one answered question, then a request sent to an agent."""
    chat = local_chat[0]
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    await ask(local_chat, session, "First", mode="general", source_snapshot=())
    rows = await chat.load_messages(LOCAL, session.conversation_id)
    chat.persistence.create_message(
        conversation_id=session.conversation_id,
        sender="user",
        parent_message_id=rows[-1]["id"],
        content="For the agent",
        metadata_json=MessageMetadata(
            origin="queued_delegation", delegated_run_id="run-1"
        ).to_json(),
    )
    return session, (await chat.load_messages(LOCAL, session.conversation_id))[-1]


@pytest.mark.asyncio
async def test_a_request_sent_to_an_agent_is_not_sent_as_a_question(local_chat):
    """It holds the user's words, but they did not say them to this model."""
    chat, _, _, provider, *_ = local_chat
    without_sources = {"mode": "general", "source_snapshot": ()}
    session, last = await _with_agent_request(local_chat)
    branch = await chat.branch(LOCAL, session.conversation_id, last)
    copied = (await chat.load_messages(LOCAL, branch.conversation_id))[-1]
    metadata = json.loads(copied["metadata_json"])
    assert metadata["origin"] == "queued_delegation"
    assert "delegated_run_id" not in metadata, "the copy does not own the agent's run"

    for conversation in (session, branch):
        await ask(local_chat, conversation, "Second", **without_sources)
        assert "First" in str(provider.messages[-1])
        assert "For the agent" not in str(provider.messages[-1])


@pytest.mark.asyncio
async def test_a_request_sent_to_an_agent_takes_no_place_in_the_history(local_chat):
    chat, _, _, provider, *_ = local_chat
    session, _ = await _with_agent_request(local_chat)
    await ask(
        local_chat,
        session,
        "Second",
        mode="general",
        source_snapshot=(),
        retrieval=ResearchRetrievalSettings(history_limit=1),
    )
    # The newest real message is the answer above the agent's request.
    assert [row["role"] for row in provider.messages[-1]] == ["assistant", "user"]


@pytest.mark.asyncio
async def test_a_request_sent_to_an_agent_is_not_edited_or_regenerated(local_chat):
    chat, _, _, provider, *_ = local_chat
    session, asked = await _with_agent_request(local_chat)
    chat.persistence.create_message(
        conversation_id=session.conversation_id,
        sender="assistant",
        parent_message_id=asked["id"],
        content="The agent is done",
    )
    report = (await chat.load_messages(LOCAL, session.conversation_id))[-1]
    sent, sessions = len(provider.messages), await chat.list_sessions(LOCAL)
    for row in (asked, report):
        with pytest.raises(ValueError, match="sent to an agent"):
            await chat.branch(LOCAL, session.conversation_id, row, at_question=True)
    with pytest.raises(ValueError, match="sent to an agent"):
        await chat.edit(LOCAL, session.conversation_id, asked, "Changed")
    with pytest.raises(ValueError, match="sent to an agent"):
        LocalResearchChat._check_retry_parent(
            turn(user_text=asked["content"], retry_user_message_id=asked["id"]), asked
        )
    assert len(provider.messages) == sent
    assert await chat.list_sessions(LOCAL) == sessions


SOURCES_OFF = {"mode": "general", "source_snapshot": ()}
DISCUSSED = 'Discuss the Studio output "Report".\n\nReport made from the sources'


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [{}, SOURCES_OFF], ids=["grounded", "sources-off"])
async def test_a_discussed_studio_output_reaches_only_an_approved_remote_provider(
    local_chat, first
):
    chat, _, _, provider, overlay, _, sources = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    await ask(local_chat, session, DISCUSSED, question_from_sources=True, **first)
    branch = await chat.branch(
        LOCAL,
        session.conversation_id,
        (await chat.load_messages(LOCAL, session.conversation_id))[-1],
    )

    provider.egress, provider.endpoint = "public_network", "https://remote.example"
    for conversation in (session, branch):
        _, outcome = await ask(local_chat, conversation, "Hello", **SOURCES_OFF)
        assert [row["content"] for row in provider.messages[-1]] == ["Hello"]
        assert "were not sent" in outcome.notice

    # The output itself needs the same approval, as a new question or a saved one.
    asked = len(provider.messages)
    with pytest.raises(ValueError, match="consent"):
        await ask(
            local_chat, session, DISCUSSED, question_from_sources=True, **SOURCES_OFF
        )
    rows = await chat.load_messages(LOCAL, branch.conversation_id)
    regenerated = await chat.branch(
        LOCAL, branch.conversation_id, rows[1], at_question=True
    )
    [question] = await chat.load_messages(LOCAL, regenerated.conversation_id)
    again = {**SOURCES_OFF, "retry_user_message_id": question["id"]}
    with pytest.raises(ValueError, match="consent"):
        await ask(local_chat, regenerated, DISCUSSED, **again)
    assert len(provider.messages) == asked

    consent = ResearchEgressConsentService()
    request = turn(
        question_from_sources=True,
        processing_route=await chat.resolve_route("fixture", "model"),
        **SOURCES_OFF,
    )
    overlay.save(
        LOCAL,
        ResearchPanePreferences(),
        expected_revision=0,
        chat_egress_consents=consent.approve(consent.preflight(request), ()),
    )
    await ask(local_chat, regenerated, DISCUSSED, **again)
    assert provider.messages[-1][-1]["content"] == DISCUSSED
    _, outcome = await ask(local_chat, session, "And now?", **SOURCES_OFF)
    assert "Report made from the sources" in str(provider.messages[-1])
    assert outcome.notice == ""


@pytest.fixture
def broken_save(local_chat, monkeypatch):
    """Answers cannot be saved until the returned function is called."""
    chat = local_chat[0]
    save = chat._persist_answer

    def locked(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(chat, "_persist_answer", locked)
    return lambda: monkeypatch.setattr(chat, "_persist_answer", save)


@pytest.mark.asyncio
async def test_a_new_question_first_saves_the_answer_that_was_kept(
    local_chat, broken_save
):
    chat, provider = local_chat[0], local_chat[3]
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    with pytest.raises(sqlite3.OperationalError):
        await ask(local_chat, session, "First question")

    with pytest.raises(ValueError, match="Choose Retry"):
        await ask(local_chat, session, "Second question")
    assert len(provider.messages) == 1, "a question was paid for that cannot be saved"
    kept = chat.unsaved_request(LOCAL, session.conversation_id)
    assert kept.user_text == "First question"

    broken_save()
    await ask(local_chat, session, "Second question")
    rows = await chat.load_messages(LOCAL, session.conversation_id)
    answer = "The study supports the result [S1]."
    assert [row["content"] for row in rows] == [
        "First question",
        answer,
        "Second question",
        answer,
    ]
    assert len(provider.messages) == 2 and not chat._unsaved


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["edited", "deleted", "conversation deleted"])
async def test_a_kept_answer_is_saved_or_dropped_when_its_question_changed(
    local_chat, broken_save, change
):
    chat, db, _, provider, _, _, sources = local_chat
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    chat.persistence.create_message(
        conversation_id=session.conversation_id, sender="user", content="Question"
    )
    [question] = await chat.load_messages(LOCAL, session.conversation_id)
    with pytest.raises(sqlite3.OperationalError):
        await ask(local_chat, session, "Question", retry_user_message_id=question["id"])
    broken_save()

    async def retry():
        kept = chat.unsaved_request(LOCAL, session.conversation_id)
        return await chat.answer(kept, lambda _: None, asyncio.Event(), sources)

    if change == "conversation deleted":
        version = db.get_conversation_by_id(session.conversation_id)["version"]
        db.soft_delete_conversation(session.conversation_id, version)
        kept = dict(chat._unsaved)
        with pytest.raises(ValueError, match="was dropped"):
            await retry()
        assert not chat._unsaved
        # Opening the workspace is enough: that conversation is not offered any more.
        chat._unsaved.update(kept)
        await chat.list_sessions(LOCAL)
        assert not chat._unsaved
        return

    if change == "edited":
        await chat.edit(LOCAL, session.conversation_id, question, "Edited question")
    else:
        await chat.delete(LOCAL, session.conversation_id, question)
    outcome = await retry()
    rows = await chat.load_messages(LOCAL, session.conversation_id)
    assert [row["content"] for row in rows] == [
        *(["Edited question"] if change == "edited" else []),
        "Question",
        "The study supports the result [S1].",
    ]
    assert outcome.assistant_message_id == rows[-1]["id"]
    assert len(provider.messages) == 1 and not chat._unsaved


@pytest.fixture
def library(local_chat, tmp_path):
    """Two real Library documents behind the fixture's chat."""
    media = MediaDatabase(tmp_path / "library.sqlite", client_id="openings")
    sources = []
    for title, text in (
        ("Reef survey", "Bleaching cost the northern reef half of its cover."),
        ("Harbour log", "Ferries were late on most winter mornings."),
    ):
        media_id, _, _ = media.add_media_with_keywords(
            title=title, media_type="document", content=text, keywords=[]
        )
        sources.append(
            replace(
                SOURCE, source_id=f"library-{media_id}", catalog_item_id=str(media_id)
            )
        )
    local_chat[0].retrieve = partial(
        search_local, SimpleNamespace(media_db=media, chachanotes_db=None)
    )

    async def selected(_ref):
        return tuple(sources)

    yield media, tuple(sources), (*local_chat[:-1], selected)
    media.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["rag", "auto"])
@pytest.mark.parametrize(
    "question", ["Summarize this", "Give me the key points", "Who won the cup final?"]
)
async def test_a_question_that_matches_nothing_reads_how_the_sources_open(
    local_chat, library, mode, question
):
    chat, provider = local_chat[0], local_chat[3]
    _, sources, fixture = library
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())
    _, outcome = await ask(
        fixture, session, question, mode=mode, source_snapshot=sources
    )
    assert outcome.retrieved
    assert "No words of your question were found" in outcome.notice
    assert "opening text of 2 of 2 selected sources" in outcome.notice
    prompt = provider.messages[-1][0]["content"]
    assert "Bleaching cost" in prompt and "Ferries were late" in prompt
    assert "only the start of each source" in prompt

    # A question that matches is answered from what matches, without that notice.
    _, outcome = await ask(
        fixture, session, "How bad was bleaching?", mode=mode, source_snapshot=sources
    )
    prompt = provider.messages[-1][0]["content"]
    assert "Bleaching cost" in prompt and "Ferries were late" not in prompt
    assert "only the start" not in prompt
    assert outcome.notice == "Passages from 1 of 2 selected sources were used."

    _, outcome = await ask(
        fixture, session, "Bleaching or ferries?", mode=mode, source_snapshot=sources
    )
    assert outcome.notice == ""


@pytest.mark.asyncio
async def test_a_failed_text_search_is_not_reported_as_missing_evidence(
    local_chat, library, monkeypatch
):
    chat = local_chat[0]
    media, sources, fixture = library
    session = await chat.create_session(LOCAL, ResearchChatSessionRequest())

    def broken(*_args, **_kwargs):
        raise OSError("fixture-private-path")

    monkeypatch.setattr(media, "search_media_db", broken)
    options = {"question": "How bad was bleaching?", "source_snapshot": sources}
    with pytest.raises(ValueError, match="text search .* failed"):
        await ask(fixture, session, mode="rag", **options)
    _, outcome = await ask(fixture, session, mode="auto", **options)
    assert not outcome.retrieved and "failed" in outcome.notice
    assert "fixture-private-path" not in outcome.notice
