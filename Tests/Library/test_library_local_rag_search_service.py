"""Tests for the production local FTS-backed Library Search/RAG service."""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
from tldw_chatbook.Library.library_fts_query import (
    build_fts_match_query,
    expand_keyword_term,
)
from tldw_chatbook.Library import library_local_rag_search_service as rag_service_module
from tldw_chatbook.Library.library_local_rag_search_service import (
    LibraryLocalRagSearchService,
    _prompt_row,
)
from tldw_chatbook.Library.library_rag_service import (
    LibraryRagSearchOutcome,
    LibraryRagSearchRequest,
    run_library_rag_search,
)
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Prompt_Management.prompt_scope_service import (
    LocalPromptService,
    PromptScopeService,
)


class FakeNotesScopeService:
    """Mirrors NotesScopeService.search_notes's exact keyword-only signature."""

    def __init__(self, rows=None, error: Exception | None = None):
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[dict] = []

    async def search_notes(
        self,
        *,
        scope,
        query,
        limit=10,
        offset=0,
        user_id=None,
        workspace_id=None,
        workspace_notes=None,
        fts_match_query=None,
    ):
        self.calls.append(
            {
                "scope": scope,
                "query": query,
                "limit": limit,
                "user_id": user_id,
                "fts_match_query": fts_match_query,
            }
        )
        if self.error is not None:
            raise self.error
        return self.rows


class FakeMediaReadingScopeService:
    """Mirrors MediaReadingScopeService.search_media's exact keyword-only signature."""

    def __init__(self, items=None, error: Exception | None = None):
        self.items = items if items is not None else []
        self.error = error
        self.calls: list[dict] = []

    async def search_media(
        self, *, mode=None, query=None, limit=20, offset=0, **filters
    ):
        self.calls.append(
            {"mode": mode, "query": query, "limit": limit, "offset": offset}
        )
        if self.error is not None:
            raise self.error
        return {
            "items": self.items,
            "total": len(self.items),
            "offset": offset,
            "limit": limit,
        }


class FakePromptScopeService:
    """Mirrors PromptScopeService.search_prompts's exact keyword-only signature."""

    def __init__(self, rows=None, error: Exception | None = None):
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[dict] = []

    async def search_prompts(
        self,
        *,
        mode="local",
        query,
        limit=10,
        include_deleted=False,
        fts_match_query=None,
    ):
        self.calls.append(
            {
                "mode": mode,
                "query": query,
                "limit": limit,
                "fts_match_query": fts_match_query,
            }
        )
        if self.error is not None:
            raise self.error
        return self.rows


class FakeRagService:
    """Mirrors RAGService.search's signature (RAG_Search/simplified/rag_service.py:476)."""

    def __init__(self, results=None, error: Exception | None = None):
        self.results = results if results is not None else []
        self.error = error
        self.calls: list[dict] = []

    async def search(
        self,
        query,
        top_k=None,
        search_type="semantic",
        filter_metadata=None,
        include_citations=None,
        score_threshold=None,
    ):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "search_type": search_type,
                "include_citations": include_citations,
            }
        )
        if self.error is not None:
            raise self.error
        return self.results


@pytest.fixture
def conversations_db():
    """Real in-memory CharactersRAGDB seeded with a conversation matched by FTS."""
    db = CharactersRAGDB(":memory:", client_id="test-client")
    conv_id = db.add_conversation({"title": "Incident retro"})
    db.add_message(
        {
            "conversation_id": conv_id,
            "sender": "user",
            "content": "The outage was caused by an expired credential.",
            "timestamp": "2026-01-01T00:00:00Z",
        }
    )
    try:
        yield db, conv_id
    finally:
        db.close_connection()


@pytest.fixture
def real_fts_app(tmp_path):
    """Real media and conversation FTS seams seeded with punctuation-rich text."""
    content = (
        "The report asks what caused the outage and says the foo-bar gateway recovered. "
        'The operator "said" hello now. Alpha appeared near the beginning, with many '
        "unrelated details in between, before omega closed the report."
    )
    conversations = CharactersRAGDB(":memory:", client_id="plain-text-fts")
    conversation_id = conversations.add_conversation({"title": "Punctuation incident"})
    conversations.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": content,
            "timestamp": "2026-01-01T00:00:00Z",
        }
    )

    media_db = MediaDatabase(
        tmp_path / "library_plain_text_fts.db", client_id="plain-text-fts"
    )
    media_id, _media_uuid, _message = media_db.add_media_with_keywords(
        title="Punctuation incident recording",
        media_type="document",
        content=content,
    )
    app = SimpleNamespace(
        media_reading_scope_service=MediaReadingScopeService(
            LocalMediaReadingService(media_db),
            None,
        ),
        chachanotes_db=conversations,
    )
    try:
        yield app, str(media_id), conversation_id
    finally:
        media_db.close_connection()
        conversations.close_connection()


@pytest.mark.asyncio
async def test_native_media_keyword_search_omits_unused_count() -> None:
    db = MediaDatabase(":memory:", client_id="media-keyword-page")
    try:
        for title in ("Kestrel north", "Kestrel south", "Kestrel east", "Unrelated"):
            media_id, _, _ = db.add_media_with_keywords(
                title=title, media_type="document", content=f"Report: {title}."
            )
            assert media_id is not None
        scope = MediaReadingScopeService(LocalMediaReadingService(db), None)
        query = "kestrel"
        expected = await scope.search_media(
            query=query, limit=2, fts_match_query=build_fts_match_query(query)
        )
        connection = db.get_connection()
        traced = []
        connection.set_trace_callback(traced.append)
        try:
            payload = await LibraryLocalRagSearchService(
                notes_user_id_getter=lambda: None,
                notes_scope_service_getter=lambda: None,
                media_reading_scope_service_getter=lambda: scope,
                chachanotes_db_getter=lambda: None,
                prompt_scope_service_getter=lambda: None,
                rag_cache_getter=lambda: None,
                rag_cache_setter=lambda _value: None,
            ).search(query, ("media",), "search", top_k=2)
        finally:
            connection.set_trace_callback(None)
        assert expected["total"] == 3
        assert [row["source_id"] for row in payload["results"]] == [
            str(row["source_id"]) for row in expected["items"]
        ]
        assert not any("COUNT(m.id)" in sql for sql in traced)
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "what caused the outage?",
        "foo-bar",
        'operator "said',
        'operator "said" now',
        "alpha omega",
    ],
)
async def test_public_keyword_search_treats_fts_queries_as_plain_text(
    real_fts_app, query
):
    app, media_id, conversation_id = real_fts_app

    result = await LibraryLocalRagSearchService.from_app(app).search(
        query,
        ("media", "conversations"),
        "search",
        top_k=5,
    )

    rows_by_type = {row["provenance"]["source_type"]: row for row in result["results"]}
    assert rows_by_type["media"]["source_id"] == media_id
    assert rows_by_type["conversation"]["source_id"] == conversation_id


@pytest.mark.asyncio
async def test_notes_keyword_search_keeps_the_plain_query_unchanged():
    notes_service = FakeNotesScopeService(rows=[])
    app = SimpleNamespace(notes_scope_service=notes_service)
    service = LibraryLocalRagSearchService.from_app(app)

    await service.search('operator "said', ("notes",), "search", top_k=5)

    call = notes_service.calls[0]
    assert call["query"] == 'operator "said'
    # (task-185) The seam also receives the pre-built widened MATCH string:
    # alphabetic terms become OR-groups; the quote-bearing term stays a
    # doubled-quote-escaped literal, never bare FTS5 syntax.
    assert call["fts_match_query"] == '("operator" OR "operators") AND """said"'


# --- Task 6: prompts as a Search source -----------------------------------


@pytest.mark.asyncio
async def test_prompts_keyword_search_sends_widened_match_query():
    prompt_service = FakePromptScopeService(rows=[])
    app = SimpleNamespace(prompt_scope_service=prompt_service)
    service = LibraryLocalRagSearchService.from_app(app)

    await service.search("feedback loop", ("prompts",), "search", top_k=5)

    call = prompt_service.calls[0]
    assert call["mode"] == "local"
    assert call["query"] == "feedback loop"
    assert (
        call["fts_match_query"] == '("feedback" OR "feedbacks") AND ("loop" OR "loops")'
    )


def test_prompt_row_uses_raw_local_id_not_composite_id():
    """Task 4 review trap: `search_prompts` normalizes each result via
    `normalize_prompt_record`, whose "id" is a composite "local:prompt:<n>"
    string -- `_prompt_row` must key off "local_id" (the raw int) instead,
    since `_open_library_item_by_id("prompt", ...)` expects the raw int.
    """
    row = _prompt_row(
        {
            "id": "local:prompt:5",
            "local_id": 5,
            "name": "Retro learnings",
            "user_prompt": "We keep creating feedback loops.",
        }
    )

    assert row["source_id"] == "5"
    assert row["title"] == "Retro learnings"
    assert row["provenance"]["source_type"] == "prompt"


@pytest.mark.asyncio
async def test_prompts_seam_missing_yields_unavailable_not_blocked():
    """A missing `prompt_scope_service` degrades like the other three seams
    (see `test_missing_media_seam_yields_notes_and_conversations_only`):
    when at least one OTHER seam is available the overall search stays
    "ready", just without any prompt rows.
    """
    notes_service = FakeNotesScopeService(rows=[])
    app = SimpleNamespace(notes_scope_service=notes_service, prompt_scope_service=None)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes", "prompts"), "search", top_k=5)

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert all(
        row["provenance"]["source_type"] != "prompt" for row in result["results"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "<script>alert('unsafe')</script>",
        "control\x00character",
        "x" * 2_001,
    ],
)
async def test_public_search_rejects_unsafe_query_before_source_calls(query):
    notes_service = FakeNotesScopeService(rows=[])
    service = LibraryLocalRagSearchService.from_app(
        SimpleNamespace(notes_scope_service=notes_service)
    )

    with pytest.raises(ValueError, match="safe Library search query"):
        await service.search(query, ("notes",), "search", top_k=5)

    assert notes_service.calls == []


@pytest.mark.asyncio
async def test_public_search_rejects_unsafe_query_before_semantic_service_call():
    rag_service = FakeRagService()
    service = LibraryLocalRagSearchService.from_app(SimpleNamespace(_rag_service=rag_service))

    with pytest.raises(ValueError, match="safe Library search query"):
        await service.search("<script>unsafe</script>", ("notes",), "rag", top_k=5)

    assert rag_service.calls == []


# (a) search mode returns note+media+conversation rows with correct source_id/provenance.
@pytest.mark.asyncio
async def test_search_mode_returns_rows_from_all_three_sources(conversations_db):
    db, conv_id = conversations_db
    notes_service = FakeNotesScopeService(
        rows=[{"id": "note-1", "title": "Runbook", "content": "Rotate the credential."}]
    )
    media_service = FakeMediaReadingScopeService(
        items=[
            {
                "id": 7,
                "source_id": "7",
                "title": "Postmortem video",
                "media_type": "video",
            }
        ]
    )
    app = SimpleNamespace(
        notes_scope_service=notes_service,
        media_reading_scope_service=media_service,
        chachanotes_db=db,
        notes_user_id="tester",
    )
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("notes", "media", "conversations"), "search", top_k=5
    )

    assert result["runtime_backend"] == "local-fts"
    rows = result["results"]
    by_type = {row["provenance"]["source_type"]: row for row in rows}
    assert by_type["note"]["source_id"] == "note-1"
    assert by_type["note"]["title"] == "Runbook"
    assert by_type["media"]["source_id"] == "7"
    assert by_type["conversation"]["source_id"] == conv_id
    assert by_type["conversation"]["snippet"] == "The outage was caused by an expired credential."
    assert notes_service.calls[0]["user_id"] == "tester"
    assert notes_service.calls[0]["scope"] == "local_note"
    # C1: keyword-mode rows uniformly show no score. The conversation row is
    # the interesting case -- `search_conversations_by_content` populates a
    # `relevance_score` derived from FTS `best_rank`, which is a ranking
    # artifact, not a retrieval similarity score, so it must not surface
    # here even though the raw data has it available.
    assert by_type["note"]["score"] is None
    assert by_type["media"]["score"] is None
    assert by_type["conversation"]["score"] is None


# (b) a missing media service quietly yields notes/conversations rows only.
@pytest.mark.asyncio
async def test_missing_media_seam_yields_notes_and_conversations_only(conversations_db):
    db, _conv_id = conversations_db
    notes_service = FakeNotesScopeService(
        rows=[{"id": "note-1", "title": "Runbook", "content": "Rotate the credential."}]
    )
    app = SimpleNamespace(
        notes_scope_service=notes_service,
        media_reading_scope_service=None,
        chachanotes_db=db,
    )
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("notes", "media", "conversations"), "search", top_k=5
    )

    types = {row["provenance"]["source_type"] for row in result["results"]}
    assert types == {"note", "conversation"}


# (c) all seams missing -> LibraryRagSearchOutcome with status == "blocked".
@pytest.mark.asyncio
async def test_all_seams_missing_returns_blocked_outcome():
    app = SimpleNamespace()
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("notes", "media", "conversations"), "search", top_k=5
    )

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert result.recovery_state is not None
    assert result.recovery_state.stable_selector == "library-rag-service-error"


# (d) AC #3 (task-249): rag mode without a runtime AND without embeddings deps
# keeps the existing "RAG unavailable" recovery state routing to setup, and
# never touches the shared-service factory (the deps gate short-circuits
# before any heavy work).
@pytest.mark.asyncio
async def test_rag_mode_without_deps_returns_blocked_outcome_and_skips_factory(
    monkeypatch,
):
    monkeypatch.setattr(
        rag_service_module, "embeddings_rag_deps_installed", lambda: False
    )

    def _fail_factory(*args, **kwargs):
        raise AssertionError(
            "get_shared_rag_service must not run when deps are missing"
        )

    monkeypatch.setattr(rag_service_module, "get_shared_rag_service", _fail_factory)
    app = SimpleNamespace(_rag_service=None)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert result.recovery_state is not None
    assert result.recovery_state.status_label == "RAG unavailable"
    # (Task-14 enabler) the recovery copy must name the pip extra to
    # install -- "unavailable" alone leaves the user with no next step.
    # Voice mirrors RAG_Search/semantic_availability.py's
    # SEMANTIC_REASON_DEPS_MISSING copy family. Also keeps the immediate
    # "switch mode to Search" escape (review finding): this is the
    # always-rendered "Next:" line, and the two sibling RAG-blocked states
    # in this module (index-empty, no-backend) both pair their durable fix
    # with an escape too.
    assert result.recovery_state.next_action == (
        'Install RAG support: pip install "tldw_chatbook[embeddings_rag]", '
        "then restart, or switch mode to Search."
    )
    assert result.recovery_state.recovery_action == "Settings > RAG"
    assert getattr(app, "_rag_service", None) is None


# (e) scope filtering: scope=("notes",) never touches the media fake.
@pytest.mark.asyncio
async def test_scope_filtering_skips_unselected_media_seam(conversations_db):
    db, _conv_id = conversations_db
    notes_service = FakeNotesScopeService(rows=[])
    media_service = FakeMediaReadingScopeService(items=[])
    app = SimpleNamespace(
        notes_scope_service=notes_service,
        media_reading_scope_service=media_service,
        chachanotes_db=db,
    )
    service = LibraryLocalRagSearchService.from_app(app)

    await service.search("credential", ("notes",), "search", top_k=5)

    assert media_service.calls == []
    assert notes_service.calls


# (f) end-to-end through run_library_rag_search: status == "ready", rows normalized.
@pytest.mark.asyncio
async def test_end_to_end_through_run_library_rag_search(conversations_db):
    db, _conv_id = conversations_db
    notes_service = FakeNotesScopeService(
        rows=[{"id": "note-1", "title": "Runbook", "content": "Rotate the credential."}]
    )
    app = SimpleNamespace(
        notes_scope_service=notes_service,
        media_reading_scope_service=None,
        chachanotes_db=db,
    )
    app.library_rag_search_service = LibraryLocalRagSearchService.from_app(app)

    request = LibraryRagSearchRequest(
        query="credential",
        source_types=("notes", "conversations"),
        mode="search",
        top_k=5,
    )
    outcome = await run_library_rag_search(app, request)

    assert outcome.status == "ready"
    assert outcome.results
    assert outcome.runtime_backend == "local-fts"
    for row in outcome.results:
        assert row.result_id
        assert row.provenance.get("source_type") in {"note", "conversation"}


# Erroring seams contribute zero rows without raising, and do not force "blocked"
# as long as another seam is available.
@pytest.mark.asyncio
async def test_erroring_notes_seam_contributes_zero_rows_without_raising(
    conversations_db,
):
    db, _conv_id = conversations_db
    notes_service = FakeNotesScopeService(error=RuntimeError("notes index unavailable"))
    app = SimpleNamespace(
        notes_scope_service=notes_service,
        media_reading_scope_service=None,
        chachanotes_db=db,
    )
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("notes", "conversations"), "search", top_k=5
    )

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert result["results"]
    assert all(row["provenance"]["source_type"] != "note" for row in result["results"])


# An erroring seam that is the ONLY queried seam must NOT report `blocked`:
# the seam is configured, so "configure retrieval" is the wrong advice. That
# intent is preserved. What changed (TASK-18903) is the rest of the sentence.
#
# This test used to assert the search returned a plain dict with zero results
# -- i.e. a SUCCESSFUL search that matched nothing. It reasoned that an
# erroring seam "is still available (attribute present)", which is exactly the
# conflation that task removed: a seam that RAN AND THREW contributed nothing,
# and its empty rows mean nothing. Worse, empty rows normalize to
# `status="empty"`, which IS in `LIBRARY_RAG_ANSWERABLE_RETRIEVAL_STATUSES`, so
# the old behaviour let a total outage reach the RAG answer path and answer
# from no context at all.
#
# Now: `failed` -- not `blocked` (the original intent), and not a silent
# success (the defect).
@pytest.mark.asyncio
async def test_erroring_only_seam_reports_failed_not_blocked_and_not_empty_success():
    notes_service = FakeNotesScopeService(error=RuntimeError("notes index unavailable"))
    app = SimpleNamespace(notes_scope_service=notes_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "search", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "failed", "a thrown seam is not a zero-row success"
    assert result.status != "blocked", "the seam IS configured; setup advice is wrong"
    assert result.recovery_state is not None


# Unknown scope types are ignored quietly rather than raising or matching a seam.
@pytest.mark.asyncio
async def test_unknown_scope_type_is_ignored_quietly():
    app = SimpleNamespace()
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("workspaces", "collections"), "search", top_k=5
    )

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"


# F3 (PR #590 review, Qodo): rag mode must post-filter semantic rows by the
# selected scope's canonical source type. Rows with an unknown/missing
# provenance source type are always kept (we cannot classify them).
@pytest.mark.asyncio
async def test_rag_mode_filters_semantic_rows_by_scope():
    rag_service = FakeRagService(
        results=[
            {
                "id": "note-chunk",
                "score": 0.9,
                "document": "Note evidence.",
                "metadata": {
                    "title": "Note doc",
                    "source_id": "note-1",
                    "source_type": "note",
                },
            },
            {
                "id": "media-chunk",
                "score": 0.8,
                "document": "Media evidence.",
                "metadata": {
                    "title": "Media doc",
                    "source_id": "media-1",
                    "source_type": "media_chunk",
                },
            },
            {
                "id": "conversation-chunk",
                "score": 0.7,
                "document": "Conversation evidence.",
                "metadata": {
                    "title": "Chat doc",
                    "source_id": "chat-1",
                    "source_type": "chat",
                },
            },
            {
                "id": "unknown-chunk",
                "score": 0.6,
                "document": "Unattributed evidence.",
                "metadata": {"title": "Mystery doc", "source_id": "mystery-1"},
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    source_ids = {row["source_id"] for row in result["results"]}
    # Only the note row (matches scope) and the unattributable row (unknown
    # provenance, always kept) survive; media and conversation are dropped.
    assert source_ids == {"note-1", "mystery-1"}


# Full scope selects every known source type, so nothing is dropped.
@pytest.mark.asyncio
async def test_rag_mode_full_scope_keeps_all_rows():
    rag_service = FakeRagService(
        results=[
            {
                "id": "note-chunk",
                "score": 0.9,
                "document": "Note evidence.",
                "metadata": {
                    "title": "Note doc",
                    "source_id": "note-1",
                    "source_type": "note",
                },
            },
            {
                "id": "media-chunk",
                "score": 0.8,
                "document": "Media evidence.",
                "metadata": {
                    "title": "Media doc",
                    "source_id": "media-1",
                    "source_type": "media_chunk",
                },
            },
            {
                "id": "conversation-chunk",
                "score": 0.7,
                "document": "Conversation evidence.",
                "metadata": {
                    "title": "Chat doc",
                    "source_id": "chat-1",
                    "source_type": "chat",
                },
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("notes", "media", "conversations"), "rag", top_k=5
    )

    source_ids = {row["source_id"] for row in result["results"]}
    assert source_ids == {"note-1", "media-1", "chat-1"}


# Empty scope never reaches the service in practice (UI gate), but the
# service must guard defensively rather than dropping every row.
@pytest.mark.asyncio
async def test_rag_mode_empty_scope_does_not_filter():
    rag_service = FakeRagService(
        results=[
            {
                "id": "note-chunk",
                "score": 0.9,
                "document": "Note evidence.",
                "metadata": {
                    "title": "Note doc",
                    "source_id": "note-1",
                    "source_type": "note",
                },
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", (), "rag", top_k=5)

    assert [row["source_id"] for row in result["results"]] == ["note-1"]


# --- Task 8: semantic coverage diagnostics ----------------------------------
#
# Live UAT (RAG-29): a "cake" query in rag mode returned three unrelated
# media fixtures at cosine 0.06-0.09 and no conversation, even though a
# conversation plainly discussing cake existed -- with nothing on screen
# distinguishing "your notes contain nothing relevant" from "semantic search
# never looked at your notes". `_search_semantic` now reports which of the
# *requested* source types are actually present in the returned rows'
# provenance, so the UI can say so honestly.


# The requested type with zero surviving rows is reported "uncovered"; the
# requested type that IS present is "covered". Order follows `source_types`
# (the caller's request), not discovery order in the raw results.
@pytest.mark.asyncio
async def test_rag_mode_diagnostics_report_uncovered_requested_source_type():
    rag_service = FakeRagService(
        results=[
            {
                "id": "media-chunk",
                "score": 0.8,
                "document": "Media evidence.",
                "metadata": {
                    "title": "Media doc",
                    "source_id": "media-1",
                    "source_type": "media",
                },
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("cake", ("notes", "media"), "rag", top_k=5)

    assert result["diagnostics"]["semantic_scope_coverage"] == {
        "covered": ["media"],
        "uncovered": ["notes"],
    }


# Every requested type present in the returned provenance -> uncovered is
# empty (the happy path the coverage note must stay silent for).
@pytest.mark.asyncio
async def test_rag_mode_diagnostics_report_all_covered_when_every_type_present():
    rag_service = FakeRagService(
        results=[
            {
                "id": "note-chunk",
                "score": 0.9,
                "document": "Note evidence.",
                "metadata": {
                    "title": "Note doc",
                    "source_id": "note-1",
                    "source_type": "note",
                },
            },
            {
                "id": "media-chunk",
                "score": 0.8,
                "document": "Media evidence.",
                "metadata": {
                    "title": "Media doc",
                    "source_id": "media-1",
                    "source_type": "media_chunk",
                },
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("cake", ("notes", "media"), "rag", top_k=5)

    assert result["diagnostics"]["semantic_scope_coverage"] == {
        "covered": ["notes", "media"],
        "uncovered": [],
    }


# Edge case (b): a row with missing/unrecognized provenance survives the
# existing scope post-filter (it cannot be attributed to any scope toggle)
# but must not silently count as "covering" any requested source type --
# otherwise an unattributable row would mask a genuinely uncovered type.
@pytest.mark.asyncio
async def test_rag_mode_diagnostics_unknown_provenance_row_does_not_count_as_covered():
    rag_service = FakeRagService(
        results=[
            {
                "id": "unknown-chunk",
                "score": 0.6,
                "document": "Unattributed evidence.",
                "metadata": {"title": "Mystery doc", "source_id": "mystery-1"},
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("cake", ("notes",), "rag", top_k=5)

    assert [row["source_id"] for row in result["results"]] == ["mystery-1"]
    assert result["diagnostics"]["semantic_scope_coverage"] == {
        "covered": [],
        "uncovered": ["notes"],
    }


# task-15 finding I2: the REAL default Search-canvas scope is all four
# toggles on -- `("notes", "media", "conversations", "prompts")` -- whenever
# the workspace has >=1 prompt. `prompts` has no entry in
# `_SEMANTIC_SOURCE_TYPE_MAP` that produces it (no semantic-index seam
# exists for prompts at all), so before this fix every non-empty rag-mode
# query under the default scope permanently reported "Semantic search found
# nothing from: Prompts." -- a structural absence misrepresented as a
# per-query "searched and found nothing" result. `prompts` must be excluded
# from the coverage computation entirely: it appears in neither `covered`
# nor `uncovered`.
@pytest.mark.asyncio
async def test_rag_mode_diagnostics_exclude_prompts_structurally_uncoverable_under_default_scope():
    rag_service = FakeRagService(
        results=[
            {
                "id": "note-chunk",
                "score": 0.9,
                "document": "Note evidence.",
                "metadata": {
                    "title": "Note doc",
                    "source_id": "note-1",
                    "source_type": "note",
                },
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "cake", ("notes", "media", "conversations", "prompts"), "rag", top_k=5
    )

    assert result["diagnostics"]["semantic_scope_coverage"] == {
        "covered": ["notes"],
        "uncovered": ["media", "conversations"],
    }


# Edge case (c): when the post-filter/merge leaves zero rows, this is the
# empty/no-match state -- Task 11's territory, not a coverage note listing
# every requested source as "uncovered". The service must not attach a
# `diagnostics` key at all here, matching the existing bare two-key
# `{"results": [], "runtime_backend": ...}` contract for the zero-rows path.
@pytest.mark.asyncio
async def test_rag_mode_diagnostics_omitted_when_rows_end_up_empty():
    rag_service = FakeRagServiceWithStore(
        results=[
            {
                "id": "media-chunk",
                "score": 0.8,
                "document": "Media evidence.",
                "metadata": {
                    "title": "Media doc",
                    "source_id": "media-1",
                    "source_type": "media",
                },
            },
        ],
        stats={"count": 12},
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    # "notes" is requested, but the only raw result is media-provenance, so
    # the scope post-filter drops it entirely and rows == [].
    result = await service.search("cake", ("notes",), "rag", top_k=5)

    assert result == {"results": [], "runtime_backend": "rag-semantic"}
    assert "diagnostics" not in result


# rag mode success path: delegates to _rag_service.search and maps results.
@pytest.mark.asyncio
async def test_rag_mode_delegates_and_maps_results():
    rag_service = FakeRagService(
        results=[
            {
                "id": "chunk-1",
                "score": 0.87,
                "document": "Rotate the credential immediately.",
                "metadata": {
                    "title": "Runbook",
                    "source_id": "note-1",
                    "source_type": "note",
                },
            }
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search(
        "credential", ("notes",), "rag", top_k=3, include_citations=True
    )

    assert rag_service.calls[0]["search_type"] == "semantic"
    assert rag_service.calls[0]["top_k"] == 3
    assert rag_service.calls[0]["include_citations"] is True
    assert result["runtime_backend"] == "rag-semantic"
    row = result["results"][0]
    assert row["title"] == "Runbook"
    assert row["source_id"] == "note-1"
    assert row["snippet"] == "Rotate the credential immediately."
    assert row["provenance"]["source_type"] == "note"


# --- task-249: rag mode initializes the RAG runtime lazily -----------------


class FakeVectorStore:
    """Mirrors the VectorStore stats seam used for empty-index detection."""

    def __init__(self, stats=None, error: Exception | None = None):
        self.stats = stats if stats is not None else {"count": 0}
        self.error = error
        self.calls = 0

    def get_collection_stats(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.stats


_SEMANTIC_RESULT = {
    "id": "chunk-1",
    "score": 0.87,
    "document": "Rotate the credential immediately.",
    "metadata": {"title": "Runbook", "source_id": "note-1", "source_type": "note"},
}


class _NoteLiveness:
    """``NotesScopeService.live_local_note_ids``'s seam, scripted."""

    def __init__(self, live: set[str] | None = None, error: Exception | None = None):
        self.live = live if live is not None else set()
        self.error = error
        self.asked: list[tuple[list[str], str | None]] = []

    async def live_local_note_ids(self, note_ids, *, user_id=None):
        self.asked.append((list(note_ids), user_id))
        if self.error is not None:
            raise self.error
        return set(self.live)


def _rag_app_over(notes_service, monkeypatch):
    """A rag-mode app whose shared runtime answers one note chunk."""
    from tldw_chatbook.Library import library_local_rag_search_service as svc

    monkeypatch.setattr(svc, "embeddings_rag_deps_installed", lambda: True)
    return SimpleNamespace(
        _rag_service=FakeRagService(results=[_SEMANTIC_RESULT]),
        notes_scope_service=notes_service,
        notes_user_id="tester",
    )


# TASK-34000.29 (review R0 I-1) and final review m-1: the liveness check.
@pytest.mark.asyncio
async def test_semantic_note_hits_are_kept_only_while_the_notes_database_says_live(
    monkeypatch,
):
    """One batched lookup per page: a live note's hit stays; a note that is
    deleted for good (or in Recently deleted) is dropped -- and that is a
    plain result, with no route note."""
    from tldw_chatbook.Library.library_rag_state import LIBRARY_RAG_ROUTE_NOTES_KEY

    live_service = _NoteLiveness(live={"note-1"})
    service = LibraryLocalRagSearchService.from_app(_rag_app_over(live_service, monkeypatch))
    result = await service.search("credential", ("notes",), "rag", top_k=5)
    assert [row["source_id"] for row in result["results"]] == ["note-1"]
    assert live_service.asked == [(["note-1"], "tester")]
    assert LIBRARY_RAG_ROUTE_NOTES_KEY not in (result.get("diagnostics") or {})

    gone_service = _NoteLiveness(live=set())
    service = LibraryLocalRagSearchService.from_app(_rag_app_over(gone_service, monkeypatch))
    result = await service.search("credential", ("notes",), "rag", top_k=5)
    assert result["results"] == []
    assert LIBRARY_RAG_ROUTE_NOTES_KEY not in (result.get("diagnostics") or {})


@pytest.mark.asyncio
async def test_a_failed_liveness_lookup_hides_note_hits_and_says_so(monkeypatch):
    """Final review m-1: when the notes database does not answer, every note
    hit on the page is withheld (never shown on a guess) AND the outcome
    carries the route note -- it never reads as a plain "no results".
    Rendered: "Note results hidden: the notes database did not answer."
    RED at 29d2272b95: the rows were dropped with only a log line."""
    from tldw_chatbook.Library.library_rag_state import (
        LIBRARY_RAG_ROUTE_NOTES_KEY,
        _route_note_sentence,
    )

    broken = _NoteLiveness(error=RuntimeError("database is locked"))
    service = LibraryLocalRagSearchService.from_app(_rag_app_over(broken, monkeypatch))

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert result["results"] == []
    notes = (result.get("diagnostics") or {}).get(LIBRARY_RAG_ROUTE_NOTES_KEY) or []
    assert any("the notes database did not answer" in note for note in notes), result
    # (The constant is read only after the behaviour is asserted, so the
    # base arm fails on the missing disclosure, not on a missing name.)
    from tldw_chatbook.Library.library_local_rag_search_service import (
        ROUTE_NOTE_NOTE_HITS_UNVERIFIED,
    )

    assert ROUTE_NOTE_NOTE_HITS_UNVERIFIED in notes
    assert _route_note_sentence(ROUTE_NOTE_NOTE_HITS_UNVERIFIED) == (
        "Note results hidden: the notes database did not answer."
    )


# AC #1: rag mode with deps installed and no app._rag_service initializes the
# runtime through the shared factory instead of returning the RAG-unavailable
# recovery state, and caches it on the app for subsequent queries/gates.
@pytest.mark.asyncio
async def test_rag_mode_lazily_initializes_shared_runtime(monkeypatch):
    monkeypatch.setattr(
        rag_service_module, "embeddings_rag_deps_installed", lambda: True
    )
    shared_service = FakeRagService(results=[_SEMANTIC_RESULT])
    factory_calls = []

    def _factory(*args, **kwargs):
        factory_calls.append(1)
        return shared_service

    monkeypatch.setattr(rag_service_module, "get_shared_rag_service", _factory)
    app = SimpleNamespace(_rag_service=None)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert result["runtime_backend"] == "rag-semantic"
    assert result["results"][0]["source_id"] == "note-1"
    assert factory_calls == [1]
    assert app._rag_service is shared_service

    # Second query reuses the cached runtime without re-resolving.
    await service.search("credential", ("notes",), "rag", top_k=5)
    assert factory_calls == [1]


# A factory that cannot produce a service (e.g. construction failed even with
# deps installed) still lands on the existing recovery state.
@pytest.mark.asyncio
async def test_rag_mode_factory_returning_none_yields_blocked_outcome(monkeypatch):
    monkeypatch.setattr(
        rag_service_module, "embeddings_rag_deps_installed", lambda: True
    )
    monkeypatch.setattr(
        rag_service_module, "get_shared_rag_service", lambda *a, **k: None
    )
    app = SimpleNamespace(_rag_service=None)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert result.recovery_state.status_label == "RAG unavailable"


# PR #671 review (gemini): a factory that RAISES during first initialization
# (model load failure, config error, DB corruption) must degrade to the same
# RAG-unavailable recovery state -- not propagate. Without the guard the
# exception would surface as run_library_rag_search's generic "Retrieval
# failed / Retry" outcome, which is wrong for an init failure retrying cannot
# fix (and non-UI callers of the service would see a raw exception).
@pytest.mark.asyncio
async def test_rag_mode_factory_raising_yields_blocked_outcome(monkeypatch):
    monkeypatch.setattr(
        rag_service_module, "embeddings_rag_deps_installed", lambda: True
    )

    def _exploding_factory(*args, **kwargs):
        raise RuntimeError("embedding model load exploded")

    monkeypatch.setattr(
        rag_service_module, "get_shared_rag_service", _exploding_factory
    )
    app = SimpleNamespace(_rag_service=None)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert result.recovery_state.status_label == "RAG unavailable"
    assert getattr(app, "_rag_service", None) is None


# An injected app._rag_service always wins: no deps probe, no factory call
# (pre-task-249 behavior for every existing caller/test fake).
@pytest.mark.asyncio
async def test_rag_mode_prefers_existing_app_rag_service(monkeypatch):
    def _fail_probe():
        raise AssertionError("deps probe must not run when a runtime already exists")

    monkeypatch.setattr(
        rag_service_module, "embeddings_rag_deps_installed", _fail_probe
    )
    monkeypatch.setattr(rag_service_module, "get_shared_rag_service", _fail_probe)
    injected = FakeRagService(results=[_SEMANTIC_RESULT])
    app = SimpleNamespace(_rag_service=injected)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert result["results"][0]["source_id"] == "note-1"
    assert injected.calls


# Race (task-249): two Library rag queries racing first-time initialization
# must construct exactly one shared service. Uses the REAL
# get_shared_rag_service (its process-wide lock is the guarantee) with a
# slow, counting create_rag_service fake underneath. It reads the config, so it
# keeps the collection-time profile (bootstrap_profile): under the per-test
# sandbox the read raises RecoveryRequired("raw_source_selection_changed").
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_concurrent_rag_queries_initialize_one_shared_service(monkeypatch):
    import threading
    import time

    from tldw_chatbook.RAG_Search import ingestion_indexing
    from tldw_chatbook.RAG_Search import simplified as simplified_module

    monkeypatch.setattr(
        rag_service_module, "embeddings_rag_deps_installed", lambda: True
    )
    constructions = []
    construction_lock = threading.Lock()

    def _slow_create(profile_name=None, **kwargs):
        with construction_lock:
            constructions.append(profile_name)
        time.sleep(0.05)
        return FakeRagService(results=[_SEMANTIC_RESULT])

    monkeypatch.setattr(simplified_module, "create_rag_service", _slow_create)
    ingestion_indexing.reset_shared_rag_service()
    try:
        app = SimpleNamespace(_rag_service=None)
        service = LibraryLocalRagSearchService.from_app(app)

        first, second = await asyncio.gather(
            service.search("credential", ("notes",), "rag", top_k=5),
            service.search("credential rotation", ("notes",), "rag", top_k=5),
        )

        assert len(constructions) == 1
        assert first["results"] and second["results"]
        assert app._rag_service is ingestion_indexing.get_shared_rag_service()
    finally:
        ingestion_indexing.reset_shared_rag_service()


# --- task-249 AC #4: empty semantic index is reported honestly -------------


class FakeRagServiceWithStore(FakeRagService):
    def __init__(self, results=None, stats=None, stats_error=None):
        super().__init__(results=results)
        self.vector_store = FakeVectorStore(stats=stats, error=stats_error)


@pytest.mark.asyncio
async def test_rag_mode_empty_index_returns_distinct_empty_outcome():
    rag_service = FakeRagServiceWithStore(results=[], stats={"count": 0})
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "empty"
    assert result.runtime_backend == "rag-semantic"
    recovery = result.recovery_state
    assert recovery is not None
    assert recovery.status_label == "Index empty"
    assert recovery.stable_selector == "library-rag-empty-state"
    assert "semantic index has no content yet" in recovery.why
    assert "backfill" in recovery.next_action


# A populated index with zero matches stays a plain zero-results payload
# (run_library_rag_search owns the generic "No results" recovery for it).
@pytest.mark.asyncio
async def test_rag_mode_zero_results_with_populated_index_stays_generic():
    rag_service = FakeRagServiceWithStore(results=[], stats={"count": 12})
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert result == {"results": [], "runtime_backend": "rag-semantic"}


# Stats that cannot be trusted (probe raised, error payload, or no
# vector_store at all) must not claim an empty index.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rag_service",
    [
        FakeRagService(results=[]),
        FakeRagServiceWithStore(results=[], stats_error=RuntimeError("stats exploded")),
        FakeRagServiceWithStore(
            results=[], stats={"count": 0, "error": "collection lost"}
        ),
    ],
    ids=["no-vector-store", "stats-raises", "stats-error-payload"],
)
async def test_rag_mode_unverifiable_stats_fall_back_to_generic_empty(rag_service):
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert result == {"results": [], "runtime_backend": "rag-semantic"}


# Results that were only removed by scope post-filtering prove the index has
# content -- the outcome must stay the generic zero-results payload without
# probing the store.
@pytest.mark.asyncio
async def test_rag_mode_scope_filtered_to_zero_is_not_index_empty():
    rag_service = FakeRagServiceWithStore(
        results=[
            {
                "id": "media-chunk",
                "score": 0.8,
                "document": "Media evidence.",
                "metadata": {
                    "title": "Media doc",
                    "source_id": "media-1",
                    "source_type": "media",
                },
            }
        ],
        stats={"count": 0},  # deliberately lying: it must never be consulted
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    result = await service.search("credential", ("notes",), "rag", top_k=5)

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert result["results"] == []
    assert rag_service.vector_store.calls == 0


# (task-185) The keyword-search conversation row's secondary line pluralizes
# its message count instead of the fixed "N messages" template.
def test_conversation_row_secondary_line_pluralizes_message_count():
    from tldw_chatbook.Library.library_local_rag_search_service import _conversation_row

    one = _conversation_row({"id": "c-1", "title": "Sync", "message_count": 1})
    many = _conversation_row({"id": "c-2", "title": "Sync", "message_count": 8})
    missing = _conversation_row({"id": "c-3", "title": "Sync"})
    malformed = _conversation_row(
        {"id": "c-4", "title": "Sync", "message_count": "n/a"}
    )

    assert one["snippet"] == "Matched conversation · 1 message"
    assert many["snippet"] == "Matched conversation · 8 messages"
    assert missing["snippet"] == "Matched conversation · 0 messages"
    assert malformed["snippet"] == "Matched conversation · 0 messages"


# --- task-185: keyword search plural/singular variant widening ------------
# FTS5 unicode61 has no stemming, so "feedback loop" never matched a note
# containing "feedback loops." (live UAT). `build_fts_match_query` widens each
# alphabetic term (length >= 3) into an OR-group of naive variants while
# keeping every user token a quoted FTS5 string literal.


def test_expand_keyword_term_singular_gains_plural():
    assert expand_keyword_term("loop") == ("loop", "loops")
    assert expand_keyword_term("feedback") == ("feedback", "feedbacks")


def test_expand_keyword_term_plural_loses_trailing_s():
    assert expand_keyword_term("loops") == ("loops", "loop")


def test_expand_keyword_term_ies_and_y_swap_both_directions():
    assert expand_keyword_term("stories") == ("stories", "story")
    assert "stories" in expand_keyword_term("story")


def test_expand_keyword_term_es_endings_both_directions():
    assert "box" in expand_keyword_term("boxes")
    assert "boxes" in expand_keyword_term("box")


def test_expand_keyword_term_short_numeric_and_nonalpha_terms_pass_through():
    assert expand_keyword_term("ab") == ("ab",)
    assert expand_keyword_term("42") == ("42",)
    assert expand_keyword_term("foo-bar") == ("foo-bar",)
    assert expand_keyword_term('say"s') == ('say"s',)


def test_build_fts_match_query_is_an_and_of_or_groups():
    assert (
        build_fts_match_query("feedback loop")
        == '("feedback" OR "feedbacks") AND ("loop" OR "loops")'
    )


def test_build_fts_match_query_quotes_short_and_nonalpha_terms_verbatim():
    assert build_fts_match_query("at foo-bar 42") == '"at" AND "foo-bar" AND "42"'


@pytest.mark.parametrize(
    "hostile",
    [
        'operator "said',
        "NEAR(a b)",
        "loop) OR (x",
        '" OR 1=1 --',
        "content:loop",
        "*wildcard ^caret",
        "a AND b OR c NOT d",
        "[bracket {brace",
    ],
)
def test_build_fts_match_query_output_is_safe_against_a_real_fts5_table(hostile):
    """FTS5-hostile input must never raise an FTS5 query-syntax error."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE probe USING fts5(content)")
        conn.execute("INSERT INTO probe(content) VALUES ('feedback loops everywhere')")
        match = build_fts_match_query(hostile)
        conn.execute(
            "SELECT content FROM probe WHERE probe MATCH ?", (match,)
        ).fetchall()
    finally:
        conn.close()


def test_build_fts_match_query_keeps_user_supplied_or_literal_not_an_operator():
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE probe USING fts5(content)")
        conn.execute("INSERT INTO probe(content) VALUES ('feedback loops everywhere')")
        match = build_fts_match_query("feedback OR missingterm")
        rows = conn.execute(
            "SELECT content FROM probe WHERE probe MATCH ?", (match,)
        ).fetchall()
    finally:
        conn.close()
    # If "OR" leaked through as an operator this would match on "feedback"
    # alone; as a quoted literal the query demands the token "or" and the
    # absent "missingterm", so nothing matches.
    assert rows == []


@pytest.fixture
def real_notes_app(tmp_path):
    """Real notes seam (NotesScopeService -> NotesInteropService -> FTS DB).

    File-backed on purpose: NotesInteropService re-opens the DB by path per
    user, so an in-memory DB would hand it a blank schema. The custom
    per-user namespace is caller-owned and must exist before the service is
    constructed.
    """
    notes_db = CharactersRAGDB(tmp_path / "library_notes_fts.db", client_id="notes-fts")
    notes_user_dbs = tmp_path / "notes_user_dbs"
    notes_user_dbs.mkdir(mode=0o700)
    interop = NotesInteropService(
        base_db_directory=notes_user_dbs,
        api_client_id="library-notes-fts-test",
        global_db_to_use=notes_db,
    )
    plural_id = interop.add_note(
        "library-user", "Retro learnings", "We keep creating feedback loops."
    )
    singular_id = interop.add_note(
        "library-user", "Draft idea", "Sketch one feedback loop for onboarding."
    )
    app = SimpleNamespace(
        notes_scope_service=NotesScopeService(
            local_notes_service=interop,
            server_service=None,
        ),
        notes_user_id="library-user",
    )
    try:
        yield app, plural_id, singular_id
    finally:
        for db in interop._db_instances.values():
            db.close_connection()
        notes_db.close_connection()


# End-to-end UAT reproduction: a note containing "feedback loops." must be hit
# by the query "feedback loop" (and the singular note by the plural query).
# real_notes_app's add_note reads the config: bootstrap_profile, as above.
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["feedback loop", "feedback loops"])
async def test_notes_keyword_search_matches_plural_and_singular_variants(
    real_notes_app, query
):
    app, plural_id, singular_id = real_notes_app

    result = await LibraryLocalRagSearchService.from_app(app).search(
        query, ("notes",), "search", top_k=5
    )

    note_ids = {row["source_id"] for row in result["results"]}
    assert {plural_id, singular_id} <= note_ids


# The media and conversations seams get the same widening: a plural query hits
# singular content ("reports" -> "report") and vice versa ("unrelated detail"
# -> "unrelated details") in the shared punctuation-rich fixture text.
@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["reports", "unrelated detail"])
async def test_media_and_conversation_keyword_search_match_plural_singular_variants(
    real_fts_app, query
):
    app, media_id, conversation_id = real_fts_app

    result = await LibraryLocalRagSearchService.from_app(app).search(
        query,
        ("media", "conversations"),
        "search",
        top_k=5,
    )

    rows_by_type = {row["provenance"]["source_type"]: row for row in result["results"]}
    assert rows_by_type["media"]["source_id"] == media_id
    assert rows_by_type["conversation"]["source_id"] == conversation_id


@pytest.fixture
def real_prompts_app(tmp_path):
    """Real prompts seam (PromptScopeService -> LocalPromptService -> Prompts FTS DB)."""
    prompts_db = PromptsDatabase(
        tmp_path / "library_prompts_fts.db", client_id="prompts-fts"
    )
    prompt_id, _uuid, _message = prompts_db.add_prompt(
        name="Retro learnings",
        author="tester",
        details="",
        system_prompt="",
        user_prompt="We keep creating feedback loops.",
        keywords=None,
    )
    app = SimpleNamespace(
        prompt_scope_service=PromptScopeService(
            local_service=LocalPromptService(prompts_db),
            server_service=None,
        ),
    )
    try:
        yield app, prompt_id
    finally:
        prompts_db.close_connection()


# End-to-end UAT reproduction (task-185 pattern applied to prompts): a prompt
# whose user prompt contains "feedback loops." must be hit by the query
# "feedback loop" via the plural/singular expansion builder.
@pytest.mark.asyncio
async def test_prompts_keyword_search_matches_plural_variant(real_prompts_app):
    app, prompt_id = real_prompts_app

    result = await LibraryLocalRagSearchService.from_app(app).search(
        "feedback loop", ("prompts",), "search", top_k=5
    )

    rows = result["results"]
    assert len(rows) == 1
    assert rows[0]["provenance"]["source_type"] == "prompt"
    assert rows[0]["source_id"] == str(prompt_id)


# Deselecting the prompts source yields zero prompt rows even though the
# same query would otherwise match (mirrors (e), the media scope-filtering
# test above).
@pytest.mark.asyncio
async def test_prompts_deselected_yields_zero_prompt_rows(real_prompts_app):
    app, _prompt_id = real_prompts_app
    app.notes_scope_service = FakeNotesScopeService(rows=[])

    result = await LibraryLocalRagSearchService.from_app(app).search(
        "feedback loop", ("notes",), "search", top_k=5
    )

    assert not isinstance(result, LibraryRagSearchOutcome)
    assert all(
        row["provenance"]["source_type"] != "prompt" for row in result["results"]
    )


# --- task-249 AC #2: real-runtime semantic results with citations -----------
# Same pattern as Tests/RAG/test_ingestion_indexing.py: a real RAGService with
# the deterministic mock embedding backend, published as the process-wide
# shared service, queried end-to-end through run_library_rag_search.

from tldw_chatbook.Utils.optional_deps import (  # noqa: E402
    embeddings_rag_deps_installed as _deps_installed,
)

_DISTINCTIVE_CONTENT = (
    "The zanzibar quokka manifesto describes how quokkas organise snorkeling "
    "expeditions near flamingo lagoons. Zanzibar quokka snorkeling requires "
    "specialised flamingo-approved equipment and a manifesto committee."
)


def _make_real_rag_service():
    from tldw_chatbook.RAG_Search.simplified.config import RAGConfig
    from tldw_chatbook.RAG_Search.simplified.rag_service import RAGService

    cfg = RAGConfig()
    cfg.embedding.model = "mock"  # deterministic bag-of-words backend, offline
    cfg.embedding.device = "cpu"
    cfg.vector_store.type = "memory"
    cfg.vector_store.persist_directory = None
    cfg.chunking.chunk_size = 60
    cfg.chunking.chunk_overlap = 10
    cfg.search.enable_cache = False
    return RAGService(cfg)


# _make_real_rag_service's RAGConfig() reads the config: bootstrap_profile, as above.
@pytest.mark.bootstrap_profile
@pytest.mark.integration
@pytest.mark.skipif(not _deps_installed(), reason="embeddings_rag deps not installed")
class TestLibraryRagAnswerRealRuntime:
    @pytest.fixture(autouse=True)
    def _isolated_shared_service(self):
        from tldw_chatbook.RAG_Search import ingestion_indexing

        ingestion_indexing.reset_shared_rag_service()
        yield
        ingestion_indexing.reset_shared_rag_service()

    @pytest.mark.asyncio
    async def test_rag_answer_returns_semantic_rows_with_citations(self):
        """AC #1 + #2 end-to-end: an uninitialized app resolves the shared
        runtime lazily, and indexed content comes back as evidence rows whose
        citations survive normalization into LibraryRagResultRow."""
        from tldw_chatbook.RAG_Search import ingestion_indexing

        real_service = _make_real_rag_service()
        await real_service.index_batch_optimized(
            [
                {
                    "id": "media_9",
                    "content": _DISTINCTIVE_CONTENT,
                    "title": "Quokka Manifesto",
                    "metadata": {
                        "source_id": "9",
                        "title": "Quokka Manifesto",
                        "source_type": "media",
                    },
                }
            ],
            show_progress=False,
        )
        ingestion_indexing.set_shared_rag_service(real_service)

        app = SimpleNamespace()  # no _rag_service attribute at all
        app.library_rag_search_service = LibraryLocalRagSearchService.from_app(app)
        request = LibraryRagSearchRequest(
            query="zanzibar quokka snorkeling manifesto",
            source_types=("notes", "media", "conversations"),
            mode="rag",
            top_k=3,
            include_citations=True,
        )

        outcome = await run_library_rag_search(app, request)

        assert outcome.status == "ready"
        assert outcome.runtime_backend == "rag-semantic"
        assert app._rag_service is real_service
        row = outcome.results[0]
        assert row.source_id == "9"
        assert row.title == "Quokka Manifesto"
        assert row.provenance.get("source_type") == "media"
        assert row.score is not None
        # Citations must serialize all the way into the evidence row.
        assert row.citations, "semantic evidence row lost its citations"
        assert row.citation_labels[0] == "Quokka Manifesto"
        assert row.citations[0].source_id == "media_9"
        assert row.citations[0].chunk_id
        assert "1 citation" in row.citation_count_badge_label

    @pytest.mark.asyncio
    async def test_rag_answer_empty_real_store_reports_index_empty(self):
        """AC #4 against the real vector-store stats API: an available
        runtime over an empty store says so instead of a bare zero-results
        state."""
        from tldw_chatbook.RAG_Search import ingestion_indexing

        ingestion_indexing.set_shared_rag_service(_make_real_rag_service())

        app = SimpleNamespace()
        app.library_rag_search_service = LibraryLocalRagSearchService.from_app(app)
        request = LibraryRagSearchRequest(
            query="zanzibar quokka snorkeling manifesto",
            source_types=("notes", "media", "conversations"),
            mode="rag",
            top_k=3,
        )

        outcome = await run_library_rag_search(app, request)

        assert outcome.status == "empty"
        assert outcome.recovery_state is not None
        assert outcome.recovery_state.status_label == "Index empty"
        assert outcome.recovery_state.stable_selector == "library-rag-empty-state"


# --- TASK-3502 note-(a): the reranker's disclosure tags had ZERO UI
# consumers, so a Hybrid Full user with a dead credential saw normal-looking
# results. Before a consumer can be built, the tag has to actually REACH the
# panel -- this is the trace, end to end through the two normalization hops
# (`_semantic_row`, then `LibraryRagResultRow.from_result`). ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tag,detail",
    [
        ("reranking_degraded", "3/5 scorings failed"),
        ("reranking_skipped", "provider call failed (fake)"),
    ],
)
async def test_reranking_disclosure_tag_survives_into_the_panels_result_rows(
    tag, detail
):
    """`enhanced_rag_service_v2._tag_first_result` writes the tag into the
    FIRST engine result's `metadata`; `_semantic_row` copies the whole
    metadata block into the row's `provenance`, and
    `LibraryRagResultRow.from_result` copies that mapping wholesale -- so it
    arrives on the outcome the Search/RAG panel renders, unchanged and
    without any extra plumbing."""
    rag_service = FakeRagService(
        results=[
            {
                "id": "note-chunk",
                "score": 0.9,
                "document": "Note evidence.",
                "metadata": {
                    "title": "Note doc",
                    "source_id": "note-1",
                    "source_type": "note",
                    tag: detail,
                },
            },
            {
                "id": "note-chunk-2",
                "score": 0.5,
                "document": "More note evidence.",
                "metadata": {
                    "title": "Note doc 2",
                    "source_id": "note-2",
                    "source_type": "note",
                },
            },
        ]
    )
    app = SimpleNamespace(_rag_service=rag_service)
    service = LibraryLocalRagSearchService.from_app(app)

    outcome = await run_library_rag_search(
        SimpleNamespace(library_rag_search_service=service),
        LibraryRagSearchRequest(
            query="credential", source_types=("notes",), mode="rag", top_k=5
        ),
    )

    assert outcome.status == "ready"
    assert outcome.results[0].provenance[tag] == detail
    # ...and only on the row the engine tagged.
    assert tag not in outcome.results[1].provenance


@pytest.mark.asyncio
async def test_real_keyword_prompt_receives_eligible_source_text(real_fts_app):
    from tldw_chatbook.Library.library_rag_answer_service import (
        generate_library_rag_answer,
    )

    app, media_id, conversation_id = real_fts_app
    service = LibraryLocalRagSearchService.from_app(app)
    result = await service.search(
        "foo-bar", source_types=("media", "conversations"), mode="search", top_k=5
    )
    assert {row["source_id"] for row in result["results"]} == {
        media_id,
        conversation_id,
    }
    requests = []

    def recording_provider(**kwargs):
        requests.append(kwargs["messages_payload"][0]["content"])
        return "The gateway recovered [S1]."

    answer = await generate_library_rag_answer(
        query="foo-bar",
        results=result["results"],
        coverage_note="",
        provider="local-llm",
        chat=recording_provider,
    )
    assert len(requests) == 1 and requests[0].count("foo-bar gateway recovered") == 2
    assert {ref.source_id for ref in answer.evidence_bundle.available_references()} == {
        media_id,
        conversation_id,
    }
    title_only = await service.search(
        "Punctuation", source_types=("media",), mode="search", top_k=5
    )
    assert title_only["results"]
    requests.clear()
    await generate_library_rag_answer(
        query="Punctuation",
        results=title_only["results"],
        coverage_note="",
        provider="local-llm",
        chat=recording_provider,
    )
    assert not requests


@pytest.mark.asyncio
async def test_keyword_media_avoids_saved_state_lookups_at_multiple_page_sizes(
    tmp_path, monkeypatch
):
    media_db = MediaDatabase(tmp_path / "keyword.db", client_id="keyword-test")
    local = LocalMediaReadingService(media_db)
    app = SimpleNamespace(
        media_reading_scope_service=MediaReadingScopeService(local, None)
    )
    service = LibraryLocalRagSearchService.from_app(app)
    try:
        for n in range(50):
            media_db.add_media_with_keywords(
                title=f"Report {n}",
                media_type="document",
                content=f"Common lotus finding {n}.",
                url=f"https://example.test/{n}",
            )
        original = local.search_media
        counts = []

        def traced(*args, **kwargs):
            statements = []
            conn = media_db.get_connection()
            conn.set_trace_callback(statements.append)
            try:
                return original(*args, **kwargs)
            finally:
                conn.set_trace_callback(None)
                counts.append(
                    sum(
                        "FROM MEDIAREADITLATERSTATE" in " ".join(q.upper().split())
                        for q in statements
                    )
                )

        monkeypatch.setattr(local, "search_media", traced)
        for size in (5, 20, 50):
            response = await service.search(
                "lotus", source_types=("media",), mode="search", top_k=size
            )
            assert len(response["results"]) == size
            assert all(
                "lotus finding" in item["snippet"] for item in response["results"]
            )
        assert counts == [0, 0, 0]
        selected = await app.media_reading_scope_service.search_media(
            mode="local",
            query="lotus",
            limit=50,
            id_allowlist=["2"],
            fts_match_query='"lotus"',
            rag_evidence=True,
        )
        assert [row["source_id"] for row in selected["items"]] == ["2"]
        assert "lotus finding 1" in selected["items"][0]["matched_excerpt"]
    finally:
        media_db.close_connection()


@pytest.mark.asyncio
async def test_keyword_pipeline_e2e_and_blank_excerpt_evidence_downgrade(real_fts_app):
    from tldw_chatbook.Library.library_rag_answer_service import (
        generate_library_rag_answer,
    )
    from tldw_chatbook.Library.library_rag_state import LibraryRagResultRow
    from tldw_chatbook.UI.Views.RAGSearch.search_handoff import (
        build_library_rag_evidence_bundle,
    )

    app, media_id, conversation_id = real_fts_app
    service = LibraryLocalRagSearchService.from_app(app)
    outcome = await run_library_rag_search(
        SimpleNamespace(library_rag_search_service=service),
        LibraryRagSearchRequest(
            query="foo-bar",
            source_types=("media", "conversations"),
            mode="search",
            top_k=5,
        ),
    )
    assert outcome.status == "ready"
    requests = []

    def recording_provider(**kwargs):
        requests.append(kwargs["messages_payload"][0]["content"])
        return "Grounded [S1]."

    answer = await generate_library_rag_answer(
        query="foo-bar",
        results=outcome.results,
        coverage_note="",
        provider="local-llm",
        chat=recording_provider,
    )
    assert len(requests) == 1
    assert {ref.source_id for ref in answer.evidence_bundle.available_references()} == {
        media_id,
        conversation_id,
    }

    # Control-char / whitespace-only text must never survive sanitization as
    # available evidence under the "No snippet available." fallback.
    row = LibraryRagResultRow.from_result(
        {
            "source_id": "m-empty",
            "title": "Blank Excerpt",
            "snippet": "\x00 \t \n",
            "provenance": {"source_type": "media", "evidence_status": "AVAILABLE"},
        }
    )
    assert row.snippet == "No snippet available."
    assert row.provenance["evidence_status"] == "missing"

    bundle = build_library_rag_evidence_bundle(
        query="foo-bar",
        results=[
            row,
            {
                "source_id": "m-raw-empty",
                "title": "Raw Empty",
                "snippet": "   ",
                "provenance": {"source_type": "media", "evidence_status": "AVAILABLE"},
            },
        ],
    )
    assert bundle.available_references() == ()
    assert all(ref.status == "missing" for ref in bundle.references)
    assert all(ref.metadata.get("evidence_status") == "missing" for ref in bundle.references)


@pytest.mark.asyncio
async def test_keyword_media_rag_evidence_validation_and_bounded_snippet_sql(
    tmp_path, monkeypatch
):
    media_db = MediaDatabase(tmp_path / "bounded.db", client_id="bounded-test")
    local = LocalMediaReadingService(media_db)
    scope = MediaReadingScopeService(local, None)
    try:
        for n in range(6):
            media_db.add_media_with_keywords(
                title=f"Doc {n}",
                media_type="document",
                content=f"Orchid signal entry {n}.",
                url=f"https://example.test/orchid/{n}",
            )
        with pytest.raises(ValueError, match="library_summary"):
            await scope.search_media(
                mode="local",
                query="orchid",
                library_summary=True,
                rag_evidence=True,
                fts_match_query='"orchid"',
            )
        with pytest.raises(ValueError, match="local FTS match query"):
            await scope.search_media(
                mode="local",
                query="   ",
                rag_evidence=True,
                fts_match_query='"orchid"',
            )
        with pytest.raises(ValueError, match="local FTS match query"):
            await scope.search_media(
                mode="local",
                query="orchid",
                rag_evidence=True,
                fts_match_query="   ",
            )

        statements: list[str] = []
        original = local.search_media

        def traced(*args, **kwargs):
            conn = media_db.get_connection()
            conn.set_trace_callback(statements.append)
            try:
                return original(*args, **kwargs)
            finally:
                conn.set_trace_callback(None)

        monkeypatch.setattr(local, "search_media", traced)
        payload = await scope.search_media(
            mode="local",
            query="orchid",
            limit=2,
            rag_evidence=True,
            fts_match_query='  "orchid"  ',
        )

        assert len(payload["items"]) == 2
        assert all("Orchid signal entry" in item["matched_excerpt"] for item in payload["items"])
        snippet_sql = [s for s in statements if "snippet(media_fts" in s]
        assert len(snippet_sql) == 1
        assert "FROM (SELECT" in snippet_sql[0]
        assert "LIMIT 2 OFFSET 0) AS hits" in snippet_sql[0]
    finally:
        media_db.close_connection()
