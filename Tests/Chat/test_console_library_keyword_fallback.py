"""Console automatic search falls back to keyword search without the extras (TASK-34100.35).

Without the optional ``embeddings_rag`` extras, every Automatic Console send on
the default Hybrid Basic profile paused at "Not sent: Library search failed":
the send's ``prewarm`` answered False (no runtime can build), and the search
service's ``rag`` mode returned a blocked outcome behind it. The Library's own
keyword (FTS5) seams work on every install, so the Console now opts into a
keyword fallback: only when the runtime resolved to None AND the extras are
missing, and only for the Console's automatic search (the first send and the
Retry of an Automatic turn). The turn's durable record says keyword ran, and
its outcome line names it.

These tests run the real ``LibraryLocalRagSearchService`` over the real profile
manager (a temporary profiles dir, the real builtins). Only the notes seam and
the shared-runtime factory are replaced, the factory by one that records each
build. The controller tests drive the real controller; the Retry test runs
over a real ChaChaNotes database.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_automatic_library_preparation import (
    ConsoleChatStore as _AutomaticStore,
    _PolicyCoordinator,
    _StreamingFence,
    _controller_for_preparation,
    _preparation,
)
from Tests.Library.test_library_local_rag_search_service import FakeNotesScopeService
from Tests.Library.test_library_rag_plain_profile_without_runtime import (
    _BuiltRuntime,
    _recording_factory,
)
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleDispatchSettlementError
from tldw_chatbook.Chat.console_library_policy import ConsoleAutoRetrieve
from tldw_chatbook.Chat.console_library_search import run_bounded_library_search
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState
from tldw_chatbook.Chat.library_preparation import (
    LIBRARY_PREPARATION_EVENT_KIND,
    LibraryPreparationValidationError,
    decode_library_preparation_event,
    encode_library_preparation_event,
    library_preparation_event_for_outcome,
    project_library_preparation,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Library import library_local_rag_search_service as service_module
from tldw_chatbook.Library.library_local_rag_search_service import (
    LibraryLocalRagSearchService,
)
from tldw_chatbook.Library.library_rag_service import (
    LibraryRagSearchOutcome,
    LibraryRagSearchRequest,
)
from tldw_chatbook.UI.Console_Modules.library_activity import library_outcome_copy

#: The builtin profiles are real `RAGConfig`s, whose defaults read the user
#: config through the config-participant admission; the per-test sandbox
#: redirect fails that closed (`raw_source_selection_changed`).
pytestmark = pytest.mark.bootstrap_profile

#: The fallback's disclosure, spelled out so this file pins the copy.
_FALLBACK_NOTE = "Profile 'Hybrid Basic': keyword search (RAG extras not installed)"
_ROUTE_NOTES_KEY = "retrieval_route_notes"
#: Every word of the prompt is in the note (the Library's FTS query is an AND).
_QUERY = "lighthouse code word"
_NOTE = {
    "id": "note-1",
    "title": "Lighthouse",
    "content": "The lighthouse code word is TANGERINE-47.",
}


@pytest.fixture
def active_profile(tmp_path, monkeypatch):
    """Point the active-profile pointer at a builtin, over a temp profiles dir.

    The same fixture as test_library_rag_plain_profile_without_runtime.py's.

    Returns:
        A one-argument function that sets the active profile id.
    """
    from tldw_chatbook.RAG_Search.config_profiles import ConfigProfileManager
    import tldw_chatbook.RAG_Search.simplified.active_config as active_config

    manager = ConfigProfileManager(profiles_dir=tmp_path / "profiles")
    state = {"active": "hybrid_basic"}
    monkeypatch.setattr(active_config, "_manager", lambda: manager)
    monkeypatch.setattr(active_config, "_active_profile_id", lambda: state["active"])
    monkeypatch.delenv("RAG_SEARCH_MODE", raising=False)

    def choose(profile_id: str) -> None:
        state["active"] = profile_id

    return choose


def _extras(monkeypatch, installed: bool) -> None:
    monkeypatch.setattr(
        service_module, "embeddings_rag_deps_installed", lambda: installed
    )


def _library(rows=(_NOTE,)) -> tuple[LibraryLocalRagSearchService, FakeNotesScopeService]:
    notes = FakeNotesScopeService(rows=[dict(row) for row in rows])
    return LibraryLocalRagSearchService.from_app(SimpleNamespace(notes_scope_service=notes)), notes


def _route_notes(result) -> tuple[str, ...]:
    diagnostics = (
        result.diagnostics
        if isinstance(result, LibraryRagSearchOutcome)
        else (result.get("diagnostics") or {})
    )
    return tuple(diagnostics.get(_ROUTE_NOTES_KEY, ()))


# -- AC#1: the service falls back for an opted-in caller ----------------------


@pytest.mark.asyncio
async def test_without_the_extras_an_opted_in_search_runs_by_keyword(
    monkeypatch, active_profile
):
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    builds = _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, notes = _library()

    assert await service.prewarm(keyword_fallback=True) is True
    result = await service.search(
        _QUERY, ("notes",), "rag", top_k=5, keyword_fallback=True
    )

    assert builds == []
    assert notes.calls, "the fallback must run the four-seam keyword search"
    assert not isinstance(result, LibraryRagSearchOutcome), result
    assert result["runtime_backend"] == "local-fts"
    assert [row["source_id"] for row in result["results"]] == ["note-1"]
    assert _FALLBACK_NOTE in _route_notes(result)
    assert result["diagnostics"]["keyword_fallback"] is True


@pytest.mark.asyncio
async def test_without_the_opt_in_rag_mode_stays_blocked(monkeypatch, active_profile):
    """The Library screen's RAG mode, the agent tool and Scheduling never opt in."""
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, notes = _library()

    assert await service.prewarm() is False
    result = await service.search(_QUERY, ("notes",), "rag", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert result.recovery_state.status_label == "RAG unavailable"
    assert not notes.calls


# -- Code review item 3: the fallback over a real notes seam ------------------

_REAL_NOTES_USER = "task34100-35-keyword-user"
_REAL_NOTES_CLIENT = "task34100-35-keyword-client"


@pytest.fixture
def real_notes_library(tmp_path):
    """The search service over a REAL notes seam, seeded with two notes.

    ``NotesScopeService`` over ``NotesInteropService`` over a real ChaChaNotes
    database, wired the way the app wires it (the same shape as
    test_library_keyword_and_then_prefix.py's ``seams``). The other tests here
    use ``FakeNotesScopeService``, which returns its rows whatever the query,
    so they cannot show that the fallback's query reaches FTS5 and decides
    what comes back. The second note shares no word with the query: a seam
    that ignored the query would return it too.

    Yields:
        ``(service, lighthouse_note_id)``.
    """
    from tldw_chatbook.Notes.Notes_Library import NotesInteropService
    from tldw_chatbook.Notes.notes_scope_service import NotesScopeService

    notes_dir = tmp_path / "keyword_notes"
    notes_dir.mkdir(mode=0o700, parents=True)
    db = CharactersRAGDB(
        tmp_path / "keyword_chachanotes.db", client_id=_REAL_NOTES_CLIENT
    )
    interop = NotesInteropService(
        base_db_directory=notes_dir,
        api_client_id=_REAL_NOTES_CLIENT,
        global_db_to_use=db,
    )
    lighthouse = interop.add_note(
        _REAL_NOTES_USER,
        "Lighthouse code word",
        "The lighthouse code word is TANGERINE-47.",
    )
    harbor = interop.add_note(
        _REAL_NOTES_USER,
        "Harbor gate",
        "The harbor gate passphrase is MARIGOLD-93.",
    )
    assert lighthouse and harbor, "seeding the real notes database failed"
    app = SimpleNamespace(
        notes_scope_service=NotesScopeService(
            local_notes_service=interop, server_service=None
        ),
        notes_user_id=_REAL_NOTES_USER,
    )
    try:
        yield LibraryLocalRagSearchService.from_app(app), str(lighthouse)
    finally:
        for other in interop._db_instances.values():
            if other is not db:
                other.close_connection()
        db.close_connection()


@pytest.mark.asyncio
async def test_the_fallback_finds_a_real_note_through_real_fts5(
    monkeypatch, active_profile, real_notes_library
):
    """An opted-in rag search without the extras runs the real notes seam's
    FTS5 query and returns only the note that matches it, marked as the
    fallback."""
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    builds = _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, lighthouse_id = real_notes_library

    assert await service.prewarm(keyword_fallback=True) is True
    result = await service.search(
        _QUERY, ("notes",), "rag", top_k=5, keyword_fallback=True
    )

    assert builds == []
    assert not isinstance(result, LibraryRagSearchOutcome), result
    assert result["runtime_backend"] == "local-fts"
    rows = result["results"]
    assert [row["source_id"] for row in rows] == [lighthouse_id]
    assert "TANGERINE-47" in json.dumps(rows)
    assert "MARIGOLD-93" not in json.dumps(rows)
    assert _FALLBACK_NOTE in _route_notes(result)
    assert result["diagnostics"]["keyword_fallback"] is True


@pytest.mark.asyncio
async def test_without_the_opt_in_the_real_notes_seam_stays_blocked(
    monkeypatch, active_profile, real_notes_library
):
    """The negative control for the test above: the same service, notes and
    query without ``keyword_fallback`` keep today's blocked outcome."""
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, _lighthouse_id = real_notes_library

    assert await service.prewarm() is False
    result = await service.search(_QUERY, ("notes",), "rag", top_k=5)

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert result.recovery_state.status_label == "RAG unavailable"
    assert not result.results


#: A longer body, so the matched passage is visibly an excerpt of it.
_FACT_BODY = (
    "Shift handover, week 49. The boiler was serviced on Tuesday. "
    "The lighthouse code word is TANGERINE-47. Keep it off the radio."
)


@pytest.fixture
def real_media_and_conversations(tmp_path):
    """A real media seam and a real conversations database (rebase onto dev 2fc70869d4).

    The media seam is ``MediaReadingScopeService`` over
    ``LocalMediaReadingService`` over a real ``MediaDatabase``, as
    Tests/Library/test_library_local_rag_search_service.py's ``real_fts_app``
    builds it. Each store holds the fact inside a longer body, plus one row
    that shares no word with the query.

    Yields:
        ``(service, media_id, conversation_id)``.
    """
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Media.local_media_reading_service import (
        LocalMediaReadingService,
    )
    from tldw_chatbook.Media.media_reading_scope_service import (
        MediaReadingScopeService,
    )

    media_db = MediaDatabase(tmp_path / "keyword_media.db", client_id="g13-media")
    media_id, _uuid, _message = media_db.add_media_with_keywords(
        title="Handover notes", media_type="document", content=_FACT_BODY
    )
    media_db.add_media_with_keywords(
        title="Harbor",
        media_type="document",
        content="The harbor gate passphrase is MARIGOLD-93.",
    )
    conversations = CharactersRAGDB(":memory:", client_id="g13-conversations")
    conversation_id = conversations.add_conversation({"title": "Handover chat"})
    conversations.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "assistant",
            "content": _FACT_BODY,
            "timestamp": "2026-01-01T00:00:00Z",
        }
    )
    app = SimpleNamespace(
        media_reading_scope_service=MediaReadingScopeService(
            LocalMediaReadingService(media_db), None
        ),
        chachanotes_db=conversations,
    )
    try:
        yield LibraryLocalRagSearchService.from_app(app), str(media_id), conversation_id
    finally:
        media_db.close_connection()
        conversations.close_connection()


@pytest.mark.asyncio
async def test_the_fallback_sends_matched_excerpts_that_pass_the_evidence_checks(
    monkeypatch, active_profile, real_media_and_conversations
):
    """Rebase onto dev 2fc70869d4. Since PR #3890 (e3ecc7cd31) a media or
    conversation keyword row carries the passage that matched, not "Matched
    media · <type>". Since 04f190fc64 the media seam validates its
    ``rag_evidence`` call (local mode, a non-blank query and FTS expression),
    and a row with a blank passage is downgraded to missing evidence. A
    rejected call would not fail the turn: ``_search_media`` reports the seam
    FAILED and the other seams' rows still go out. So the fallback runs here
    over the real media seam and a real conversations database. Both seams
    must answer, each row's snippet must be the matched passage, and the
    Console's evidence bundle must keep both rows as available evidence."""
    from tldw_chatbook.Library.library_rag_service import _outcome_from_service_result
    from tldw_chatbook.UI.Views.RAGSearch.search_handoff import (
        build_library_rag_evidence_bundle,
    )

    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    builds = _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, media_id, conversation_id = real_media_and_conversations

    assert await service.prewarm(keyword_fallback=True) is True
    raw = await service.search(
        _QUERY, ("media", "conversations"), "rag", top_k=5, keyword_fallback=True
    )

    assert builds == []
    assert not isinstance(raw, LibraryRagSearchOutcome), raw
    assert raw["diagnostics"]["keyword_fallback"] is True
    assert "keyword_seams" not in raw["diagnostics"], raw["diagnostics"]
    assert _FALLBACK_NOTE in _route_notes(raw)
    rows = {row["provenance"]["source_type"]: row for row in raw["results"]}
    assert set(rows) == {"media", "conversation"}
    assert rows["media"]["source_id"] == media_id
    assert rows["conversation"]["source_id"] == str(conversation_id)
    for row in rows.values():
        assert "TANGERINE-47" in row["snippet"]
        assert not row["snippet"].startswith("Matched ")
        assert row["provenance"]["evidence_status"] == "available"
    assert "MARIGOLD-93" not in json.dumps(raw["results"])

    outcome = _outcome_from_service_result(raw)
    bundle = build_library_rag_evidence_bundle(outcome.results, query=_QUERY)
    available = bundle.available_references()
    assert {ref.source_id for ref in available} == {media_id, str(conversation_id)}
    assert all("TANGERINE-47" in ref.snippet for ref in available)


def test_only_the_console_automatic_search_opts_into_the_fallback():
    """Review r1 g13-ev-3: the Console-only rule rests on the off default AND on
    no other caller passing the option. A Library screen, agent tool or
    Scheduling caller that opted in would fall back silently, with nothing to
    catch it. This census lists every place the option is passed by keyword,
    and every exact "keyword_fallback" string literal (a mapping key, a
    subscript, a getattr name); a new one must be a deliberate edit here."""
    import ast
    from pathlib import Path

    root = Path(service_module.__file__).resolve().parents[1]
    found: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "keyword_fallback" not in source:
            continue
        where = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg == "keyword_fallback":
                        value = ast.unparse(keyword.value)
                        found.add((where, f"keyword_fallback={value}"))
            elif isinstance(node, ast.Constant) and node.value == "keyword_fallback":
                found.add((where, "string literal"))

    assert found == {
        # `automatic_search_outcome`: the first send and the Retry.
        ("Chat/console_library_search.py", "keyword_fallback=True"),
        # `run_bounded_library_search` forwards its own (default-off) argument
        # as `{"keyword_fallback": True}` to a service that declares it.
        ("Chat/console_library_search.py", "string literal"),
        # `search` hands its argument on to `_search_rag`.
        (
            "Library/library_local_rag_search_service.py",
            "keyword_fallback=keyword_fallback",
        ),
        # LIBRARY_RAG_KEYWORD_FALLBACK_KEY: the result's diagnostic, which
        # records that the fallback ran; not the option.
        ("Library/library_rag_state.py", "string literal"),
    }


# -- AC#2: never while a runtime exists or the extras are installed -----------


@pytest.mark.asyncio
async def test_with_the_extras_an_opted_in_search_runs_the_profile_not_keyword(
    monkeypatch, active_profile
):
    active_profile("hybrid_basic")
    _extras(monkeypatch, True)
    runtime = _BuiltRuntime("hybrid", "Hybrid Basic")
    builds = _recording_factory(monkeypatch, runtime)
    service, notes = _library()

    assert await service.prewarm(keyword_fallback=True) is True
    result = await service.search(
        _QUERY, ("notes",), "rag", top_k=5, keyword_fallback=True
    )

    assert builds == ["build"]
    assert runtime.searches == [_QUERY]
    assert not notes.calls, "a hybrid profile with the extras runs the engine"
    assert _FALLBACK_NOTE not in _route_notes(result)
    diagnostics = (
        result.diagnostics
        if isinstance(result, LibraryRagSearchOutcome)
        else result.get("diagnostics") or {}
    )
    assert "keyword_fallback" not in diagnostics


@pytest.mark.asyncio
async def test_a_failed_build_with_the_extras_is_not_covered_by_the_fallback(
    monkeypatch, active_profile
):
    """Extras installed but the runtime did not build: retrying may fix it, so
    the send keeps pausing as before rather than quietly searching by keyword."""
    active_profile("hybrid_basic")
    _extras(monkeypatch, True)
    monkeypatch.setattr(service_module, "get_shared_rag_service", lambda: None)
    service, notes = _library()

    assert await service.prewarm(keyword_fallback=True) is False
    result = await service.search(
        _QUERY, ("notes",), "rag", top_k=5, keyword_fallback=True
    )

    assert isinstance(result, LibraryRagSearchOutcome)
    assert result.status == "blocked"
    assert not notes.calls


@pytest.mark.asyncio
async def test_an_injected_runtime_wins_and_the_extras_are_never_probed(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the extras probe runs only after no runtime resolved")

    monkeypatch.setattr(service_module, "embeddings_rag_deps_installed", forbidden)
    monkeypatch.setattr(service_module, "get_shared_rag_service", forbidden)
    runtime = _BuiltRuntime("hybrid", "Hybrid Basic")
    notes = FakeNotesScopeService(rows=[dict(_NOTE)])
    service = LibraryLocalRagSearchService.from_app(
        SimpleNamespace(_rag_service=runtime, notes_scope_service=notes)
    )

    assert await service.prewarm(keyword_fallback=True) is True
    result = await service.search(
        _QUERY, ("notes",), "rag", top_k=5, keyword_fallback=True
    )

    assert runtime.searches == [_QUERY]
    assert _FALLBACK_NOTE not in _route_notes(result)


# -- AC#1: the Console seam opts in, and only a service that accepts it -------


class _Recorder:
    """A Library backend that records the exact options each call received."""

    def __init__(self) -> None:
        self.prewarms: list[dict[str, object]] = []
        self.searches: list[dict[str, object]] = []

    async def prewarm(self, **kwargs):
        self.prewarms.append(kwargs)
        return True

    async def search(self, query, source_types, mode, **kwargs):
        self.searches.append(kwargs)
        return {"results": []}


class _OptingRecorder(_Recorder):
    accepts_keyword_fallback = True


def _request() -> LibraryRagSearchRequest:
    return LibraryRagSearchRequest(query=_QUERY, source_types=("notes",), top_k=3)


@pytest.mark.asyncio
async def test_the_console_seam_passes_the_opt_in_only_to_a_service_that_accepts_it():
    opting, plain = _OptingRecorder(), _Recorder()

    await run_bounded_library_search(
        opting, _request(), search_budget=5, keyword_fallback=True
    )
    await run_bounded_library_search(
        plain, _request(), search_budget=5, keyword_fallback=True
    )
    await run_bounded_library_search(opting, _request(), search_budget=5)

    assert opting.prewarms == [{"keyword_fallback": True}, {}]
    assert opting.searches[0] == {
        "top_k": 3,
        "include_citations": True,
        "keyword_fallback": True,
    }
    assert opting.searches[1] == {"top_k": 3, "include_citations": True}
    # A backend that never declared the option keeps its exact call shape.
    assert plain.prewarms == [{}]
    assert plain.searches == [{"top_k": 3, "include_citations": True}]


# -- AC#1: the first Automatic send -------------------------------------------


@pytest.mark.asyncio
async def test_a_first_automatic_send_without_the_extras_sends_keyword_evidence(
    monkeypatch, active_profile
):
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    builds = _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, _notes = _library()
    controller, store = _controller_for_preparation(_preparation(draft=_QUERY), service)

    outcome = await controller.prepare_library_for_turn("preparation-1")

    assert outcome.error_code is None, outcome.error_code
    assert outcome.state is ConsoleTurnPreparationState.READY
    assert builds == []
    assert len(outcome.evidence_bundle.references) == 1
    event = outcome.contribution.event
    assert (event.outcome, event.result_count) == ("evidence_sent", 1)
    assert event.search_kind == "keyword"
    payload = json.loads(encode_library_preparation_event(event))
    assert payload["search_kind"] == "keyword"
    assert store.preparation_for_session("session-1").pause_kind is None


@pytest.mark.asyncio
async def test_a_keyword_send_that_matches_nothing_still_says_keyword(
    monkeypatch, active_profile
):
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, _notes = _library(rows=())
    controller, _store = _controller_for_preparation(_preparation(draft=_QUERY), service)

    outcome = await controller.prepare_library_for_turn("preparation-1")

    assert outcome.state is ConsoleTurnPreparationState.READY
    assert outcome.evidence_bundle is None
    event = outcome.contribution.event
    assert (event.outcome, event.search_kind) == ("zero_matches", "keyword")


@pytest.mark.asyncio
async def test_with_the_extras_a_first_send_record_keeps_its_v1_bytes(
    monkeypatch, active_profile
):
    """AC#2 control: a semantic-capable install writes no search kind."""
    active_profile("hybrid_basic")
    _extras(monkeypatch, True)
    runtime = _BuiltRuntime("hybrid", "Hybrid Basic")
    _recording_factory(monkeypatch, runtime)
    service, notes = _library()
    controller, _store = _controller_for_preparation(_preparation(draft=_QUERY), service)

    outcome = await controller.prepare_library_for_turn("preparation-1")

    assert outcome.state is ConsoleTurnPreparationState.READY
    assert runtime.searches == [_QUERY] and not notes.calls
    event = outcome.contribution.event
    assert event.search_kind is None
    assert "search_kind" not in json.loads(encode_library_preparation_event(event))


# -- AC#1: the durable record and its line -------------------------------------


def _event(outcome="evidence_sent", count=2, **extra):
    return library_preparation_event_for_outcome(
        outcome,
        attempt_id="attempt-1",
        result_count=count,
        source_types=("notes", "media"),
        **extra,
    )


def test_a_record_without_a_search_kind_keeps_its_exact_v1_bytes():
    assert encode_library_preparation_event(_event()) == (
        '{"version":1,"outcome":"evidence_sent","attempt_id":"attempt-1",'
        '"result_count":2,"source_types":["notes","media"]}'
    )


@pytest.mark.parametrize("outcome,count", [("evidence_sent", 2), ("zero_matches", 0)])
def test_a_keyword_record_round_trips(outcome, count):
    event = _event(outcome, count, search_kind="keyword")
    encoded = encode_library_preparation_event(event)

    assert encoded.endswith(',"search_kind":"keyword"}')
    assert decode_library_preparation_event(encoded) == event


@pytest.mark.parametrize(
    "payload",
    [
        # Only the one known kind, and only as a string.
        '"search_kind":"semantic"',
        '"search_kind":null',
        '"search_kind":1',
        '"search_kind":""',
    ],
)
def test_the_decoder_accepts_the_key_only_with_a_valid_value(payload):
    encoded = (
        '{"version":1,"outcome":"evidence_sent","attempt_id":"attempt-1",'
        f'"result_count":2,"source_types":["notes"],{payload}}}'
    )

    with pytest.raises(LibraryPreparationValidationError):
        decode_library_preparation_event(encoded)


def test_a_bypassed_record_cannot_claim_a_search_kind():
    """A bypassed send did not search; nothing ran by keyword."""
    with pytest.raises(LibraryPreparationValidationError):
        _event("bypassed", 0, search_kind="keyword")
    with pytest.raises(LibraryPreparationValidationError):
        decode_library_preparation_event(
            '{"version":1,"outcome":"bypassed","attempt_id":"attempt-1",'
            '"result_count":0,"source_types":[],"search_kind":"keyword"}'
        )


def test_the_projection_and_the_line_carry_the_keyword_mark():
    def row(event, turn_id):
        return {
            "event_kind": LIBRARY_PREPARATION_EVENT_KIND,
            "turn_id": turn_id,
            "message_id": turn_id,
            "seq": 1,
            "payload_json": encode_library_preparation_event(event),
        }

    views = project_library_preparation(
        [
            row(_event("evidence_sent", 2, search_kind="keyword"), "turn-1"),
            row(_event("zero_matches", 0, search_kind="keyword"), "turn-2"),
            row(_event("evidence_sent", 1), "turn-3"),
        ],
        ["turn-1", "turn-2", "turn-3"],
    )

    assert [view.search_kind for view in views] == ["keyword", "keyword", None]
    assert [library_outcome_copy(view) for view in views] == [
        "Library: 2 sources sent · keyword search",
        "Library: 0 matches · sent without Library evidence · keyword search",
        "Library: 1 source sent",
    ]


# -- AC#1: the Retry of an Automatic turn keeps the mark -----------------------


def _keyword_records(db: CharactersRAGDB, conversation_id: str) -> list:
    return [
        decode_library_preparation_event(row.payload_json)
        for row in db.get_trajectory_rows(conversation_id)
        if row.event_kind == LIBRARY_PREPARATION_EVENT_KIND
    ]


@pytest.mark.asyncio
async def test_a_retry_of_a_keyword_turn_searches_by_keyword_and_keeps_the_mark(
    tmp_path, monkeypatch, active_profile, owned_console_databases
):
    """Owner decision 2026-11-29 (ADR-079): a Retry of an Automatic turn searches
    again. Its replaced record must still say keyword ran.

    The provider gateway is a stand-in that honours the real gateway's contract
    (await ``before_provider_dispatch``, then call the run's
    ``provider_dispatch_callback``); the Retry's record is written only on that
    callback, so a real gateway that stopped calling it would not turn this
    red. The real gateway was exercised in the live Retry run (task notes,
    evidence g13v6-retry/06; review r1 g13-ev-2)."""
    active_profile("hybrid_basic")
    _extras(monkeypatch, False)
    builds = _recording_factory(monkeypatch, _BuiltRuntime("hybrid", "Hybrid Basic"))
    service, notes = _library()
    db = CharactersRAGDB(tmp_path / "keyword-retry.sqlite", "task34100-35")
    store = _AutomaticStore(persistence=ChatPersistenceService(db))
    store.library_policy_coordinator = _PolicyCoordinator(ConsoleAutoRetrieve.AUTOMATIC)
    session = store.create_session(session_id="session-1")
    requests: list[str] = []
    failures = [ConsoleDispatchSettlementError("settlement failed")]

    async def deliver(_resolution, messages, **kwargs):
        # As the real gateway does: await `before_provider_dispatch` at provider
        # entry, then report the admitted call on the run's signals
        # (`_note_provider_dispatch`); the Retry's record is written then.
        if (enter := kwargs.get("before_provider_dispatch")) is not None:
            await enter()
        run = getattr(kwargs.get("signals"), "_aggregate", kwargs.get("signals"))
        if (report := getattr(run, "provider_dispatch_callback", None)) is not None:
            report()
        # The report schedules the record write with `call_soon_threadsafe`; a
        # real provider call turns the loop (network I/O) before it answers.
        await asyncio.sleep(0)
        requests.append(json.dumps(messages))
        if failures:
            raise failures.pop()
        yield "ok"

    gateway = _StreamingFence()
    gateway.stream_chat = deliver
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        agent_runtime_enabled=False,
    )
    bind_app(controller, SimpleNamespace(library_rag_search_service=service))
    owned_console_databases(db, controller)

    with contextlib.suppress(ConsoleDispatchSettlementError):
        await controller.submit_draft(_QUERY, session_id=session.id)
    conversation_id = session.persisted_conversation_id
    first = _keyword_records(db, conversation_id)
    notes.rows.append(
        {"id": "note-2", "title": "Lighthouse two", "content": "lighthouse code word"}
    )

    result = await controller.retry_dispatch_recovery(session.id)

    assert result.accepted, result.visible_copy
    assert builds == []
    assert len(notes.calls) == 2, "the Retry searched the Library again"
    assert "TANGERINE-47" in requests[1]
    assert [(e.outcome, e.result_count, e.search_kind) for e in first] == [
        ("evidence_sent", 1, "keyword")
    ]
    replaced = _keyword_records(db, conversation_id)
    assert [(e.outcome, e.result_count, e.search_kind) for e in replaced] == [
        ("evidence_sent", 2, "keyword")
    ]
    assert replaced[0].attempt_id != first[0].attempt_id  # the Retry's own record
