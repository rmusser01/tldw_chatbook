"""Wrapped store offloads leave no pool-thread lease, per surface (TASK-34100.16.1.5).

Each test drives a real call site against real SQLite files and then asks what a
backup's local pause needs: no live lease on another thread. Before the wraps,
each of these offloads ran its callable bare on an executor thread, kept that
thread's cached connection, and made every later idle Create backup end in
``admission_timeout``. ``Tests/Architecture/test_bare_store_offload_census.py``
keeps new bare offloads out; these tests show the wrap does what it claims.
"""

import asyncio
import time
from datetime import UTC, datetime
from functools import partial
from types import SimpleNamespace

import pytest

from Tests.Backup_Recovery.test_finite_db_retirement import (
    per_call_close as per_call_close,  # noqa: PLC0414 - autouse here too
    worker_leases,
)
from Tests.Backup_Recovery.test_participant_lifetimes import (
    local_root as local_root,  # noqa: PLC0414
)
from tldw_chatbook.Backup_Recovery import storage_admission as storage
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


def _local_pause_drains_for(*dbs, timeout: float = 1.0) -> bool:
    """Whether a backup's local pause sees these stores' leases end.

    Under a real local pause (its listeners run), wait for every live lease on
    these stores' files to go. ``_local_pause_drains`` waits for every lease
    in the process, so a handle an earlier test left open on another file
    failed all of these tests whatever they did (review r1 g24-TE-2:
    ``Tests/Research_Workspace`` first, then this file, gave 9 failures).
    """
    paths = {db.db_path for db in dbs}
    pause = storage._begin_local_pause()
    try:
        deadline = time.monotonic() + timeout
        while True:
            with storage._lock:
                startups = set(storage._startups.values())
                live = [
                    lease
                    for lease in storage._live_leases - startups
                    if lease.resource_path in paths
                ]
            if not live:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
    finally:
        pause.resume()


def _assert_drained(what, *dbs):
    """No worker-thread lease, and a backup's local pause drains these stores.

    The pause owner retires its own thread's caches before it drains
    (``participants.retire_current_thread_caches``), so this closes the test
    thread's handles only after the worker-thread check.
    """
    leaked = [str(lease.resource_path) for db in dbs for lease in worker_leases(db)]
    assert leaked == [], f"{what} kept its worker connection"
    _idle(*dbs)
    assert _local_pause_drains_for(*dbs), "a backup's local pause could not drain"


@pytest.fixture
def stores(tmp_path, local_root):
    """Real ChaChaNotes and Media stores, with no setup handle left open."""
    db = CharactersRAGDB(tmp_path / "notes.db", "test")
    media = MediaDatabase(tmp_path / "media.db", client_id="test")
    _idle(db, media)
    yield db, media
    db.close_connection()
    media.close_connection()


def _idle(*dbs):
    """Close this thread's own handles; they are not under test."""
    for db in dbs:
        close = getattr(db, "close_connection", None) or db.close
        close()


@pytest.mark.asyncio
async def test_roleplay_character_select_thread_worker_retires(stores):
    """Roleplay select: CCP's Textual thread worker (``run_worker(thread=True)``).

    Textual runs a thread worker with ``loop.run_in_executor(None, ...)``, the
    pool ``asyncio.to_thread`` uses, so the worker is run the same way here.
    """
    from tldw_chatbook.UI.CCP_Modules.ccp_character_handler import CCPCharacterHandler

    db, media = stores
    character_id = db.add_character_card({"name": "Ada"})
    _idle(db, media)
    started = []
    window = SimpleNamespace(
        app_instance=SimpleNamespace(),
        _character_db=lambda: db,
        run_worker=lambda work, **kwargs: started.append((work, kwargs)),
        call_from_thread=lambda callback, *args: None,
    )
    handler = CCPCharacterHandler(window)

    await handler.load_character(character_id)

    [(work, kwargs)] = started
    assert kwargs["thread"] is True
    await asyncio.get_running_loop().run_in_executor(None, work)
    _assert_drained("selecting a Roleplay character", db)


@pytest.mark.asyncio
async def test_roleplay_expression_slot_read_retires(stores):
    """Roleplay editor: the expression-slot reads before Generate all."""
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    db, media = stores
    character_id = db.add_character_card({"name": "Ada"})
    _idle(db, media)
    screen = SimpleNamespace(
        _local_character_actions_allowed=lambda: True,
        app_instance=SimpleNamespace(chachanotes_db=db),
    )
    editor = SimpleNamespace(has_avatar_image=lambda: False)

    overwrite = await PersonasScreen._generate_all_would_overwrite(
        screen, character_id, editor
    )

    assert overwrite is False
    _assert_drained("reading the expression slots", db)


@pytest.mark.asyncio
async def test_research_quick_note_create_list_and_delete_retire(tmp_path, stores):
    """Research: a Quick Note's receipt chain runs on WorkspaceDB worker threads.

    The receipt calls go to ``LocalWorkspaceRegistryService`` over WorkspaceDB, a
    finite-worker store; a bare one keeps a WorkspaceDB lease.
    """
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Notes.Notes_Library import NotesInteropService
    from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
    from tldw_chatbook.Research_Workspace import (
        QualifiedWorkspaceRef,
        ResearchNotePageRequest,
        ResearchNoteSaveRequest,
        WorkspaceDataSource,
    )
    from tldw_chatbook.Research_Workspace.local_adapter import (
        LocalResearchWorkspaceAdapter,
    )
    from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

    db, media = stores
    interop = NotesInteropService(
        base_db_directory=tmp_path, api_client_id="test", global_db_to_use=db
    )
    # The note side is NotesScopeService's own finite path; serve it from the
    # store under test rather than a second instance on the same file.
    interop._db_instances["test"] = db
    notes = NotesScopeService(
        local_notes_service=interop, server_service=None, policy_enforcer=None
    )
    registry_db = WorkspaceDB(tmp_path / "workspaces.db", client_id="test")
    registry = LocalWorkspaceRegistryService(registry_db)
    ref = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "workspace-local")
    registry.create_workspace(workspace_id=ref.workspace_id, name="Research")
    registry_db.close()
    _idle(db, media)
    adapter = LocalResearchWorkspaceAdapter(
        registry, notes_scope_service=notes, notes_user_id="test"
    )
    try:
        created = await adapter.save_note(
            ref, ResearchNoteSaveRequest(title="Lease", content="Body")
        )
        page = await adapter.list_notes(
            ref, ResearchNotePageRequest(query="Lease", limit=10, offset=0)
        )
        assert [note.note_id for note in page.items] == [created.note_id]
        assert await adapter.delete_note(ref, created.note_id, created.version)

        _assert_drained("a Research Quick Note", db, registry_db)
    finally:
        registry_db.close()


@pytest.mark.asyncio
async def test_console_character_pick_read_retires(stores):
    """Console character picker: the card read behind a pick."""
    from tldw_chatbook.UI.Console_Modules.character import ConsoleCharacterController

    db, media = stores
    _idle(db, media)
    notices = []
    controller = SimpleNamespace(
        _character_db_accessor=lambda: db,
        _notify=lambda *args, **kwargs: notices.append(args),
    )
    controller._fetch_character_card_for_avatar = partial(
        ConsoleCharacterController._fetch_character_card_for_avatar, controller
    )

    await ConsoleCharacterController._apply_console_character_choice_async(
        controller, SimpleNamespace(character_id=404, name="Ghost")
    )

    assert notices, "the pick did not reach its card read"
    _assert_drained("a Console character pick", db)


@pytest.mark.asyncio
async def test_console_character_picker_listing_retires(stores):
    """Console character picker: the card list it opens with.

    Found live (g24 base run): the residue named this read on ``asyncio_*``
    after one picker open (``_console_character_picker_options``).
    """
    from tldw_chatbook.UI.Console_Modules.character import ConsoleCharacterController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    db, media = stores
    db.add_character_card({"name": "Ada"})
    _idle(db, media)
    controller = SimpleNamespace(_character_db_accessor=lambda: db)
    screen = SimpleNamespace(
        _character=SimpleNamespace(
            _console_character_picker_options=partial(
                ConsoleCharacterController._console_character_picker_options,
                controller,
            )
        ),
        app=SimpleNamespace(notify=lambda *args, **kwargs: None),
        _owns_console_screen_stack=lambda: False,
        _console_may_open_dialog=lambda: False,
    )

    await ChatScreen._open_console_character_picker(screen)

    _assert_drained("opening the Console character picker", db)


@pytest.mark.asyncio
async def test_console_save_image_persisted_read_retires(stores):
    """Console Save Image on a reopened chat reads the attachment from the DB."""
    from tldw_chatbook.Chat.console_chat_models import MessageAttachment
    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController

    db, media = stores
    conversation = db.add_conversation({"title": "Images"})
    message_id = db.add_message(
        {"conversation_id": conversation, "sender": "user", "content": "look"}
    )
    _idle(db, media)
    notices = []
    message = SimpleNamespace(
        attachments=(
            MessageAttachment(
                data=None, mime_type="image/png", display_name="", position=0
            ),
        ),
        image_data=None,
        persisted_message_id=message_id,
    )
    controller = SimpleNamespace(
        _ensure_console_chat_store=lambda: SimpleNamespace(
            get_message=lambda _id: message
        ),
        app_instance=SimpleNamespace(
            chachanotes_db=db,
            notify=lambda *args, **kwargs: notices.append(args),
        ),
    )

    await ConsoleMessageController._save_console_message_image(controller, "m1")

    assert notices == [("The complete attachment data is unavailable for this message.",)]
    _assert_drained("Console Save Image", db)


@pytest.mark.asyncio
async def test_watchlists_kept_briefings_list_retires(stores):
    """Watchlists ▸ Kept briefings: the list and the selected-row reads."""
    from tldw_chatbook.UI.Watchlists_Modules.kept_briefings_modal import (
        KeptBriefingsModal,
    )

    db, media = stores
    kept = db.create_kept_briefing(
        source_briefing_id=1,
        watchlist_name="Security Watch",
        body_markdown="## Kept\n",
        origin="manual",
    )
    _idle(db, media)
    modal = KeptBriefingsModal(db, initial_kept_id=kept + 1000)

    await modal._load_kept()

    assert [row["id"] for row in modal._kept] == [kept]
    _assert_drained("listing kept briefings", db)


@pytest.mark.asyncio
async def test_mcp_conversation_search_and_character_list_retire(stores):
    """MCP tools: conversation search and the character list."""
    from tldw_chatbook.MCP.tools import MCPTools

    db, media = stores
    conversation = db.add_conversation({"title": "hello there"})
    db.add_message(
        {"conversation_id": conversation, "sender": "user", "content": "hello"}
    )
    db.add_character_card({"name": "Ada"})
    _idle(db, media)
    tools = MCPTools(db, media)

    found = await tools.search_conversations("hello")
    characters = await tools.list_available_characters()

    assert found and "error" not in found[0], found
    assert "Ada" in [row.get("name") for row in characters]
    _assert_drained("MCP conversation search and character list", db, media)


@pytest.mark.asyncio
async def test_dreams_profile_signal_reads_retire(tmp_path, stores):
    """Dreams: the profile-signal reads of notes and media topics."""
    from tldw_chatbook.DB.Dreams_DB import DreamsDB
    from tldw_chatbook.Dreams.cycle_service import _refresh_profile_signals

    db, media = stores
    db.add_note("Topic", "body")
    dreams = DreamsDB(tmp_path / "dreams.db")
    dreams.close()
    _idle(db, media)
    deps = SimpleNamespace(
        dreams_db=dreams,
        chachanotes_db_getter=lambda: db,
        media_db_getter=lambda: media,
        pc_service_getter=lambda: None,
        guardian_db_getter=None,
    )
    try:
        notes = await _refresh_profile_signals(deps, datetime.now(UTC))

        assert not [note for note in notes if "failed" in note], notes
        _assert_drained("Dreams profile signals", db, media, dreams)
    finally:
        dreams.close()
