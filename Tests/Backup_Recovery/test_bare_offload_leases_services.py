"""Store offloads made through a service leave no pool-thread lease (TASK-34100.16.1.5).

Review round r1 found user-reachable offloads that reach ChaChaNotes, Media or
WorkspaceDB through a service object rather than the store itself (a marks
service, a scope service, a creation service, a forwarding helper). Each test
drives the real call site against real SQLite files, then checks what a
backup's local pause needs: no live lease left on a worker thread.
"""

import asyncio
import io
import threading
from functools import partial
from types import SimpleNamespace

import pytest

from Tests.Backup_Recovery.test_bare_offload_leases import (
    _assert_drained,
    _idle,
    _local_pause_drains_for,
    stores as stores,  # noqa: PLC0414 - fixture
)
from Tests.Backup_Recovery.test_finite_db_retirement import (
    per_call_close as per_call_close,  # noqa: PLC0414 - autouse here too
    worker_leases,
)
from Tests.Backup_Recovery.test_participant_lifetimes import (
    local_root as local_root,  # noqa: PLC0414
)


def _conversation(db, title="Chat"):
    return db.add_conversation({"title": title})


# -- Console -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_console_star_toggle_retires(stores):
    """Console ▸ Star: the marks service reads and writes ChaChaNotes."""
    from tldw_chatbook.Chat.conversation_local_marks_service import (
        ConversationLocalMarksService,
    )
    from tldw_chatbook.UI.Console_Modules.workspace import ConsoleWorkspaceController

    db, media = stores
    cid = _conversation(db)
    marks = ConversationLocalMarksService(db)
    _idle(db, media)
    notices = []
    controller = SimpleNamespace(
        _console_star_toggle_lock=asyncio.Lock(),
        _sync_console_workspace_context=lambda: None,
        app_instance=SimpleNamespace(notify=lambda *a, **k: notices.append(a)),
    )

    await ConsoleWorkspaceController._toggle_console_conversation_star_off_loop(
        controller, marks, cid, starred=False, conversation_title="Chat"
    )

    assert notices == [('Starred "Chat".',)]
    _assert_drained("the Console star toggle", db)


@pytest.mark.asyncio
async def test_console_unread_reminder_clear_retires(stores):
    """Console: opening a chat clears its unread reminder (``mark_read``)."""
    from tldw_chatbook.Chat.conversation_local_marks_service import (
        ConversationLocalMarksService,
    )
    from tldw_chatbook.UI.Console_Modules.session import (
        ConsoleManualReadVisit,
        ConsoleSessionController,
    )

    db, media = stores
    cid = _conversation(db)
    marks = ConversationLocalMarksService(db)
    token = marks.mark_unread(cid)
    _idle(db, media)
    session = SimpleNamespace(id="s1", persisted_conversation_id=cid)
    controller = SimpleNamespace(
        _ensure_console_chat_store=lambda: SimpleNamespace(
            sessions=lambda: [session], active_session_id="s1"
        ),
        _manual_navigation_generation=1,
        _manual_profile_key=lambda: "profile",
        _pending_manual_read_visit=None,
        _painted_session_accessor=lambda: "s1",
        _refresh_manual_read_rows=lambda: None,
        app_instance=SimpleNamespace(
            conversation_local_marks_service=marks, notify=lambda *a, **k: None
        ),
    )
    visit = ConsoleManualReadVisit("profile", marks, cid, "s1", token, 1)

    cleared = await ConsoleSessionController._acknowledge_manual_read_visit(
        controller, visit
    )

    assert cleared is True
    _assert_drained("clearing a Console unread reminder", db)


@pytest.mark.asyncio
async def test_console_appearance_write_retires(stores):
    """Console ▸ Appearance: the conversation service reads and updates the row."""
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_appearance import ConsoleConversationAppearance
    from tldw_chatbook.UI.Console_Modules.workspace import ConsoleWorkspaceController

    db, media = stores
    cid = _conversation(db)
    service = ChatConversationService(db)
    _idle(db, media)
    notices = []
    controller = SimpleNamespace(
        app_instance=SimpleNamespace(
            local_chat_conversation_service=service,
            notify=lambda *a, **k: notices.append(a),
        ),
        _sync_console_workspace_context=lambda: None,
        _invalidate_console_persisted_rows_cache=lambda: None,
    )

    await ConsoleWorkspaceController._write_console_conversation_appearance_off_loop(
        controller,
        service.set_conversation_appearance,
        cid,
        ConsoleConversationAppearance(),
        "Chat",
    )

    assert notices == [('Cleared the icon for "Chat".',)]
    _assert_drained("a Console appearance write", db)


@pytest.mark.asyncio
async def test_console_fork_io_retires(stores):
    """Console ▸ Fork: ``_run_fork_io`` runs the persistence calls of a fork."""
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

    db, media = stores
    cid = _conversation(db)
    _idle(db, media)
    controller = SimpleNamespace(
        _ensure_console_chat_store=lambda: SimpleNamespace(
            persistence=SimpleNamespace(db=db)
        )
    )

    row = await ConsoleSessionController._run_fork_io(
        controller, db.get_conversation_by_id, cid
    )

    assert row["id"] == cid
    _assert_drained("a Console fork's persistence call", db)


def _applier_controller(db):
    """A send's applier seam with no frozen inputs (no turn context)."""
    from tldw_chatbook.Chat.console_runtime import (
        _apply_chat_dictionaries_for_app,
        _apply_world_info_for_app,
    )

    cid = _conversation(db)
    app = SimpleNamespace(chachanotes_db=db)
    session = SimpleNamespace(id="s1", persisted_conversation_id=cid)
    return SimpleNamespace(
        _chat_dictionary_applier=partial(_apply_chat_dictionaries_for_app, app),
        _world_info_applier=partial(_apply_world_info_for_app, app),
        store=SimpleNamespace(sessions=lambda: [session]),
    )


@pytest.mark.asyncio
async def test_console_dictionary_read_retires(stores):
    """Console send: without frozen inputs the dictionary applier reads the
    conversation's active dictionaries from ChaChaNotes."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    db, media = stores
    controller = _applier_controller(db)
    _idle(db, media)
    messages = [{"role": "user", "content": "hello"}]

    assert await ConsoleChatController._apply_chat_dictionaries(
        controller, messages, "s1"
    ) == messages
    _assert_drained("the Console send's dictionary read", db)


@pytest.mark.asyncio
async def test_console_world_info_read_retires(stores, monkeypatch):
    """Console send: without frozen inputs the world-info applier reads the
    conversation's world books from ChaChaNotes."""
    from tldw_chatbook import config
    from tldw_chatbook.Character_Chat import world_info_resolver
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    real_setting = config.get_cli_setting
    monkeypatch.setattr(
        config,
        "get_cli_setting",
        lambda section, key, default=None: (
            True
            if (section, key) == ("character_chat", "enable_world_info")
            else real_setting(section, key, default)
        ),
    )
    collected = []
    real_collect = world_info_resolver._collect_active_world_books

    def collect(*args, **kwargs):
        collected.append(threading.current_thread() is not threading.main_thread())
        return real_collect(*args, **kwargs)

    monkeypatch.setattr(world_info_resolver, "_collect_active_world_books", collect)
    db, media = stores
    controller = _applier_controller(db)
    _idle(db, media)
    messages = [{"role": "user", "content": "hello"}]

    assert await ConsoleChatController._apply_world_info(
        controller, messages, "s1"
    ) == messages
    assert collected == [True], "the world-info read did not run on a worker"
    _assert_drained("the Console send's world-info read", db)


@pytest.mark.asyncio
async def test_console_inspector_trace_read_retires(stores):
    """Console ▸ Inspect ▸ Costs: the durable trace fallback read."""
    from tldw_chatbook.UI.Console_Modules.context_spend import (
        _build_console_inspector_exchanges_loader,
    )

    db, media = stores
    cid = _conversation(db)
    message_id = db.add_message(
        {"conversation_id": cid, "sender": "assistant", "content": "answer"}
    )
    _idle(db, media)
    read = []

    def reader(persisted_id):
        read.append(db.get_message_by_id(persisted_id)["id"])
        return ()

    loader = _build_console_inspector_exchanges_loader(
        {"m1": SimpleNamespace(exchanges=(), persisted_message_id=message_id)}, reader
    )

    assert await loader("m1") == []
    assert read == [message_id]
    _assert_drained("the Inspector's durable trace read", db)


@pytest.mark.asyncio
async def test_conversation_scope_service_locate_and_archive_reads_retire(stores):
    """Library and Console reach these by awaiting the scope service directly."""
    from tldw_chatbook.Chat.chat_conversation_scope_service import (
        ChatConversationScopeService,
    )
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService

    db, media = stores
    cid = _conversation(db)
    _idle(db, media)
    scope = ChatConversationScopeService(
        local_service=ChatConversationService(db), server_service=None
    )

    located = await scope.locate_conversation_page(cid)
    states = await scope.get_conversation_archive_states([cid])

    assert located is not None
    assert states == {cid: False}
    _assert_drained("the conversation scope service's local reads", db)


# -- Roleplay ------------------------------------------------------------------


def _png() -> bytes:
    from PIL import Image

    output = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(output, format="PNG")
    return output.getvalue()


@pytest.mark.asyncio
async def test_roleplay_actor_pack_create_retires(tmp_path, stores):
    """Roleplay ▸ New character: the Actor Pack creation write."""
    from tldw_chatbook.Actor_Packs.creation import ActorPackCreationService
    from tldw_chatbook.Actor_Packs.persona_coordinator import (
        PersonaActorPackCoordinator,
    )
    from tldw_chatbook.Actor_Packs.repository import ActorPackRepository
    from tldw_chatbook.Character_Chat.local_character_persona_service import (
        LocalCharacterPersonaService,
    )
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    db, media = stores
    repository = ActorPackRepository(db)
    local_service = LocalCharacterPersonaService(
        db, persona_store_path=tmp_path / "personas.json"
    )
    creation = ActorPackCreationService(
        db, repository, PersonaActorPackCoordinator(repository, local_service)
    )
    _idle(db, media)
    finished, stale = [], []

    async def refresh_stale(result, session):
        stale.append(result)

    screen = SimpleNamespace(
        _begin_actor_pack_operation=lambda session, portrait_generation: (
            "task",
            threading.Event(),
        ),
        _finish_actor_pack_operation=finished.append,
        _actor_pack_session_is_current=lambda session: False,
        _refresh_stale_actor_pack_commit=refresh_stale,
        _show_actor_pack_creation_error=lambda error, session: pytest.fail(repr(error)),
        _notify=lambda *a, **k: None,
        app_instance=SimpleNamespace(actor_pack_creation_service=creation),
    )

    # The undecorated body: ``@work`` needs a mounted DOM node.
    await PersonasScreen._create_actor_pack_worker.__wrapped__(
        screen,
        {"name": "Pack Hero", "description": "Portable"},
        SimpleNamespace(actor_kind="character"),
        portrait=_png(),
        portrait_generation=1,
    )

    assert finished == ["task"]
    assert [result.actor_kind for result in stale] == ["character"]
    _assert_drained("an Actor Pack character create", db)


@pytest.mark.asyncio
async def test_roleplay_persona_shared_visual_identity_reads_retire(tmp_path, stores):
    """Roleplay ▸ Persona ▸ Reactions: the authority capture reads the linked
    character from ChaChaNotes, four times around the pack read."""
    from tldw_chatbook.Character_Chat.local_character_persona_service import (
        LocalCharacterPersonaService,
    )
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    db, media = stores
    character_id = db.add_character_card({"name": "Ada"})
    local_service = LocalCharacterPersonaService(
        db, persona_store_path=tmp_path / "personas.json"
    )
    persona = local_service.create_persona_profile(
        {"name": "Guide", "character_card_id": character_id}
    )
    _idle(db, media)
    shown = []

    async def show_pack(metadata):
        shown.append(metadata)
        return "mounted"

    async def nothing(*_args):
        return None

    editor = SimpleNamespace(
        show_shared_visual_identity_pack=show_pack,
        show_shared_visual_identity_unavailable=nothing,
        discard_shared_visual_identity_pack=nothing,
    )
    snapshot = SimpleNamespace(
        local_service=local_service,
        persona_id=persona["id"],
        persona_revision=persona["version"],
        db=db,
        editor_ref=lambda: editor,
    )
    screen = SimpleNamespace(
        _persona_shared_visual_identity_snapshot_is_current=lambda s: True,
        _unbound_persona_shared_visual_identity_metadata=(
            PersonasScreen._unbound_persona_shared_visual_identity_metadata
        ),
        _visual_identity_pack_metadata=lambda graph: pytest.fail("no pack bound"),
        _persona_shared_visual_identity_authority=None,
    )

    await PersonasScreen._configure_persona_shared_visual_identity(screen, snapshot)

    assert len(shown) == 1
    assert screen._persona_shared_visual_identity_authority is not None
    _assert_drained("a Persona's shared reactions authority reads", db)


@pytest.mark.asyncio
async def test_buddy_publish_independent_character_retires(
    tmp_path, stores, monkeypatch
):
    """Buddy ▸ Create independent character: the publish runs on a worker."""
    from tldw_chatbook.Character_Chat import buddy_conversion
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_character_review import (
        BuddyCharacterReviewDialog,
    )

    db, media = stores
    _idle(db, media)

    def publish(conversion, *, name, db, authority_guard, **_kwargs):
        assert authority_guard()
        character_id = db.add_character_card({"name": name})
        return SimpleNamespace(character_id=character_id, cleanup_pending=False)

    monkeypatch.setattr(buddy_conversion, "publish_buddy_character", publish)
    statuses = []
    fields = {
        "#buddy-name": SimpleNamespace(value="Pip"),
        "#buddy-personality": SimpleNamespace(text=""),
        "#buddy-greeting": SimpleNamespace(text=""),
    }
    dialog = SimpleNamespace(
        _conversion=object(),
        _conversion_key="k",
        _key=lambda: "k",
        _sync_controls=lambda: None,
        _set_status=statuses.append,
        _current=lambda: True,
        query_one=lambda selector, _kind=None: fields[selector],
        _db=db,
        _local_service=None,
        _profile_root=tmp_path,
        _allow_open_console=False,
        app=SimpleNamespace(call_from_thread=lambda callback: callback()),
    )

    await BuddyCharacterReviewDialog._publish(dialog)

    assert statuses[-1] == "Created Pip. Find it in Characters."
    _assert_drained("publishing a Buddy's independent character", db)


# -- MCP -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_character_create_retires(stores):
    """MCP ▸ create_character: tool bodies run on a worker (``in_worker``)."""
    from tldw_chatbook.MCP.tools import MCPTools

    db, media = stores
    _idle(db, media)
    tools = MCPTools(db, media)

    created = await tools.create_character("Ada", {"description": "Analyst"})

    assert "error" not in created, created
    _assert_drained("MCP character create", db, media)


# -- RAG -----------------------------------------------------------------------


class _PoolUser:
    """A pool user, as ``RAGService`` is one."""


@pytest.mark.asyncio
async def test_rag_media_keyword_pool_retires_on_local_pause(tmp_path, local_root):
    """Library RAG search: the FTS pool's own thread keeps a Media connection.

    The pool is not the default executor and is kept warm between searches by
    design (TASK-38714), so a wrap would close it after every search. A local
    pause retires it instead (review r1 F4/F3/g24-TE-1), and the next search
    builds a fresh pool.
    """
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.RAG_Search.simplified.db_connection_pool import (
        get_connection_pool,
        pool_executor,
        release_pools,
    )

    path = tmp_path / "media.db"
    media = MediaDatabase(path, client_id="test")
    media.close_connection()
    user = _PoolUser()  # the pool keeps its users weakly
    loop = asyncio.get_running_loop()

    def search(pool):
        return pool.execute_query("SELECT COUNT(*) FROM Media").fetchone()[0]

    try:
        pool = get_connection_pool(str(path), user=user)
        assert await loop.run_in_executor(pool_executor(pool), search, pool) == 0
        assert [str(lease.resource_path) for lease in worker_leases(media)], (
            "the pool thread should hold its warm connection between searches"
        )

        assert _local_pause_drains_for(media), (
            "a backup's local pause could not drain the RAG FTS pool"
        )

        fresh = get_connection_pool(str(path), user=user)
        assert fresh is not pool
        assert await loop.run_in_executor(pool_executor(fresh), search, fresh) == 0
    finally:
        release_pools(user)
    assert worker_leases(media) == []


# -- Research ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_research_source_list_readiness_and_scope_retire(tmp_path, local_root):
    """Research ▸ Sources: the WorkspaceDB membership, scope and readiness reads
    and the scope write (review r1 g24-TE-3)."""
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Research_Workspace import (
        QualifiedWorkspaceRef,
        WorkspaceDataSource,
    )
    from tldw_chatbook.Research_Workspace.local_adapter import (
        LocalResearchWorkspaceAdapter,
    )
    from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

    registry_db = WorkspaceDB(tmp_path / "workspaces.db", client_id="test")
    registry = LocalWorkspaceRegistryService(registry_db)
    ref = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "workspace-local")
    registry.create_workspace(workspace_id=ref.workspace_id, name="Research")
    registry_db.close()

    async def metadata(*, media_ids):
        return {}

    adapter = LocalResearchWorkspaceAdapter(
        registry,
        media_scope_service=SimpleNamespace(local_research_source_metadata=metadata),
    )
    try:
        page = await adapter.list_sources(ref)
        readiness = await adapter.get_readiness(ref)
        selected = await adapter.set_selected_scope(ref, ())

        assert page.items == () and readiness == ()
        assert selected.desired_source_ids == ()
        _assert_drained("Research source listing, readiness and scope", registry_db)
    finally:
        registry_db.close()


@pytest.mark.asyncio
async def test_research_screen_recent_operations_retire(tmp_path, local_root):
    """Research ▸ Sources: the screen's recent-operation read (WorkspaceDB)."""
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Research_Workspace import (
        QualifiedWorkspaceRef,
        WorkspaceDataSource,
    )
    from tldw_chatbook.Research_Workspace.source_operation_store import (
        ResearchSourceOperationStore,
    )
    from tldw_chatbook.UI.Screens.research_workspace_screen import (
        ResearchWorkspaceScreen,
    )

    workspace_db = WorkspaceDB(tmp_path / "workspaces.db", client_id="test")
    store = ResearchSourceOperationStore(workspace_db)
    workspace_db.close()
    screen = SimpleNamespace(operation_store=store)
    try:
        operations = await ResearchWorkspaceScreen._recent_operations(
            screen, QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "workspace-local")
        )

        assert operations == ()
        _assert_drained("the Research screen's recent operations", workspace_db)
    finally:
        workspace_db.close()
