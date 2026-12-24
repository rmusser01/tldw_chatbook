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


@pytest.mark.asyncio
async def test_console_doctor_integrity_check_retires(stores, monkeypatch):
    """Console ▸ ``/doctor``: the integrity PRAGMA runs on the default pool
    against ``services.storage.chachanotes`` (code review of r2: bare, and the
    census could not see that spelling of the store)."""
    from tldw_chatbook.UI.Console_Modules import command_draft
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    db, media = stores
    _idle(db, media)
    monkeypatch.setattr(command_draft, "take_ran_command_draft", lambda owner: None)
    reports = []

    async def append(message, **_kwargs):
        reports.append(message)

    screen = SimpleNamespace(
        app_instance=SimpleNamespace(
            services=SimpleNamespace(storage=SimpleNamespace(chachanotes=db))
        ),
        _append_native_console_system_message=append,
    )

    await ChatScreen._console_command_doctor(screen, SimpleNamespace(args=""))

    [report] = reports
    assert "[PASS] database" in report or "[OK] database" in report, report
    _assert_drained("Console /doctor's integrity check", db)


@pytest.mark.asyncio
async def test_chat_dictionary_scope_fallback_retires(stores):
    """The dictionary scope service's local call outside the dictionary job.

    Review r2 (census re-run): a file-backed local backend the dictionary
    job does not take runs on the default pool; it reads ChaChaNotes there.
    """
    from tldw_chatbook.Character_Chat.chat_dictionary_scope_service import (
        ChatDictionaryScopeService,
    )

    db, media = stores
    cid = _conversation(db)
    _idle(db, media)

    class Backend:  # file-backed and local, but no LocalChatDictionaryService
        def __init__(self, db):
            self.db = db

        def read(self):
            return self.db.get_conversation_by_id(cid)["id"]

    backend = Backend(db)
    scope = ChatDictionaryScopeService(local_service=backend, server_service=None)

    assert await scope._call_backend(backend, backend.read) == cid
    _assert_drained("a local dictionary call outside the dictionary job", db)


@pytest.mark.asyncio
async def test_console_retry_library_choice_read_retires(stores):
    """Console ▸ Retry of a recovered Automatic turn: whether it searches the
    Library is read from the turn's trajectory rows in ChaChaNotes, through
    ``run_preparation_read`` (review r2: the census, once it read a copied
    context's ``run``, found this callback reading the store bare)."""
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleDispatchRecoveryKind,
        ConsoleSubmissionOrigin,
    )
    from tldw_chatbook.Chat.console_library_preparation import (
        retry_searches_library,
    )

    db, media = stores
    cid = _conversation(db)
    _idle(db, media)
    controller = SimpleNamespace(
        _ordinary_library_text=lambda *a, **k: True,
        _preparation_reads=set(),
        store=SimpleNamespace(
            get_message=lambda message_id: SimpleNamespace(content="find notes"),
            persistence=SimpleNamespace(db=db),
        ),
    )
    recovery = SimpleNamespace(
        kind=ConsoleDispatchRecoveryKind.ACCEPTED,
        checkpoint=SimpleNamespace(
            conversation_id=cid,
            user_message_id="m1",
            origin=ConsoleSubmissionOrigin.MANUAL.value,
        ),
    )

    assert await retry_searches_library(controller, "s1", recovery) is True
    _assert_drained("reading a recovered turn's Library choice", db)


@pytest.mark.asyncio
async def test_console_message_delete_undo_and_release_retire(stores):
    """Console ▸ message ▸ Delete, then Undo, then the final reference release.

    All three run their ChaChaNotes work through ``run_durable_off_loop``
    (review r2 R2-2: it ran the work bare on the default pool).
    """
    from Tests.Chat.test_console_delete_off_loop import _chain, _open
    from tldw_chatbook.Chat.console_message_delete import (
        delete_subtree_off_loop,
        restore_subtree_off_loop,
    )
    from tldw_chatbook.UI.Console_Modules.message_delete import _finalize

    db, media = stores
    conversation_id, ids = _chain(db, 4)
    store, session_id, native = _open(db, conversation_id)
    _idle(db, media)

    deleted, _held = await delete_subtree_off_loop(store, native[ids[2]])
    _assert_drained("a Console message delete", db)
    assert [db.get_message_by_id(i) is not None for i in ids] == [True, True, False, False]
    _idle(db, media)

    await restore_subtree_off_loop(store, deleted)
    _assert_drained("a Console message Undo", db)
    assert [db.get_message_by_id(i) is not None for i in ids] == [True] * 4
    _idle(db, media)

    deleted, _held = await delete_subtree_off_loop(store, native[ids[3]])
    _idle(db, media)
    released = []
    persistence = store.persistence
    real_release = persistence.release_recovered_media_references

    def release(held_ids):
        released.append(tuple(held_ids))
        return real_release(held_ids)

    persistence.release_recovered_media_references = release

    async def synced():
        return None

    host = SimpleNamespace(
        _ensure_console_chat_controller=lambda: SimpleNamespace(
            clear_original_attempts_for_session=lambda session: None
        ),
        _console_original_attempt_previews={},
        _sync_native_console_chat_ui=synced,
        app_instance=SimpleNamespace(notify=lambda *a, **k: None),
    )
    await _finalize(host, store, deleted, (ids[3],))

    assert released == [(ids[3],)]
    _assert_drained("releasing a final Console delete's held references", db)


# -- Library -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_library_character_repair_refresh_and_repair_retire(stores):
    """Library ▸ unresolved character ▸ Repair: the dialog's choices refresh
    and the compare-and-set repair read and write ChaChaNotes through the
    navigation service (review r2 R2-3: both ran bare)."""
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        CharacterConversationNavigationService,
        CharacterRepairRequest,
        CharacterRepairResult,
        UnresolvedConversationKey,
    )
    from tldw_chatbook.UI.Library_Modules.library_character_repair_controller import (
        LibraryCharacterRepairController,
        LibraryCharacterRepairDialog,
    )
    from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
        LibraryCharacterRepairContext,
        RoleplayReturnTarget,
    )

    db, media = stores
    character_id = db.add_character_card({"name": "Ada"})
    authority = db.get_local_authority_id()
    db.add_conversation(
        {
            "id": "broken",
            "title": "Broken link",
            "assistant_kind": "character",
            "character_id": character_id,
            "assistant_id": str(character_id),
            "assistant_authority_id": authority,
        }
    )
    with db.transaction(immediate=True) as connection:
        connection.execute(
            "UPDATE conversations SET assistant_id = ?, assistant_authority_id = NULL"
            " WHERE id = ?",
            ("Historical card", "broken"),
        )
    context = LibraryCharacterRepairContext(
        UnresolvedConversationKey(authority, "broken"),
        db.get_conversation_by_id("broken")["version"],
        "Historical card",
        RoleplayReturnTarget.personas_conversations(),
    )
    controller = LibraryCharacterRepairController(
        service=CharacterConversationNavigationService(db),
        invalidate_keyword=lambda: None,
        invalidate_semantic=lambda: None,
        return_to_anchor=lambda target: None,
        focus_refresh=lambda: None,
        source_revision=db.get_character_conversation_search_revision,
    )
    _idle(db, media)
    seen = {}
    real_load, real_repair = controller.load_refresh, controller.perform_repair

    def load_refresh(*args, **kwargs):
        seen["choices"] = real_load(*args, **kwargs)
        return seen["choices"]

    def perform_repair(request):
        seen["result"] = real_repair(request)
        return seen["result"]

    controller.load_refresh = load_refresh
    controller.perform_repair = perform_repair
    token = object()
    # Unmounted: each worker returns right after its read, before any UI.
    dialog = SimpleNamespace(
        controller=controller,
        context=context,
        _operation_token=token,
        is_mounted=False,
        is_running=False,
        _pruning=False,
        _closing=False,
    )

    await LibraryCharacterRepairDialog._refresh_owned(dialog, token)

    [candidate] = [
        candidate
        for candidate in seen["choices"].page.candidates
        if candidate.key.character_id == character_id
    ]
    _assert_drained("refreshing the character-repair choices", db)
    request = CharacterRepairRequest(
        unresolved=context.unresolved,
        replacement=candidate.key,
        expected_conversation_version=seen["choices"].context.expected_conversation_version,
    )

    await LibraryCharacterRepairDialog._apply_owned(dialog, token, request, context)

    assert seen["result"] is CharacterRepairResult.APPLIED
    _assert_drained("applying a character repair", db)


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


def _persona_reaction_author(tmp_path, db, monkeypatch):
    """A saved local Persona, its authority, and the Reactions editor's seams.

    Returns the screen (the PersonasScreen methods under test bound to a plain
    namespace), the author snapshot, its browser and the local service.
    Publication and preview read pack files from one scratch profile.
    """
    from types import MethodType

    from tldw_chatbook.Character_Chat import visual_identity
    from tldw_chatbook.Character_Chat.local_character_persona_service import (
        LocalCharacterPersonaService,
    )
    from tldw_chatbook.Character_Chat.persona_visual_identity import (
        capture_local_persona_visual_identity,
    )
    from tldw_chatbook.UI.Screens import personas_screen
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    profile = tmp_path / "profile"
    profile.mkdir(mode=0o700)
    monkeypatch.setattr(personas_screen, "get_user_data_dir", lambda: profile)
    monkeypatch.setattr(visual_identity, "get_user_data_dir", lambda: profile)
    character_id = db.add_character_card({"name": "Ada"})
    local_service = LocalCharacterPersonaService(
        db, persona_store_path=tmp_path / "personas.json"
    )
    persona = local_service.create_persona_profile(
        {"name": "Guide", "character_card_id": character_id}
    )
    authority = capture_local_persona_visual_identity(local_service, persona["id"])
    browser = SimpleNamespace(
        pack=SimpleNamespace(binding_id=0, pack_id=0, pack_version_id=0, assets=()),
        parent=None,
        selected_asset=None,
        previews=[],
        set_saving=lambda saving: None,
        set_preview=lambda renderable, *, asset_id: browser.previews.append(asset_id),
        set_preview_unavailable=lambda *, asset_id: browser.previews.append(None),
    )
    snapshot = SimpleNamespace(
        editor_ref=lambda: None,
        browser_ref=lambda: browser,
        db=db,
        local_service=local_service,
        persona_id=persona["id"],
        persona_revision=persona["version"],
        persona_authority=authority,
        screen_generation=1,
        editor_session_token=1,
        binding_id=0,
        pack_id=0,
        pack_version_id=0,
    )
    notices = []

    async def nothing(*_args):
        return None

    screen = SimpleNamespace(
        _persona_shared_visual_identity_authoring=None,
        _persona_shared_visual_identity_publication_inflight=False,
        _persona_shared_visual_identity_author_snapshot_is_current=lambda s: True,
        _discard_persona_shared_visual_identity_authoring=lambda: None,
        _begin_persona_shared_visual_identity_operation=lambda s: (
            "task",
            threading.Event(),
        ),
        _finish_persona_shared_visual_identity_operation=lambda task, b: None,
        _invalidate_visual_identity_publication=nothing,
        _build_avatar_pixels=lambda cache, key: "pixels",
        _avatar_render_cache=None,
        _notify=lambda *a, **k: notices.append(a),
        notices=notices,
    )
    for name in (
        "_persona_shared_visual_identity_authority_is_current",
        "_persona_shared_visual_identity_candidate",
        "_save_persona_shared_visual_identity_pack",
        "_render_persona_shared_visual_identity_preview",
    ):
        setattr(screen, name, MethodType(getattr(PersonasScreen, name), screen))
    return screen, snapshot, browser, local_service


@pytest.mark.asyncio
async def test_roleplay_persona_reaction_authoring_retires(tmp_path, stores, monkeypatch):
    """Roleplay ▸ Persona ▸ Reactions: draft, Save and preview a reaction.

    The authority re-check, the candidate create, the publish and both
    preview resolutions each read or write ChaChaNotes on a worker (review r2
    R2-1: all five ran bare and left a lease a local pause could not drain).
    """
    from tldw_chatbook.Character_Chat.persona_visual_identity import (
        resolve_persona_visual_identity,
    )

    db, media = stores
    screen, snapshot, browser, local_service = _persona_reaction_author(
        tmp_path, db, monkeypatch
    )
    _idle(db, media)

    assert await screen._persona_shared_visual_identity_authority_is_current(snapshot)
    _assert_drained("the Persona reaction authority re-check", db)

    state = await screen._persona_shared_visual_identity_candidate(
        snapshot, threading.Event()
    )
    assert state is not None
    _assert_drained("creating a Persona reaction candidate", db)

    state.candidate.stage_replacement("neutral", _png())
    assert await screen._save_persona_shared_visual_identity_pack() is True
    assert screen.notices == []
    _assert_drained("publishing a Persona reaction pack", db)

    published = resolve_persona_visual_identity(
        db,
        local_service,
        persona_id=snapshot.persona_id,
        requested_state="idle",
        manual_expression_key="neutral",
    )
    _idle(db, media)
    asset = SimpleNamespace(asset_id=published.asset_id, expression_key="neutral")
    browser.selected_asset = asset
    preview = SimpleNamespace(
        **{
            **vars(snapshot),
            "pack_id": published.pack_id,
            "pack_version_id": published.pack_version_id,
        }
    )

    await screen._render_persona_shared_visual_identity_preview(preview, asset)

    assert browser.previews == [published.asset_id]
    _assert_drained("previewing a Persona reaction", db)


@pytest.mark.asyncio
async def test_roleplay_persona_reaction_publish_cleanup_retires(
    tmp_path, stores, monkeypatch
):
    """Roleplay ▸ Persona ▸ Reactions ▸ Save that fails with an orphan: the
    cleanup reads ChaChaNotes for the orphan's references on a worker."""
    from tldw_chatbook.Character_Chat.visual_identity import (
        VisualIdentityPublicationError,
    )
    from tldw_chatbook.UI.Screens import personas_screen

    db, media = stores
    screen, snapshot, _browser, _service = _persona_reaction_author(
        tmp_path, db, monkeypatch
    )
    state = await screen._persona_shared_visual_identity_candidate(
        snapshot, threading.Event()
    )
    state.candidate.stage_replacement("neutral", _png())
    orphan = f"packs/profile-{'a' * 32}/versions/{'b' * 32}"
    # The orphan a failed publish leaves: an empty version directory.
    orphan_dir = tmp_path / "profile" / "visual_identities" / orphan
    orphan_dir.mkdir(mode=0o700, parents=True)
    for directory in (orphan_dir, *orphan_dir.parents):
        if directory == tmp_path:
            break
        directory.chmod(0o700)

    def publish(*_args, **_kwargs):
        raise VisualIdentityPublicationError(
            "visual_identity_publication_failed", cleanup_candidate_relpath=orphan
        )

    monkeypatch.setattr(personas_screen, "publish_visual_identity_candidate", publish)
    _idle(db, media)

    assert await screen._save_persona_shared_visual_identity_pack() is False
    assert screen.notices == [("Reaction pack was not saved.", "error")]
    assert not orphan_dir.exists(), "the cleanup did not run"
    _assert_drained("cleaning up a failed Persona reaction publish", db)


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


@pytest.mark.asyncio
async def test_buddy_prepare_independent_character_retires(tmp_path, stores):
    """Buddy ▸ Create independent character ▸ Prepare preview, for a saved Buddy.

    The source check (``snapshot.is_current``) and the conversion, which
    checks the source again, re-read the saved pack from ChaChaNotes on a
    worker (review r2 R2-4: both ran bare).
    """
    import json
    from types import MethodType

    from Tests.Persona_Visual.test_persona_visual_importer import _write_archive
    from tldw_chatbook.Character_Chat.buddy_conversion import suggest_buddy_mappings
    from tldw_chatbook.Persona_Visual.repository import PersonaVisualRepository
    from tldw_chatbook.Persona_Visual.snapshot import read_buddy_archive, read_saved_buddy
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_character_review import (
        BuddyCharacterReviewDialog,
    )

    db, media = stores
    source = read_buddy_archive(_write_archive(tmp_path / "native.zip"))
    asset = source.assets[0]
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "idle.png").write_bytes(asset.data)
    repository = PersonaVisualRepository(db)
    repository.activate_new_pack(
        persona_id="buddy",
        title="Saved Buddy",
        description="",
        source_kind="manual",
        source_context={"source_id": "private", "license": "Artist terms"},
        manifest=json.loads(source.manifest_json),
        manifest_storage_relpath="manifest.json",
        assets=[
            {
                "asset_key": asset.metadata.asset_key,
                "role": "frame",
                "storage_relpath": "idle.png",
                "mime_type": "image/png",
                "bytes": len(asset.data),
                "sha256": asset.metadata.sha256,
                "width": 4,
                "height": 5,
                "frame_count": 1,
                "duration_ms": None,
            }
        ],
        expected_persona_revision=1,
        authority_guard=lambda: True,
    )
    snapshot = read_saved_buddy(repository, "buddy", profile)
    mappings = {row.source_state: row.expression_key for row in suggest_buddy_mappings(snapshot)}
    _idle(db, media)

    async def nothing(*_args):
        return None

    widgets = {}

    def query_one(selector, _kind=None):
        return widgets.setdefault(
            selector,
            SimpleNamespace(remove_children=nothing, value=False, update=lambda *a: None),
        )

    statuses = []
    dialog = SimpleNamespace(
        snapshot=snapshot,
        _busy=False,
        _conversion=None,
        _preview_generation=0,
        _review_closed=False,
        query_one=query_one,
        _key=lambda: (tuple(mappings.items()), False, "idle", ""),
        _current=lambda: True,
        _sync_controls=lambda: None,
        _set_status=statuses.append,
        _show_preview=nothing,
    )
    dialog._source_current = MethodType(BuddyCharacterReviewDialog._source_current, dialog)
    # Stop after the conversion: no portrait widget to mount here.
    dialog._current = lambda: dialog._conversion is None

    await BuddyCharacterReviewDialog._prepare(dialog)

    assert dialog._conversion is not None, statuses
    _assert_drained("preparing a saved Buddy's independent character", db)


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
@pytest.mark.parametrize("maintenance_closed", [False, True])
async def test_rag_media_keyword_pool_retires_on_local_pause(
    tmp_path, local_root, monkeypatch, maintenance_closed
):
    """Library RAG search: the FTS pool's own thread keeps a Media connection.

    The pool is not the default executor and is kept warm between searches by
    design (TASK-38714), so a wrap would close it after every search. A local
    pause retires it instead (review r1 F4/F3/g24-TE-1), and the next search
    builds a fresh pool. The close must also run once maintenance has refused
    new searches (PR #3345), or the connection stays open and is forgotten.
    """
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.RAG_Search.simplified import db_connection_pool as pools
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

        monkeypatch.setattr(pools.maintenance, "_closed", maintenance_closed)
        assert _local_pause_drains_for(media), (
            "a backup's local pause could not drain the RAG FTS pool"
        )
        monkeypatch.setattr(pools.maintenance, "_closed", False)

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
