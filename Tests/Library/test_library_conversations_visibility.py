"""Library Browse ▸ Conversations must see Console-created workspace chats.

Regression suite for the live-UAT "Conversations (0)" bug (task-179):
Console chats started inside a workspace session persist with
``scope_type='workspace'`` (``console_chat_store.persist_session_if_needed``
-> ``ChatPersistenceService.create_conversation``), but the Library
conversations snapshot used the service's default 'global' scope and so
neither listed nor counted them. The Library now requests
``scope_type='all'``; these tests exercise that seam against a REAL
in-memory ``CharactersRAGDB``.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, InputError


class _StaticWorkspaceRegistry:
    """Minimal registry double: real DB behavior stays in CharactersRAGDB."""

    def __init__(self) -> None:
        self.links: list[tuple[str, dict[str, Any]]] = []

    def get_workspace(self, workspace_id: str) -> dict[str, str]:
        return {"id": workspace_id}

    def link_membership(self, workspace_id: str, **kwargs: Any) -> dict[str, Any]:
        self.links.append((workspace_id, kwargs))
        return {"workspace_id": workspace_id, **kwargs}


@pytest.fixture()
def db() -> CharactersRAGDB:
    return CharactersRAGDB(":memory:", "library-visibility-client")


def _create_console_workspace_chat(
    db: CharactersRAGDB,
    *,
    title: str = "Console chat",
    workspace_id: str = "ws-chats",
    message: str | None = "hello",
) -> str:
    """Persist a conversation exactly the way Console does for a workspace session."""
    persistence = ChatPersistenceService(
        db, workspace_registry=_StaticWorkspaceRegistry()
    )
    conversation_id = persistence.create_conversation(
        assistant_kind="generic",
        assistant_id="console",
        conversation_title=title,
        workspace_id=workspace_id,
        scope_type="workspace",
    )
    if message is not None:
        persistence.create_message(
            conversation_id=conversation_id,
            sender="user",
            content=message,
            image_data=None,
            image_mime_type=None,
        )
    return conversation_id


def test_library_scope_all_lists_console_workspace_chats(db: CharactersRAGDB) -> None:
    console_id = _create_console_workspace_chat(db, title="Console chat")
    seeded_id = db.add_conversation({"title": "Seeded conversation"})

    service = ChatConversationService(db)
    result = service.list_conversations(scope_type="all", limit=50, offset=0)

    by_id = {item["id"]: item for item in result["items"]}
    assert set(by_id) == {console_id, seeded_id}
    assert result["pagination"]["total"] == 2
    assert by_id[console_id]["scope_type"] == "workspace"
    assert by_id[console_id]["workspace_id"] == "ws-chats"
    assert by_id[console_id]["message_count"] == 1
    assert by_id[seeded_id]["scope_type"] == "global"


def test_default_global_scope_still_excludes_workspace_chats(
    db: CharactersRAGDB,
) -> None:
    """Console's per-scope rail queries rely on the 'global' default staying strict."""
    console_id = _create_console_workspace_chat(db)
    seeded_id = db.add_conversation({"title": "Seeded conversation"})

    service = ChatConversationService(db)
    result = service.list_conversations(limit=50, offset=0)

    ids = [item["id"] for item in result["items"]]
    assert ids == [seeded_id]
    assert console_id not in ids
    assert result["pagination"]["total"] == 1


def test_scope_all_count_is_exact_when_list_page_is_capped(db: CharactersRAGDB) -> None:
    """The Library rail badge is count-based; the page cap must not cap the COUNT."""
    for index in range(3):
        _create_console_workspace_chat(
            db,
            title=f"Console chat {index}",
            workspace_id=f"ws-{index}",
        )
    db.add_conversation({"title": "Seeded conversation"})

    service = ChatConversationService(db)
    result = service.list_conversations(scope_type="all", limit=2, offset=0)

    assert len(result["items"]) == 2
    assert result["pagination"]["total"] == 4
    assert result["pagination"]["has_more"] is True


def test_scope_all_excludes_soft_deleted_conversations(db: CharactersRAGDB) -> None:
    console_id = _create_console_workspace_chat(db)
    kept_id = db.add_conversation({"title": "Kept conversation"})
    row = db.get_conversation_by_id(console_id)
    db.soft_delete_conversation(console_id, expected_version=int(row["version"]))

    service = ChatConversationService(db)
    result = service.list_conversations(scope_type="all", limit=50, offset=0)

    assert [item["id"] for item in result["items"]] == [kept_id]
    assert result["pagination"]["total"] == 1


def test_scope_all_with_explicit_workspace_id_narrows_to_that_workspace(
    db: CharactersRAGDB,
) -> None:
    """An explicit workspace_id always wins over the 'all' sentinel."""
    target_id = _create_console_workspace_chat(db, workspace_id="ws-target")
    _create_console_workspace_chat(db, title="Other chat", workspace_id="ws-other")
    db.add_conversation({"title": "Seeded conversation"})

    service = ChatConversationService(db)
    result = service.list_conversations(
        scope_type="all",
        workspace_id="ws-target",
        limit=50,
        offset=0,
    )

    assert [item["id"] for item in result["items"]] == [target_id]
    assert result["pagination"]["total"] == 1


def test_search_conversations_page_rejects_all_scope_with_workspace_id(
    db: CharactersRAGDB,
) -> None:
    with pytest.raises(InputError):
        db.search_conversations_page(None, scope_type="all", workspace_id="ws-chats")


def test_get_all_conversation_ids_matches_library_scope_all(
    db: CharactersRAGDB,
) -> None:
    """Chatbook export resolves from the same all-scope population the Library lists."""
    console_id = _create_console_workspace_chat(db)
    seeded_id = db.add_conversation({"title": "Seeded conversation"})
    deleted_id = db.add_conversation({"title": "Deleted conversation"})
    row = db.get_conversation_by_id(deleted_id)
    db.soft_delete_conversation(deleted_id, expected_version=int(row["version"]))

    assert set(db.get_all_conversation_ids()) == {console_id, seeded_id}


def test_scope_all_spans_client_ids(tmp_path) -> None:
    """TASK-721: Browse-everything ("all") must not hide rows written by a
    different client id. The live UAT saw Library count "Conversations (1)"
    while the Console workspace browser listed six chats: Console's
    membership rows carry no client filter, but the Library snapshot's count
    query filtered on the reading handle's client_id, so rows written by any
    other client (server sync, seeds, another install) were invisible."""
    db_path = str(tmp_path / "shared.db")
    mine = CharactersRAGDB(db_path, "app-client")
    theirs = CharactersRAGDB(db_path, "other-client")

    _create_console_workspace_chat(mine, title="Mine")
    _create_console_workspace_chat(theirs, title="Theirs", workspace_id="ws-other")

    service = ChatConversationService(mine)
    result = service.list_conversations(scope_type="all", limit=50, offset=0)

    titles = sorted(item["title"] for item in result["items"])
    assert titles == ["Mine", "Theirs"]
    assert result["pagination"]["total"] == 2


def test_scoped_listing_keeps_client_filter(tmp_path) -> None:
    """Scoped (non-"all") listings keep the historical client_id filter."""
    db_path = str(tmp_path / "shared.db")
    mine = CharactersRAGDB(db_path, "app-client")
    theirs = CharactersRAGDB(db_path, "other-client")

    mine.add_conversation({"title": "Mine global"})
    theirs.add_conversation({"title": "Theirs global"})

    service = ChatConversationService(mine)
    result = service.list_conversations(scope_type="global", limit=50, offset=0)

    assert [item["title"] for item in result["items"]] == ["Mine global"]
    assert result["pagination"]["total"] == 1


class _LocatorLocalService:
    def __init__(self, *, is_memory_db: bool) -> None:
        self.db = SimpleNamespace(is_memory_db=is_memory_db)
        self.thread_idents: list[int] = []

    def locate_conversation_page(self, conversation_id: str, **kwargs: Any):
        self.thread_idents.append(threading.get_ident())
        return {"items": [{"id": conversation_id}], "pagination": kwargs}


@pytest.mark.asyncio
async def test_scope_locator_routes_file_backed_local_work_off_loop() -> None:
    local = _LocatorLocalService(is_memory_db=False)
    service = ChatConversationScopeService(local_service=local, server_service=None)
    caller_thread = threading.get_ident()

    result = await service.locate_conversation_page(
        "conv-target", mode="local", scope_type="all", limit=20
    )

    assert result["items"] == [{"id": "conv-target"}]
    assert local.thread_idents and local.thread_idents[0] != caller_thread


@pytest.mark.asyncio
async def test_scope_locator_keeps_memory_db_inline() -> None:
    local = _LocatorLocalService(is_memory_db=True)
    service = ChatConversationScopeService(local_service=local, server_service=None)
    caller_thread = threading.get_ident()

    await service.locate_conversation_page("conv-target", mode="local", limit=20)

    assert local.thread_idents == [caller_thread]


@pytest.mark.asyncio
async def test_scope_locator_explicitly_rejects_unsupported_server_mode() -> None:
    service = ChatConversationScopeService(
        local_service=_LocatorLocalService(is_memory_db=True),
        server_service=object(),
    )

    with pytest.raises(ValueError, match="Server conversation page locator"):
        await service.locate_conversation_page(
            "conv-target", mode="server", scope_type="all", limit=20
        )


def test_export_everything_counts_every_conversation_the_rail_counts(tmp_path) -> None:
    """task-32058: Export "Everything" reported 0 against a rail count of 6.

    ``search_conversations_page`` dropped its ``client_id`` filter for the
    browse-everything scope in TASK-721, but ``get_all_conversation_ids`` --
    the export enumerator -- kept it, so a library whose rows were written by
    another client (server sync, a seeded profile, another install) counted
    six in the rail and zero in the export form. Both surfaces must resolve
    the same population.
    """
    from tldw_chatbook.Library.library_export_scope import (
        ExportScope,
        count_export_scope,
    )

    db_path = str(tmp_path / "shared.db")
    mine = CharactersRAGDB(db_path, "app-client")
    seeded = CharactersRAGDB(db_path, "seed-client")
    for index in range(6):
        seeded.add_conversation({"title": f"Seeded {index}"})

    service = ChatConversationService(mine)
    rail = service.list_conversations(scope_type="all", limit=50, offset=0)

    class _NoMedia:
        def get_all_active_media_ids(self, media_type=None):
            return []

        def count_active_media(self, media_type=None):
            return 0

    counts = count_export_scope(
        ExportScope(kind="everything"), _NoMedia(), mine, None
    )

    assert rail["pagination"]["total"] == 6
    assert counts["conversations"] == 6
