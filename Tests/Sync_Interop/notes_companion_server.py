"""Handle one request in the companion server's own Python environment."""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=3)
def _application(with_notes: bool, with_history: bool):
    """Build each route table once in a paired session; each request rebinds its owners."""
    from fastapi import FastAPI
    from tldw_Server_API.app.api.v1.endpoints import sync

    app = FastAPI()
    app.include_router(sync.router, prefix="/api/v1/sync")
    if with_notes:
        from tldw_Server_API.app.api.v1.endpoints import notes

        app.include_router(notes.router, prefix="/api/v1/notes")
    if with_history:
        from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions, character_messages, chat

        app.include_router(character_chat_sessions.router, prefix="/api/v1/chats")
        app.include_router(character_messages.router, prefix="/api/v1")
        app.include_router(chat.router, prefix="/api/v1/chat")
    return app


def dispatch(command: dict) -> dict:
    """Use real routes and SQLite with one disposable authenticated principal."""
    if selection := command.get("resolve_history"):
        from tldw_Server_API.app.core.Chat.history_selection import resolve_history_selection

        return resolve_history_selection(selection["snapshot"], selection["view"], "send", "client-context")["selection"]

    from fastapi.testclient import TestClient
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
        User,
        check_rate_limit,
        get_request_user,
    )
    from tldw_Server_API.app.api.v1.endpoints import sync
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.factory import default_sync_v2_registry
    from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer
    from tldw_Server_API.app.core.Sync.v2.security import (
        server_trusted_encryption_status_from_config,
    )
    from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    notes = CharactersRAGDB(str(Path.cwd() / "notes.db"), client_id="101")
    try:
        if seed := command.get("seed_pre_enrollment_note"):
            # These ordinary product writes predate even the creation of SyncDatabase.
            note_id = notes.add_note(seed["title"], "First draft")
            notes.update_note(note_id, {"content": seed["content"]}, expected_version=1)
            if seed.get("trashed"):
                notes.soft_delete_note(note_id, expected_version=2)
            return {"note_id": note_id}
        if command.get("seed_historical_notes"):
            # Pre-enrollment notes exist in the product with no Sync v2 receipts.
            notes.add_note("Historical title", "private historical Markdown")
            trashed = notes.add_note("Old draft", "private discarded Markdown")
            notes.soft_delete_note(trashed, expected_version=1)
            return {"seeded": True}
        if command.get("seed_links"):
            conversation_id = notes.add_conversation({"title": "Source"})
            message_id = notes.add_message(
                {
                    "conversation_id": conversation_id,
                    "sender": "user",
                    "content": "Source text",
                }
            )
            return {"conversation_id": conversation_id, "message_id": message_id}

        materializers = {"notes.note": NotesMaterializer(notes)}
        if command.pop("with_chat", False):
            from tldw_Server_API.app.core.Sync.v2.materializers import (
                ChatConversationMaterializer,
                ChatMessageMaterializer,
            )

            materializers["chat.conversation"] = ChatConversationMaterializer(notes)
            materializers["chat.message"] = ChatMessageMaterializer(notes)
        service = SyncV2Service(
            store=SyncV2Store(SyncDatabase(sqlite_path=Path.cwd() / "sync.db")),
            adapters=default_sync_v2_registry(),
            materializers=materializers,
            settings=SyncV2Settings(
                supported_domains=list(materializers),
                operations={
                    name: ["append" if name == "chat.message" else "upsert", "tombstone"]
                    for name in materializers
                },
                server_trusted_encryption=server_trusted_encryption_status_from_config(
                    mode="managed_storage",
                    server_trusted_enabled=True,
                    auth_mode="multi_user",
                ),
            ),
        )
        binding_path = Path.cwd() / "test-home-binding"
        if provision := command.get("provision_purge"):
            import base64
            import secrets
            from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
                NotesDeletionHome,
            )
            from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import (
                LedgerLocation,
                NotesDeletionLedger,
            )

            ext = Path(provision["external_dir"])
            key = secrets.token_bytes(32)
            ledger, genesis = NotesDeletionLedger.provision(
                LedgerLocation(ext / "ledger.db", Path.cwd(), Path.cwd() / "backups"),
                authority_id="qualified-home",
                key=key,
            )
            dataset = provision["dataset_id"]
            binding = {
                "101": {
                    dataset: {
                        "authority_id": "qualified-home",
                        "generation": "original",
                        "default_personal": True,
                        "ledger_id": ledger.ledger_id,
                        "path": str(ledger.location.path),
                        "key": base64.b64encode(key).decode(),
                        "genesis_mac": genesis.mac,
                    }
                }
            }
            pin = ext / "binding.json"
            pin.write_text(json.dumps(binding))
            binding_path.write_text(str(pin))
            os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"] = pin.read_text()
            NotesDeletionHome(service.store.db).enroll("101", dataset)
            return {"enrolled": True}
        if binding_path.exists():
            from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
                NotesDeletionHome,
            )
            from tldw_Server_API.app.core.Sync.v2 import factory

            os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"] = Path(
                binding_path.read_text()
            ).read_text()
            # Native recovery opens the authenticated product through this factory.
            factory._chacha_notes_db_for_user = lambda user: notes
            service.notes_deletion_home = NotesDeletionHome(service.store.db)
        notes_request = command.get("url", "").startswith("/api/v1/notes/")
        history_request = command.get("url", "").startswith(("/api/v1/chats/", "/api/v1/messages/", "/api/v1/chat/"))
        app = _application(notes_request, history_request)
        app.dependency_overrides[get_request_user] = lambda: User(
            id="101", username="notes-test"
        )
        app.dependency_overrides[check_rate_limit] = lambda: True
        app.dependency_overrides[sync.get_sync_v2_service] = lambda: service
        app.dependency_overrides[sync.get_sync_v2_profile_service] = lambda: service
        # Bind the disposable store at the factory. Native endpoints still decide
        # whether this device and product are enrolled before they capture a write.
        from tldw_Server_API.app.core.Sync.v2 import factory
        factory.sync_v2_storage_exists_for_user = lambda user: user == "101"
        factory.sync_v2_service_for_user = lambda user: service if user == "101" else None
        # Native writes look up an existing service without creating a store.
        # Bind that lookup to the same product database as the Sync routes.
        factory.existing_sync_v2_service_for_user = factory.sync_v2_service_for_user
        if history_request:
            from contextlib import ExitStack
            from unittest.mock import AsyncMock, patch
            from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions, character_messages, chat

            for module in (character_chat_sessions, character_messages, chat):
                app.dependency_overrides[module.get_chacha_db_for_user] = lambda: notes
                app.dependency_overrides[module.require_expected_user] = lambda: None
            with ExitStack() as stack:
                for module in (character_chat_sessions, character_messages):
                    stack.enter_context(patch.object(module, "get_character_rate_limiter", return_value=AsyncMock()))
                with TestClient(app) as client:
                    response = client.request(**command)
                    return {"status": response.status_code, "body": response.json() if response.content else None}
        if notes_request:
            from unittest.mock import AsyncMock, Mock
            from tldw_Server_API.app.api.v1.endpoints import notes as notes_api

            app.dependency_overrides[notes_api.get_chacha_db_for_user] = lambda: notes
            app.dependency_overrides[notes_api.get_rate_limiter_dep] = lambda: Mock(
                check_user_rate_limit=AsyncMock(return_value=(True, {}))
            )
            with TestClient(app) as client:
                response = client.request(**command)
                return {
                    "status": response.status_code,
                    "body": response.json() if response.content else None,
                }
        with TestClient(app) as client:
            response = client.request(**command)
            return {"status": response.status_code, "body": response.json()}
    finally:
        notes.close_all_connections()


if __name__ == "__main__":
    # Configuration and optional dependencies may print during import.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if sys.argv[1:] == ["--session"]:
        for request in sys.stdin:
            print(json.dumps(dispatch(json.loads(request))), file=protocol, flush=True)
    else:
        print(json.dumps(dispatch(json.load(sys.stdin))), file=protocol, flush=True)
