"""Run the real server on an ephemeral loopback socket with an isolated personal library."""

import base64
import json
import os
from pathlib import Path
import secrets
import socket


def provision_notes_ledger(data: Path) -> None:
    """Register an independent Notes deletion ledger for this disposable home."""
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
        NotesDeletionHome,
    )
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import (
        LedgerLocation,
        NotesDeletionLedger,
    )
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    independent = data.parent / (data.name + "-ledger")
    independent.mkdir(mode=0o700)
    database = SyncDatabase(user_id="1")
    # The operator binds the external ledger before any installation opts into Notes.
    dataset = (
        SyncV2Store(database)
        .get_or_create_default_personal_dataset("1", reading_only=True)
        .dataset_id
    )
    key = secrets.token_bytes(32)
    ledger, genesis = NotesDeletionLedger.provision(
        LedgerLocation(independent / "ledger.db", data, data / "backups"),
        authority_id="file-test-home",
        key=key,
    )
    os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"] = json.dumps(
        {
            "1": {
                dataset: {
                    "authority_id": "file-test-home",
                    "generation": "original",
                    "default_personal": True,
                    "ledger_id": ledger.ledger_id,
                    "path": str(ledger.location.path),
                    "key": base64.b64encode(key).decode(),
                    "genesis_mac": genesis.mac,
                }
            }
        }
    )
    NotesDeletionHome(database).enroll("1", dataset)


def main():
    import uvicorn

    data = Path.cwd()
    provision_notes_ledger(data)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        (data / "port").write_text(str(sock.getsockname()[1]))
        server = uvicorn.Server(
            uvicorn.Config("tldw_Server_API.app.main:app", log_level="warning")
        )
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
