# Background Database Notes — TASK-1602.17

ADR required: yes
ADR path: backlog/decisions/387-background-database-notes.md
Reason: A device can now exchange content without a per-run confirmation.
1. Exercise explicit opt-in, persistent target binding, exclusion, retries, conflict and stop behavior with a durable state store.
2. Reuse the native Notes owner and deferred app worker. Add independent Settings controls and a privacy-safe result.
3. Verify two populated libraries, edits from both sides, restart and disabling on an authenticated disposable home. Check manual Notes and deletion behavior and update usage docs.

## Verification

Chatbook reuses the server’s existing Notes API and synchronization contract. The device-specific approval and recurring worker follow [ADR-387](../../../backlog/decisions/387-background-database-notes.md). No server migration or server change was needed.

The [timed integration test](../../../Tests/Sync_Interop/test_automatic_database_notes_live.py) passed twice with an authenticated disposable tldw_server. It enabled automatic sync through Settings, exchanged existing notes and subsequent edits in both directions on the app timer, received an edit made only on the server following a restart, and verified that stopping left later edits on their originating side. No manual sync run was requested.

To repeat that check, point `TLDW_SYNC_SERVER_ROOT` and `TLDW_SYNC_SERVER_PYTHON` at the companion checkout and its interpreter. Run `python -m pytest -q Tests/Sync_Interop/test_automatic_database_notes_live.py` with loopback access. [Control tests](../../../Tests/Sync_Interop/test_automatic_database_notes.py) cover failed transfers, conflicts, account and library changes, maintenance, overlapping runs and consent withdrawn during a preview.
