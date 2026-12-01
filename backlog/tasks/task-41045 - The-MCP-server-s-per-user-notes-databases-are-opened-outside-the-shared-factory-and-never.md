---
id: TASK-41045
title: "The MCP server's per-user notes databases are opened outside the shared factory and never closed"
status: Done
created_date: 2026-11-15 02:03
assignee:
- '@claude'
updated_date: 2026-11-28 23:02
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
- mcp
- database
priority: low
references:
- tldw_chatbook/Notes/Notes_Library.py
- tldw_chatbook/MCP/server.py
- tldw_chatbook/app_services.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`NotesInteropService` (`Notes/Notes_Library.py:179`) lazily opens one `CharactersRAGDB` per user_id. In the MCP server, these handles bypass the profile-storage factory that TASK-36947.7 introduced. Nothing calls `close_all_user_connections()` at shutdown either (no code calls it at all), so the handles are left to process exit with no WAL checkpoint.

TASK-36947.7's review points out that a plain close is not enough: shutdown needs a quiesce-style close (`quiesce_connections`) that closes every registered handle on the same file. Re-read on dev ecad404bd4 (2026-11-15).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The MCP server opens per-user notes handles through a factory opener
- [x] #2 MCP shutdown closes every per-user handle with a quiesce-style close
- [x] #3 A test shows that no handle is left open after the MCP server shuts down
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write the tests first, in `Tests/MCP/test_server_notes_service.py`, and show them red at base:
   - a note tool's per-user handle is opened by `app_services.open_chachanotes_db` with the notes user id as `client_id`;
   - after the real `main()` shuts down, no handle on the ChaChaNotes file is registered, and the per-user handle opened on the tool's worker thread is closed.
2. AC#1: `NotesInteropService._get_db` opens each per-user handle through `app_services.open_chachanotes_db`, imported lazily. The options are the same as today: the migration seed is always passed, with no integrity check and no built-in seeding. The fix is in the shared method, so every root that uses the service goes through the opener, not only the MCP server. The `Notes/Notes_Library.py` row leaves the Q2 census (`AD_HOC_PROFILE_DB_CONSTRUCTIONS`). The two Workflows fixtures that patched the seed loader by its `Notes_Library` name patch `config`'s instead, which is where the opener reads it.
3. AC#2: add `TldwMCPServer.close()`, which `main()`'s `finally` calls.
   - It runs `quiesce_connections` on the server's ChaChaNotes database. That closes every registered handle on the file, on every thread, including the per-user handles that `asyncio.to_thread` tool calls opened. Then it calls `storage.close()`.
   - If the quiesce fails, it logs and leaves ChaChaNotes unclosed but still closes Media, as the mobile shutdown does.
   - The `_Server` fake in `test_mcp_unified_stdio.py` gains a `close()`.
4. Covering tests: `Tests/MCP`, `Tests/Notes`, `Tests/Workflows`, plus `Tests/Architecture` run serially. Then preflight, the ruff gates, and the boot-import ratchets.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The per-user notes handles now open through the shared factory's opener, and the MCP server's shutdown closes every ChaChaNotes handle on every thread.

**Approach**
- **AC#1.** `NotesInteropService._get_db` opens each per-user handle with `app_services.open_chachanotes_db`, imported inside the method. The constructor arguments are the same as before: the seed is passed, there is no integrity check, and built-in content is not seeded. Every root that uses the service gets this, not only the MCP server. The path stays a `str`, because `Path(":memory:")` would name a real file, so the opener's `path` is annotated `str | Path`. The `Notes/Notes_Library.py` row is gone from the Q2 census. ADR-250 section 6's `open_profile_storage` signature is unchanged.
- **AC#2.** `TldwMCPServer.close()` runs `storage.close()` first, then `quiesce_connections(timeout_seconds=5)` on the server's ChaChaNotes database, which closes every handle left on the file. A failed quiesce is logged by exception type.
- **Why storage closes first (review r1).** `storage.close()` checkpoints the WAL and the quiesce does not. SQLite's own last close checkpoints only when no other process has the file open, and a running TUI does. The first version quiesced first and left a 2,566,792-byte WAL beside another process; base left 0. No data was at risk.
- **Drain first (not in the plan).** asyncio cannot cancel a worker thread, so a note write still running when `run()` returns reopened a handle after the close. `main()` now waits up to 300 s for the default executor before closing, which follows ADR-250 section 5 (stop workers, then close stores). `asyncio.run` already waits that long for the executor on its way out, at base too, so shutdown takes no longer. A first version waited 5 s: a note write longer than that committed at base and was refused and lost there, so it was raised (coordinator, 2026-11-28). A worker that outlasts 300 s is refused its next statement (`database_maintenance_in_progress`) and loses its write; its handle stays open to process exit.
- **Deviations from the plan.** The plan copied the mobile shutdown, which quiesces first and leaves a database that did not quiesce unclosed. Here that would have skipped the checkpoint and left open a handle that base always closed. The tests are in `Tests/Architecture/test_application_services_bundle.py`, not `Tests/MCP/test_server_notes_service.py`, which skips without the `mcp` extra.
- `close_all_user_connections()` still has no product caller. It closes only the calling thread's connections, so it cannot close these handles (negative control below).

**AC#3 covers the ChaChaNotes file, not Media.** The criterion says "no handle". It is read here as no handle on the ChaChaNotes file, which is what the title, the description ("every registered handle on the same file") and AC#1/AC#2 name. Two other handles do stay open to process exit, at base and at head alike, and are out of this task's scope as titled:
- Media handles that MCP tools open on worker threads. `MediaDatabase` has no `quiesce_connections`. Measured: after three worker threads used Media, three handles were still registered when `main()` had returned, and `lsof` showed their descriptors open.
- The `SubscriptionsDB` that `build_server_local_provider`'s resolver opens on first use. Nothing in the standalone server closes it.

**Red and green evidence**
- All five tests below are in `Tests/Architecture/test_application_services_bundle.py`, plain, config-free and without the `mcp` extra. That file runs whole on a PR lane, so the shutdown gate needs no lane entry.
- At base, under a temporary `@private_profile_test` marker (a plain run stops at `RecoveryRequired` in the old seed-loader call): `test_per_user_notes_handles_open_through_the_factory_opener` failed on `[] == [(..., 'mcp-user')]`, and `test_mcp_main_shutdown_leaves_no_notes_handle_open` on `assert 1 == 0` (one handle still registered after `main()`).
- At c063ba5107 (quiesce first): `test_mcp_main_shutdown_checkpoints_the_wal_beside_another_process`, with a child process holding the file open, failed on `assert 2566792 == 0`. If the child does not open the file, the test fails too (`FileNotFoundError`), so it cannot pass vacuously.
- Plain runs, under temporary source edits:
  - direct construction restored: the opener test fails on `[] == [...]`, and so did the census test;
  - no quiesce, or `close_all_user_connections()` in its place: the leak test and the in-flight test fail on `assert 1 == 0`;
  - no executor drain: `test_mcp_main_shutdown_waits_for_a_note_write_in_flight` fails on `assert 1 == 0`;
  - no `storage.close()`, or a close without the checkpoint: the WAL test fails on `assert 2566792 == 0`;
  - no `storage.close()`, or ChaChaNotes only: `test_mcp_close_finishes_when_the_notes_file_does_not_quiesce` fails on the handle assertion;
  - the warning removed, or carrying the exception's text: the same test fails on the captured log.
- All five pass at head. The leak test also checks that each captured native handle raises "closed".
- The diagnostic inventory gains one row count: `MCP/server.py` 8 to 9. The added statement was read before `--write`; it interpolates only an exception type name.

**Not verified here**
- `mcp-unified` is not installed in this venv, so `Tests/MCP/test_server_notes_service.py` and `Tests/MCP/test_mcp_unified_stdio.py` skip. The edited `main()` test in the latter was run against a scratch stub of the package's imported names: it passes, and it fails when `main()` does not close the server. The reviewer ran both files against the real gateway's source at c063ba5107 (quiesce first): the same 8 failures as base. The real gateway was not run on the final close order.

**Files:** `tldw_chatbook/MCP/server.py`, `tldw_chatbook/Notes/Notes_Library.py`, `tldw_chatbook/app_services.py` (one annotation), `Docs/security/production-diagnostic-inventory.json`, `Tests/Architecture/test_application_services_bundle.py` (five new tests and the census row), `Tests/MCP/test_mcp_unified_stdio.py`, and the fixtures that patched the moved names: `Tests/Notes/test_notes_library_unit.py`, `Tests/Workflows/test_local_steps.py`, `Tests/Workflows/test_session.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
