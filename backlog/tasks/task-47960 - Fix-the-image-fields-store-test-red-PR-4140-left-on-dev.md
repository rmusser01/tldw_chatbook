---
id: TASK-47960
title: Fix the image-fields store test red PR 4140 left on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-20 15:12'
updated_date: '2026-12-20 17:14'
labels:
  - console
  - attachments
  - dev-red
dependencies: []
references:
  - Tests/Chat/test_console_chat_store.py
  - Tests/Chat/test_console_trace_action_calls.py
  - tldw_chatbook/Chat/console_chat_store.py
  - tldw_chatbook/Chat/attachment_core.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4140 (portable sync background) merged into dev at `d926f130a7`. Since then
`Tests/Chat/test_console_chat_store.py::test_append_message_persists_image_fields` fails with
`assert None == b'\x89PNG-bytes'`; it passes on the merge's first parent `242c0515a8`. The merge queue's
"Dev smoke and affected contracts" job runs that file, so every PR that selects it is evicted. The red has to be
traced to its cause: either Console messages with an image now lose their bytes when they are saved, or #4140 moved
where those bytes are written and the test still reads the old place.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of the red is shown from #4140's diff, with whether a user's image bytes are lost on save
- [x] #2 A Console message with a named image, saved through the real persistence service, reads back with the same bytes, MIME type and name through the resume read
- [x] #3 The test fails if the save drops the image bytes, shown with a temporary mutation
- [x] #4 The whole test file, #4140's touched Chat test files and the predicted light tier pass, apart from reds shown to be local-only or present on dev without this change
- [x] #5 The predicted light tier's other #4140 red, the Console trace index-plan test, passes without weakening its plan checks
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no (test follows a storage contract #4140 already shipped).

1. Diff `242c0515a8..d926f130a7` for the Console store, the persistence service and the attachment helpers; trace a
   named image from `append_message` to the database row and back through the resume read.
2. If bytes are lost, fix the product at the shared write. If #4140 moved the write, rewrite the test to save through
   a real `ChatPersistenceService` and read back through `ChatConversationService.get_conversation_tree` plus
   `console_messages_from_conversation_tree`.
3. Negative control: make `primary_attachment_fields` drop the bytes and show the test red.
4. Run the whole file, #4140's touched Chat tests, sibling image tests, the predicted light tier, size ratchets,
   Tests/Architecture by node id against dev, ruff F, ruff_gate and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both reds were test-contract changes from #4140. Product code is unchanged and no user data was lost.

**Red 1, `test_append_message_persists_image_fields`.** #4140 changed `ConsoleChatStore._persist_new_message`: a
message whose attachment has a display name now goes to `create_message` as the `attachments` slot list, with
`image_data=None` and `image_mime_type=None` beside it. Only the scalar path dropped the name. In the real
`ChatPersistenceService.create_message`, `attachment_core.primary_attachment_fields` maps slot 0 to `image_data`,
`image_mime_type` and the v97 `attachment_display_name` column. The test's `RecordingPersistence.create_message`
takes `**kwargs`, so it got the slot list and recorded `image_data=None`. The database keeps the bytes. Every named
image follows this path, including the real send path (the controller builds each `MessageAttachment` with the
picker's display name), and `ChatPersistenceService` is the only real `create_message`. The test now saves through a
real `ChatPersistenceService` on a real database (`real_db_store`) and reads back through
`ChatConversationService.get_conversation_tree` and `console_messages_from_conversation_tree`. It checks the bytes,
MIME type, name and persisted id. Red/green: red at base (`assert None == b'\x89PNG-bytes'`); the new test is green
on unchanged product code. It goes red when `primary_attachment_fields` returns `image_data: None` (temporary edit,
reverted), which the old kwargs check could not catch.

**Red 2, `test_the_undo_and_the_turn_boundary_reads_use_their_indexes`.** Found in the predicted light tier. #4140's
Notes purge monitor (`Notes/notes_purge_restore._ObservedSource.changed`) runs `PRAGMA data_version` inside
`CharactersRAGDB.get_connection()` whenever a cached connection is returned outside a transaction. The test turned
tracing off with `database.get_connection().set_trace_callback(None)`, so that PRAGMA was recorded. It has no query
plan, so `step == ''`. It failed 3 of 3 at base and on the first head, and passed 2 of 2 at #4140's first parent
`242c0515a8`. The callback is now set and cleared on `cursor.connection`. The plan assertions and `len(read) == 2`
are unchanged, and it passes 3 of 3. The 17 other test files that clear a trace callback through `get_connection()`:
880 passed, 1 failed. The failure is `test_send_does_not_stall_event_loop_while_write_lock_is_held`, a 1.0 s
event-loop stall at load average ~90; it also fails at base and at `242c0515a8`.

**Other reds seen, not fixed (no file this PR's light tier selects).** These are from #4140's touched Chat test files
and sibling image tests: 9 nodes, all also red at base.
- 4 `test_console_semantic_mutation_inventory.py` nodes are #4140's: the unclassified route
  `Sync_Interop/chat_replica.py::ChatReplicaOwner._project::call:db:add_message_with_semantic_sidecars`, and
  `DB/prompt_replica_rows.py` building `KeywordStore` from `replace(db._keywords.spec, ...)` instead of a keyword
  literal. Neither signature appears at `242c0515a8`.
- 5 nodes also fail at `242c0515a8` under this load: 4 durable-turn cancellation nodes (TimeoutError,
  CancelledError) and the atomic-promotion context-policy node.

**Verification (2026-12-20, base `d926f130a7`).**
- Whole `test_console_chat_store.py`: 422 passed, 1 failed (`test_hidden_db_legacy_cas_miss_with_unavailable_reader_marks_live_stale`,
  local `RecoveryRequired: raw_source_selection_changed`; it passes in CI job 156251400880).
- Light tier, first head: 17 targets, 3656 passed, 2 failed (that local node and red 2).
- Light tier, final head: 13 targets. The 5 that changed or are new, run with `Tests/CI`: 3091 passed, 0 failed.
- `Tests/Architecture`, serial, CI mode: 15 failed on head and the same 15 node ids on base.
- Size ratchets: 246 passed (no product file touched).
- Screen pre-import payload: 422,578 on dev and head (pin 428,555).
- ruff F (package), `ruff_gate`, markup census and preflight: green.

Files: `Tests/Chat/test_console_chat_store.py`, `Tests/Chat/test_console_trace_action_calls.py`.
<!-- SECTION:NOTES:END -->
