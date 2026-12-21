---
id: TASK-47960
title: Fix the Chat test reds PR 4140 left on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-20 15:12'
updated_date: '2026-12-20 19:09'
labels:
  - console
  - attachments
  - dev-red
dependencies: []
references:
  - Tests/Chat/test_console_chat_store.py
  - Tests/Chat/test_console_transaction_contribution.py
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
where those bytes are written and the test still reads the old place. #4140 left more Chat reds that evict PRs the
same way: two in the semantic mutation census and one in the concurrent-repository transaction test.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of the red is shown from #4140's diff, with whether a user's image bytes are lost on save
- [x] #2 A Console message with a named image, saved through the real persistence service, reads back with the same bytes, MIME type and name through the resume read
- [x] #3 The test fails if the save drops the image bytes, shown with a temporary mutation
- [x] #4 The whole test file, #4140's touched Chat test files and the predicted light tier pass, apart from reds shown to be local-only or present on dev without this change
- [x] #5 The predicted light tier's other #4140 red, the Console trace index-plan test, has a fix that keeps its plan checks: armed PR #4250 carries it (verified on #4250's head), so this PR carries no copy
- [x] #6 The four semantic mutation inventory nodes #4140 turned red have a fix that classifies the replica's attachment write and builds every KeywordStore from a literal spec with unchanged behaviour: armed PR #4250 carries it (verified on #4250's head), so this PR carries no copy
- [x] #7 The concurrent-repository transaction test #4140 turned red passes without loosening the installed-catalog check or its own assertions
- [x] #8 The stale generation test reaches the reload guard for both send and estimate without reading redirected settings.
- [x] #9 The concurrent test closes both repositories on the creating thread and releases each worker connection.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no (tests follow contracts #4140 already shipped; the census fix keeps ADR-337's rule).

1. Diff `242c0515a8..d926f130a7` for the Console store, the persistence service and the attachment helpers; trace a
   named image from `append_message` to the database row and back through the resume read.
2. If bytes are lost, fix the product at the shared write. If #4140 moved the write, rewrite the test to save through
   a real `ChatPersistenceService` and read back through `ChatConversationService.get_conversation_tree` plus
   `console_messages_from_conversation_tree`.
3. Negative control: make `primary_attachment_fields` drop the bytes and show the test red.
4. Run the whole file, #4140's touched Chat tests, sibling image tests, the predicted light tier, size ratchets,
   Tests/Architecture by node id against dev, ruff F, ruff_gate and preflight.
5. Census: read ADR-337's rules; classify `_project`'s sidecar call by what it writes; give the replica the literal
   KeywordStoreSpec through one builder; negative controls for both.
6. Transaction test: find why the second constructor refuses the database and fix the test's order, not the check.
Supply an explicit turn snapshot in the quarantine test to isolate the real history projection from unrelated settings admission.
Register main-thread finalizers and close each worker connection in its own thread, then inspect the remaining SQLite handles.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
#4140 left seven Chat reds on dev. Six were test-contract changes; one was product code that hid table names from
ADR-337's census. No user data was lost.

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

**Reds 2-6: carried by armed PR #4250, not duplicated here.** The first push of this PR (head `8c8bec269e`,
still in the PR's push history) also fixed the Console trace index-plan test and the four
semantic mutation inventory nodes. Review r1 found armed #4250 carries the same fixes on the same base: a
byte-identical inventory doc change and census entry, the same trace-test fix (with try/finally), and the same
KeywordStore builder under the same name `_keyword_store` but with an incompatible signature (`(*, exact=False)`
there, `(normalize_keyword, canonicalize_keywords)` here). Whichever landed second would conflict in four files, and
a mixed resolution would raise `TypeError` in `replace_stored_keywords`. This PR therefore drops those hunks and the
`Prompts_DB.py` +5 size row. The causes, for the record:
- Trace test: #4140's Notes purge monitor runs `PRAGMA data_version` in `CharactersRAGDB.get_connection()` on a
  cached connection, so clearing the trace callback through `get_connection()` recorded that PRAGMA (no plan,
  `step == ''`).
- Inventory: `ChatReplicaOwner._project`'s `add_message_with_semantic_sidecars` call was unclassified (it is
  model-visible, like its persistence-service and importer siblings), and `prompt_replica_rows` built a
  `KeywordStore` from `replace(db._keywords.spec, ...)`, which ADR-337's census rejects.
- #4250's head `c99a0d7260` passes the trace node, the whole inventory file and the exact-spelling drift guard
  `test_inbound_preserves_reader_history_links_mixed_keywords_and_native_undo` (see Verification).

**Red 7, `test_concurrent_repositories_serialize_and_reject_second_active_owner`.** Red 3 of 3 at base, green 3 of 3
at `242c0515a8`. `_service()` adds three test-only probe tables. #4140 made a repeated open of a v90..v100 database
verify the exact installed catalog (`chachanotes_history.installed_history`; ADR-401: "An unrecognized or mixed
catalog fails closed"), so the second `CharactersRAGDB` raised "ChaChaNotes v100 has an unsupported installed
catalog". The test now opens the second repository before the probes exist. Both still use separate connections to
one file; every assertion is unchanged; the product check is not loosened. Green 3 of 3; whole file 52 passed.
Neither #4307 nor #4250 touches this test or `chachanotes_history.py`.

**Reds seen, not fixed.**
- `test_prompts_db_properties.py`: two Hypothesis nodes fail on a `'\x00'` keyword at delete. Replaying the saved
  examples on dev base fails the same way, and the light tier does not select the file.
- 5 nodes fail at `242c0515a8` under this load: 4 durable-turn cancellation nodes and the atomic-promotion node.
- Three nodes another fixer reported fail at every dev point checked (`d926f130a7`, `242c0515a8`, 12-08 `4308b60ca6`,
  12-03 `49e6968f94`, 11-15 `cc6006fcf5`), so not from #4140. No open PR edits them; #4010/#4011 edit other tests in
  the file. None of 30 recent smoke jobs, nor #3330's or #3856's PR runs, ran these files.
  - `test_console_terminal_citation_persistence.py::test_settlement_failure_after_arming_keeps_the_armed_finalizer`
    also fails at 11-01 `559bc8699c`. A stack capture shows the None publish comes from the native-owner arm of
    `resume_durable_postcommit`, which calls `publish_durable_recovery_owner(session_id, commit)` with no
    `dispatch_recovery_for_session is None` gate (added by #3023, `14e13bb82c`, 2026-10-16). With only the
    `publish_calls == []` pin relaxed (temporary), the rest passes: the trace persists after resume, so no data is
    lost. Gating that arm or re-pinning TASK-22617's mechanism is an owner decision.
  - `test_console_send_disabled_state.py::test_enter_hotkey_still_sends_when_send_is_enabled` also fails at 11-01
    (#3330, the merge that last changed the file). After Enter on the focused composer the submit spy is never
    awaited and the gateway receives nothing within the 60 s step deadline. Root cause not found.
  - `test_console_send_disabled_state.py::test_enter_hotkey_queues_draft_behind_accepted_run`: pressing Send never
    streams the first chunk within 60 s (deadline raised from 4 s, temporary), so not load. A first-parent bisect
    of 188 merges puts it at #3480 (`e10ce63fe8`, 2026-11-11, TASK-39147 native-phase rebuild, 1,132 files): 3 of 3
    pass at the merge before it (#3494, `7775edb567`) and 3 of 3 fail at #3480. Not small; not fixed here.

**Verification (2026-12-20, base `d926f130a7`, load average 65-90).**
- Whole `test_console_chat_store.py`: 422 passed, 1 failed (`test_hidden_db_legacy_cas_miss_with_unavailable_reader_marks_live_stale`,
  local `RecoveryRequired: raw_source_selection_changed`; it passes in CI job 156251400880).
- Census: the 4 nodes red at base and on the unfixed head; green after, 5 of 5 with the document test.
Verification after review r1 (head rebuilt on dev `a67d951e7c`, 2026-12-20):
- #4250's head `c99a0d7260`: the trace node, the whole inventory file and the exact-spelling drift guard, 138 passed.
- Light tier for this PR's diff (48 targets, `run_light.py`): 1 failed, the rest passed (444 + 52 + 44 + 21 + 17 + 35
  + 11 + 110 + 5 + 16). The failure is the trace index-plan node, the dev red #4250 fixes; this PR's light tier
  selects its file, so this PR lands after #4250.
- First push (before the rebuild): `Tests/Prompts_DB` + `Tests/Sync_Interop/test_automatic_prompts.py` 361 passed and
  2 failed (`test_prompts_db_properties.py` `'\x00'` keyword nodes, red identically on dev); `Tests/Architecture`,
  serial, CI mode, the same 15 node ids red on head and base.
- Screen pre-import payload: unchanged (this PR touches no product code).
- `ruff --select F` on the two changed test files: one F811 in `test_console_chat_store.py`, a duplicate
  `test_messages_for_session_defers_pending_row_persistence_off_thread` (lines 289 and 9750) present on dev since
  `940a2e82b8` (2026-09-27); not touched here: the copies are identical and open PR #3636 deletes the first. `ruff_gate` and preflight: green.

Files: `Tests/Chat/test_console_chat_store.py`, `Tests/Chat/test_console_transaction_contribution.py`.
The first #4312 run failed on the quarantined estimate before reading history. Capturing a test turn explicitly avoids the unrelated local_tools_enabled read. The three focused cases passed, then both Chat files passed 475 tests with a session file descriptor warning.
The three changed tests retained 11 descriptors, including the concurrent SQLite handles. With both worker handles closed before thread exit and fixture finalizers for both repositories, the same three passed with no growth at a zero threshold.
<!-- SECTION:NOTES:END -->
