---
id: TASK-45921
title: Three Tests/DB hard-delete nodes bypass the semantic message mutation guard
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 13:24'
updated_date: '2026-12-12 02:44'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45919
priority: medium
references:
  - Tests/DB/test_chachanotes_message_exchanges.py
  - Tests/DB/test_chachanotes_sync_log_retention.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45919 (2026-12-11). These three nodes fail for the cause TASK-45919 fixed in Tests/ChaChaNotesDB. Since c78f641adf (2026-08-30), the v57 guard refuses a raw `DELETE FROM messages` on a message that has a live revision ("semantic mutation authorization required"). The tests still delete raw instead of through the coordinator route the product uses (`semantic_coordinator_for(db).mutate_message(..., hard_delete=True)`, as `Canvas.repository.hard_purge_conversation` does):
- `Tests/DB/test_chachanotes_message_exchanges.py::test_hard_delete_cascades`
- `Tests/DB/test_chachanotes_sync_log_retention.py::test_hard_deleting_a_message_removes_its_body_from_sync_log`
- `Tests/DB/test_chachanotes_sync_log_retention.py::test_hard_deleting_a_conversation_cascades_the_purge_to_its_messages`
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each node deletes through the sanctioned route and keeps every cascade and sync-log assertion it was written for
- [x] #2 The three nodes pass, and a negative control (the cascade or purge disabled) turns each red
- [x] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

1. Reproduce the three reds on dev 2ea33145bc.
2. Move each node to the coordinator delete route, as TASK-45919 did in Tests/ChaChaNotesDB.
3. Keep the conversation cascade under test on a message with no revision.
4. Run negative controls through a scratch plugin that turns off the FK cascade or drops the purge trigger on each test's `db` fixture.

## Implementation Notes

All three nodes failed on dev 2ea33145bc with `sqlite3.IntegrityError: semantic mutation authorization required for message delete`. They now delete tracked messages through `semantic_coordinator_for(db).mutate_message(..., creation_reason="hard_delete", hard_delete=True)`, the route the product uses. The coordinator's own DELETE still fires the FK cascade and the `sync_log_prune_messages_hard` trigger.

**Changes per node:**
- `test_hard_delete_cascades`: deletes through the coordinator. It now also asserts the exchange row exists before the delete (`before == 1`), so it cannot pass on an empty table.
- `test_hard_deleting_a_message_removes_its_body_from_sync_log`: deletes through the coordinator. It now also asserts the body is in `sync_log` before the delete.
- `test_hard_deleting_a_conversation_cascades_the_purge_to_its_messages`: under v57, a raw conversation delete is refused while a tracked message remains. So the cascade is shown on a message with no revision, the shape a pre-v56 row keeps after an upgrade (the TASK-45919 approach).
  - The tracked message leaves through the coordinator first, as `hard_purge_conversation` does.
  - The legacy row is inserted raw, and its body is asserted present in `sync_log`.
  - It must leave by the cascade alone, along with its `sync_log` body. That assertion comes first, so the trigger control lands on it.

**Negative controls.** A scratch pytest plugin (not committed) turned the FK cascade off (`PRAGMA foreign_keys=OFF`) or dropped `sync_log_prune_messages_hard` on each test's `db` fixture:
- FK off: `test_hard_delete_cascades` (`1 == 0` at the exchange count) and the conversation node (the legacy row is still present) fail.
- Trigger dropped: the message node fails on its own `sync_log` body (line 193), and the conversation node fails on the legacy row's `sync_log` body (line 253).
- With neither: all 3 pass.

**Runs.** Both files pass 43 of 43 at -n 4, twice. Ruff: no findings on either file, on dev or on the branch. The sync-log file already had two `ruff format` hunks on dev; they are untouched, and the new lines add none.

**Lanes (AC #3).** Neither file is on a pull-request lane (`derived-artifacts.yml` lists other Tests/DB files only). Task PRs do not edit workflow files, so both are queued for the architecture-review lanes PR.

Files: `Tests/DB/test_chachanotes_message_exchanges.py`, `Tests/DB/test_chachanotes_sync_log_retention.py`.
