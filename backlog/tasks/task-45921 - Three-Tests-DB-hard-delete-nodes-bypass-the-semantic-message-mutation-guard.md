---
id: TASK-45921
title: Three Tests/DB hard-delete nodes bypass the semantic message mutation guard
status: To Do
assignee: []
created_date: '2026-12-11 13:24'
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
- [ ] #1 Each node deletes through the sanctioned route and keeps every cascade and sync-log assertion it was written for
- [ ] #2 The three nodes pass, and a negative control (the cascade or purge disabled) turns each red
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
