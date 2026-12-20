---
id: TASK-47960
title: Fix the image-fields store test red PR 4140 left on dev
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-20 15:12'
updated_date: '2026-12-20 15:12'
labels:
  - console
  - attachments
  - dev-red
dependencies: []
references:
  - Tests/Chat/test_console_chat_store.py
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
- [ ] #1 The cause of the red is shown from #4140's diff, with whether a user's image bytes are lost on save
- [ ] #2 A Console message with a named image, saved through the real persistence service, reads back with the same bytes, MIME type and name through the resume read
- [ ] #3 The test fails if the save drops the image bytes, shown with a temporary mutation
- [ ] #4 The whole test file, #4140's touched Chat test files and the predicted light tier pass, apart from reds shown to be local-only or present on dev without this change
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
