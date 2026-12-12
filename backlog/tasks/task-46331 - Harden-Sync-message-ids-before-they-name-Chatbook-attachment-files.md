---
id: TASK-46331
title: Harden Sync message ids before they name Chatbook attachment files
status: To Do
assignee: []
created_date: '2026-12-12 12:19'
labels:
  - sync
  - chatbooks
  - security
  - hardening
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
This is latent, not exploitable today.

A chat message created by Sync takes its id straight from the Sync stable key. On origin/dev 87e7233194, `CharactersRAGDBChatSyncSource._split_chat_sync_stable_key` (`Sync_Interop/chat_sync_source.py:665-672`) splits `conversation_id:message_id` at the first colon and checks only that both parts are non-empty. `append_chat_message` (line 732+) then stores a new message under that id. So an id can contain `/`, `..`, `\` or further colons.

The Chatbook exporter names attachment files from the message id: `ChatbookCreator._export_message_attachments` writes `attachments/<message_id>-<position><ext>` (`Chatbooks/chatbook_creator.py:1162-1163`). An id like `../../x` would write outside the export work folder, and on Windows an id with a colon would be read as an NTFS stream name. Conversation files avoid this with `_safe_conversation_file_id` (line 1226-1236): sanitize, validate, else a hash.

Why this is not reachable today, per the PR #4160 security review:
- the Sync payload carries no attachments (`Sync_Interop/envelope_applier._normalize_payload`, line 270+, keeps only role, content, the continuation, thinking blocks and generation state);
- Console edits never change a message's attachments.

A future path that attaches bytes to a Sync-created message would make it real.

Source: local review of PR #4160, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Sync refuses, or normalizes, a message id that is not a safe shape (for example one with path separators, `..`, a colon or control characters) before it is stored
- [ ] #2 The exporter names attachment files from a sanitized id, as it does for conversation files, so no stored id can place a file outside the attachments folder
- [ ] #3 Tests cover both: an unsafe Sync key is refused or normalized, and exporting a message with an unsafe id keeps its attachment inside the bundle
<!-- AC:END -->
