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

The Chatbook exporter names attachment files from the message id: `ChatbookCreator._export_message_attachments` writes `attachments/<message_id>-<position><ext>` (`Chatbooks/chatbook_creator.py:1162-1163`). The same raw name becomes the bundle's member path (`"file": f"content/conversations/attachments/{file_name}"`, line 1167). What an unsafe id would do:
- **`/` or `..`:** an id like `../../x` would write outside the export work folder.
- **A colon on Windows:** the write goes to an NTFS alternate stream. A scratch check here, 2026-12-12: writing `attachments/m1:x-0.png` left one empty file named `m1` and put the bytes in its stream. The zip is built from the folder listing, so the bundle would hold an empty `m1` and not the file its manifest names.
- **Any of `:<>"|?*` in a member name:** PR #4162's import rule refuses the whole bundle on such a name, so one bad id would make the entire export unimportable.

Conversation files avoid all this with `_safe_conversation_file_id` (line 1226-1236): sanitize, validate, else a hash.

Who can supply a message id: `add_message` accepts a caller-supplied `id` unchecked (`DB/ChaChaNotes_DB.py:14167`, `msg_data.get("id") or self._generate_uuid()`). On dev, two callers supply one:
- Sync (`chat_sync_source.py:776`), with the raw stable-key id described above;
- Console voice promotion (`Chat/chat_persistence_service.py:955`, 968), whose ids are uuid5 values from `derive_voice_promotion_identities` (`Chat/console_voice_promotion.py:1332-1348`) and so always a safe shape.

Every other caller lets the database generate a UUID.

Why this is not reachable today, per the PR #4160 security review:
- the Sync payload carries no attachments (`Sync_Interop/envelope_applier._normalize_payload`, line 270+, keeps only role, content, the continuation, thinking blocks and generation state);
- Console edits never change a message's attachments.

A future path that attaches bytes to a Sync-created message would make it real.

Source: local review of PR #4160, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Sync refuses, or normalizes, a message id that is not a safe shape (for example one with path separators, `..`, a colon or control characters) before it is stored
- [ ] #2 The exporter's attachment file name and member path are safe for every stored id (for example hash-named when the id is not a safe shape), as conversation files already are, so no id can place a file outside the attachments folder, write an NTFS stream, or produce a member name the importer refuses
- [ ] #3 Tests cover both: an unsafe Sync key is refused or normalized, and exporting messages whose ids contain `:` and `/` produces a bundle whose attachments are inside it and which imports
<!-- AC:END -->
