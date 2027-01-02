---
id: TASK-220
title: Sync chat message images through Sync v2 attachments
status: Done
assignee:
  - '@codex'
created_date: '2026-07-13 09:30'
updated_date: '2026-12-02 23:41'
labels:
  - sync
  - console
dependencies:
  - TASK-57
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console image messages (PR #621) sync text-only: the Sync v2 chat enqueue passes content fields and skips image bytes by design. Once the Sync v2 attachment upload client (task-57) is available, carry chat message images through it so a synced conversation round-trips its images. Depends on task-57. Image-only messages (no text content) currently do not enqueue to Sync v2 at all, because the enqueue guard skips any message where `not message.content`, so the receiving side is missing the message entirely, not just its image.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Sending an image message enqueues its image via the Sync v2 attachment path alongside the chat message
- [x] #2 Restore/pull rehydrates the image on the receiving side (chip renders; bytes present)
- [x] #3 Text-only fallback preserved when the attachment API is unavailable
- [x] #4 New explicitly attached documents and ordered images retain their original stored bytes, MIME types, and portable filenames when reopened on either enrolled product.
<!-- AC:END -->

## Implementation Plan

1. Qualify the separate attachment-enabled Chat contract against the authenticated home and register this device without changing plain Chat compatibility.
2. Freeze the ordered native originals with their append, verify parent-bound bytes on download, and commit their projection with its native receipt.
3. Preserve picked filenames and explicit file attachments in the ordinary Console while retaining insertion as text.
4. Test legacy homes, native chips, attachment-only turns, interrupted transfer, Undo and both real HTTP directions.
ADR required: yes
ADR path: backlog/decisions/378-native-chat-attachments-and-managed-media-originals.md
Reason: extends ADR-414 to explicitly selected original files bound to portable messages.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Console preserves ordered images and explicitly attached original files, including a filename in the primary slot and zero-byte documents. Existing editable text insertion is preserved. Settings records attachment consent for the enrolled device. The Chat owner freezes bytes with its append and verifies the full ordered manifest before applying the saved message and its receipt. Insufficient quota, unavailable bytes and unfinished Undo keep their records available for retry. [ADR-378](../decisions/378-native-chat-attachments-and-managed-media-originals.md)

The mounted Settings companion upgraded a previously text-only Chat device, exchanged mixed image and document messages in both directions with a private live home, and reopened history on an initially empty second installation. The native regression run passed all 76 attachment, legacy image, SQL table, trigger and index checks. It covered a lost first pull response, a missing original and its dependent reply, independent progress, retry, and reopened bytes. A mounted Console picker kept the original file after the selected path was removed. [Paired product verification](../../Tests/Sync_Interop/test_settings_binary_companion.py) · [Native attachment cases](../../Tests/Sync_Interop/test_chat_attachments.py)
<!-- SECTION:NOTES:END -->
