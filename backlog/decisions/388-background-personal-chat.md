# ADR-388 — Background exchange of saved personal Chat history

Accepted December 11, 2026 for TASK-1602.18. This extends [personal Chat](377-production-sync-owner-transactions.md) and the [per-device timer](387-background-database-notes.md).

## Decision

After enabling personal Chat, a device can grant recurring access to its current Chat selection in Settings. Keep this local approval separate from Notes. Store the native target digest in sync profile metadata beside the selection. The digest covers the home, account, workspace, enrollment, credential binding, databases, storage generation and selected Chat features. [Attachments](378-native-chat-attachments-and-managed-media-originals.md) require the existing explicit selection and a recurring confirmation that names files. Adding attachments to a text selection invalidates the previous recurring approval. Neither Research workspace Chat nor any other product is enabled by this action.

Run a bounded pass after startup and every minute while Chatbook is open in Server mode on the enrolled account and Default workspace. Check consent again after local preview, skip busy ticks and serialize with manual Chat runs. Keep deletion recovery and Notes independent. The existing owner handles both histories, publication receipts, retries and review. Unsettled replies and deletions awaiting Undo retain their existing holds. Settings shows the latest safe result for the approved target. Stop prevents additional runs. An admitted pass can finish.

## Alternatives

Enabling every enrolled product automatically would change consent on existing devices. Listening only to Console edits would miss remote-only changes. A separate background publisher could bypass Undo or send an incomplete conversation. The native owner and app timer already provide those boundaries.
