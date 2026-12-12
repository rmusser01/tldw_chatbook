# ADR-392 — Recurring exchange of managed Library files

Accepted December 11, 2026 for TASK-1602.19. Extends [verified file custody](378-native-chat-attachments-and-managed-media-originals.md), [scheduled Notes](387-background-database-notes.md) and [personal Chat consent](388-background-personal-chat.md).

## Decision

An installation may independently authorize recurring transfer of its selected Library Media records and managed originals. The Settings confirmation identifies the home and the files involved. Store an opaque target digest beside the native selection. Keep enrollment revisions, device sequences and cursors intact. A replacement account, credential binding, store, restore generation or enrollment cannot inherit the grant.

Use the existing deferred worker in the Default workspace on the selected Server account. Check after startup and once a minute, even with no local changes. Recheck consent after preview. Serialize the native Media exchange with manual transfers. Skip busy ticks, retry on a subsequent check and report verified counts or holds to Settings. Stopping prevents future automatic transfers. An admitted exchange can finish. Each product can keep working when another is unavailable.

Chat attachments remain part of the exact Chat selection. Including files on a text-only enrollment clears its prior recurring approval. The new confirmation explicitly includes attachments. Neither schedule implies the other. Both use the native authenticated file transports, ownership checks, receipts and digest verification.

## Alternatives

One global file switch would grant access to unrelated libraries. A second file copier would duplicate transfer recovery and could mistake a path for a managed original. Relying on local edit notifications would miss changes made only on the home.
