# ADR-394 — Automatic Reading List sync

Accepted December 11, 2026 for TASK-1602.20. Extends [Reading List content](379-reading-list-content-sync.md) and the [application sync timer](387-background-database-notes.md).

## Decision

After bookmark enrollment, Settings can approve recurring transfer for this device. Default to off. Store a digest on its existing personal sync profile covering the current home, account, credential, device, enrollment, local library and exact native content selection. Include the kept-copy store and link targets for content sync. A changed selection pauses the old grant. Stop and start again to authorize the new scope. Stopping works while the home is unreachable and leaves manual selections intact.

Check at startup and each minute from Default on the authenticated home while Chatbook runs. Run after the independently selected Notes and Media passes. Recheck the grant under the existing Collections lock before sending. An admitted pass can finish. Invoke either the bookmark exchange or the content exchange, which already runs bookmarks first. Keep the native conditional writes, review queue, missing-target holds, quota and byte verification. Never enroll, decide conflicts or permanently purge on a timer.

## Alternatives

Extending manual consent automatically could publish reading activity or offline files without approval. A second bookmark scan would duplicate work and bypass the richer review path. Local edit triggers alone miss server-only changes.
