# ADR-394 — Automatic Reading List transfers

Accepted December 11, 2026 for TASK-1602.20. Extends [Reading List content](379-reading-list-content-sync.md) and the [per-device scheduler](387-background-database-notes.md).

## Decision

Settings offers recurring Reading List sync for the selected device. The server can read the transferred content. The local sync profile stores a digest of the confirmed home, account, enrollment, device, personal dataset, database identity, restore generation, bookmark authority and approved scope. No tokens or article text enter the approval. Always capture the live session afresh. A bookmark-only approval stays bookmark-only when the user later enables content. Stop and restart to include the new selection. A full approval requires the same content selection to remain present.

Check after startup and every minute while Chatbook runs in Server mode in the Default workspace. Run off the UI loop under the existing maintenance and Collections locks. A busy or unavailable library can retry on the next tick. Use the existing bookmark exchange before the content exchange. Preserve version checks, review, quotas and integrity checks on explicitly kept files. Never resolve a conflict automatically or enroll a missing dependency. A link can wait for a verified Note or Media target. The separate Notes and Media schedules run first if enabled. Stopping the schedule leaves manual sync and other products unchanged.

## Alternatives

Following the latest selection without a new confirmation would allow a bookmark-only approval to publish files. Creating a second copying service would bypass the native owners. Sending the whole Notes library to satisfy a link would exceed Reading List consent.
