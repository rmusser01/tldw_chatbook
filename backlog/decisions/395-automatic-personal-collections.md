# ADR-395 — Automatic personal collections

Accepted December 11, 2026 for TASK-1602.21. Extends [editable personal collections](380-editable-personal-collections-and-reviewed-import.md) and [the Collections timer](394-automatic-reading-list.md).

## Decision

Each enrolled installation can explicitly start or stop automatic personal collection sync. Store a separate digest on the personal profile for the reviewed selection, native library and installation binding, authenticated home and credential. Check the local profile and native selection before dispatch, including under the existing Collections lock. Stop works with the home unreachable. An admitted exchange can finish. Manual enrollment survives stopping.

Run on the existing startup and minute timer in Server mode in Default after the independent Reading List check. Exchange only editable documents, including member labels, order and portable references. Use the same conditional revisions, durable retries, archive and restore, ancestry checks and manual conflict choices. Keep all legacy imports and relinking explicit.

## Alternatives

Sharing Reading List consent could reveal membership without permission. A separate timer would compete for the same database lock. Checking only for local edits would miss remote changes.
