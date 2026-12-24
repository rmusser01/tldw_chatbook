# ADR-399 — Reviewed sync recovery in Settings

December 12, 2026 · TASK-1602.28

## Decision

Settings provides one entry for the seven personal library families. Use the existing selection and confirmation paths for retry. Selection of a family never grants enrollment or a new background permission. Compare individual records privately. Do not persist previews in Settings, transfer file bytes into a dialog, or include payloads in diagnostics.

Keep [product transaction ownership](414-production-sync-owner-transactions.md), [file custody](378-native-chat-attachments-and-managed-media-originals.md), and the existing Reading, collection, prompt and Research decisions. The native owner verifies the selected account, store and both versions again on confirmation. A pending change may be rebased on the reviewed predecessor for ordinary conditional publication, or the reviewed incoming version may be applied with its receipt. Never drop a frozen request with an uncertain result. Do not use a new mutation to resolve missing history, an unverified identity, a permanent deletion or an immutable Chat message. Existing first-link adoption rules still govern unrelated Notes with matching IDs. Resolve one eligible conflict at a time. Recheck via the normal exchange.

## Alternatives

A single cross-product overwrite could lose dependencies, bypass Undo or recreate a permanently deleted Note. A second persistent conflict store would duplicate private data and become stale independently of owner receipts. A combined view therefore delegates to each owner. An unavailable library cannot block inspection of another.
