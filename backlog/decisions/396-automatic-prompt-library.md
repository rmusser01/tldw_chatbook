# ADR-396 — Automatic sync of saved prompts and recipes

Accepted December 11, 2026 for TASK-1602.22. Extends [Prompt Library ownership](381-prompt-library-artifact-sync.md) and the [device timer](387-background-database-notes.md).

## Decision

Require an explicit per-device start for automatic Prompt Library sync. Bind approval to the enrolled home, account, credential, installation and native Prompt Library selection. Keep the digest in the existing profile and recheck it under the Prompt Library lock. Stopping can happen offline and preserves manual enrollment. An active exchange may finish.

While Chatbook runs on that server in Default, check at startup and every minute even without local writes. Reuse the native conditional exchange, receipts, conflict decisions and recovery guards. Transfer saved text, exact authored definitions in either dialect, metadata, keywords and Trash state. Never render or execute recipes, transfer draft or runtime values, or choose between conflicting edits. Report counts and retry status without including prompt content.

## Alternatives

Implicitly scheduling every manual enrollment could publish private instructions without consent. Watching local edits alone misses remote changes. Recompiling received recipes would change authored definitions and could interpret a foreign format incorrectly.
