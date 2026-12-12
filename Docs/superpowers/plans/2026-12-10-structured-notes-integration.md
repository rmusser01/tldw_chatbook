# Structured Notes current-dev integration — 2026-12-10

Published source: `5afd95ddf931b4a0c5a856f7ca9edb6018c7fd0a`; common base: `74cf92e2f807250fbc07ff7a1ed272bd8d0a80a3`; pinned target: `dd2ef076d9492add70a9334fe8eefc19985dda39`. Continue existing draft PR3096 with its full approved feature. Root explicitly directs that merged dev identities remain unchanged despite the older-date default in lessons-backlog-hygiene. The complete feature block moves to retain earlier-ID dependencies; historical notes and physical/deferred status remain.

| Original feature task | Integration task | Disposition |
| --- | --- | --- |
| TASK-34564 | [TASK-45738](../../../backlog/tasks/task-45738%20-%20Preserve-structured-note-source-in-sync-and-File-Notes.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34565 | [TASK-45739](../../../backlog/tasks/task-45739%20-%20Define-structured-document-engine-contracts-and-conformance-fixtures.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34570 | [TASK-45740](../../../backlog/tasks/task-45740%20-%20Qualify-structured-formatting-in-native-editor-undo-history.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34571 | [TASK-45741](../../../backlog/tasks/task-45741%20-%20Persist-structured-note-language-through-canonical-storage-and-Notes-APIs.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34651 | [TASK-45742](../../../backlog/tasks/task-45742%20-%20Preserve-negotiated-source-language-in-Notes-clients.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34652 | [TASK-45743](../../../backlog/tasks/task-45743%20-%20Recover-exact-Notes-drafts-with-language-across-restart.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34653 | [TASK-45744](../../../backlog/tasks/task-45744%20-%20Preserve-structured-source-and-language-in-portable-note-imports-and-exports.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34654 | [TASK-45745](../../../backlog/tasks/task-45745%20-%20Qualify-source-preserving-Python-document-engines.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34655 | [TASK-45746](../../../backlog/tasks/task-45746%20-%20Bound-structured-document-checks-with-worker-ownership-and-deadlines.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34656 | [TASK-45747](../../../backlog/tasks/task-45747%20-%20Integrate-structured-document-checking-into-Library-Notes.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34657 | [TASK-45748](../../../backlog/tasks/task-45748%20-%20Expose-structured-source-downloads-and-portable-note-exports.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34658 | [TASK-45749](../../../backlog/tasks/task-45749%20-%20Qualify-structured-Notes-across-editors-sync-files-and-recovery.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34818 | [TASK-45750](../../../backlog/tasks/task-45750%20-%20Enable-durable-server-readable-Notes-sync-in-Chatbook.md) | Moved as one ordered feature block; merged dev records retained |
| TASK-34911 | [TASK-45751](../../../backlog/tasks/task-45751%20-%20Rebase-structured-Notes-PR-3096-onto-dev-and-review-the-integration.md) | Moved as one ordered feature block; merged dev records retained |

ADR194 retains its identity and approved rationale. Current allocation/refusal specifics belong in an integration amendment, not a rewritten historical decision. No new standalone ADR for the direct current-owner port; ADR126/194/232/239/296/353 apply.

The current task plan is TASK-45751. Source-port ledger and exact command/source receipts are retained under `/private/tmp/structured-notes-pr-resume-2026-12-10/c-integration`; every original feature path and hunk starts pending until its final current owner is recorded. Staged storage/archive commits precede UI qualification; no intermediate stage is publication-ready.

## Refusal boundary correction

2026-12-10 Root scope correction: refusal occurs after the existing ordinary admitted connection, before logical schema/data migration, repair, seeding or index changes. Existing SQLite journal/permission/connection setup remains allowed. Preserve the logical catalog, all rows and exact note source; do not claim all filesystem bytes unchanged. Read live WAL through that normal owner; do not add primary read-only authority, recovery-owner borrowing, immutable-WAL probing, cross-lineage conversion or blanket refusal of native historical WAL stores. Reject the divergent unreleased feature81 lineage with a fixed actionable notice. This supersedes step15 only where it said before any write/byte preservation; all other safety and qualification limits remain.

The first partial renumbering (34564→45705, 34565→45706, 34818→45707, 34911→45708) was superseded by the ordered full-block mapping above. CLI receipts retain that history. All original task bodies and physical/deferred status remain; only IDs, dependent references and current-accounting notes changed.
