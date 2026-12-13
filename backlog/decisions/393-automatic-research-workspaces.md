# ADR-393 — Automatic sync for owned Research workspaces

Accepted December 11, 2026 for TASK-1602.16.12. Extends [workspace ownership](382-owned-workspace-sync.md), [Studio history](390-studio-artifact-history.md) and the [device timer](387-background-database-notes.md).

## Decision

An installation may explicitly authorize repeated exchange of its current owned workspace selection in Settings. This includes the owner's shared originals. Show every selected category, including rich Chat and Studio files, before confirmation. Existing installations start off. Adding a workspace category clears the approval. Bind the grant to the local enrollment, credential, native stores and exact choices using an opaque digest in the existing sync profile. Keep enrollment revisions and cursors intact. Never enable a category during a scheduled pass.

Use the app's existing deferred worker while in Server mode on the enrolled home in Default. Check after startup and every minute including when only the home has changes. Run after the independently approved libraries. Exchange workspace metadata first, then ordered sources, conversations, Quick Note links and Studio outputs. Rich Chat and Studio files each replace their simpler exchange. Personal Notes still owns Note bodies and Media still owns library originals. Missing prerequisites hold the affected work. Use the same native conditional writes, file verification, shared WorkspaceDB lock, Undo and review rules as manual sync. Skip overlapping ticks. Recheck approval after capture before dispatching each product. Stopping leaves manual exchange enabled and an admitted exchange may finish.

## Alternatives

Automatic enrollment by default would disclose existing drafts without permission. Independent timers could race on the same workspace store or publish references before their targets. A scheduler that reacts only to local writes would miss server-only edits. A background approval covering future categories would silently expand what collaborators can see.
