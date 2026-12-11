# ADR-382 Console-approved external folder access

Accepted · December 10, 2026

## Context

Ordinary Console turns capture their workspace roots and acquire a worktree activity claim before tool execution. A user might approve a local directory only after the assistant starts working. A later folder pin changes the workspace's saved authority and may schedule Change Review preparation. Each action needs a decision tied to the exact user-visible folder scope.

## Decision

1. A foreground Console turn may request read-only search and reads in named local folders. The existing Console decision host settles the individually reviewed scope for the current runtime attempt. The grant covers the reviewed directories and operations and binds the approved provider route. Live tool policy, exclusions and Stop can withdraw access. Temporary roots stay in this tool's scope.
2. Use the original turn's activity claim where it covers an approved operation. Otherwise acquire finite additional read coverage through the same arbiter after approval. Admit the complete operation against live work and recovery protection while treating overlap with the original turn as owned. Physically drain the worker and publish or discard its result before releasing the additional coverage. Keep the approval wait free of the additional read coverage.
3. Verify each target through the confined worker and limit actual scan work. Use app-issued match references for follow-up reads. Send scoped evidence only through its approved route during that attempt. Project status-only metadata to ordinary hooks and diagnostics. The card explains that returned evidence may be kept in chat history and enabled trace capture. Post-generation model helpers must prove the same destination before sending an answer based on that evidence.
4. Allow a separate, single-use **Pin folder** decision. The canonical workspace registry validates and inserts the read-only binding in one transaction, with insert-time conflict checks shared by Settings. Ordinary later turns admit the pin under their own workspace and policy capture. Existing Change Review preparation may start after commit when enabled, and the pin card discloses it.

This adds a user-reviewed Console entry point to ADR-028 and a bounded read admission path to ADR-285. ADR-340 continues to govern ordinary workspace tool roots.

## Alternatives considered

- Reusing an opaque activity claim for each external request would serialize unrelated Console work. Finite read coverage gives the arbiter the actual scope and lets independent work proceed.
- Creating a saved workspace binding for each temporary search would couple ordinary tool authority and workspace history to transient discovery. A turn-owned grant expires with its attempt and a separate pin records a durable user decision.

## Qualification

The first implementation milestone exercises the mid-turn read claim through a live Console turn, with its own writable project inside the external folder, separate writer contention, and physical drain after Stop. Qualify verified file opens on each supported platform before advertising the operation there.

[Design](../../Docs/superpowers/specs/2026-12-10-console-external-file-search-design.md) · [Implementation plan](../../Docs/superpowers/plans/2026-12-10-console-external-folder-access.md) · [ADR-028](028-settings-workspaces-category-and-folder-roots.md) · [ADR-235](235-console-approval-interaction-and-feedback.md) · [ADR-285](285-native-phased-agent-workflows.md) · [ADR-340](340-console-run-admitted-local-path-authority.md)
