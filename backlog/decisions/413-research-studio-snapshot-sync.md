# ADR-413 — Saved Research Studio outputs

Accepted December 11, 2026 for TASK-1602.16.5. Amends section 4 of [ADR-322](322-research-workspace-authority-and-screen-boundaries.md) for saved Studio snapshots and extends [ADR-400](400-owned-workspace-sync.md). The companion server decision is ADR-160.

## Decision

WorkspaceDB owns the current local Studio snapshot for a summary, report, source comparison, set of flashcards or quiz. The home uses its existing workspace artifact API and native version history. The snapshot records what was saved to Studio. Publishing a separate Chatbook, deck or quiz remains an explicit action governed by its specialist owner. A learner's Study schedule and attempts stay there. Local drafts can be assembled on device using selected local source text. Only an explicit save adds a draft to the durable library.

The separate device selection `research_workspace_studio_v1` carries a completed Studio output in an acknowledged owned workspace, including a workspace shared by its owner. Each saved item gets a portable UUID. Matching names, titles, local IDs or payloads convey no right to overwrite an existing row. Native writes and conditional receipts commit together. Concurrent changes and diverging restored histories require review. Removing an output hides it in Studio and emits a content-free tombstone for enrolled replicas. It never deletes the source, a separately published Study record or another workspace.

Carry rendered text and structured study items together. Translate references through the acknowledged workspace source association and Media UUID. Unavailable references, unsupported payloads, drafts still being generated and incomplete records cannot replace a saved revision. Keep native version journals, review authority, credentials, generation settings, sharing rules, specialist IDs and export handles at their owner. Receipt of a document never generates a new answer, runs code or enrolls a learner.

## Alternatives

Creating Study decks, quizzes or published Chatbooks on receipt would enroll users in workflows they did not choose and duplicate independent edits. Exporting only Markdown loses answers, options and source relationships. A generic artifact vault would duplicate specialist owners. Limit this store to the workspace's own saved outputs.

Renumbering-Provenance: Drafted as ADR-383 and initially renumbered to ADR-408 in PR #4140. Renumbered again to ADR-413 because the older decision on llama.cpp model associations and projector authority retains ADR-408.
