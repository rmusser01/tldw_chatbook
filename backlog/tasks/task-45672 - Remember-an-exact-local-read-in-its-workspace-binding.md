---
id: TASK-45672
title: Remember an exact local read in its workspace binding
status: Done
assignee:
  - '@codex'
created_date: '2026-12-10T15:36:50Z'
labels:
  - console
  - permissions
  - approvals
dependencies: []
references:
  - backlog/decisions/440-remembered-local-read-approvals.md
  - backlog/docs/task-45672-local-read-approval-decisions.md
  - Docs/Architecture/mcp-hub.md
  - Docs/Architecture/console-file-authority.md
  - backlog/decisions/174-workspace-binding-exclusions.md
  - tldw_chatbook/Agents/local_tool_provider.py
  - backlog/decisions/300-local-agent-tool-permission-boundary.md
  - backlog/decisions/110-cross-provider-fallback-and-history-projection.md
  - backlog/decisions/052-console-conversation-memory-and-compaction-policy.md
  - backlog/decisions/136-scoped-child-progress-and-supervisor-relay.md
  - backlog/decisions/334-console-chat-fork-copy-and-authority-boundary.md
  - backlog/decisions/068-console-text-selection-and-annotations.md
  - Docs/Architecture/rag.md
  - backlog/decisions/073-notes-sync-round-trip-and-interoperability-constraints.md
  - backlog/decisions/126-complete-local-backup-and-recovery.md
  - https://antigravity.google/docs/permissions/
priority: high
updated_date: 2027-01-01 21:40
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let a Console user approve repeated reads of a specific file and line range without approving the whole `fs_read` tool. The same relative path can refer to a different project after a workspace switch.

This task covers when a named local folder read qualifies for saved approval. The [design reference](../docs/task-45672-local-read-approval-decisions.md) preserves the related decisions on approval management, agent coordination, and handling content after a read. A read approval grants no permission to forward content to another destination.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer Remember this read only for a reviewable direct path in a named local binding. Show the workspace, folder, path, range, profile and credential-free provider and endpoint. Explain that later edits and regular-file replacements at the same path are covered.
- [x] #2 Reuse requires the same tool definition, workspace, verified folder binding, permission profile, path, provider and endpoint. A leading ./ or a model change at that destination keeps the match. Symlinks, scratch and SSH paths cannot use it.
- [x] #3 Under Ask, lines 1–40 cover 12–18 after an edit but leave 30–50 subject to confirmation. Combine separately revocable ranges only when every requested line is covered. Allow once never expands coverage.
- [x] #4 A fixed range never covers an open-ended request. Remembering a read through end of file requires a notice that later additions are included.
- [x] #5 Recheck access at use. Off, the kill switch, exclusions, sensitive paths, applicable declines and mandatory confirmations take precedence. Paused, revoked or expired grants contribute no coverage.
- [x] #6 The card explains helper reuse. A helper can reuse matching coverage only when its own current policy permits the read without confirmation.
- [x] #7 Console labels each covered read Saved approval used. Details show the requested and contributing ranges, destination and a link to manage the approvals individually in Settings.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/440-remembered-local-read-approvals.md
Reason: Saving consent for a file range adds a private permission record and a new decision shared by Console, Settings and local tool dispatch.

1. Test inclusive line coverage and independently expiring, revocable records scoped to the verified folder, file, tool, profile and destination.
2. Capture reviewable direct paths on Ask cards. Recheck policy, destination, file authority and exact scope at dispatch, including helpers and mixed batches.
3. Show saved use on Console results and support individual removal in Tools & MCP. Verify targeted provider, worker, UI and backlog checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented direct local fs_read approvals under ADR-440. Store independent 30-day ranges beside the permission store. Recheck current binding, access, tool definition, profile and endpoint at dispatch. Only the pinned file worker consumes saved coverage. The Console card shows the scope, tool results show saved use and Settings removes individual grants.

Tests use real local workers, the permission service and mounted Textual components. Unresolved destinations and platforms without no-follow directory operations use ordinary review. This change stops automatic fallback for the current run after a remembered read. The wider design for transferring history, notes and backups remains separate.

Final review verified ADR-440 against all seven criteria. Isolated batch decisions by call ID and nested runs by scope. Overlapping declines take precedence over later tool grants, helper confirmation takes precedence over session access, and saved consent requires a live kill-switch check. The targeted run passed 292 tests, the final saved-read file passed 20 including the additional platform fallback case, and six relay tests passed. Worker regeneration, module budgets, ADR and backlog validation passed. Ruff found no new violations against the existing baseline.

PR #4717 preflight review. The only new diagnostic in Agents/local_tool_dispatch.py logs a fixed warning when saving a read approval fails. It includes no file path, content, credentials, destination or exception details and adds no persistent sink. Regenerated the inventory after reviewing the statement. Guarded Settings refresh against unmount during the store read, handled optional paths and approval cards explicitly, and verified 29 targeted tests plus the Textual, Ruff and mypy checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
