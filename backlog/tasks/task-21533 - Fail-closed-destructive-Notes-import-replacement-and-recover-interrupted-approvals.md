---
id: TASK-21533
title: >-
  Fail closed destructive Notes import replacement and recover interrupted
  approvals
status: In Progress
assignee:
  - '@codex'
created_date: '2026-08-24 06:13'
updated_date: '2026-12-11 18:18'
labels:
  - notes
  - import
  - safety
  - recovery
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make one-time Notes import safe when reversible content replacement is unavailable, and preserve the exact approved authority when execution is interrupted after durable admission.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Import once never authorizes irreversible replacement of an existing note body; explicit folder-placement-only updates remain available and are labeled truthfully in review, progress, and receipt copy.
- [x] #2 An interrupted import retains the exact approval. Durable nonterminal work can resume without duplicating effects; verified terminal work shows its existing receipt; unreadable receipt state does not authorize writes or expose private data.
- [x] #3 A failure before durable admission returns to the same review only when no session was started or absence is verified. A failed read or a previously admitted session going missing never grants a fresh approval.
- [x] #4 A fresh Library visit in the same app can reopen active progress, recovery, or the latest receipt. New selection cannot supersede unresolved authority, detached views receive no late updates, and app shutdown joins admitted work before storage teardown.
- [x] #5 Real SQLite and mounted-controller tests prove existing content is preserved, resumed effects are not duplicated, private content is not exposed, and the UI remains responsive.
- [x] #6 A folder-only import preserves prior content-matching evidence. An unchanged source stays recognized, and a source that changed and was only filed still defaults to Create new.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Design: [Notes import safety and recovery](../../Docs/superpowers/specs/2026-08-23-notes-import-safety-recovery-design.md).
Plan: [December implementation plan](../../Docs/superpowers/plans/2026-12-10-notes-import-safety-recovery.md).

1. Repair the focused test fixtures and stale backup-inventory assertion without bypassing profile admission.
2. Pin and enforce folder-only Library approval, truthful progress/receipt copy, and preservation of repeat-import evidence.
3. Add read-only exact-approval inspection and retry that requires the existing durable session.
4. Retain and recover the exact approval on one app-owned coordinator; wire view reattachment and shutdown.
5. Run affected tests and private-profile route verification, update the Notes guide, and record the actual results before closing the task.

ADR required: yes — amendment
ADR path: [backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md](../decisions/059-notes-folder-import-and-device-local-sync-ownership.md#amendment-2026-12-10-import-once-execution-and-recovery)
Reason: App-session import ownership and shutdown cross the Library screen lifecycle; no schema, lasting-sync, or server-contract change.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented the [ADR-059 app-session import amendment](../decisions/059-notes-folder-import-and-device-local-sync-ownership.md#amendment-2026-12-10-import-once-execution-and-recovery) for local Database Notes. No schema migration, restart recovery, lasting-sync policy, or server API change.

- Import once can create notes or attach reviewed folder placements. It cannot replace existing content. Folder-only receipts do not supersede earlier content fingerprints. Review, progress, and receipts distinguish created notes from existing notes filed.
- One lazy app-owned coordinator keeps the exact approval and storage binding. Recovery verifies the receipt without writing; explicit retry can touch only the same session. Retired picker and queued retry events cannot apply newer authority. Shutdown joins the worker before SQLite retirement.
- Rebased on `origin/dev` at `2bb0e6277d`. Passed 766 Notes executor/receipt/plan tests, 207 focused import UI/state and app lifecycle tests, 334 architecture/design-token checks, 220 picker/modal checks, and five relevant sync-journey cases. All 39 canvas tests passed after the final wording change. Preflight, the pinned Ruff baseline gate, scoped format checks, and diff checks passed.
- Native backup/restore proves notes and folder placements transfer without restoring the device-local approval ledger. Keyboard checks used Textual Pilot at 60 and 120 columns on isolated profiles. Mounted production tests exercised a fresh Library visit, actual SQLite commits, and app shutdown. Independent review found an applied-membership replay case and a stale retry gesture; both have regression coverage.

Kept In Progress: broader adjacent Notes preview and lasting-sync lifecycle probes hit older profile-fixture failures. The full suite, hosted CI, and an interactive terminal smoke run were not performed. Changes were grouped into implementation and verification closeout instead of per-milestone commits.

Follow-up on `origin/dev` `9d8a9e2f55`: retained TASK-34000.30's destination reveal for ordinary completed imports that created a note. Filed-only, partial and count-only recovery receipts use the normal Notes list. Stale button presses cannot change a different receipt or hidden Notes route. No additional ADR or product sync change.

All 67 previously affected Notes preview/lifecycle tests passed after restoring guarded fixtures and current boot evidence; 4 mounted production import lifecycle tests passed in the same run. Keyboard entry to a fresh Library screen and retry after a real SQLite write passed at 60 and 120 columns. The 767 storage/planner tests, native backup, architecture checks, Ruff ratchet and preflight also passed.

The whole `test_library_notes_files_sync_journey.py` file had 33 inherited failures vs. 37 on clean `dev`; all 33 node IDs and failure reasons matched. The branch fixed the four Import once cases. Whole-file cleanup is tracked by TASK-34000.30.15. Kept In Progress under the repository's broader verification requirements; no full repository sweep, manual PTY smoke, or hosted CI was run.

PR preparation: rebased onto `a97a8d5a5b`. Preserved the four repaired Import once journey cases in `Tests/UI/test_library_note_import_flow.py` (all four passed); kept the legacy suite identical to `dev` pending TASK-34000.30.15. Verified the unchanged light-lane selector chooses the focused file, not the legacy whole file.

Self-review of PR #4097: a pending Library Mount could reach the Notes import coordinator after app teardown drained it, failing the Skills and Search routes in the UI lane. A closed coordinator now declines the late subscription without reopening command admission. Repeat-import review selects only the existing note's title and version, not its body or keywords. A gated production mount and a real SQLite authorizer reproduced the two issues before their fixes and passed afterwards. Both changes implement the existing ADR-059 boundary.
<!-- SECTION:NOTES:END -->
