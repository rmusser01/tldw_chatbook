---
id: TASK-21533
title: >-
  Fail closed destructive Notes import replacement and recover interrupted
  approvals
status: In Progress
assignee:
  - '@codex'
created_date: '2026-08-24 06:13'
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
- [ ] #1 Import once never authorizes irreversible replacement of an existing note body; explicit folder-placement-only updates remain available and are labeled truthfully in review, progress, and receipt copy.
- [ ] #2 An interrupted import retains the exact approval. Durable nonterminal work can resume without duplicating effects; verified terminal work shows its existing receipt; unreadable receipt state does not authorize writes or expose private data.
- [ ] #3 A failure before durable admission returns to the same review only when no session was started or absence is verified. A failed read or a previously admitted session going missing never grants a fresh approval.
- [ ] #4 A fresh Library visit in the same app can reopen active progress, recovery, or the latest receipt. New selection cannot supersede unresolved authority, detached views receive no late updates, and app shutdown joins admitted work before storage teardown.
- [ ] #5 Real SQLite and mounted-controller tests prove existing content is preserved, resumed effects are not duplicated, private content is not exposed, and the UI remains responsive.
- [ ] #6 A folder-only import preserves prior content-matching evidence. An unchanged source stays recognized, and a source that changed and was only filed still defaults to Create new.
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
