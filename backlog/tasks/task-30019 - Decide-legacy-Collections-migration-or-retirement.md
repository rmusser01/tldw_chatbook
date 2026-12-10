---
id: TASK-30019
title: Decide legacy Collections migration or retirement
status: Done
assignee:
  - '@codex'
created_date: '2026-09-03T03:04:00Z'
updated_date: '2026-12-10T20:43:40Z'
labels:
  - library
  - collections
  - legacy
  - adr
  - decision
dependencies:
  - TASK-18919
references:
  - TASK-18919
  - Docs/superpowers/specs/2026-09-01-collections-followup-backlog-design.md
  - backlog/decisions/113-collections-capture-authority-and-legacy-boundary.md
  - backlog/decisions/380-editable-personal-collections-and-reviewed-import.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Inventory the v1 schema, code reachability, compatibility promises, and downgrade paths using only repository evidence and synthetic fixtures. No real-user database, telemetry, row count, path, identifier, name, item text, URL, or membership is inspected or collected. Compare at least: retained export-only recovery, explicit user-approved migration into captures, and retirement after a defined release/notice window. The task produces a new accepted ADR defining authority mapping, canonical-URL collisions, membership handling, consent, backup/export requirements, rollback, retention, privacy boundaries, and removal gates. No legacy data is mutated or deleted in this decision task. Atomic implementation tasks are created only after the ADR selects an outcome.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Repository code/schema/recovery reachability, compatibility promises, and downgrade behavior are inventoried with synthetic fixtures only; no real-user data or telemetry is inspected.
- [x] #2 Retained export-only recovery, explicit user-approved capture migration, and time-bounded retirement are compared with evidence and stated trade-offs.
- [x] #3 A new accepted ADR selects the lifecycle and defines authority mapping, canonical collisions, memberships, consent, backup/export, rollback, retention, privacy, and removal gates.
- [x] #4 The decision task mutates or deletes no legacy data and changes no production lifecycle.
- [x] #5 Any approved implementation is decomposed into atomic Backlog tasks only after the ADR selects an outcome; those tasks do not reference uncreated future IDs.
- [x] #6 Decision evidence, ADR linkage, documentation checks, and task closeout satisfy repository DoD.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/380-editable-personal-collections-and-reviewed-import.md
Reason: the owner approved a distinct editable, mixed-member collection with explicit legacy import in both products. Inventory native recovery, parent/member fields and synthetic archive cases. Record alternatives, consent, rollback, retention and verification. Create the implementation task after accepting the ADR.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
ADR-380 records the owner's choice of an editable personal collection with reviewed import, the original source and export, and the evidence behind the alternatives. The review used only the installed schema, read-only recovery path and synthetic fixtures. TASK-30019.1 implements the decision in Chatbook and tldw_server. The original v1 rows remain intact across edits and recovery. See backlog/decisions/380-editable-personal-collections-and-reviewed-import.md and Docs/Development/Personal-collections-sync.md.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Accepted editable mixed personal collections with explicit import. Keep the original reader and complete export. The implementation is tracked in TASK-30019.1.
<!-- SECTION:FINAL_SUMMARY:END -->
