---
id: TASK-45782
title: Converge Chatbook Notes database histories on native open and restore
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-10T17:11:26Z'
updated_date: '2026-12-10T17:20:54Z'
labels:
  - sync
  - migrations
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Upgrade populated current-dev and December 2 sync databases to one installed ChaChaNotes schema while keeping Notes, Chat, receipts and current Console data.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Native open and detached restore recognize both historical catalogs, including the reused version numbers, and reach the same supported schema.
- [ ] #2 Populated user rows, sync receipts, Console preferences and search survive upgrade, reopening and recovery.
- [ ] #3 Unknown or mixed catalogs and interrupted migrations preserve the original database and version.
- [ ] #4 Notes, Chat, attachments, managed Library media and Reading List bookmarks round-trip through Settings and both products' readers on the combined branches.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/376-converge-native-sync-schema-histories.md
Reason: installed database histories reuse native schema numbers.
Follow Docs/superpowers/plans/2026-12-10-sync-history-integration.md. Verify native upgrades, staged recovery and the paired product controls.
<!-- SECTION:PLAN:END -->
