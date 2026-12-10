---
id: TASK-45782
title: Converge Chatbook Notes database histories on native open and restore
status: Done
assignee:
  - '@codex'
created_date: '2026-12-10T17:11:26Z'
updated_date: '2026-12-10T18:34:43Z'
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
- [x] #1 Native open and detached restore recognize both historical catalogs, including the reused version numbers, and reach the same supported schema.
- [x] #2 Populated user rows, sync receipts, Console preferences and search survive upgrade, reopening and recovery.
- [x] #3 Unknown or mixed catalogs and interrupted migrations preserve the original database and version.
- [x] #4 Notes, Chat, attachments, managed Library media and Reading List bookmarks round-trip through Settings and both products' readers on the combined branches.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/376-converge-native-sync-schema-histories.md
Reason: installed database histories reuse native schema numbers.
Follow Docs/superpowers/plans/2026-12-10-sync-history-integration.md. Verify native upgrades, staged recovery and the paired product controls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
ChaChaNotes v98 recognizes the original installed catalogs before overlaying the missing migration history. Native open and detached restore use the same decision. Nine historical native inputs, the shared Subscriptions owner and retained backup aliases preserve user data, FTS, Console preferences and private receipts. A mixed catalog or failed migration leaves the original recoverable.

The local branch codex/sync-history-integration-20261210 is based on Chatbook dev 2fc70869d4 and pairs with server dev 5dc32728de. General Settings enrollment reserves an empty home. Notes, Chat, attachment bytes, managed Media originals and Reading List bookmarks use separately confirmed selections. Confirmed Notes deletion still reaches an offline installation and survives restoring older server and client files.

Verification on these branches included 45 native and detached history cases, 8 complete-profile backups, 76 owner inventory checks, 3 mounted Notes, 4 mounted Chat, 3 binary/shared-home, 2 Reading List and 8 first-link/deletion cases. The combined Settings and app architecture regression suite passed 326 checks. The prior raw-SQL setup for two message-generation metadata tests was changed to use the installed native mutation owners; all 38 message metadata and mutation coordinator cases passed. The optional briefing fixture requires initializing its configured Research DB. Its independent verification and the remaining portable families are recorded in the integration plan.

[ADR-376](../decisions/376-converge-native-sync-schema-histories.md) · [Delivery and verification](../../Docs/superpowers/plans/2026-12-10-sync-history-integration.md)
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Populated development and sync-checkpoint libraries now converge on the same installed schema through normal open and backup restore. The rebased products exchange Notes, Chat, files and Reading List bookmarks through their normal readers.
<!-- SECTION:FINAL_SUMMARY:END -->
