---
id: TASK-44362
title: Exercise cleanup after transaction admission fails in legacy Library recovery
status: Done
created_date: 2026-12-02 17:31
priority: low
references:
- Tests/Library/test_collections_legacy_recovery.py
- tldw_chatbook/Library/collections_legacy_recovery.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:54
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-08 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the focused recovery test with the production private connection factory. The test exits while constructing its substitute connection before simulating a failed BEGIN or observing closure.

Reached through Targeted repository regression → production owner in the named files. Affected code is test_path_recovery_closes_connection_when_transaction_setup_fails and its sqlite3.connect stand-in.

Evidence (measured). The targeted test raised TypeError for duplicate factory keyword arguments. Its wrapper passes factory=FailingBeginConnection and expands kwargs containing the production factory.

Smallest improvement. Inject failure through the active connection seam and preserve the ownership/lifetime assertions.

Related work. Searched the exact node, its factory error and legacy collection recovery tasks. No matching open fix was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fault happens during transaction setup on a real disposable database connection.
- [x] #2 The recovery path reports the intended failure and closes the opened connection before returning.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Inject the real abort failure at transaction admission and verify native cleanup without stopping at a stale test double.

ADR required: no
ADR path: N/A
Reason: Repair regression fixtures while preserving production behavior and the existing ownership contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A native SQLite authorizer refuses BEGIN on the real recovery connection. Removing the finally close made the attempted query succeed and failed the test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
