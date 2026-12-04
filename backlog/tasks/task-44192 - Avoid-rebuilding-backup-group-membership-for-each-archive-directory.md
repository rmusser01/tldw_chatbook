---
id: TASK-44192
title: Avoid rebuilding backup group membership for each archive directory
status: Done
created_date: 2026-12-02 17:03
priority: medium
references:
- tldw_chatbook/Backup_Recovery/group_selection.py
- tldw_chatbook/Backup_Recovery/archive_reader.py
- tldw_chatbook/Backup_Recovery/archive_writer.py
- tldw_chatbook/Backup_Recovery/capture.py
updated_date: 2026-12-02 19:22
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding NTS-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Back up or inspect a version 2 selection containing thousands of admitted directories. The group check repeatedly allocates and copies the same lookup set. Selected-group capture, writing and inspection each call the validator.

Reached through Backup & Restore → RecoveryService.start_backup or start_inspection → capture._manifest_for, write_archive or archive_reader._inspect → validate_archive_group_scope. Affected code is validate_archive_group_scope (group_selection.py:103).

Evidence (measured). notes-backup-probe.py generated valid Config-only manifests. At 101/501/1,001/2,001/4,001/8,001 directories, the median of three warm group checks was 0.17/1.25/4.28/14.87/58.06/338.18 ms. The full manifest parser took 0.89/4.58/10.33/30.67/97.16/393.13 ms. The largest manifest was 2,045,762 bytes. These timings exclude archive I/O and encryption.

Smallest improvement. Compute the union of admitted and synthetic logical IDs once before testing directories, or use direct membership in each existing set. Small local change.

Related work. Searched task, draft and archived records for group selection, archive manifest validation, validate_archive_group_scope, synthetic directories, admitted groups and quadratic walks. TASK-32000 introduced restore-group planning. The existing reachability optimization in resolve_inventory_groups handles a different loop.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A valid selected-group manifest with thousands of directories performs a single membership-set construction and scales approximately linearly.
- [x] #2 Unexpected directories still fail validation. Required synthetic ancestors and valid v1/v2 manifests retain their current behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/126-complete-local-backup-and-recovery.md
Reason: retain the existing archive admission policy and validation results.
1. Reproduce directory membership scaling with the original multi-size audit probe.
2. Remove repeated set construction and verify unadmitted and synthetic directories.
3. Repeat the benchmark and targeted reader, writer, and group-scope tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The archive scope validator adds synthetic directory IDs to the admitted set after payload checks and then uses constant-time membership lookups. Existing v1/v2 scope policy and the treatment of independently selected payloads are preserved. A 2,001-directory regression caught 2,002 set unions on dev. The original six-size audit benchmark measured 17.59/67.75/365.53 ms before and 3.06/6.75/14.89 ms after at 2,001/4,001/8,001 directories (three warm validation medians; excludes encryption and archive I/O). Unexpected directories still fail and required synthetic directories succeed. Targeted reader/writer/group-scope suites passed (94), Ruff and git diff --check passed. Existing ADR-126 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
