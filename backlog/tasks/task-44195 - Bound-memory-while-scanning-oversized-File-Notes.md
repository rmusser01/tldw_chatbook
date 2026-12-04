---
id: TASK-44195
title: Bound memory while scanning oversized File Notes
status: Done
created_date: 2026-12-02 17:04
priority: medium
references:
- tldw_chatbook/Notes/file_notes_service.py
- tldw_chatbook/Notes/file_notes_replica.py
- tldw_chatbook/Widgets/Library/library_file_notes_workspace.py
updated_date: 2026-12-02 19:12
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding NTS-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Open or rescan a File Notes folder containing a large Markdown file above the 8,000,000-byte display limit. The scanner loads complete raw bytes and makes further parsing/replica allocations even though the editor displays none of that file body. Process memory grows with the largest file.

Reached through Library File Notes → _scan_for_root → FileNotesService.scan → _load_file → _read_regular_file and replica upsert. Affected code is FileNotesService.scan (file_notes_service.py:436), _load_file (2115), _parse_opened (2374), _read_regular_file (2493).

Evidence (measured). notes-file-probe.py ran three real service scans of each on-disk fixture, using an in-memory SQLite recovery replica. With 1/4/8/16 MiB files, maximum traced Python allocations were 3.27/12.13/24.13/48.13 MiB and median scan time 96.49/87.11/163.85/317.12 ms. The 8/16 MiB files returned too-many-bytes. Exact bytes stored in the replica matched each input size. Tracemalloc excludes native SQLite allocations.

Smallest improvement. Use descriptor metadata to bypass full frontmatter decoding and editor parsing for files above the display limit. Stream hashing and exact-byte recovery storage in bounded chunks while retaining the existing recovery/export and search contracts.

Related work. Searched large File Notes, file scan, read-all, replica bytes, truncation, rendering and cache/scanner limits. Done TASK-399.4.1 bounded editor rendering, interactive previews and exact export. Done TASK-34423 bounded enumerated entries and idle signature work. Neither caps per-file scan allocations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Scanning above-limit fixtures at increasing sizes keeps peak Python allocations within a fixed streaming budget.
- [x] #2 Large-file status and bounded previews stay correct, and exact bytes including line endings remain recoverable and exportable.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/296-file-notes-disk-authority.md and backlog/decisions/351-file-notes-replica-retention.md
Reason: retain the same SQLite schema, disk authority, exact recovery bytes and FTS search policy.
1. Reproduce scan allocations at two increasing above-limit file sizes and assert search/recovery behavior.
2. Stream file hashing, validation and replica BLOB storage in one transaction for large scan entries.
3. Verify large and invalid UTF-8 inputs, warm reconciliation, export, rollback, static checks and targeted suites.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-44195 partitions folder scans by descriptor size. Above the 8,000,000-byte editor limit, scan and reconcile (including deferred disk moves) hash and verify the file while writing its exact bytes through SQLite incremental BLOB I/O. UTF-8 validity, full-text search and prior recovery bytes survive failed transactions. The existing audit fixture measured 0.17 MiB peak traced Python allocations at 8 and 16 MiB (three primed scans each; previous 24.13/48.13 MiB). The cold 8/16 MiB scan and reconcile tests measured around 2.1 MiB each, previously 40.3/80.2 MiB. Native SQLite memory is outside tracemalloc. Verified exact bytes, export, interrupted rollback, valid/split/invalid UTF-8, deferred moves, existing small-file behavior; 89 scoped service and replica tests pass, Ruff lint and diff checks pass. No schema change (ADRs 296/351).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
