---
id: TASK-44148
title: Persist skipped Library imports so restart preserves their actual outcome
status: Done
created_date: 2026-12-02 16:51
priority: medium
references:
- tldw_chatbook/DB/Library_Ingest_Jobs_DB.py
- tldw_chatbook/Library/library_ingest_jobs.py
- tldw_chatbook/app_ingest_queue.py
updated_date: 2026-12-02 19:43
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A folder contains an unsupported file, its neutral skipped receipt appears, then the app is restarted. Recent ingests changes a deliberate skip into 'Interrupted by app restart', marks it failed and permits a misleading retry. A folder with many such files can reappear as a series of failures.

Reached through Folder import returns unsupported_file_type → mark_skipped → _persist → ingest_jobs CHECK → later startup plan_restore. Affected code is LibraryIngestJobsDB._initialize_schema:236; LibraryIngestJobRegistry.mark_skipped:1352; plan_restore:1807.

Evidence (measured). library-skipped.json: real v7 SQLite registry transitioned queued → parsing → skipped. In memory the job was skipped; the durable row remained parsing. Direct persistence showed the CHECK permits only queued/parsing/writing/done/failed/cancelled. After reopening, real plan_restore yielded failed with 'Interrupted by app restart'.

Smallest improvement. Migrate the durable state constraint to accept skipped and preserve its neutral semantics in retention, restore and clearing.

Related work. TASK-2220 is Done and explicitly claimed automatic DB round-tripping; its live tests use the registry alone. Architecture already mentions the missing CHECK but understates the restart outcome. New durability regression follows that completed task; no open matching issue was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fresh and previously created stores retain unsupported-file skips, reason and completion time across close/reopen without offering Retry.
- [x] #2 Genuine unfinished work still becomes interrupted; completed and failed jobs retain their own semantics after upgrade.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/371-durable-skipped-library-imports.md. Extend the SQLite state constraint transactionally, preserve job identifiers and all metadata, test public restore and retry semantics, and verify the exact backup catalog before and after migration.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR-371 (backlog/decisions/371-durable-skipped-library-imports.md) adds skipped to the durable state constraint through a transactionally rebuilt v8 table. Tests retained IDs, metadata, reason and completion time on fresh and migrated databases and checked interruption and retry behavior. Restricted recovery migrated a populated v7 archive. All 141 targeted DB, registry and restore tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
