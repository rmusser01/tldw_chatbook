---
id: TASK-44720
title: Make standalone mass ingestion write to the Media database the app opens
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:41'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'Helper_Scripts/Mass-Ingestion/mass_ingest.py:283'
  - 'tldw_chatbook/config.py:8510'
  - 'tldw_chatbook/config.py:8724'
  - 'tldw_chatbook/app.py:2177'
  - Tests/Local_Ingestion/test_local_file_ingestion.py
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit mass-db (P1).

On a fresh disposable profile the documented CLI without --db-path exited 0 and inserted a real Media row in the raw legacy sentinel path. The application-selected profile-local database had zero matching rows. The script independently interprets database.media_db_path.

Use the app's get_media_db_path() for implicit destinations, preserving explicit --db-path. This shares profile resolution without coupling the CLI to the UI.

Related work and boundaries

TASK-658 concerned the earlier config key. ADR-040 defines profile ownership.

Evidence locations

- Helper_Scripts/Mass-Ingestion/mass_ingest.py:283
- tldw_chatbook/config.py:8510
- tldw_chatbook/config.py:8724
- tldw_chatbook/app.py:2177
- Tests/Local_Ingestion/test_local_file_ingestion.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A no-override CLI import is visible through the application Media accessor after restart in both default and named-profile cases.
- [x] #2 An explicitly supplied --db-path still directs the import there. The legacy sentinel filename is not created by the default path.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/040-profile-owned-state-and-shared-asset-paths.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through Helper_Scripts/Mass-Ingestion/mass_ingest.py and add or run the focused regression before modifying production code.
2. Use the app's get_media_db_path() for implicit destinations, preserving explicit --db-path. This shares profile resolution without coupling the CLI to the UI.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: An explicitly supplied --db-path still directs the import there. The legacy sentinel filename is not created by the default path.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Nine checks passed. Separate CLI and app processes agreed on profile and explicit database paths. A 640-word zero-overlap input produced four disjoint stored chunks. [Implementation PR #3925](https://github.com/rmusser01/tldw_chatbook/pull/3925).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Local_Ingestion/test_mass_ingest_cli.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
