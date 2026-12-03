---
id: TASK-44720
title: Make standalone mass ingestion write to the Media database the app opens
status: To Do
assignee: []
created_date: '2026-12-03 01:41'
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
- [ ] #1 A no-override CLI import is visible through the application Media accessor after restart in both default and named-profile cases.
- [ ] #2 An explicitly supplied --db-path still directs the import there. The legacy sentinel filename is not created by the default path.
<!-- AC:END -->
