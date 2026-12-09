---
id: TASK-45538
title: Three guard and recovery tests red on dev after the 12-02 schema and CLI changes
status: Done
created_date: 2026-12-07 19:50
labels:
- ci
- follow-up
- tests
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-07 19:50
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-07 nightly (run 47790030458) failed three tests that fail on every run of current dev. The keyring census found a new Python spawn it cannot read (TASK-44720's mass-ingest CLI test), whose child also lacked the null keyring pin. The recovery core's runtime-independence child forbids every DB module outside its allowlist, and db.library_ingest_jobs' schema policy now imports the v8 migration constants (54dd3b1e8d). The RAG index moved to schema 1 with projection_items (20f8c20934), so the pre-embedding-cache fixture, built from a current index minus one table, became a catalog no real install has.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The keyring census passes and the mass-ingest CLI child pins the null keyring backend
- [x] #2 The recovery core runtime-independence check passes without admitting any module that reads config, keyring or a store
- [x] #3 The pre-embedding-cache index fixture is a schema-0 catalog a real install can have, and recovery still accepts it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each red on current dev.
2. Pin the null keyring backend in the mass-ingest CLI child and add its spawn to the census table.
3. Admit the constants-only migration module to the recovery purity child.
4. Build the pre-cache fixture as the real schema-0 catalog.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All three failed on every run of dev a5d53f5798 and on the 12-06 and 12-07 nightlies; none involved product code.

- Keyring census: `Tests/Local_Ingestion/test_mass_ingest_cli.py`'s `run` passes an `env` the census cannot read, so it is a new unjudged spawn. Its `profile` fixture set HOME but not `PYTHON_KEYRING_BACKEND`; it now pins the null backend, and the spawn has a row in `_UNJUDGED_SPAWNS`.
- Recovery purity: `DB/recovery_core.py`'s `schema_policy` imports `DB/migrations/library_ingest_jobs_v7_to_v8` for db.library_ingest_jobs (54dd3b1e8d). That module defines constants and imports nothing, so the child admits it and its namespace package `tldw_chatbook.DB.migrations`; config, keyring and store imports stay blocked.
- RAG catalog: since 20f8c20934 a new index is schema 1 with `projection_items`. An index made before the embedding cache predates both, so the fixture now also drops `projection_items` and sets `user_version = 0`. Mutation check: changing one index string in recovery's schema-0 catalog makes the test fail.

Verification: `test_keyring_isolation.py` 96 passed, `test_core_owners.py` 66, `test_rag_indexing_recovery.py` 8, `test_mass_ingest_cli.py` 6 (`-n 2`).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
