---
id: TASK-46502
title: A complete capture is impossible for a profile with a custom research database path that Research never created
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.** Five roundtrip tests fail at their first `preview_capture` with `complete=False, issues=('missing_required',)`:
- `test_workspace_shadow_roundtrip`
- `test_note_import_receipts_roundtrip`
- `test_selected_local_options_roundtrip`
- `test_tts_retained_references_roundtrip`
- `test_shared_chatbook_registry`

A probe shows the one missing item is `research.local` at `profile/custom/research.db`. Each fixture sets `[database] research_db_path` to a custom path and never uses Research, so the file is never created. Research has created its schema lazily, on first use, since 92f9dba52c (TASK-21105, 2026-08-23). `DB/recovery_operations._sqlite_inventory_status` treats an absent database as `unused` only for the default location; an explicitly configured path is "never unused" (unchanged since b5251e9a6e). `test_complete_roundtrip` passes because it seeds a research session.

No commit that turned these five red was found. The deferral predates the tests, and searching `-S`/`-G` on the status rule, the research recovery adapter, `custom_database_input` and the research service's init/close found no change.

**Why it matters.** It is not only these tests. A user who points `research_db_path` at a custom location and never opens Research gets an incomplete capture (`missing_required`) with no way to finish it except allow-partial.

**Options:**
- **A (product): an explicit custom path whose file is absent counts as unused.** For an owner that creates its file lazily, an absent file with no SQLite sidecars at an explicit path is treated like the default case. The risk to weigh: a database the user deleted would then be omitted silently.
- **B (product): create the file eagerly.** When a custom `research_db_path` is configured, Research creates its (empty) database at startup.
- **C (tests only): seed Research in the fixtures**, as test_complete_roundtrip does. The user-facing gap stays.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A capture of a profile whose custom research_db_path was never used either completes or names the missing research database with an action the user can take
- [ ] #2 The five roundtrip tests pass, and none relies on a seeding step that a real profile does not perform, unless option C is chosen and recorded
- [ ] #3 A test fails if a capture silently omits a research database that existed and was deleted
<!-- AC:END -->
