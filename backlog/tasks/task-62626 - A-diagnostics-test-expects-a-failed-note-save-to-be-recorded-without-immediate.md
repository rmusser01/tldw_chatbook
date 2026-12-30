---
id: TASK-62626
title: 'A diagnostics test expects a failed note save to be recorded without "immediate"'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the test.**

**Evidence.** `Tests/Backup_Recovery/test_thread_diagnostics.py::test_notes_failed_write_reports_retained_entry_without_database_calls[outer]`, `[nested]` and `[borrowed]` fail, also alone: the recorded entry says `"immediate": True`, the test expects `False`. `[provided-cursor]` passes.

**Cause.** 15616628ee (2026-12-10) lets `add_note` open its transaction with `immediate=True`, on purpose: a comment there says why. The entry records that value in all three cases. Only in `outer` does it also take the write lock first; in the other two a transaction is already open. The test still describes the earlier behaviour.

**Proof.** With the earlier behaviour put back, for one run and only in memory, the three cases pass.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All four cases pass on dev
- [ ] #2 For the three cases the test expects `immediate: True` in the recorded entry
<!-- AC:END -->
