---
id: TASK-46505
title: Restored rag.projections stays refused after the projection's activation is approved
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

**Evidence.** `Tests/Backup_Recovery/test_projection_publication.py::test_restored_whole_root_requires_reconciliation[isolated|replace]` fails at script line 109: constructing the projection store raises `RAGActivationRequired`, even after `ActivationStore(control/'activation').approve('restored', 'rag.projections')`. A probe of `admission_runtime.execution` shows the refusal comes from its batched scope check: `_check_execution_scopes(pending_scopes)` returns False for the restored `rag.projections` path, and the hidden exception is `RAGActivationRequired` at line 212. An earlier triage found that disabling the 2026-12-03 batch path (c99e271b77 / 542a7427c6) does not change the outcome. The retained-scope check that answers False was not traced further.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The scope check that refuses the approved restored rag.projections path is identified, along with what approval or reconciliation it now requires
- [ ] #2 Both projection_publication nodes pass, or are re-pinned to a cited product change, with a control that fails when the restored root is used without reconciliation
<!-- AC:END -->
