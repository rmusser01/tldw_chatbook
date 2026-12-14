---
id: TASK-46500
title: Decide which rule proves a directory's state after a publish rename that crashed before its record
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
The Backup_Recovery recovery protocol has two rules about which journal records prove a published directory's state, and they disagree in one crash window. Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**The window.** A publish rename of a child into a directory that carries archived metadata completes and its `move_observed` record is written, but the process dies before `artifact_published` is recorded. A fresh journal then runs `validate_installed`.

**The two rules (both since b5251e9a6e):**
- Publication (`publication._directory_expected`, used by `_check_directory_states`) counts the directory states recorded in `move_observed` as proven. So the state check passes and `_apply_directory_metadata` goes on to append `directory_metadata_started`.
- The journal's append-time validator (`journal._validate`, the `_DirectoryIntent` branch) takes the expected `before` state only from `artifact_retired` / `artifact_published` records. It rejects that append as `directory_metadata_progress_invalid`, which surfaces as `journal_evidence_invalid`.

**Evidence.** `Tests/Backup_Recovery/test_directory_metadata_rollback.py::test_child_rename_without_recorded_directory_timestamp_remains_fenced` expects `directory_metadata_unproven` and gets `journal_evidence_invalid`. A probe on the same state shows:
- the journal ends at `move_intended, move_observed`;
- `validate_installed` raises `journal_evidence_invalid` and appends nothing;
- `journal.recover()` returns `recovery_required`.

So the operation stays fenced; only the refusal reason, and which rule spoke, differs. None of the test, `_directory_expected`, `_complete_move` or the `_DirectoryIntent` rule has changed since b5251e9a6e.

**Options (an ADR-126-level choice; not decided here):**
- **A: `move_observed` proves the directory state.** The journal validator also takes `expected_before` from `move_observed` directory evidence. Validation then applies the directory metadata in this window instead of refusing. The test's expectation (stay fenced as unproven) would be wrong and must be re-pinned to the new outcome.
- **B: only `artifact_*` records prove it.** `_directory_expected` stops counting `move_observed`, so `_check_directory_states` refuses `directory_metadata_unproven`, as the test expects. The in-flight checks that run between `move_observed` and `artifact_published` would need their own allowance, since they rely on `move_observed` today.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner has chosen which record kinds prove a published directory's state after a publish rename, and the choice is recorded in ADR-126
- [ ] #2 In the crash window between move_observed and artifact_published, installed validation and the journal validator reach the same verdict, and the operation stays fenced or proceeds as the chosen rule says
- [ ] #3 test_child_rename_without_recorded_directory_timestamp_remains_fenced passes and asserts the chosen outcome, with a negative control that fails when the other rule is applied
<!-- AC:END -->
