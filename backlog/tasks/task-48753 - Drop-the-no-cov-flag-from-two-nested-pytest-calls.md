---
id: TASK-48753
title: Drop the no-cov flag from two nested pytest calls
status: To Do
assignee: []
created_date: 2026-12-24 22:50
updated_date: 2026-12-24 22:50
labels:
- backup
- tests
priority: low
references:
- Tests/Backup_Recovery/test_mobile_owning_transactions.py
- Tests/DB/test_mobile_imported_run_log_fix1.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both files start a nested pytest with `--no-cov`. The PR tier does not install pytest-cov, so the nested run stops with "unrecognized arguments" and the test fails there. Coverage is off by default, so the flag does nothing. TASK-48504 removed it from `test_mobile_captured_authority_custody.py`.

`test_mobile_owning_transactions.py` has no recorded run time in CI, and each CI job stops after 40 minutes. Changing it makes the PR tier run it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both files pass where pytest-cov is not installed
- [ ] #2 The PR that changes them stays under the job limit
<!-- AC:END -->
