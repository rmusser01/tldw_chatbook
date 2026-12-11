---
id: TASK-45911
title: Unlaned test files fail closed under the per-test config redirect
status: To Do
assignee: []
created_date: '2026-12-11 09:18'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: high
references:
  - Tests/conftest.py
  - Tests/Backup_Recovery/config_test_support.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/conftest.py::isolate_test_environment` points `TLDW_CONFIG_PATH` at a per-test directory with `setenv`. The config source imported at collection stays bound to the bootstrap profile, so the config participant admission refuses the first uncached config read with `RecoveryRequired("raw_source_selection_changed")` (since #2642, 24094f23d5, merged 2026-09-16). Files enrolled in the `keep_bootstrap_profile` set avoid this. Files that are not enrolled have failed closed ever since.

No CI lane runs these files, so nobody saw them fail. A 2026-12-11 local sweep of dev 4d35801ee9 found the signature in Tests/Agents (for example, every node but 2 in `test_project_instruction_path_targets.py`; bisected to #2642), Tests/App (`test_submit_library_ingest_job.py`, 34 nodes), Tests/Audio and Tests/Auth_Account. Many more "error == done" run-status assertions in Tests/Agents look like the same error swallowed into a run result.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every test file whose local failures on dev are this signature passes locally, both alone and in its directory's run, and the task notes list each file with its before and after counts
- [ ] #2 Each file either keeps the bootstrap profile (enrolled with a comment naming the signature and the evidence) or selects its own config with `select_config_source`, and a file that writes config does not share those writes across tests
- [ ] #3 A negative control shows one representative file going red again without its fix
- [ ] #4 Failures in the same files with a different cause are filed or fixed rather than hidden by the enrollment
<!-- AC:END -->
