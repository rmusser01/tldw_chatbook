---
id: TASK-46110
title: Bring the private SQLite helper distribution audit up to date with its import closure
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 08:29'
updated_date: '2026-12-12 17:36'
labels:
  - tests
  - packaging
  - sqlite
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Packaging/test_private_sqlite_helper_distribution.py` fails 13 of its 19 tests on dev 3a9adfec6a. TASK-45990 found this on 2026-12-12 and confirmed it on an unmodified checkout of dev.

The failing tests are `test_owned_import_and_file_audit_stays_inside_installed_leaf_closure` and all 12 cases of `test_owned_import_audit_rejects_controlled_forbidden_names`. Each one also reports `tldw_chatbook.Utils.platform_files` as an unexpected import. For example: `assert ['keyring', 'tldw_chatbook.Utils.platform_files'] == ['keyring']`.

`Utils/private_paths.py` has imported `platform_files` since b5251e9a6e (TASK-32628, 2026-09-16). Every helper therefore loads it. The test's hand-kept `PRIVATE_HELPER_CLOSURE` never gained that file.

The wheel ships the whole package, so installs are not affected. But the audit cannot catch a real forbidden import while it fails on every run. It stayed red for nearly three months because no PR or routine dev lane runs this file. Only `test.yml`'s full `pytest Tests --ignore=Tests/UI` runs it, and that workflow is reached only through `release-qualification.yml`, `publish-pypi.yml` (pushes to main) and manual dispatch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The audit's helper closure matches what the installed helper actually imports, and `platform_files` is reviewed as a helper dependency: it imports nothing outside the standard library or the approved closure
- [x] #2 The file passes on macOS and Linux
- [x] #3 A PR or routine dev lane runs the file, or a recorded decision says why only release qualification does
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check that `platform_files` is an acceptable helper dependency and add it to the closure.
2. Run the file on macOS and on a CI-like Linux.
3. Give it a nightly lane that already installs the wheel build tools.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`Tests/Packaging/test_private_sqlite_helper_distribution.py`'s `PRIVATE_HELPER_CLOSURE` gains `Utils/platform_files.py`. On POSIX that module imports only `os` and `fcntl`. Its Windows branch loads `windows_files`, but Windows prepares in-process and starts no helper.

**Lane.** A serial step of its own in the nightly-only `backup-recovery-binding-dev` job, which already installs `build` and `setuptools>=77` for another wheel fixture and took 19 of its 40 minutes on the 12-12 nightly (run 48959954247). Serial, so the wheel is built once. It follows the owner's "Nightly-only job" choice for TASK-45545. `test_backup_binding_suites_run_on_dev_pushes_only_and_are_never_required` pins it.

**Runs.** All 19 pass on macOS (13 failed before). The exact nightly command passed 19 of 19 in 54 s in an ubuntu:24.04 container (Python 3.12.3) with the job's install line and the network off.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The helper's distribution audit matches its real import closure again, passes on macOS and Linux, and runs on the nightly.
<!-- SECTION:FINAL_SUMMARY:END -->
