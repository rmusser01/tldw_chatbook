---
id: TASK-46110
title: Bring the private SQLite helper distribution audit up to date with its import closure
status: To Do
assignee: []
created_date: '2026-12-12 08:29'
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
- [ ] #1 The audit's helper closure matches what the installed helper actually imports, and `platform_files` is reviewed as a helper dependency: it imports nothing outside the standard library or the approved closure
- [ ] #2 The file passes on macOS and Linux
- [ ] #3 A PR or routine dev lane runs the file, or a recorded decision says why only release qualification does
<!-- AC:END -->
