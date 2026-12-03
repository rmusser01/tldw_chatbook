---
id: TASK-44741
title: Restore the host OS setting before the atomic-write test releases its profile
status: To Do
assignee: []
created_date: '2026-12-03 01:54'
labels:
  - code-audit
dependencies: []
references:
  - 'Tests/Utils/test_atomic_file_ops.py:462'
  - 'Tests/conftest.py:2145'
  - 'Tests/conftest.py:2217'
  - 'tldw_chatbook/Utils/file_durability.py:93'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit atomic-test (P2).

On macOS the Windows directory-fsync test passes its assertions, then the shared os.name patch makes the autouse profile fixture construct a WindowsPath and fail during teardown. The module and standalone test reproduced the error. A scratch copy which restored the OS overrides inside the test passed with the same fixtures.

Scope the OS patch to the Windows behavior assertion so profile teardown sees the real host. Keep production directory durability checks intact.

Related work and boundaries

TASK-42225 corrects the same pattern in Tool Pack archive tests and names that separate suite; it does not change the Utils durability test.

Evidence locations

- Tests/Utils/test_atomic_file_ops.py:462
- Tests/conftest.py:2145
- Tests/conftest.py:2217
- tldw_chatbook/Utils/file_durability.py:93
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Running the atomic-file suite on a POSIX host with the real profile teardown returns success for the Windows directory-fsync case.
- [ ] #2 The Windows simulation still verifies no directory open is attempted and restores both os.name and os.open before the profile cleanup runs.
<!-- AC:END -->
