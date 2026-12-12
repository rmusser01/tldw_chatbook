---
id: TASK-44741
title: Restore the host OS setting before the atomic-write test releases its profile
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:54'
updated_date: '2026-12-12 23:52'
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
- [x] #1 Running the atomic-file suite on a POSIX host with the real profile teardown returns success for the Windows directory-fsync case.
- [x] #2 The Windows simulation still verifies no directory open is attempted and restores both os.name and os.open before the profile cleanup runs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through Tests/Utils/test_atomic_file_ops.py and add or run the focused regression before modifying production code.
2. Scope the OS patch to the Windows behavior assertion so profile teardown sees the real host. Keep production directory durability checks intact.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: The Windows simulation still verifies no directory open is attempted and restores both os.name and os.open before the profile cleanup runs.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 32 atomic file operations tests passed on macOS, including the Windows no-op probe and real host teardown. [Implementation PR #3928](https://github.com/rmusser01/tldw_chatbook/pull/3928).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Utils/test_atomic_file_ops.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
