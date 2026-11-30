---
id: TASK-43119
title: The mounted real-terminal lifetime test has been dead since September behind RecoveryRequired
status: To Do
assignee: []
created_date: '2026-11-30 20:50'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - terminal
  - tests
dependencies: []
priority: medium
references:
  - Tests/integration/test_console_terminal_lifetime.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/integration/test_console_terminal_lifetime.py::test_posix_mounted_real_terminal_focus_input_and_navigation` fails on dev a1e85a8fc9 with `RecoveryRequired: raw_source_selection_changed`, on Linux CI and on macOS alike. Under the `bootstrap_profile` marker it gets further and fails on `ChatScreen._submit_console_native_draft`, which b7dd8e53f2 removed on 2026-09-10. Sending through the composer instead does not reach the gateway either: the test's app has no ChaChaNotes `messages` table and no runs database. So the file has proven nothing about real PTY I/O across mounted Console lifetimes for about eleven weeks.

It surfaced because dev's sanity tier runs a PR's dependents: PR #3828 changes `Tests/fixtures/terminal/*`, so the tier ran this test and the merge queue evicted #3828 twice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test passes on dev on macOS and on Linux CI, driving a real send through the Console's own controls, with every assertion it had kept or replaced by one that checks the same thing
- [ ] #2 It fails when the terminal's PTY is not kept across the Console recompose it checks, shown by a negative control
- [ ] #3 The notes say why no lane caught it, and the file runs on a lane or the notes say why not
<!-- AC:END -->
