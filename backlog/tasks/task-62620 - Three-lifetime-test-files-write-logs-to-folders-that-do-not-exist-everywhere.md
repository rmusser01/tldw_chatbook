---
id: TASK-62620
title: 'Three lifetime test files write logs to folders that do not exist everywhere'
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

**Side: the tests.** What they check still holds.

**Evidence.** Ten cases fail with `FileNotFoundError: /private/tmp/chatbook-backup-execution-hgp11i7t/phase1….log`, also alone: five in `Tests/Backup_Recovery/test_visual_identity_lifetimes.py` and five in `test_persona_visual_lifetimes.py`.

**Cause.** After each child run they write its output to that fixed folder, before they look at its exit code. The folder belonged to the session that wrote the tests. The lines are there since b5251e9a6e (2026-09-16), so these cases fail on every other computer and on every runner.

**Proof.** With the writes sent to a new temporary folder, for one run and only in memory, both files pass (57 passed).

**The same on Linux.** `test_compound_chat_source_lifetimes.py` writes its logs straight into `/private/tmp` (two places). Its 43 cases pass on macOS. Linux has no such folder, so the cases that write there are expected to fail on a runner. That was not tried.

**Direction:** write to `tmp_path`, or put the output in the assertion message as the neighbouring tests do.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The three files pass on macOS and on Linux, without a folder made by hand
- [ ] #2 No test in `Tests/Backup_Recovery` writes to a fixed folder under `/private/tmp`
- [ ] #3 When a child fails, its output is still shown
<!-- AC:END -->
