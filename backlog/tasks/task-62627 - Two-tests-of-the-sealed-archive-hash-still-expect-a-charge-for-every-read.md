---
id: TASK-62627
title: 'Two tests of the sealed-archive hash still expect a charge for every read'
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

**Side: the tests.** The app changed on purpose.

**Evidence.** `Tests/Backup_Recovery/test_archive_hash_buffer.py::test_budgeted_seal_hash_refuses_at_read_and_view_boundaries` fails in both cases, `read` and `partial-view`.

**Cause.** The test uses up the read allowance after the buffer is made and expects a refusal before the next read. d7fbfcba91 ([PR 4384](https://github.com/rmusser01/tldw_chatbook/pull/4384), on dev since 2026-12-25) charges the 512 bytes once with the buffer instead of before every read, because a large archive used up the 16 MiB allowance. So the read is now allowed. The allowance itself, the charge for a partial last chunk and the one at the end of the file are still there.

**Proof.** With the 512 bytes charged before every read again, for one run and only in memory, both cases pass. `test_budgeted_seal_hash_keeps_original_eof_fee_and_coupled_debit` in the same file then fails, because it already expects the new rule.

**Direction:** expect what the app now promises: one charge with the buffer, a refusal before the partial view, and a cost that does not grow with the archive beyond one buffer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both cases pass on dev and describe the present charges
- [ ] #2 The test fails when the charge for the partial view is removed from the app
<!-- AC:END -->
