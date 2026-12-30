---
id: TASK-62621
title: 'The parent-close failure test replaces a constructor with one that lacks its newer argument'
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

**Side: the test.**

**Evidence.** `Tests/Backup_Recovery/test_domain_owners.py::test_simulated_parent_close_failure_retains_real_exclusion_until_process_exit[ordinary_read]` and `[ordinary_digest]` fail with `assert '' == 'LIVE_PARENT_ONCE'`, also alone. The other six cases pass. The child reports `RecoveryRequired('storage_admission_unavailable')`, which hides the real error.

**Cause.** The child replaces `_CaptureFileDescriptors.__init__` with `activate(self, scope)`. Since 40dc6c053a ([PR 3345](https://github.com/rmusser01/tldw_chatbook/pull/3345), on dev since 2026-12-24) the admission thread calls this constructor with `_verify_closed=True`. The call fails in that thread, so no admission is given and the test never reaches the close it wants to fail.

**Proof.** With a stand-in that passes further arguments on, and that arms the simulated failure only for the reader's own object, all eight cases pass.

**Note.** Such a stand-in alone is not enough: if the admission thread's object arms the failure too, it fires at the wrong place.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All eight cases pass on dev
- [ ] #2 The simulated failure is armed only for the reader's own descriptors
<!-- AC:END -->
