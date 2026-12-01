---
id: TASK-43601
title: test_console_turn_execution_context.py has 17 local failures on dev
status: To Do
assignee: []
created_date: '2026-12-01 04:18'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
priority: medium
references:
  - Tests/Chat/test_console_turn_execution_context.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-36947.4.1 (slice 1 of TASK-36947.4). `Tests/Chat/test_console_turn_execution_context.py` has 17 failing tests on dev cad3453e54 itself, run locally (`-n 4 --dist loadfile`, scratch profile). The same 17 fail on the TASK-36947.4.1 branch, which changes no production file.
- `test_manual_runtime_custody_reaches_the_existing_agent_bridge_once` and `test_accepted_writable_selection_forwards_exact_live_worktree_authority` fail with `AttributeError: 'NoneType' object has no attribute 'activate'`. The error is raised inside the custody task (`tldw_chatbook/Chat/console_runtime.py:3374`). The first test fails the same way with the RecoveryRequired trap removed (the repo's `bootstrap_profile` marker added), so this is not the local profile trap.
- Five tests fail with `AttributeError: '_CustodyController' object has no attribute 'store'` or `'_EvidenceCustodyController' object has no attribute 'store'`: the evidence and recovery custody tests.
- Six parameters of `test_runtime_created_controller_captures_owning_workspace_policy` assert `() == ('<tmp>/approved',)`.
- `test_runtime_custody_transfers_exact_attachments_and_frozen_inputs` asserts that the pending attachments are empty.
- `test_durable_acceptance_survives_cancellation_for_terminal_callback` and `test_runtime_custody_does_not_release_newer_evidence_staged_during_capture` hit the 300 s pytest-timeout.

**CI: not checked.** No job in `.github/workflows/derived-artifacts.yml` (the PR lanes and the nightly dev run) names this file, and the census does not list it either. The whole-tree workflows (`test.yml` on dev, `nightly-deep.yml` on main) last ran in September 2026. So no current CI run is known to execute it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the 17 failures is attributed to a cause on current dev (a stale test double, a moved seam, or a product defect)
- [ ] #2 The file passes on current dev, or each remaining red has its own task
- [ ] #3 The file runs on a PR lane or a scheduled CI run, or the task notes say why not
<!-- AC:END -->
