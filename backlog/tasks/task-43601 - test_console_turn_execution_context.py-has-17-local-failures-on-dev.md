---
id: TASK-43601
title: test_console_turn_execution_context.py has 17 local failures on dev
status: To Do
assignee: []
created_date: '2026-12-01 04:18'
updated_date: '2026-12-01 04:47'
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
Found by TASK-36947.4.1 (slice 1 of TASK-36947.4). `Tests/Chat/test_console_turn_execution_context.py` has 17 failing tests on dev cad3453e54 itself, run locally (`-n 4 --dist loadfile`, scratch profile). The same 17 fail on the TASK-36947.4.1 branch, which changes no production file. The file carries `pytestmark = pytest.mark.bootstrap_profile` (`:75`), so the local RecoveryRequired trap does not apply to it. The failures fall into five groups, which add up to 17:
- **2 fail with `AttributeError: 'NoneType' object has no attribute 'activate'`**, raised inside the custody task (`tldw_chatbook/Chat/console_runtime.py:3374`):
  - `test_manual_runtime_custody_reaches_the_existing_agent_bridge_once`;
  - `test_accepted_writable_selection_forwards_exact_live_worktree_authority`.
- **6 fail with `... object has no attribute 'store'`**:
  - `_EvidenceCustodyController`: `test_runtime_custody_releases_only_its_exact_durable_staged_evidence` and `test_runtime_custody_leaves_evidence_staged_before_durable_acceptance`;
  - `_CustodyController`: `test_pre_durable_custody_failures_keep_ordered_turn_keyed_recoveries`, `test_recovery_refuses_to_merge_an_ambiguous_live_draft_and_keeps_suffix`, and `test_recovery_restores_exact_objects_before_later_attachment_suffix[]` and `[captured draft]`.
- **6 parameters of `test_runtime_created_controller_captures_owning_workspace_policy`** (`[False-queue]`, `[False-edit]`, `[False-fleet_wake]`, `[True-queue]`, `[True-edit]`, `[True-fleet_wake]`) assert `() == ('<tmp>/approved',)`.
- **1:** `test_runtime_custody_transfers_exact_attachments_and_frozen_inputs` finds pending attachments where it expects none.
- **2 hit the 300 s pytest-timeout:** `test_durable_acceptance_survives_cancellation_for_terminal_callback` and `test_runtime_custody_does_not_release_newer_evidence_staged_during_capture`.

**CI.** No PR lane on dev runs the file: no job in `.github/workflows/derived-artifacts.yml` names it, and the census does not list it. It does run in `test.yml`'s "Core Tests (all but UI)" job (`pytest Tests --ignore=Tests/UI`, sharded). That workflow is a `workflow_call` target, called:
- by `publish-pypi.yml` on every push to main. The last such run, 44549304009 at main 28391c524c on 2026-11-19, failed in the core shards;
- by `release-qualification.yml`, which `derived-artifacts.yml`'s `release-qualification` job calls on PRs into main and on release dispatches.

Those shards run with `--maxfail=1`, so a shard stops at its first failure. Whether these 17 fail in CI is therefore unknown; they are not unrun.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the 17 failures is attributed to a cause on current dev (a stale test double, a moved seam, or a product defect)
- [ ] #2 The file passes on current dev, or each remaining red has its own task
- [ ] #3 The file's result in CI is known: a CI run that reaches the file (test.yml's core shards stop at their first failure) shows whether it passes, or the task notes say why that cannot be shown
<!-- AC:END -->
