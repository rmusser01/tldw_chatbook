---
id: TASK-41040
title: "Console worktree-recovery preview tests are red on dev: the previewed tools no longer match the live request"
status: In Progress
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 08:29
assignee: ['@claude']
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- console
- workspaces
priority: medium
references:
- Tests/UI/test_console_worktree_recovery.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev ecad404bd4 (2026-11-15) (bootstrap profile, `-n 4`), `Tests/UI/test_console_worktree_recovery.py` fails about 50 nodes. A plain local run stops earlier at RecoveryRequired: raw_source_selection_changed (TASK-32908); these results come from adding the bootstrap_profile marker that Tests/conftest.py honours (for example via a -p plugin): the file at -n 4, and one previews param run alone, which fails the same way (assert 2 == 3). The probe can also create a red of its own (`Tests/Chat/test_console_skill_script_confirm.py::test_request_skill_script_confirm_parks_for_a_non_active_session` passes plain and fails under it), so check a node that fails only under the probe before treating it as real.
- **`test_controller_previews_match_live_worktree_schemas` (up to all 48 params; 42 in a 2026-11-15 rerun).** Each fails one of two ways:
  - The first-request plan count is 2 where the test expects 3.
  - The previewed tool schemas differ from the live request's. For example, `calculator` appears where `read_agent_messages` is expected.
- **`test_controller_bridge_turn_child_write_visible_confirmation[True|False]`.** Both params fail on a missing file, and one also errors at teardown with a FleetChat scripting fault.
- **`test_reopened_record_manual_action_uses_real_controller_card_and_git`** also failed in the review's rerun.

Architecture-review runs on 2026-11-13 also saw these nodes red on dev.

If the product is wrong, the tool list the Console previews for a recovered worktree turn is not the list it sends. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The task notes say whether the preview, the live request or the test is wrong, and name the commit
- [ ] #2 Every node of the file passes on dev at `-n 4`; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the file plainly and with the `bootstrap_profile` marker (RecoveryRequired hides everything without it) at the base, and group the reds by cause.
2. For the preview cases: log the live and the preview plans' inputs for one param of each failure shape, find which input differs, and find the commit that made it differ. Decide from the code and the ADRs whether the preview, the live request or the test is wrong. If it is a product choice they do not settle, stop and report.
3. For the child-write cases and `test_reopened_record_manual_action_uses_real_controller_card_and_git`: same, by cause and commit.
4. Fix the wrong side. A product fix gets a red test first (these nodes are that test) and a live check.
5. Mark the file `bootstrap_profile`, run it at `-n 4`, and run the files that import from it or share its helpers.
<!-- SECTION:PLAN:END -->
