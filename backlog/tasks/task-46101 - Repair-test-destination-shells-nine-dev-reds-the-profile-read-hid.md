---
id: TASK-46101
title: 'Repair test_destination_shells: nine dev reds the profile read hid'
status: To Do
assignee: []
created_date: '2026-12-10 22:00'
labels:
  - tests
  - bug
dependencies: []
references:
  - Tests/UI/test_destination_shells.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_destination_shells.py is red on dev today and no lane reports it. Run whole the light tier's way on dev 2fc70869d4, 65 of its 90 tests fail before their assertions: `_build_test_app()` → `load_settings()` raises `RecoveryRequired: raw_source_selection_changed` under the per-test sandbox (TASK-36381), because the file lacks the `bootstrap_profile` marker. PR #3990's dev-smoke run showed 66 failed and 23 passed on it (run 47243154675). With the file-level marker, the 65 become 9 different reds, which fail on dev too:

- `test_destination_action_buttons_explain_their_outcome[library|schedules|settings]`: 2, 11 and 3 buttons without tooltips (`settings-open-plugins`, `settings-single-pane-back`, `settings-manual-sync-run`; `scheduling-chip-*`, runs-on cancel/retry, automation pause-resume/run-now/duplicate);
- `test_library_destination_service_failure_uses_recovery_copy`: copy drift (expected "…are unavailable", actual "Library source services unavailable; retry Library later. · an unexpected error.");
- `test_automation_destination_wrappers_explain_ownership[workflows-…]`: "Run unavailable" never appears;
- `test_workflows_empty_state_offers_real_authoring_with_disabled_run`: "No active workflow run" is missing;
- `test_models_shell_keeps_external_paths_inside_the_dedicated_edit_view`: times out waiting for `#external-models-view`;
- `test_workflows_existing_approval_is_followed_in_console_without_run_controls`: flaky, 11 of 30 under -n 8;
- `test_primary_destination_wrappers_mount[meetings-…]`: teardown ERROR "Native app workers remain uncertain; config retirement refused".

Under -n 8 only: `[meetings]` buttons 30/30, meetings real-height 12/30, the paste-collapse toggle 5/30, `[workflows]` buttons 4/30, library mount 1/30 (cause not established).

The light tier runs a touched test file whole (TASK-33621.197), so every PR that touches this file is red on these, including the fixes for TASK-44963 and TASK-44965 (B3 follow-up burn-down, branch fix/task-44963-44965-destination-shells-flakes), which the owner chose to land after this repair (2026-12-10). All of this exists on dev today; this task fixes it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The file carries the `bootstrap_profile` marker and, run whole the light tier's way (serial, plain pytest), passes on its own in 10 of 10 runs
- [ ] #2 Each of the nine reds is fixed at its cause — the product where the product drifted (for example a missing tooltip), the test where the test is stale — and the notes say which, per test, with the evidence
- [ ] #3 Whole-file runs under -n 8 pass in 10 of 10, or each remaining -n 8-only failure is named in the notes with its cause and a filed follow-up
- [ ] #4 No assertion is weakened to pass: every changed assertion still fails when the behaviour it pins breaks, shown by a named mutation per changed test
<!-- AC:END -->
