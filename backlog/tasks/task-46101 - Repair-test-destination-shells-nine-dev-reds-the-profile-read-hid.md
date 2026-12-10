---
id: TASK-46101
title: 'Repair test_destination_shells: nine dev reds the profile read hid'
status: In Progress
assignee: []
created_date: '2026-12-10 22:00'
updated_date: '2026-12-10 22:30'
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

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add the file-level `bootstrap_profile` marker as its own first commit, byte-identical to the sibling branch's block (fix/task-44963-44965-destination-shells-flakes) so that branch rebases onto this one without a conflict. Re-run the file whole, serial, on this base (9fc2b5ae5b) to confirm the nine reds.
2. Per red, find the cause (`git log -S` for copy, `git log -L` for the test, the product commit that changed the behaviour) and decide product-drift or stale-test:
   - copy drift (Library recovery tooltip, Workflows "Run unavailable" / "No active workflow run"): cite the commit; re-pin the test to the current copy if the product change was deliberate (and the User Guide agrees), else restore the product copy;
   - "buttons explain their outcome" (library, schedules, settings): per button, read what dev's other destinations do for the same kind of control; add a tooltip in the product where it is missing, with `escape_markup` around any runtime value (TASK-1513); update the User Guide only if it quotes the copy;
   - Models external view: find when the view became lazy; drive the test the user's way (select the External view) without weakening what it pins;
   - Meetings teardown ERROR: capture which native worker is still running at config retirement; fix at the owner if the app leaks it, or handle it the way the repo handles platform-specific native workers; never skip without the owner (STOP if that is the only option);
   - Workflows approval flake: reproduce under `-n 8`, find the race, prefer a product guard if the race is real in the app; else a bounded wait in the test.
3. AC#4: for every changed assertion, apply a named mutation (product or test-side), record the red line, restore with Edit.
4. Do NOT fix TASK-44963 / TASK-44965 (the sibling's); record their failures as the sibling's if seen.
5. Loops: whole file serial 10x (light-tier way: plain pytest, `--timeout=180 --tb=short`), whole file `-n 8` 10x; record load per run; compare any failure with origin/dev.
6. Gates: preflight, ruff vs origin/dev on touched files, light-tier replay of `select_changes` for the branch (every selected file whole), census checker if a Tests/UI test is added or moved, ratchet rows raised with the dated owner-decision comment if any grow.
<!-- SECTION:PLAN:END -->
