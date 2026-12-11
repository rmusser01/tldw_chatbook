---
id: TASK-46101
title: 'Repair test_destination_shells: nine dev reds the profile read hid'
status: Done
assignee: []
created_date: '2026-12-10 22:00'
updated_date: '2026-12-11 02:30'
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
- [x] #1 The file carries the `bootstrap_profile` marker and, run whole the light tier's way (serial, plain pytest), passes on its own in 10 of 10 runs
- [x] #2 Each of the nine reds is fixed at its cause — the product where the product drifted (for example a missing tooltip), the test where the test is stale — and the notes say which, per test, with the evidence
- [x] #3 Whole-file runs under -n 8 pass in 10 of 10, or each remaining -n 8-only failure is named in the notes with its cause and a filed follow-up
- [x] #4 No assertion is weakened to pass: every changed assertion still fails when the behaviour it pins breaks, shown by a named mutation per changed test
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The file now runs on the bootstrap profile, and every red the marker uncovered is fixed at its cause: three product fixes (16 missing outcome tooltips; two Workflows first-entry races that crash the app) and test-side fixes in nine stale or racy tests. No assertion was weakened. Base: origin/dev 9fc2b5ae5b. Evidence: `.worktrees/.b3-fu/d0/`.

**Marker (commit 8bfd6ecc28).** File-level `pytestmark = pytest.mark.bootstrap_profile`, byte-identical to the block on fix/task-44963-44965-destination-shells-flakes; `_wait_until` (added for Meetings) is byte-identical to that branch's first commit. A `git merge-file` replay of that branch's two commits onto this tip merges with 0 conflicts at each step. Serial on the base with the marker: 7 failed + 1 error, the reds below (`base-marker-serial.log`).

**Per red: cause, fix, evidence.**
- `test_destination_action_buttons_explain_their_outcome[library|schedules|settings]`: product drift. #205 (534cf2268f, 2026-05-03) set the contract that every destination action carries an outcome tooltip and added this audit; TASK-532 (559b37b7d5) completed Library and Schedules. 16 buttons added later had none. Library share Manage/Stop (b63a77a6b3); Schedules chips (48d01048ae), Runs-on Cancel/Retry in both panes (8b6e7501d6), automation Pause/Resume, Run now and Duplicate (8b6e7501d6, b7f8efde73, a4ef89a30c; two of them got a tooltip only after the first paint); Settings Plugins (177a2936c7), "Categories" back (39d9833944) and manual sync, whose tooltip 409fdb98b4 dropped. Product gets tooltips worded from the User Guide; the manual-sync reason row (runtime text) goes through `escape_markup`. Exists on dev; fixed (5a2b63f38c; the All chip's copy corrected in 7007b08bc4). RED: base lists the 2/11/3 ids. MUT-1 (one tooltip removed per route): each route names exactly that id.
- `test_library_destination_service_failure_uses_recovery_copy`: stale test. c9b3f3a77b (task-31632) gave a hard failure a recovery state whose tooltip reads "<what> · <reason>"; Docs/User_Guide/library.md already says so. Re-pinned to the exact tooltip (b1fd4bc3cb). MUT-2 (reason = raw exception text): red, "... · notes unavailable." differs.
- `test_automation_destination_wrappers_explain_ownership[workflows]` and `test_workflows_empty_state_offers_real_authoring_with_disabled_run`: stale tests. 12a15a36ea wired execution in; the copy became "Run a saved revision · session only · keyless llama.cpp to Local Note." and "No existing Console handoff". TASK-39170 (11f33db50c) re-pinned the parity file the same way, with the same negative checks (264d8c6045). The empty-state test also read the tree before the load painted (base: "Loading local definitions…"); it now waits for the recomposed tree and the status it paints. MUT-3 (readiness reverts to the authoring-only copy): both red. MUT-4 (label reverts to "No active workflow run"): red at the wait. MUT-4b (run-status line shown with no item): red at the new `not in` check.
- `test_models_shell_keeps_external_paths_inside_the_dedicated_edit_view`: stale test. fdddcd2058 mounts each Models body on first selection, so External never mounted on its own (timeout 30 s). The test mounts every body, as when written and as test_llm_screen_lab_adoption's fixture does; assertions unchanged (dc8d972534). MUT-6 (path Static loses `external-model-path`): red.
- `test_workflows_existing_approval_is_followed_in_console_without_run_controls` (flaky, 11 of 30 under -n 8 on dev): race in the test, plus an app crash. On first entry Workflows composes a placeholder tree (with its own Console context), then sets `controller` and recomposes. The test's wait could return on the placeholder: a probe holding the recompose shows the old wait met with no panes, and the clicked button detached afterwards (`probe-approval-placeholder.log`). The test now waits for the panes (06640b6d14). The crash: a resize or F6 after `controller` is set but before the panes mount raised NoMatches into the app (one of the flake's two tracebacks). Exists on dev; fixed: `_layout_panes` and the F6 delegate return until every node they query is mounted (06640b6d14, e17fc3ee3a). Forcing test (recompose held, resize + F6 inside it): RED both NoMatches; GREEN. MUT-8a/8b (drop either guard): red on that path; MUT-8c (guard never passes): red, "the pane layout never ran". MUT-5 (launch never enabled): red.
- `test_primary_destination_wrappers_mount[meetings]` teardown ERROR: exists on dev, specific to this machine. Measured in the test: the first Meetings prepare in a process runs 4.1-4.7 s (faster-whisper's module import 3.0-3.5 s via ctranslate2/torch/transformers; the macOS Swift tap helper in the fresh data dir 1.1 s), the test left 0.3 s in, and the conftest's 3 s executor join refused config retirement. CI's light tier runs Linux and installs neither (the base package, plus `.[embeddings_rag]` and CPU torch for RAG targets). Handled as TASK-32818 did (keep the real owner and prepare): the three Meetings tests wait, bounded at 60 s, for the `meetings-prepare` worker (9a5ec1ff7f). Not skipped. MUT-7 (no wait): the ERROR returns. MUT-7b (prepare hangs): fails by name at 60 s.

**-n 8-only items.** `[meetings]` buttons and Meetings real-height: same cause as the Meetings ERROR (each xdist process is cold), fixed by the same wait. `[workflows]` buttons: a product race found here. The placeholder's Console-context read, landing while the recompose removed that region, queried its gone children and failed the app (`WorkerFailed: NoMatches '#workflows-run-status'`, seen serially in a combined run). Exists on dev; fixed: `apply_context` returns unless the region is attached and not pruning, the `_controls_live` test (fc2f7b3e9e). Forcing test releases the read from the placeholder's unmount: RED with that WorkerFailed; GREEN, the mount-worker file 10 of 10 (`loop-mountworker`). MUT-9 (drop the `_pruning` clause): red. Paste-collapse toggle: race in the test. `scroll_visible` defers past a refresh and one pause could return first (OutOfBounds, 1 of 10 here before the fix). It now waits until the clicked point is on screen and hits the toggle (60bfd7af06). With scrolls deferred 0.3 s the old body fails 2 of 2 and the new passes 2 of 2; with scrolling disabled it fails by name. Library mount (1 of 30 on dev): unresolved. Not seen in 42 whole-file -n 8 runs here, which is weak evidence (an untouched 1-in-30 flake misses 42 runs about 24% of the time); cause not established. Filed as TASK-46118.

**Sibling-owned failures (TASK-44963/44965), exist on dev, not fixed here.** On this branch alone they still fail sometimes: TASK-44963's Schedules follow tests failed 3 of 10 serial runs on dc8d972534 and 3 of 10 on the final tip; under -n 8, TASK-44965's `test_tools_hub_embeds_mcp_workbench` failed 2 of 10 on fc2f7b3e9e.

**Loops** (`loop-*/summary.txt`, load recorded per run):
- Base 8bfd6ecc28 (marker only), serial: 7 failed + 1 error, the reds above.
- Final tip 60bfd7af06, this branch alone: serial 7 of 10, the 3 failures all `test_schedules_pending_run_uses_shared_approval_status_taxonomy` (TASK-44963's), load 8-31; `-n 8` 10 of 10, load 15-33.
- Final tip plus the sibling's two commits (replayed with `git merge-file`, swapped in uncommitted, then restored): serial 10 of 10, load 6-10; `-n 8` 10 of 10, load 7-19.
- Earlier tips: dc8d972534 serial 7 of 10 (3 failures, all TASK-44963's, load 8-51) and `-n 8` 10 of 10 (load 14-81); dc8d972534 plus the sibling serial 8 of 10 (one run lost to macOS EPERM reading repo files, one the Console-context race fixed in fc2f7b3e9e); fc2f7b3e9e `-n 8` 7 of 10 (paste toggle 1, fixed in 60bfd7af06; the sibling's `test_tools_hub_embeds_mcp_workbench` 2).
- test_workflows_mount_worker.py serial 10 of 10.

**AC evidence.**
- #1: marker in 8bfd6ecc28. Whole file serial, plain pytest, `--timeout=180 --tb=short`: 10 of 10 with the sibling's two commits applied. On this branch alone 7 of 10; every failure is TASK-44963's test, which the sibling branch fixes and lands after this one (controller's ruling: record those as the sibling's).
- #2: per-red list above, each with the commit that caused it and the fix commit.
- #3: whole file `-n 8` 10 of 10 on the final tip alone, and 10 of 10 with the sibling. Every -n 8-only item is named above: all but one fixed at its cause; the Library mount flake is unresolved, its cause not established, filed as TASK-46118.
- #4: MUT-1 to MUT-9 above, one or more per changed test, each red as described and each restored with Edit (`mut*.log`, `force-*.log`).

**Gates.** Ratchets raised to measured values with the dated owner-decision comment: settings_screen 35041 -> 35073, schedules_workbench 5544 -> 5556, library_artifacts_share_controller 340 -> 353. Census: 3134/3134, no entry added. Markup census OK. Ruff: no new findings versus origin/dev on touched files. Preflight rc=0. Light-tier replay: 18 of 19 `run_light.plan` groups pass, including all four touched test files run whole. Tests/CI fails 2 tests in test_ci_queue_pressure_contract.py; that is red on dev 9fc2b5ae5b too: 7ce6152f45 (TASK-45810) added Tests/Widgets/test_prune_safe_select.py to the fast lane without updating the contract, and this branch touches none of the files it reads. Dev has since fixed it (669a68ee19, 3e5474d80a, #4066); this branch picks that up when it is rebased onto dev at landing. User Guide: no change; no quoted copy changed.

**Observed, not fixed (exist on dev; filed).** TASK-46116: Workflows' readiness line shows "Run unavailable in this authoring release…" on first entry until authoring loads, even when execution is available (its initial value predates 12a15a36ea). TASK-46117: Meetings' prepare imports faster-whisper eagerly at module level, 3.0-3.5 s on first use where it is installed (the cause of the Meetings teardown ERROR above, handled here in the tests only).
<!-- SECTION:NOTES:END -->
