---
id: TASK-45820
title: "Approval-card tests on no lane drifted from the post-#3036 card and the reusable Console route"
status: Done
assignee: ['@claude']
created_date: '2026-12-10 20:22'
updated_date: '2026-12-10 20:52'
labels:
  - follow-up
  - tests
  - console
  - approvals
dependencies: []
priority: low
references:
  - Tests/UI/test_scoped_collapsible_select_rules.py
  - Tests/UI/test_console_denial_reasons.py
  - Tests/UI/test_console_approval_first_open_render.py
  - tldw_chatbook/Widgets/Chat_Widgets/chat_approval_card.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Another session saw four nodes fail on a clean dev 2fc70869d4 worktree on macOS. None was in the 12-10 nightly: none of the three files is in `scripts/ui_pr_gate_census.txt` or any `derived-artifacts.yml` step, so no CI job runs them.

- `Tests/UI/test_scoped_collapsible_select_rules.py::test_approval_decision_select_keeps_its_bounded_share_of_the_row`: the row's decision Select has size 0x0.
- `Tests/UI/test_console_denial_reasons.py::test_denial_paths_deliver_each_rows_reason[row]` and `[bulk]`: a click on `#approval-submit` lands on nothing.
- `Tests/UI/test_console_approval_first_open_render.py::test_first_open_paints_an_answerable_card_nav_away_path`: "screens are never cached".

Find each cause, name the commit that introduced it, and fix the product or re-pin the test to the behaviour that replaced what it pinned, without loosening what it proves.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Once More options discloses a row's decision Select, the Select has a nonzero width, is narrower than its row and ends inside it; `test_approval_decision_select_keeps_its_bounded_share_of_the_row` proves this against the current card, red before the change and green after
- [x] #2 Each row's denial reason reaches the `ApprovalDecided` payload on the row path (More options, the row's Select, Apply) and on the bulk path (Deny all, which commits the round itself); both `test_denial_paths_deliver_each_rows_reason` cases prove it against the current card, red before and green after
- [x] #3 A round armed while the user is away from Console paints an answerable card on the first open of a freshly built Console view; `test_first_open_paints_an_answerable_card_nav_away_path` proves it on a navigation path that really builds a fresh view, and is red with task-17500's mount-deferred hide temporarily restored
- [x] #4 All three files run on the PR UI lane, so a change that turns any of their nodes red fails the PR; each passes under the lane's own command, twice
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce all four nodes at dev 9fc2b5ae5b and at the 12-10 nightly sha 498a527f00 (rules out #4062, #4035, #4017).
2. Bisect: nodes 1-2 at #3036's merge b498bc3aec vs its first parent; node 3 at ef13624a86 vs its parent, plus a first-parent bisect of the earlier precondition red.
3. Nodes 1-2: re-pin to the post-#3036 card through TASK-40097's `_open_staged_choices` (More options) and `_commit_bulk` (Deny all commits); every outcome assertion kept.
4. Node 3: build a fresh Console view on return with a runtime-identity flip (TASK-39161's precedent), assert it is fresh, keep the painted-frame verdict; negative control with the old mount-deferred hide restored.
5. Each node red before, green twice at -n 4; preflight, ruff F, ruff_gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change: no product defect. All four nodes are drift from deliberate product changes, in files no CI job runs. All runs through run.sh.

**Reproduced.** At dev 9fc2b5ae5b, `-n 4`: 4 failed, 3 passed, twice. Same 4 failed at the 12-10 nightly sha 498a527f00, so #4035 and #4062 did not cause them, and the bisect below puts all of them before #4017.

**Nodes 1-2: #3036 (merge b498bc3aec, 2026-11-09).** At its first parent 7e4a7efa88 both files pass (6 passed); at b498bc3aec the same 3 nodes fail.
- a2fcbe61bc builds each row's decision Select hidden (`select.display = False` in `set_batch`) and hides Apply (`#approval-submit`) until More options opens the staged choices (`_set_options_open`). The Select test measured a `display: none` widget (0x0). The `[row]` click on Apply found no visible target.
- a2fcbe61bc's `_commit_bulk` makes Deny all set every row AND commit the round, so `[bulk]`'s Apply click after it had no target.
- Not a product defect: disclosed, the Select is 28 cells wide and ends inside its row (the Console-mounted twin, `test_approval_batch_geometry.py`, pins the same), and both paths deliver each row's reason.
- Re-pins: the Select test opens More options (TASK-40097's `_open_staged_choices`) before its unchanged geometry asserts. `[row]` opens More options, sets the row's Select to Deny and clicks Apply; `[bulk]` clicks Deny all only. All three cases now also assert exactly one `ApprovalDecided`; every reason and decision assert is unchanged.

**Readiness race (same file).** My first green run had `test_reason_draft_survives_sync_and_is_cleared_for_a_new_round` fail with `IndexError` (no answer posted); TASK-45810 saw it under load too. a41da77591 (#3036, `_defer_decisions`) refuses every decision until a worker has awaited the row mounts and an after-refresh callback runs; one pause after `set_batch` is not that under load. Both tests now wait for `card._information_ready` (`_until_actionable`, bounded 5 s) before deciding. Negative control: with `call_after_refresh(ready)` temporarily replaced by `set_timer(0.5, ready)` in the card, the old file failed `reason_draft` and `[fast]` with `IndexError` (and row/bulk on the drift); the new file passed 5 of 5. Reverted.

**Node 3: ef13624a86 (TASK-39120, in #3486, 2026-11-10).** It changed the shared `_seed_console` to take the reusable Console route and re-pinned its own file's `screens are never cached`, but not this importer. Since fed0b7257a (TASK-31520) a plain return resumes the suspended Console, which mounts nothing, so task-17500's first-open race cannot happen there. At ef13624a86's parent the node was already red at the harness precondition ("the mount sync must have built the rows"). At fed0b7257a and its parent it passed. A local bisect of when that earlier red began did not settle it: RecoveryRequired masks every run from #2642 (24094f23d5, 2026-09-16), and under a scratch `bootstrap_profile` plugin the older commits fail on other errors (`NoMatches '#console-left-rail'`).
- Re-pin (TASK-39161's path): after leaving for Library and arming the round, the test flips `app._current_runtime_identity`. The route then drops and disposes the cached Console, so the open builds a fresh view. It asserts `chat2 is not chat`, then gives the unchanged painted-frame verdict. The "must actually unmount" message now says "be left", because the screen is suspended.
- Negative control: with task-17500's old mount-deferred hide temporarily restored (an `on_mount` calling `call_after_refresh` to hide `#approval-batch-body`), the re-pinned node is red with the close-out pane: "the card painted TITLE-ONLY ... (title_painted=True tool_painted=False controls_painted=False)". Under the same change, a probe of the plain-resume path stayed green, so only a fresh view can catch the regression. Reverted.

**Node 1 negative controls.** A bare `Select { width: 100%; margin: 0 0 1 0; }` appended to the bundle fails `assert 1 == 0` (margin). `.approval-row-decision { width: 100%; }` fails `assert 194 < 194`. Reverted.

**Green.** The three touched files at `-n 4`: 16 passed, twice (load 12). Serial whole-file: 5 passed in 14 s wall, 5 passed in 6 s, 6 passed in 26 s (load about 11). preflight (PYTHON 3.12) passed; `ruff check --select F` is clean; `Tests/lint/ruff_gate.py` rc 0. `test_scoped_collapsible_select_rules.py` is not `ruff format`-clean at HEAD either; my lines add no new format change. No product code changed, so `Tests/Architecture` was not rerun.

**Lanes (round 2, AC #4).** The three files join the Tests/UI census tail as whole-file entries, and `MINIMUM_FILES` rises by 3 to the measured entry count. No node of them needs to stay off: the two `bootstrap_profile` files and the plain select-rules file (one `@private_profile_test` node) all pass plain under run.sh, so none hits the RecoveryRequired trap, and none is platform-bound. No workflow edit: the lane deals untimed census entries at run time (6 s each until a recording times them).
- Lane command (`pytest <3 files> --timeout=180 --durations=0 --durations-min=0 --tb=short`, no xdist), twice: 16 passed in 31.7 s and 30.3 s (load 8-11).
- Preflight: census OK at the new floor. The census-pinning `Tests/CI` files at `-n 4`: 1228 passed, 2 failed. Both failures (`test_ci_queue_pressure_contract.py::test_fast_lane_target_set_is_exact_and_non_overlapping` and `::test_exact_invocation_accepts_comments_without_changing_executable_argv`) fail the same way at plain dev 9fc2b5ae5b and pass at 2fc70869d4. #4062 added `Tests/Widgets/test_prune_safe_select.py` to the fast-lane step, and `FAST_LANE_TARGETS` does not list it. Not this task's.

**Files.** `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py` (round 2), `Tests/UI/test_scoped_collapsible_select_rules.py`, `Tests/UI/test_console_denial_reasons.py`, `Tests/UI/test_console_approval_first_open_render.py`, `backlog/docs/lessons-testing-evidence.md` (shared-helper importer lesson).
<!-- SECTION:NOTES:END -->
