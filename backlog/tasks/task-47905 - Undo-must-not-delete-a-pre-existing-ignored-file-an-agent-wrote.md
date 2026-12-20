---
id: TASK-47905
title: Undo must not delete a pre-existing ignored file an agent wrote
status: Done
created_date: 2026-12-19 22:23
labels:
- console
- change-review
- data-loss
priority: high
updated_date: 2026-12-20 18:56
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 independent review of the folder-mode design (Docs/superpowers/specs/2026-12-19-console-folder-mode-design.md §4.4). Change review force-adds the paths a turn's write tools touched only at the end snapshot (Workspaces/change_turn_tracker.py:29, WRITE_TOOL_NAMES at :55). A file the folder's .gitignore ignores and that existed before the turn (.env is the canonical case) is therefore missing from the baseline. After an agent writes it, the turn diff shows it as Added, and Undo All's un-create path (Workspaces/change_revert.py) would delete the user's original file instead of restoring its earlier content. The module's own docstring gives the same reasoning for keeping read tools out of the force-add set. Reproduce with a failing test first: a pre-existing ignored file, a write_file to it in a turn, then Undo All. If it reproduces, fix it so Undo restores the pre-turn content or refuses with a clear reason, and never deletes a file that existed before the turn.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A regression test writes a pre-existing gitignored file during a turn, runs Undo All, and proves the original content survives (it fails on the current code if the bug is real)
- [x] #2 Undo All never deletes a file that existed before the turn; it restores the pre-turn content or refuses that path with a plain reason
- [x] #3 If the bug does not reproduce, Implementation Notes record the evidence and the task closes without code changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce: real temp root with .gitignore'd .env holding user content; tracked turn where write_file rewrites it (touched paths derived via ChangeTurnTracker.tool_touched_paths, as production does); run the real Console Undo All (prepare/apply_console_turn_undo over AgentRunsChangeReviewProvider). Confirm red.
2. Fix at the single delete site every Undo path shares: change_revert._guarded_uncreate. A B-absent path is deleted only when B would have captured it had it existed (shadow repo check-ignore --no-index says not ignored). Ignored/excluded paths are refused per path with a plain reason; the file is kept.
3. Keep non-ignored un-create unchanged (positive control in the same turn).
4. Negative control: revert the fix, confirm the regression test goes red.
5. Update Docs/User_Guide Change review page for the refusal; run touched/importing tests, size ratchets, ruff F, ruff_gate, markup check, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The bug reproduced. Undo now never deletes a file it can't prove the turn created: it keeps the file and gives a plain reason.

Reproduction (red on base 833ac8d952): a real temp root whose .gitignore lists .env, with user content in .env. A tracked turn rewrites the file. Its touched paths come from ChangeTurnTracker.tool_touched_paths over a write_file step, the same way production derives them. The test then runs the real Console Undo All: prepare/apply_console_turn_undo over AgentRunsChangeReviewProvider. The diff called .env "A", and Undo All deleted it: `AssertionError: Undo All deleted the user's .env`.

Root cause: a file absent from the turn's baseline (B) is not proof that the turn created it, because B only holds what its snapshot captured. change_revert._guarded_uncreate is the only delete in Change review, and every Undo route reaches it through revert_paths: the Console card's Undo All, the Review screen's u/U, and native confirmed Undo. It now deletes a B-absent path only when none of these refusals (_uncreate_refusal) applies:
1. Ignored now. ShadowRepo.is_ignored runs `git check-ignore --no-index ./<path>` in the shadow repo, with the same .gitignore, info/exclude and global-excludes rules as `add -A`. --no-index makes a force-added path still count as ignored. The ./ prefix stops a leading ':' from being read as pathspec magic: probed, a bare ':env' answered "not ignored".
2. Skipped by B. Every snapshot now unions the existing paths it left out (over the size cap, and nested repos as a "dir/" prefix) into git_dir/tldw-baseline-skips/<sha>, written atomically under the repo lock. A path found there is refused. If a baseline has no record (taken before this change, or the record was lost), every un-create is refused. Because one sha can be the baseline of several windows, the record is a union and can only cause more refusals. It is keyed by the B sha, not stored on the DB row: every window's baseline is a snapshot sha, while rows are written by four different callers, so the DB route would have needed a schema change and plumbing through each of them.
3. Ignore rules changed. ShadowRepo.ignore_rules_changed compares the .gitignore files in B's tree (ls-tree) with those on disk (ls-files --cached --others --exclude-standard, then a byte comparison). If any were added, removed or edited, every un-create is refused with "kept: this turn changed the folder's ignore rules, so Chatbook can't tell whether this file existed before". revert_paths reverts .gitignore paths first (outcomes keep request order) and memoizes the comparison until a rule file is reverted. So Undo All of an edited .gitignore restores it, and the rest of the turn still undoes. The user's own .git/info/exclude is not checked: the shadow repo reads its own info/exclude, so the user's never affected what B captured.

Trade-offs: Undo keeps several kinds of genuinely new file that it used to delete: ignored files (a new .env, files under dist/ or node_modules/); every file added in a turn that created a .gitignore; and files added by turns recorded before this change. Each notice says why, and the safe direction was the coordinator's call. Un-create of non-ignored files in a turn that left the rules alone is unchanged.

AC#3 does not apply, because the bug reproduced.

Evidence. Regression tests in Tests/Workspaces/test_change_revert.py, all red on the previous head e083db45c9:
- a .gitignore'd .env, a forced-exclude path and a ':env' file, each written during Undo All;
- a root .gitignore rule removed and then the file written; the same with a nested .gitignore;
- a sparse file of 10 MB + 1 byte shrunk under the cap;
- a nested repo whose .git the turn removed;
- a missing skip record.
Positive controls: Undo All of an edited .gitignore still removes a new .editorconfig, which sorts before .gitignore. A new tracked file in a turn that left the rules alone is still removed. Negative controls: disabling the rules check reds both rule tests; disabling the skip check reds the size, nested-repo and missing-record tests; removing the rule-files-first ordering reds the Undo All test; removing ./ reds the ':env' case.

Checks (2026-12-20, rebased onto 1337708e6d):
- Change-tracking, revert and Undo files (12 files, -n 3): 401 passed, 6 failed. Rerun serially, 5 of the 6 pass on both base and branch; they were native await_baseline timeouts under load. test_workspace_shadow_roundtrip fails on base too.
- Both size ratchets: 246 passed.
- ruff --select F: clean. ruff_gate: RATCHET OK. check_markup_interpolation: OK. preflight (PYTHON=.venv): all derived-artifact checks passed.

Files: tldw_chatbook/Workspaces/change_revert.py, tldw_chatbook/Workspaces/change_tracking.py, Tests/Workspaces/test_change_revert.py, Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
