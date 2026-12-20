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
updated_date: 2026-12-20 20:41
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
2. Fix at the single delete site every Undo path shares: change_revert._guarded_uncreate. A B-absent path is deleted only when B would have captured it had it existed, judged by a record of what B's snapshot left out, written with B (round 3 replaced the first check-ignore approach; see notes). Otherwise the path is kept with a plain reason.
3. Keep non-ignored un-create unchanged (positive control in the same turn).
4. Negative control: revert the fix, confirm the regression test goes red.
5. Update Docs/User_Guide Change review page for the refusal; run touched/importing tests, size ratchets, ruff F, ruff_gate, markup check, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The bug reproduced. Undo now never deletes a file it can't prove the turn created: it keeps the file and says why.

Reproduction (red on base 833ac8d952): a real temp root whose .gitignore lists .env, with user content in .env. A tracked turn rewrites the file; its touched paths come from ChangeTurnTracker.tool_touched_paths over a write_file step, as in production. The real Console Undo All (prepare/apply_console_turn_undo over AgentRunsChangeReviewProvider) deleted it: `AssertionError: Undo All deleted the user's .env`.

Root cause: a file absent from the turn's baseline (B) is not proof the turn created it; B holds only what its snapshot captured. change_revert._guarded_uncreate is the only delete in Change review, and every Undo route reaches it through revert_paths (Console Undo All, the Review screen's u/U, native confirmed Undo).

Fix (round 3 replaces round 2's check-ignore and ignore-rule byte compare, which an adversarial review broke):
- B's own record. Every snapshot writes git_dir/tldw-baseline-skips/<sha>: the existing paths it left out, taken right after the commit with the same env and excludes as `add -A`: `ls-files -o -i --exclude-standard --directory` (.gitignore files, global excludes, FORCED_EXCLUDES, the oversize/nested info/exclude lines) plus the oversize and nested-repo lists (newline names never reach info/exclude). `--directory` also lists a folder that merely holds only ignored files beside those files, so folder entries are kept only when `check-ignore --stdin` says the folder itself is ignored. One sha can be several windows' baseline, so the record is a union. Written with fsync, then rename, and an empty-token end marker: an empty or cut-short record reads as missing. Reuse refreshes its mtime.
- Un-create (_uncreate_refusal) deletes a B-absent path only when: every component is listed byte-for-byte by os.listdir of its folder, and no folder on the way is a symlink (realpath of the parent stays in the root); B's tree (ls-tree -r -t, read once per call) has no entry for the path or an ancestor that differs only by case or NFC (fold_name); a complete record exists; and neither the path nor an ancestor is in it. So each path is judged by B's rules, not today's: a self-ignored .gitignore or a global-excludes edit no longer changes the answer, autocrlf/symlinked .gitignore files no longer block every un-create, and an ignored file the turn created is removed again. A missing record refuses every un-create, which is why no check-ignore fallback remains: it could never allow a delete. Git failures fail closed (ls-tree is checked; a missing git raises).
- Force paths take the stored spelling (_exact_force_paths): each component as its folder lists it, then the index's spelling when that names the same file (samefile), so `config.json` written over `Config.json` stages no second entry and diffs as one M row.
- The .gitignore-first ordering in revert_paths is gone: with the record, order cannot change any answer.
- Retention prunes a live root's records unused for retention_days plus one day (prune_skip_records); before, they went only with the container.
- Notices: RevertOutcome.kept_reason marks a kept file. revert_notice (Console Undo All and the Review screen) gives one sentence per reason with up to five paths each, at warning severity when every other path reverted. A kept file is not a failure: the card ends "Undone, N kept" instead of offering a retry that would keep it again. That state lasts for the session; a reloaded card offers Undo All again.

Trade-offs: Undo keeps genuinely new files when B's tree has a case/accent twin (also on case-sensitive Linux) and for turns recorded before this change. Every snapshot runs up to four more git commands: ls-files for the record, check-ignore when it lists folders, and ls-files --cached in each of the two force-path passes.

AC#3 does not apply, because the bug reproduced.

Evidence: Tests/Workspaces/test_change_revert.py.
- Round 3 tests, red on 7e6afecad1 unless noted, each turned from a reviewer repro where one existed: force-path spelling (case, NFD, NFD on disk); un-create of a case or NFD twin, one row and Undo All; a self-ignored .gitignore and a global-excludes edit; an ignored file the turn created, also in a folder holding only ignored files (record read once per call); autocrlf and symlinked .gitignore; a folder turned symlink (green before only because check-ignore exited 128); an empty and a truncated record; git failing or missing (green before too); grouped notice. Tests/Workspaces/test_change_bounds.py: record pruning. Tests/UI: card "Undone, 2 kept" and the mounted Console flow (warning, "Undone, 1 kept"), both red on the old UI.
- Negative controls, each red: spelling checks off (case one-row/Undo All); link checks off (symlink test); record check off (10 tests); no-record check off (3 tests); the index-spelling step off (NFD on disk).

The reviewer's repro scripts (case, nfd, nfdbig, selfign, globalign, crlf, symgi, symlink) all end safe on this head: the user's file is kept or restored, and new files are removed.

Checks (2026-12-20, on 1337708e6d):
- 20 change-tracking, revert and Undo files (-n 3): 503 passed, 15 failed. Rerun serially, 12 pass. The 2 test_console_turn_file_card_factory tests fail the same way on base (RecoveryRequired: raw_source_selection_changed). test_real_native_git_pins_helpers_preserves_ignore_and_historical_bytes is flaky on both: it failed 1 of 3 runs on base and 1 of 3 on the branch, against a 5 s wait.
- Both size ratchets: 246 passed. chat_screen.py is 5 lines shorter, change_review_screen.py 1 line shorter.
- ruff --select F: clean. Tests/lint/ruff_gate.py: RATCHET OK. check_markup_interpolation: OK. The kept count in the button label goes through escape_markup.
- preflight (PYTHON=.venv, scratch HOME): all derived-artifact checks passed. The touched test files re-run at the end: 113 passed, plus 2 that failed under -n 3 with RecoveryRequired: bootstrap_creation_unsettled and pass serially.

Files: tldw_chatbook/Workspaces/change_revert.py, change_tracking.py, change_retention.py; tldw_chatbook/UI/Screens/chat_screen.py, change_review_screen.py; tldw_chatbook/Widgets/Console/console_turn_file_card.py; Tests/Workspaces/test_change_revert.py, test_change_bounds.py; Tests/UI/test_console_turn_undo_all.py, test_console_turn_file_card.py; Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
