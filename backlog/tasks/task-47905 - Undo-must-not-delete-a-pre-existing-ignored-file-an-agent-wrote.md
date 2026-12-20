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
updated_date: 2026-12-20 18:22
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
The bug reproduced, and Undo now refuses to delete the file instead.

Reproduction (red on base 833ac8d952): a real temp root whose .gitignore lists .env, with user content in .env. A tracked turn rewrites the file. Its touched paths come from ChangeTurnTracker.tool_touched_paths over a write_file step, the same way production derives them. The test then runs the real Console Undo All: prepare/apply_console_turn_undo over AgentRunsChangeReviewProvider. The diff called .env "A", and Undo All deleted it: `AssertionError: Undo All deleted the user's .env`.

Fix: change_revert._guarded_uncreate is the only delete in Change review. Every Undo route reaches it through revert_paths: the Console card's Undo All, the Review screen's u/U, and native confirmed Undo. A path absent from B is now deleted only when B would have captured it. The new ShadowRepo.is_ignored runs `git check-ignore --no-index` in the shadow repo, which applies the same .gitignore, info/exclude and global-excludes rules as a snapshot's `add -A`. --no-index makes a force-added path still count as ignored. Any answer other than a clean "not ignored", git errors included, refuses that path as a per-path outcome with a plain reason and leaves the file in place. The path goes to git as ./<path> because check-ignore reads a leading ':' as pathspec magic: probed, a bare ':env' answered "not ignored".

Why refuse instead of capturing the pre-turn content: rewriting a turn's B after the fact would break the shared-sha boundary between a survivor window and its successor (end_turn and _defer_to_successor compare baselines by sha). The folder-mode design (§4.2) also already treats writes to ignored files as "can't be undone".

Trade-offs: Undo no longer deletes an ignored file the agent genuinely created, such as a new .env or files under dist/ or node_modules/. The notice says the file was kept and why. Un-create of non-ignored files is unchanged. Two holes remain, noted in a ponytail comment in _guarded_uncreate. Ignore state is read at revert time, so these cases still show as Added and can be deleted: a turn that un-ignores a pre-existing file in .gitignore and then writes it, and a turn that shrinks a pre-existing file over the 10 MB cap to under it. Closing them needs B-time exclusions recorded with the snapshot.

AC#3 does not apply, because the bug reproduced.

Evidence. The regression test is parametrized over three cases: a .gitignore'd .env, a forced-exclude path (node_modules/pkg/index.js) and a name with a leading ':'. Each case asserts three things: the file survives with the user's content, the path is refused with "ignored" in the reason, and a new tracked file from the same turn is still un-created. Negative controls: with base change_revert.py, all 3 cases fail ("Undo All deleted the user's ..."). With the ./ prefix removed, the ':env' case fails.

Checks (2026-12-20, branch fix/task-47905-undo-ignored on 833ac8d952):
- The 74 non-Architecture test files that import the touched modules (-n 3): 249 failed, dominated by "Native workflow stores are unavailable" and "RecoveryRequired" from mounted Console tests under a 2-hour loaded run. I reran exactly those 249 node IDs with base sources swapped in (29 fail) and on the branch (26 fail). No test fails on the branch only; the branch's 26 are a subset of base's 29.
- Architecture tests, run serially (3 importer files plus both size ratchets): 3 reds, all in files this change doesn't touch: layer_direction (LLM_Management imports), and the size ratchet for Model_Artifacts/service.py and for llm_screen.py.
- ruff --select F: clean. ruff_gate: RATCHET OK. check_markup_interpolation: OK.
- preflight: only "Canvas Mermaid generated assets" fails ("use the pinned Python build version"), a toolchain check over files this change doesn't touch.

Files: tldw_chatbook/Workspaces/change_revert.py, tldw_chatbook/Workspaces/change_tracking.py, Tests/Workspaces/test_change_revert.py, Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
