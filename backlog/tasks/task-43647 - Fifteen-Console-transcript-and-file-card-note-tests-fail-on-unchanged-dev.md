---
id: TASK-43647
title: Fifteen Console transcript and file-card note tests fail on unchanged dev
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-30T07:56:00Z'
updated_date: '2026-12-03T18:10:00Z'
labels:
  - tests
  - console
  - ci
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fifteen tests fail on unchanged dev: twelve in Tests/UI/test_console_native_transcript.py and three in Tests/UI/test_console_turn_file_card_notes.py. Neither file is in scripts/ui_pr_gate_census.txt, so no pull request lane runs them unless a test file they import is edited. The light CI tier then runs them and the pull request goes red for failures it did not cause: that is how they surfaced, on draft pull request 3847 (TASK-43561), run 46363089477, job 141665243595. Nobody has looked at the causes. Each failure needs a recorded cause (a stale test expectation after an intended product change, or a product regression) and the stale ones need repairing, so that a pull request that edits a file these tests import can go green again.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the fifteen failing tests has a recorded cause, naming the commit that made it red where it can be found
- [x] #2 Each failure is classified as a stale test expectation or a product regression, with the evidence that the product change was intended wherever a test is changed to match the product
- [ ] #3 Every repaired test passes on the branch, with before and after runs recorded
- [ ] #4 No test is skipped, marked xfail, loosened or given a longer allowance to reach green
- [x] #5 Any test left red is listed with the reason
- [x] #6 The run time of both files is measured against the UI pull request gate's budget and a recommendation on adding them to scripts/ui_pr_gate_census.txt is recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both files on unchanged dev under the private test profile and compare each message with CI job 141665243595.
2. For each failure, find the product commit its assertion contradicts (`git log -S`/`-G`) and the evidence that the change was intended (its own tests, the User Guide).
3. Probe what the mounted tests actually see where the message alone is ambiguous (widget under the pointer, the ordered focus trail, the sync's return values).
4. Repair the stale expectations without loosening them; mark the three config-trap nodes `bootstrap_profile`.
5. Repeat the repaired tests to find intermittent failures that the earlier errors had hidden.
6. Measure both files against the UI lane's budget; rebase, re-run, preflight, draft PR.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change. All fifteen were stale test expectations after intended product changes; none is a product regression. No product code changed; nothing skipped, xfailed or removed. Two repairs replace one `pilot.pause()` with a bounded poll for the state the test then asserts (see "Waits" below): that is a longer wait than before and is the owner's call.

**Per test: cause, the commit that made it red, and the evidence the product change was intended.** "Made it red" is the first commit whose behaviour the old assertion contradicts, read from `git log -S`/`-G`; none of them was bisected by running old trees.

| # | Test (file) | Cause | Commit | Intended because |
|---|---|---|---|---|
| 1 | `test_assistant_turn_reconcile_preserves_container_and_answer_identity` (transcript) | A turn with no activity owns no activity stack; the first activity builds it | 95ca4bf47b (2026-11-14) | b5116d4690 pins `turn.activity_stack is None` in `test_console_assistant_turn.py` |
| 2 | `test_console_transcript_failed_action_row_includes_retry_without_exceeding_budget` | A failed reply's row has no Continue | 62621cffc3 (TASK-31383, 2026-09-04) | That commit's title and its own tests in `Tests/Chat/test_console_message_actions.py` |
| 3 | `test_console_transcript_more_menu_captures_message_and_closes_before_choice` | The More menu grew: two span note actions, "Capture as note", a leading "Copy all" | e4a3a59f8c (TASK-31759, 2026-09-06), then ee770201a6 (task-32146), 681bc7becb (2026-10-28) | Feature commits; the labels are declared in `console_message_actions.py` |
| 4 | `test_console_more_choice_keeps_captured_target_after_selection_race` | The captured dispatch gained `source_session_id=`; the test's stand-in rejected it with `TypeError` | 95ca4bf47b | The "Copy all" route checks that session before it posts (`console_message_more_menu.py`) |
| 5 | `test_console_more_tab_traversal_stays_inside_menu_at_80_columns` | Focus starts on the new first row, "Copy all" | 681bc7becb | As #3 |
| 6-8 | `test_console_selected_action_rows_fit_reference_terminals[message3-...-size0/1/2]` | As #2 | 62621cffc3 | As #2 |
| 9 | `test_console_transcript_click_background_clears_selection` | The harness loads no app stylesheet, so the two rows (containers, `Vertical` since 065970aa49) fill the viewport; the (5, 20) click landed on the selected row's Copy button, a protected control. The product still clears the selection on a background click | Not pinned: probably 065970aa49 (2026-08-09) | A probe of `screen.get_widget_at` at every line; with the bundle loaded a click on real background clears it |
| 10 | `test_mounted_console_sync_replaces_effective_memory_banner_without_stacking` | The sync calls `context_control_inputs(..., include_global=False)`; the test's lambda had no such keyword, and the sync's broad except turned the `TypeError` into "no banner" | 267413eb56 (TASK-35444, 2026-10-19) | That commit's purpose (skip the cold global-policy read), stated in the controller's docstring |
| 11 | `test_console_tab_reaches_major_console_screen_regions` | F6 now lands each rail on its first content control; the Inspector's collapse button is 10 Tabs in, and the old walk took 6 | 8863151afe (TASK-32321, 2026-09-11) | User Guide `console.md`: F6 "lands on each rail's first content control, never its collapse button" |
| 12 | `test_mounted_console_refreshes_tool_status_after_assistant_preamble` | Dispatch start shows "Starting"; "Running" waits for the backend's first output | a2fcbe61bc (2026-10-15) | `Tests/Chat/test_console_approval_feedback.py` pins `dispatch_started -> starting` |
| 13-15 | the three real-transcript tests in the notes file | The transcript's row pass reads `[console] turn_file_cards` through the config participant (31caa46d69, 2026-09-19); under the per-test config sandbox admission refuses (`RecoveryRequired: raw_source_selection_changed`, since b5251e9a6e, TASK-32628) | Red since 31caa46d69 at the latest | The sandbox refusal is by design; `test_console_turn_undo_all.py` marks its mounted nodes `bootstrap_profile` the same way |

**Repairs.** #1 asserts no stack before activity, then that the stack and both disclosures keep their identity across a later reconcile (a new step; the old identity check moved there). #2, #6-8: the failed row without Continue. #3: the eight labels, and the keyboard choice is still "Helpful" (asserted focused before Enter). #4: the stand-in takes the keyword, and the capture also checks the session passed is the transcript's. #5: wrap between the actual first and last rows. #9: loads the bundle, clicks (5, 5), and asserts `get_widget_at` there is the transcript before clicking and that `selected_message_id` is `None` after. #10: the double takes `include_global` and the test asserts the sync passed `False`. #11: rewritten as a whole lap per pane: after each F6, Tab until focus returns (bound 40), asserting every stop stays in the same Tab region; it now also asserts the four F6 landings and that both rails' collapse buttons are reached. #12: asserts "Starting" after dispatch, then feeds a `tool_output` step and asserts "Running". #13-15: `@pytest.mark.bootstrap_profile` on the three nodes.

**Waits (owner's call).** Two repaired tests failed intermittently once the earlier error stopped hiding their later lines:
- #4 failed 1 of 17 runs with one `pilot.pause()`: the press reaches dispatch three scheduled turns later. It now polls `pilot.pause(0.02)` up to 100 times for the dispatch; 16 of 16 instrumented runs saw it on the first poll. A dropped choice still fails.
- #13-15 failed 2 of 30 with `OutOfBounds`: `scroll_home` lands on a later refresh, and in 1 of 6 traced runs the row was still 2 lines above the viewport after one pause. A helper now polls (bound 60 x 0.02 s) until `scroll_y == 0` and the row is on screen, then clicks it.

**Before and after, this Windows machine (private test profile, serial).**
- Unchanged dev `bbe6876cec`: transcript 13 failed / 155 passed (the 12, plus `test_mounted_console_repaints_when_transcript_style_changes`, which failed again only in the first branch run and in no later one; not in CI's 12); notes 3 failed / 11 passed.
- Unchanged dev `6d60c2b7b1` (after rebase): transcript 13 failed / 155 passed (the 12 plus `test_console_media_card_actions_fit_reference_terminals[generated-image-size2]`, see below); notes 3 failed / 11 passed.
- Branch before rebase: the fifteen (27 nodes with parameter siblings) 27 passed; #4 15 of 15 and #13-15 30 of 30 after the waits; notes file 14 passed in 3 of 3 runs.
- Branch after rebase onto `6d60c2b7b1` (no dev commit touched either file): notes file 14 passed. Transcript file: one run was killed by pytest-timeout in the teardown `gc.collect()` of `test_mounted_console_repaints_when_transcript_style_changes` (not touched here); the other gave 4 failed / 164 passed in 493 s, three of them outside the fifteen (media-card `video-size1`, the style-repaint test, and `test_empty_preview_activity_...[full-output]`, which then passed 10 of 10 on both the branch and dev's copy), and the memory-banner test (#10), see below.
- #10 after the rebase fails before any repaired line, at the test's own "Console transcript sync did not complete" (400 x 10 ms): 5 of 5 on the branch, and dev's unchanged copy fails the same way 3 of 3 on the same tree. Instrumented, every sync attempt found a whole-sync replay owed (`_console_control_bar_replay_whole_sync`), because the readiness projection's `warm()` kept refusing, and the banner itself was derived without error. Another session was running about 24 test processes at the time (three runs of one test took 388 s against about 40 s earlier). So the rebased-tree runs of #10 show nothing either way; before the rebase, on a quieter machine, the branch passed it and dev's copy reached CI's `assert None is not None`. This PR's CI run decides it.

Local messages matched CI's for all fifteen. The memory-banner test, run alone on dev's copy, failed 3 of 3 with CI's `assert None is not None`; inside a loaded whole-file run it failed earlier, at "Console transcript sync did not complete".

**Left red, not among the fifteen.**
- `test_console_media_card_actions_fit_reference_terminals[*-size2]` (80x24): `max_scroll_x == 1`. It fails intermittently on this machine on unchanged dev too (dev's copy: 4 of 10 repeats; whole-file runs: 1 of 2 of dev's copy, 4 of 5 of the branch's; `video-size1` once) and passed in CI's run. Not investigated. This PR does not touch it.
- `test_console_transcript_click_scrollbar_does_not_clear_selection` failed once in 10 repeats on the branch and 0 of 10 on dev's copy, with `'m24' == 'm15'`. This PR does not touch that test. Seen once, not investigated.

**Found, not fixed (product gap).** F6 pressed from the session tab strip (`#console-native-tab-strip` and its tabs) restarts the pane cycle at the context rail, and Shift+F6 restarts at the composer. The strip is in the transcript's Tab region but in no F6 pane and not in `CONSOLE_FOCUS_PANE_FOR_WIDGET`. The fix looks like one map entry in `chat_screen.py`, but that file sits under a size ratchet, so it is not done here. #11's walk avoids that position and says so in a comment.

**Census (criterion 6).** Neither file was added. CI times from job 141665243595 (Linux): the transcript file 121.6 s (with its 12 failing early), the notes file 20.9 s. Locally on a quiet machine: 158-187 s and 33-43 s. The UI lane now deals 17 shards by recorded duration (TASK-43400); the heaviest records 29.2 of 38.25 min (76%) and the checker allows 85%, about 3.4 min a shard. Either file fits by time: the transcript file would take a shard to about 31.2 min (82%). Recommendation: add the notes file; the transcript file is the owner's call, because it carries the intermittent media-card red above and mounts the real app in private-profile child processes. The transcript file is module-marked `bootstrap_profile` and the notes file's three mounted nodes are; the census holds such files already (for example `test_console_turn_undo_all.py`).

**Not verified.** Linux: the only Linux evidence will be this PR's own CI run. Times above are from one loaded machine. Nothing was bisected by running old trees.

Files: `Tests/UI/test_console_native_transcript.py`, `Tests/UI/test_console_turn_file_card_notes.py`, `backlog/docs/lessons-testing-evidence.md` (three entries), this task file.

Criteria #3 and #4 stay open: #3 waits for this PR's Linux CI run (and #10 after the rebase, above); #4 is the owner's call on the two bounded waits.
<!-- SECTION:NOTES:END -->
