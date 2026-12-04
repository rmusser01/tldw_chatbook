---
id: TASK-42940
title: Remove the causes of two intermittent UI failures in the required check
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 20:55'
updated_date: '2026-11-28 23:51'
labels:
  - tests
  - flaky
  - ci
  - console
  - notes
dependencies: []
references:
  - Tests/UI/test_console_response_rules.py
  - Tests/UI/test_library_notes_folder_picker_lists_every_folder.py
  - tldw_chatbook/Chat/console_runtime.py
  - backlog/decisions/225-app-scoped-sqlite-retirement.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two UI tests failed intermittently in the required CI check, where one red shard blocks a pull request and can evict it from the merge queue.

`test_console_mount_refreshes_never_wait_for_a_config_rebuild` failed with `sqlite_retirement_incomplete:AgentRuns` in runs 46035438493 (`[roleplay]`), 46111377409 and 46206810388 (`[mount]`).

`test_move_note_picker_offers_nested_folders_on_a_fresh_visit_and_narrows_by_typing` timed out waiting for **Move note** to open the folder picker, with a tree row selected, in run 46206810388, after TASK-42629's wait. Run 46158982381, first listed with it, is not the same failure: it is PR #3345's own `[pending-layout]` variant, which moves the button on purpose before it clicks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Console mount test retires its runtime with no view read of the agent runs database still running: with a sub-agent badge count or a run history read held on its thread, all three start cases pass, and they fail with the retirement refusal without the change
- [x] #2 The folder-picker tests click a folder action only after the relayout and repaints that follow a note's open: with the editor's relayout, a held layout pass, a note-open load or the list repaint arriving late the test passes, and it fails with the CI message without the change
- [x] #3 Neither failure is handled with a skip, a retry, a longer timeout or a weaker assertion
- [x] #4 Both tests pass in repeated parallel runs, recorded in the notes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the failing job logs, the code they depend on, ADR-225, TASK-34661 and TASK-42426, and search dev and open branches for fixes in flight.
2. Trace what runs between each test's last wait and its failing step. Force each race with a temporary harness and require the CI error from the unchanged test.
3. Fix each cause where it is, then rerun the forced orderings and repeated parallel runs of both files.
4. Lessons, ruff, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Measured on dev c1eb4691ab, then rebased onto ad116fca2a; the commits in between touch none of these files. Windows 10, Python 3.12.10, Textual 8.2.8. Test-only; no product change. ADR required: no.

**Retirement.** The mount test called `runtime.dispose()` with the Console still mounted. A view read of `agent_runs.db` on its executor thread holds a counted core operation, `close_if_idle` refuses and dispose raises. Either view reader can be that holder: the sub-agent badge count (`console-subagent-counts`, the holder TASK-42426 found) or the run history read (`console-agent-history`). A trace of the unchanged test showed the badge count worker still running when dispose was called. CI prints no holder. Quit fences the view and drains its workers before it disposes (`settle_view_and_dispose`), and ADR-225 keeps a busy handle's refusal, so the test now does what quit does. The three changed lines and their import are byte-identical to c98782614a on PR #3771.

**Folder picker.** The test waited for the opened note's snapshot and clicked at once. The editor's relayout comes after that snapshot and moves **Move note** from cell (77,22) to (43,21). Pilot reads the button's cells, pauses, then clicks them, so the click went to the old cells, where the Keywords box now is. A replay of that order on unchanged dev paints the failure screen of run 46206810388 on all 44 rows. The note's loads also repaint the list after the snapshot, and a Click sent while a repaint is due goes to the button being replaced and is dropped, though `pilot.click` returns True. `_open_picker` now clicks only when no worker of the Library screen is running, no app batch is open (it holds the layout pass), no screen or list repaint is pending, a hit test finds the button, and the button is in the same cells on two polls. TASK-42629's selected-row check stays. The wait keeps the same 10 s bound and now includes the screen's workers.

The first commit on this branch recorded the dropped Click as CI's cause, from a replay that raised the same message with a different screen, and still missed a click while a layout pass was held by a batch elsewhere. A local review found both.

**Forced orderings** (temporary harnesses around the real tests, not committed).
- Retirement: one AgentRuns read blocked inside its counted operation until retirement was tried. Unchanged test: 6 of 6 (three starts, two reads) failed with `sqlite_retirement_incomplete:AgentRuns`, naming `count_subagents_by_conversation` or `_derive_historical_snapshot`. Changed: 6 of 6 passed.
- Picker, four orderings: the relayout and the list repaint after the snapshot, both held and released once Pilot had read the cells; the same for a layout pass held by a batch on the editor pane, with the button shifted two cells; the tree locator's answer, and the list repaint, held and released between mouse-up and Click. Unchanged test: 4 of 4 failed with the CI message, the first with CI's screen. Changed: 4 of 4 passed. PR #3345's helper failed all four.

**Repeated runs on the changed files.**
- Mount cases: 33 of 33, with 4 to 6 workers.
- Picker file, final version: 40 of 40, 20 with 4 workers and 20 with 6.
- Whole `test_console_response_rules.py`, 4 workers: 25 of 26. `[rebuild]` of `test_rule_phase_events_project_only_the_mounted_current_session` failed; run side by side it failed 3 of 4 times on unchanged dev and 3 of 4 here. An earlier run while a second run loaded the machine passed 22 of 26, the failures being TASK-39166's load-sensitive nodes. None of these runs a changed line.

**One new way to fail.** The Library gives its source snapshot 5 s and replaces the Notes list when it overruns. The new wait covers that snapshot, so an overrun that starts as a picker closes now fails the picker wait, where dev's helper clicked first (one snapshot read held 6 s: both tests fail here and pass on dev). It has also happened with nothing forced: a separate, instrumented 6-worker run of this branch alone failed 2 of 12 tests this way, both at the picker wait. In principle any worker of the screen still running at 10 s would fail the wait too; only the snapshot has been seen to. In the review's side-by-side run under 6 workers the same overrun also failed dev's file once, at its final tree check, while this branch's file passed 12 of 12 and dev's 8 of 12, three of its failures with CI's screen. Skipping the deadline workers did not remove the overrun failures there, so the wait stays.

**Seen, not changed.** In the running app the same two orderings can lose a user's click on a Notes list action; seen only under the test harness. `mounted_rules_console` still catches the retirement refusal around its own direct dispose. The folder-row click in the picker file's second test has the same shape; no failure of it is known. PR #3345 also rewrites `_open_picker`, so whichever merges second must keep this wait, and the `expected_position=` argument its `[pending-layout]` call passes.

**Files.** `Tests/UI/test_console_response_rules.py`, `Tests/UI/test_library_notes_folder_picker_lists_every_folder.py`, `backlog/docs/lessons-testing-evidence.md` (two additions).
<!-- SECTION:NOTES:END -->
