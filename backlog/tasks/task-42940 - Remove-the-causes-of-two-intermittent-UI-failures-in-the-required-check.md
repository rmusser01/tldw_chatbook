---
id: TASK-42940
title: Remove the causes of two intermittent UI failures in the required check
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 20:55'
updated_date: '2026-11-28 20:55'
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

`test_move_note_picker_offers_nested_folders_on_a_fresh_visit_and_narrows_by_typing` timed out waiting for **Move note** to open the folder picker, with a tree row selected, in run 46206810388 (after TASK-42629's wait) and in run 46158982381 (PR #3345, with that branch's version of the wait).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Console mount test retires its runtime with no view read of the agent runs database still running: with a sub-agent badge count or a run history read held on its thread, all three start cases pass, and they fail with the retirement refusal without the change
- [x] #2 The folder-picker tests click a folder action only when nothing in flight can repaint the Notes list: with a note-open load or the list repaint arriving late the test passes, and it fails with the CI message without the change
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
Base dev c1eb4691ab, Windows 10, Python 3.12.10, Textual 8.2.8. Test-only; no product change. ADR required: no.

**Retirement.** The mount test called `runtime.dispose()` with the Console still mounted. A view read of `agent_runs.db` on its executor thread holds a counted core operation, `close_if_idle` refuses and dispose raises. Either view reader can be that holder: the sub-agent badge count (`console-subagent-counts`, the holder TASK-42426 found) or the run history read (`console-agent-history`). A trace of the unchanged test showed the badge count worker still running when dispose was called. CI prints no holder. Quit fences the view and drains its workers before it disposes (`settle_view_and_dispose`), and ADR-225 keeps a busy handle's refusal, so the test now does what quit does. The three changed lines and their import are byte-identical to c98782614a on PR #3771.

**Folder picker.** Opening a note repaints the Notes list from several workers (the detail load, the tree locator). The test clicked once **Move note** was on screen, enabled and a row selected. A Click that Pilot sends while a repaint is pending goes to the button being replaced and is dropped, although the new button sits in the same cells and `pilot.click` returns True. `_open_picker` now runs what is queued, then waits until no worker of the Library screen is running, the list canvas has no pending or running recompose, and a hit test finds the button. TASK-42629's selected-row check stays. Which late repaint CI hit is not recorded in its logs.

**Forced orderings** (temporary harnesses around the real tests, not committed).
- Retirement: one AgentRuns read blocked inside its counted operation until retirement was tried. Unchanged test: 6 of 6 (three starts, two reads) failed with `sqlite_retirement_incomplete:AgentRuns`, naming `count_subagents_by_conversation` or `_derive_historical_snapshot`. Changed: 6 of 6 passed.
- Picker: the tree locator's answer, or the list repaint, held and released between the click's mouse-up and Click. Unchanged test: 2 of 2 failed with the CI message. Changed: 2 of 2 passed. PR #3345's `_open_picker` failed both too.

**Repeated runs on the changed files.**
- Mount cases: 33 of 33, with 4 to 6 workers.
- Picker file: 20 of 20 with 4 workers; 19 of 20 with 6 workers while a second run loaded the machine. That failure was the unchanged 10 s wait for the note to open, before any changed line.
- Whole `test_console_response_rules.py`, 4 workers: 25 of 26. `[rebuild]` of `test_rule_phase_events_project_only_the_mounted_current_session` failed; run side by side it failed 3 of 4 times on unchanged dev and 3 of 4 here. Under the double load three more of TASK-39166's load-sensitive nodes failed once. None of these runs a changed line.

**Seen, not changed.** In the running app the same repaint can swallow a click on a Notes list action if it falls between press and release. `mounted_rules_console` still catches the retirement refusal around its own direct dispose. The folder-row click in the picker file's second test has the same shape; no failure of it is known. PR #3345 also rewrites `_open_picker`, so whichever merges second must keep the wait for pending work.

**Files.** `Tests/UI/test_console_response_rules.py`, `Tests/UI/test_library_notes_folder_picker_lists_every_folder.py`, `backlog/docs/lessons-testing-evidence.md` (two additions).
<!-- SECTION:NOTES:END -->
