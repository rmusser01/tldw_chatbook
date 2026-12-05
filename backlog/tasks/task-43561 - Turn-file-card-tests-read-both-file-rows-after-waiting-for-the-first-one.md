---
id: TASK-43561
title: Turn file card tests read both file rows after waiting for the first one
status: Done
assignee:
  - '@claude'
created_date: '2026-11-30T04:52:00Z'
updated_date: '2026-12-05T18:05:00Z'
labels:
  - tests
  - ci
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
One red UI Fast Lane shard blocks a merge into `dev` through the required check, so test-side timing gaps are being removed before they fail there.

`Tests/UI/test_console_turn_file_card.py` has a helper, `_settled_card`, that returns as soon as the card has one file row. `ConsoleTurnFileCard._load_rows` mounts the rows one at a time in a worker and awaits each mount, so the second row enters the tree several event-loop passes after the first. Four tests read every row straight after the helper and need two: `test_header_shows_marker_and_rows_load_async`, `test_expand_provider_construction_failure_never_crashes_app`, `test_toggle_all_label_reflects_manually_expanded_rows_not_just_toggle_state` and `test_row_tooltip_carries_the_full_unelided_path`. A poll that wakes between the two rows would see one.

This was read from the code while surveying sibling files for TASK-43450. It has not been measured and no CI failure of it is known. The gap, if real, belongs to the tests: a user who sees one row sees the second a moment later. `Tests/UI/test_console_turn_file_card_notes.py` carries its own copy of the helper.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The four tests in their unchanged form are run with the card's row loading held after the first row until the test has read the rows, and whether each fails every time is recorded; if the test cannot reach that state, that is recorded as the finding and nothing is changed
- [x] #2 If the state is reachable, the tests wait, with a bound, for the card's own signal that row loading finished before they read the rows
- [x] #3 Under the same forced order the changed tests pass, and the whole file passes without it
- [x] #4 No other check in the file is removed, loosened, skipped or given a longer allowance
- [x] #5 Whether any test in `Tests/UI/test_console_turn_file_card_notes.py` needs more than the first row after its own copy of the helper is recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read `ConsoleTurnFileCard._load_rows` and how Textual 8.2.8's `run_test` and `Pilot.pause` wait, to name the states the helper's query can see.
2. Trace the unchanged tests with a temporary pytest plugin (nothing edited): when each row and diff body enters the tree, when the load ends, and where the test's looks fall.
3. Force the order: hold the row loader after the first row, and separately after the first diff body, until the test has looked. Run the unchanged file and the notes file under each hold.
4. If the four tests fail there, make `_settled_card` wait, within its existing bound, for the card's own end-of-load signal.
5. Run the same holds on the changed file, then the whole file without the plugin.
6. Run `scripts/preflight.sh` and open a draft pull request into `dev`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change: `_settled_card` in `Tests/UI/test_console_turn_file_card.py` now waits, within its existing 60 polls, until the card's Undo All button is enabled. No product code, no skip, no retry, no longer allowance. Measured on Windows 10, Python 3.12.10, Textual 8.2.8, on dev `3fd4756b9f`, 2026-11-30 (UTC), and the key cells again after the rebase onto dev `67b6e77e57` (below). Nothing was run on Linux.

**Finding: the gap is reachable, and the unchanged tests pass on a margin of one event-loop pass.**

Traced with a temporary pytest plugin that edits nothing (two unforced runs of the unchanged file, 18 two-row tests each):

- The loader awaits each mount, so the first row is alone in the tree for 6 loop passes: 10.6 to 36.9 ms (medians 19.4 and 21.7) of a load that takes 14.3 to 47.9 ms (medians 24.8 and 26.6). The hosts load the app's real CSS, so a mount costs milliseconds.
- The helper's first look comes straight after `run_test`'s own screen wait. That look fell 1 pass after the second row entered the tree in 32 of 36 tests, and before the load had finished in 36 of 36. The fake provider's read ends while the app is still starting; nothing else lines the look up with the rows.

Forced and slowed runs, unchanged file against changed file:

| Order | Unchanged | Changed |
|---|---|---|
| Whole file, loader held after the first row until the test looks | 4 failed, 17 passed | 21 passed |
| Whole file, loader held after the first diff body until the test looks | 4 failed, 17 passed | 21 passed |
| The four tests, five runs, held after the first row | 20 of 20 failed | 20 of 20 passed |
| The four tests, five runs, held after the first diff body | 20 of 20 failed | 20 of 20 passed |
| Whole file, nothing held, provider read 2, 5, 10, 20, 30 and 50 ms slower (one run each) | the four failed 24 of 24, the other 17 passed (an earlier set of six runs: 18 of 24) | 6 runs of 21 passed |
| Whole file, held after the second row, and after the second diff body | 21 passed; the hold never began in 18 tests, because the test had already found a row | 21 passed |
| Whole file, hold after the second row kept through the test's key press | 3 toggle-all tests failed | 21 passed |

The four failures are `assert 1 == 2` three times and `IndexError` on `rows[1]` once, in exactly the four tests named in the description. In the changed runs the helper looked at the card while the load was held in 20 of 20 tests per hold, saw Undo All disabled, kept waiting, and the tests then read two rows.

Without the plugin the changed file passed 105 of 105 (five repeats in one process) and 21 of 21 in four further runs. Run alternately, the unchanged file took 30.6, 20.8 and 24.2 s and the changed one 25.0, 22.9 and 21.2 s.

After the rebase onto dev `67b6e77e57` (the card, its tests, the CSS and the dependency pins are the same in both bases): the changed file passed 20 of 20 under each of the two holds, 21 of 21 as a whole file under the first-row hold, and 21 of 21 with the read 10 ms slower. The unchanged file from that base failed 20 of 20 under the first-row hold, and two of the four with the read 10 ms slower.

**Why the end-of-load signal and not the row count.** With both rows in the tree the second diff body is still missing. A hold there, kept through the key press, made three toggle-all tests fail: the card's handler skips a row whose body is not mounted. That order was forced only. Unforced, the second diff body entered the tree 9 or more passes before the card's first handler read, in 26 of 26 pressing tests over two runs, so it is not shown reachable. The helper now returns after it either way.

**The notes file (criterion 5).** No test in `Tests/UI/test_console_turn_file_card_notes.py` needs more than the first row when its copy of the helper returns: its fixture has one file, and the three two-window tests poll for two rows themselves before reading. Under both holds its 11 other tests passed. It is not changed.

**Not verified.**

- Linux. How much slower a provider read must be there is not known: the 20 ms poll on this Windows machine wakes early (15.6 ms clock), which Linux does not do.
- No CI failure of these four tests is known, and none was looked for beyond what the brief said.

**Not local-only: dev reds this PR's CI depends on.** Three tests in `Tests/UI/test_console_turn_file_card_notes.py` that mount a real transcript (`test_note_input_survives_sync_tick_and_selection_move`, `test_note_input_enter_submits_inside_real_transcript_not_select`, `test_note_input_swallows_up_down_arrow_keys_no_selection_move`) fail with `RecoveryRequired: raw_source_selection_changed` on unchanged dev: on this machine (7 of 7 file runs, no plugin) and on Linux in this PR's light CI job (run 46363089477), together with 12 tests in `Tests/UI/test_console_native_transcript.py`. This change does not cause them. TASK-43647 (PR #3976) repairs all fifteen; this PR's CI can pass only after that lands, so the merge queue holds it until then.

**Seen in passing, read from code, not run.** `ConsoleTurnFileCard._expand_all` sets the header to "collapse all" even when it expanded nothing, so a press on the header toggle before the rows have loaded leaves the label wrong until the next press.

Files: `Tests/UI/test_console_turn_file_card.py`, `backlog/docs/lessons-testing-evidence.md`, this task file.

This task was numbered 43480 locally at first. Another task took that id on origin within the same hour, so this one was renumbered before anything was pushed.
<!-- SECTION:NOTES:END -->
