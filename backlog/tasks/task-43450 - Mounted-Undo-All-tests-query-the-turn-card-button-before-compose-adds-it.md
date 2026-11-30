---
id: TASK-43450
title: 'Mounted Undo All tests query the turn card button before compose adds it'
status: Done
assignee:
  - '@claude'
created_date: '2026-11-30 03:32'
updated_date: '2026-11-30 04:20'
labels:
  - tests
  - ci
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2026-11-30 the Linux job "UI Fast Lane (7)" (workflow "Derived Artifacts", run 46306183250, job 141562021402) failed on one test, `Tests/UI/test_console_turn_undo_all.py::test_mounted_turn_card_confirms_cancels_then_undoes_real_files_off_thread`, with `NoMatches: No nodes match '.console-turn-file-undo-all-btn' on ConsoleTurnFileCard(...)`. The pull request it ran for (3830, TASK-43170) changes Windows-only code that Linux does not run. One red UI shard blocks a merge into `dev` through the required check.

The test waits until a screen query returns a `ConsoleTurnFileCard`, then at once asks that card for the Undo All button its `compose()` yields. Textual registers a mounted widget in the tree before its composed children exist, so the query can run in the gap. Two more mounted tests in the same file have the same shape.

The gap belongs to the tests, not to the card: a user cannot press a button that is not drawn yet. The tests should wait for the button, and keep everything else they check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the card mounted by a Console sync other than the test's own call, and the card's nested children held back until the test asks for the button, each of the three mounted tests in its unchanged form fails with `NoMatches` for the Undo All button every time, and this is recorded
- [x] #2 The three mounted tests wait, with a bound, for the Undo All button to exist before they use it
- [x] #3 Under the same forced order the three tests pass, and the whole file passes without it
- [x] #4 No other check in the three tests is removed, loosened, skipped or given a longer allowance
- [x] #5 The pull request lists every other place in `Tests/UI/test_console_turn*.py` and `Tests/UI/test_change_review*.py` that queries a composed child of a widget right after finding the widget by a query
- [x] #6 The three reads of the revert confirmation that have the same shape (one in this file, two in `Tests/UI/test_change_review_screen.py`) wait for the text they read, each shown failing and then passing under a forced order
- [x] #7 The baseline-restored wait in the first mounted test treats a file that is absent while the restore rewrites it as not yet restored (the cause TASK-42137 recorded for the Review screen file), shown failing and then passing with the file absent while the restore runs
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read CI's log for the failed job and confirm the failing line and message.
2. Read how Textual 8.2.8 mounts a widget (`Widget._on_compose`, `App._register`) and how the transcript mounts the card, to name the state the test sees.
3. Build a forced order that needs no luck: hold the card's `compose` children until the test has made its query, and run the three tests in their current form under it.
4. Replace the immediate query at the three sites with a bounded wait for the button.
5. Run the three tests under the forced order again, then the whole file without it, repeated.
6. Survey the sibling test files for the same shape and list the findings.
7. Run `scripts/preflight.sh`, open a draft pull request into `dev`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change. No product code, no skip, no retry, no longer allowance. Verified on Windows 10, Python 3.12.10, Textual 8.2.8, branch `test/console-turn-undo-all-compose-wait` on dev `3fd4756b9f`, 2026-11-30 (UTC). Nothing here was run on Linux.

**Cause, as measured.** The plan's step 3 changed once the tests were traced.

- The test's own `await screen._sync_native_console_chat_ui()` normally mounts the card in the test's task and returns after the card's children are mounted. On that path there is no gap, and a hold on the card's children cannot be reached by the test's query.
- That call returns `False` without syncing when a Console sync is already running; a `console-sync` worker mounts the card later. Unforced, this happened in 1 of 15 local runs, in the test that failed in CI. Its call comes 12 to 158 ms after the Console's last mount-time sync ends; in the other two tests about 300 ms.
- The button is yielded inside `with Horizontal(...)`. The card's first step mounts the row; the row's first step, one loop pass later, mounts the button (2 passes after the card in 15 of 15 runs). A stand-in (one task mounts, another polls on a timer) found a directly yielded button 200 of 200 times, and missed a nested one 200 of 200 times when the poll's timer came due in the loop pass of the mount, 0 of 200 one pass later.

Which task mounted the card in the CI run is not known; its log does not say.

**Forced orders** (temporary pytest plugin, not committed; 5 repeats of each test):

| Forced order | Unchanged dev files | This branch |
| --- | --- | --- |
| A `console-sync` worker is started before the test's sync call; the header row's children are held until the test asks the card for the button | 15 of 15 fail, `NoMatches` for the button (CI's message) | 15 of 15 pass |
| The same, with all of the card's children held | 15 of 15 fail, same message | 15 of 15 pass |
| The worker only, nothing held (control) | 14 of 15 pass; 1 fails with the `FileNotFoundError` of AC 7 | 15 of 15 pass |
| Undo All test 1: the confirmation's box holds its children until the test asks the modal | 5 of 5 fail, `NoMatches` for `#change-revert-edited-warning` | 5 of 5 pass |
| Review screen, 2 tests: the same hold, and the preflight held until the test waits for the confirmation | 10 of 10 fail (5 `NoMatches` for the warning, 4 `IndexError` on `children[0]`, 1 `NoMatches` for the box itself) | 10 of 10 pass |
| Undo All test 1: the reverted file is absent from the start of the restore until the test has read it once | 5 of 5 fail, `FileNotFoundError` | 5 of 5 pass |

In every passing forced run the first query found nothing and a later one found the widget. Without the preflight hold, the Review screen tests failed 4 of 10 under the modal hold: in the other 6 `pilot.press("u")` itself was waiting for the modal, a path with no gap.

**Changes.**

- `Tests/UI/test_console_turn_undo_all.py`: `_wait_for_child` polls `query_one(selector, type)` with the file's own `_wait_for` and its default bound. The three Undo All button queries and the confirmation warning read use it. The baseline-restored wait uses `_reads` from the Review screen file.
- `Tests/UI/test_change_review_screen.py`: a wait for the confirmation's text before each of the two reads; the reads themselves are unchanged.
- `backlog/docs/lessons-testing-evidence.md`: one entry.

AC 6 and AC 7 were added after the survey and the control run found them; AC 7 is a different cause from the rest.

**Other runs.** The whole `Tests/UI/test_console_turn_undo_all.py`, no plugin, 5 times in one process: 80 of 80. The whole `Tests/UI/test_change_review_screen.py`, once: 60 of 61; `test_pruned_snapshots_render_pruned_by_retention` fails with `PermissionError: [WinError 5]` and fails 3 of 3 on the unchanged dev file too (local to this Windows machine, not touched here). Control: with the row held and no worker started, the test's own call mounted the card in 6 of 6 runs, the hold ran to its 20 s limit and the tests passed, so the held state is not reachable on that path. `scripts/preflight.sh`: 12 of 13 checks pass; "Canvas Mermaid generated assets" needs Python 3.12.11 and this machine has 3.12.10.

**Survey.** The pull request lists what was read. One different shape was seen and not changed: `_settled_card` in `Tests/UI/test_console_turn_file_card.py` returns when the first file row exists, and four tests then assert two rows. Not forced, not verified.

**Not verified.** Linux. The UI Fast Lane does not run for a test-only pull request into `dev`; the light job runs both changed files on Linux.
<!-- SECTION:NOTES:END -->
