---
id: TASK-48721
title: >-
  Three UI lane tests fail on timing, and a busy lock freezes the Console status
  line
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 23:30'
updated_date: '2026-12-24 23:30'
labels:
  - console
  - library
  - flake
  - tests
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2026-12-24, PRs 3771 and 4364 failed the required UI fast lane on tests neither PR set out to change. A rerun of one shard takes about 40 minutes, and a failure restarts or evicts PRs in the merge queue.

The failures handled here:
- `test_library_character_repair.py::test_repair_continuation_reaches_every_candidate_and_restarts_after_mutation[size0]`: `assert 42 == 47`.
- `test_library_notes_folder_picker_lists_every_folder.py::test_moving_a_folder_into_a_collapsed_folder_shows_the_destinations_notes`: `ValueError: substring not found`.
- `test_console_received_intent_feedback.py::test_send_feedback_survives_preparation_and_provider_wait[send-button]`: "Streaming" was not painted within 5 s of the provider's reply.

The fourth failure of that day, `test_buddy_conversation_modal.py::test_cold_home_saved_buddy_bootstraps_only_after_explicit_open`, is TASK-48718.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the three failures has a stated cause, reproduced by a forced delay or a forced lock rather than by reruns
- [x] #2 The two Library tests pass when the late layout or late folder reload that broke them is forced, with every original assertion kept
- [x] #3 While another thread keeps meeting the Console with a busy config or storage lock, refused full syncs retry every 0.2 s, and the status line shows "Streaming" within the test's own 5 s
- [x] #4 A lasting refusal still backs off as TASK-38696 requires
- [x] #5 The folder picker test that failed once in this task's own local run waits for its rows to be painted, shown failing before and passing after under a forced late layout
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each failure with a scratch-only probe that delays one layout, one reload or one lock.
2. Tests 1 and 2: wait for the state the next step needs.
3. Test 3: fix the product. A refusal that only met a busy lock must not grow the full-sync replay backoff. Pin it with a test that holds the real locks.
4. Show each fix failing before and passing after under the same forced condition.
5. Review round 1: fix the folder picker test's paint race too, limit the busy-lock flag to the current full sync, and mark the native fallback's busy lock as well.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two of the three CI failures were test races and are fixed in the tests. The third was a product bug and is fixed in the Console. A fourth race, found in this task's own local run, is fixed too.

**1. Character repair, `assert 42 == 47`: test race.**
- On the small screen, a loaded page's status text wraps to a second line and moves the buttons down one row. `app.workers.wait_for_complete()` returns before that layout is applied, and `pilot.click` takes the button's top row before it settles. The click landed on the row above.
- In CI the Refresh click hit the disabled Next button, so page 3 (id 42) stayed. A second gap: a `Button.press()` can still be queued when the test finds no worker to wait for.
- The test now waits until the page is loaded and no widget owes a layout, and asserts that each click landed. No other assertion changed.

**2. Notes folder move, `substring not found`: test race.**
- After the move, the destination's folders and notes reload in two workers. The test waited only for the notes, then looked for the moved folder. It now waits for both. The order assertions are unchanged.

**3. "Streaming" not painted within 5 s: product bug.**
- A full Console sync paints the status line partway through, then checks its display again at the rail step. If another thread holds the config or storage lock at that instant, the sync is refused and replayed.
- Since 40dc6c053a those refusals share TASK-38696's backoff, so consecutive ones wait 0.2, 0.4, 0.8, 1.6, 3.2, then 5 s. While a replay is owed, the 0.2 s poll paints nothing. A send's own threads take these locks constantly, so "Waiting for reply" could stay for up to 5 s while the reply streamed.
- Fix: a refusal that met a busy lock restarts the count, so its replay waits the fixed 0.2 s. Refusals of any other kind back off as before. If a lasting refusal overlaps a busy lock, its backoff starts over from 0.2 s.

**4. Folder picker, `'Projects / Thesis' is not painted`: test race.**
- `test_move_note_picker_offers_nested_folders_on_a_fresh_visit_and_narrows_by_typing[settled]` failed once in this task's whole-file run (1 of 48 tests, load about 110), then passed alone on the base and on this branch.
- The picker mounts its rows and then updates the "5 folders" label. The label repaints in place, while the rows still wait for a layout. The test waited for the row widgets and the label, then read the rows' paint. It now waits for the paint of the rows it asserts.

**Evidence.** Each pair ran the old and the fixed code under the same scratch-only probe.

| Test | Forced condition | Old | Fixed |
|---|---|---|---|
| 1, `size0` | the dialog's layout applied 0.4 s late | failed: the click aimed at y=10 and the button was at y=11 | passed, both sizes, queued presses also delayed |
| 2 | the destination's folder reload 4 s late | failed with CI's `ValueError` | passed |
| 3, both routes | storage lock held at each rail step, reply released just after a paint | failed with CI's frames: "Sending", "Waiting for reply" | passed: "Streaming" 0.2-0.4 s after the release |
| 4, both parameters | any layout pass that places new rows held back 1 s | failed with the same message | passed |

- The old test 1 stopped at an earlier assertion than CI (`20 == 40`), because the probe also makes the first click miss. The mechanism is the same.
- New `test_a_busy_lock_never_grows_the_refusal_backoff[config_read|display_check]` holds the real locks. Old code: `[True, 0.4, 0.8, 1.6]`. Fixed: four fixed 0.2 s replays.
- What is inferred: no CI log records the lock itself. The CI timings fit (status painted 4.6 s after the provider call, then nothing for 5 s), and unforced local runs show the same refusals. In CI only the button route failed; the forced lock breaks both routes, so the route is not part of the cause.
- A first probe for test 4 delayed only the rows' own layout requests. It broke `pending-layout` but not `settled`, because a layout that was already queued placed the rows. Holding every layout pass broke both.
- Live check, scratch profile and a scripted local server: two sends by clicking Send showed Sending, Connecting tools, Waiting for reply and Streaming in order. Repeated after the review fixes: "Streaming" was on screen about 0.6 s after the first token.

**Review (local, Opus).** No critical finding, one important and four minor, all fixed: the folder picker race above; the busy-lock flag now covers only the current full sync; the native fallback marks a busy lock too, so the sentence in `console.md` is accurate; the new `display_check` test runs on a hand-held clock, so a stalled loop cannot age the display into a different refusal; this file is closed out.

A second round found nothing critical or important. Test 3 and the new backoff test were then run again, old and fixed, on the final code, with the same results. Known limit: a full sync that accepts a still-fresh display just after a read met a busy lock can count one lock as an ordinary refusal, which costs one 0.4 s wait instead of 0.2 s.

**Files.** `tldw_chatbook/UI/Console_Modules/config_sync.py`, `tldw_chatbook/UI/Console_Modules/console_spend_projection.py`, `Docs/Architecture/console.md`, `backlog/docs/lessons-testing-evidence.md`, and the three test files.
<!-- SECTION:NOTES:END -->
