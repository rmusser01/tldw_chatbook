---
id: TASK-48940
title: Two shared UI test waits fail unrelated PRs on a slow runner
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 05:45'
updated_date: '2026-12-25 05:55'
labels:
  - test
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two timing faults in shared UI tests failed the UI Fast Lanes of an unrelated PR (run 51692560698, one in each attempt). In one, a test that had passed errored in clean-up because the test fixture gave leftover threads only three seconds. In the other, a Library notes test read focus at its last line while the screen was still rebuilding. The app is right in both cases; the tests give up or look too early.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An app test whose leftover thread is slow but finishes passes its clean-up.
- [x] #2 An app test whose leftover thread outlasts the clean-up limit still fails.
- [x] #3 The app's own worker cancellation limit is unchanged.
- [x] #4 The Library notes trash test passes when a late Trash re-read rebuilds the screen after the import ends (the CI failure, line 146), and when the focus replay arrives after the busy notice (line 120). It still fails if focus never returns to the row.
- [x] #5 Both tests pass repeatedly on a loaded machine.
- [x] #6 The bootstrap-profile restore test reads its child's pytest summary whatever a plugin prints to stderr.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Record what the default executor still runs when the fixture joins it.
2. Trace focus through the notes test, and reproduce both CI failures on unmodified `dev`.
3. Give the fixture its own join limit; make the notes test wait for the state it asserts.
4. Repeat both tests under load, with a control for a thread that outlasts the limit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Tests only; no app code changed.

**Clean-up limit.** `retire_test_app_owners` joined the event loop's threads with the app's `WORKER_CANCELLATION_GRACE_SECONDS` (3 s), which the app documents as "not a physical thread join". The fixture now has its own `APP_OWNER_JOIN_SECONDS = 30.0`.

- Cause: a slow job, not a leak. A probe that sampled the executor's threads during the join caught `_save_console_rail_preferences`, the config write the test's own rail click starts. It ran for 1.06 s and ended 0.06 s into the join; the longest job in the other runs was 2.9 s. Every sampled join finished.
- Limit of the evidence: the CI log does not name its thread, so that it was this same write is inferred.
- With that write slowed by 5 s, unmodified `dev` gives the CI error word for word, and the fix passes. Slowed by 50 s, the fix still fails.

The cost: work that outlives an app by 3 to 30 s no longer fails a test by itself. The old limit did catch such work once (TASK-38462).

**Notes focus.** Focus does come back; the app is right. The test makes the same check at two lines, and CI failed at the second, the last line of the test (146). Line numbers here are from before this change.

- Line 146: when the import ends, the app's own tree reload re-reads the Trash. That rebuild parks focus on the grip until its replay. Starting that re-read during the test's last pause gives the CI failure at line 146 on unmodified `dev`. That this re-read is what CI hit is inferred; the wait covers any late Notes rebuild. With the fix the test passes under the same forcing, and the trace shows the app putting focus back on `restore-4` 1.1 s after it was parked.
- Line 120: the rebuild that paints the busy notice does the same, and if another rebuild is queued, `PostRecomposeCallback.recompose` leaves the replay to that one. Not the CI failure; forced locally.
- Both now wait for focus with `_until` on a settled screen (`notes_settled`), and time out if the replay never comes.
- The first version of this fix changed only line 120. The local review caught it from the line number in the CI traceback.

**Other early reads in the same test.** One local run failed at the click on "Recently deleted", before the button was mounted. That click and Next now use `click_settled`, and each key aimed at a focused control waits for `notes_settled`, as in `test_library_notes_trash_during_import.py`.

**Repeat runs.** Mac at load 47 to 150, scratch `HOME`, final code: the notes test 6 of 6 in two processes, plus once under each forcing; the Console rail test 11 of 11 in two processes, its whole file 12 of 12. CI's failure rate was never measured, so the forced runs are the evidence, not the counts. With the app fix this test guards undone (`_say_library_notes_trash_busy` owing no row), it still fails, with focus on `restore-0`.

**Found by this PR's CI.** `test_the_config_is_restored_even_when_an_earlier_teardown_step_raises` took the last line of its child's stdout plus stderr as pytest's summary. CI's pytest-asyncio prints a deprecation warning to stderr, so it read that instead. Editing the file's docstring put it in the smoke run. It now reads stdout only; with a line forced onto stderr it fails at CI's line before the change and passes after.

**Not covered.** Attempt 1 also failed `test_console_projection_reads_off_loop.py::test_a_successful_readiness_read_during_a_backoff_renders_at_once`. That is a different fault, outside this task.

Files: `Tests/conftest.py`, `Tests/UI/test_app_factory_cleanup.py`, `Tests/UI/test_library_notes_trash_x_under_import_keeps_its_row.py`, `Tests/test_bootstrap_profile_config_reset.py`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
