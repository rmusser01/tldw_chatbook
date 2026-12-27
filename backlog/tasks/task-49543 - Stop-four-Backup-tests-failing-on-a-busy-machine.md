---
id: TASK-49543
title: Stop four Backup tests failing on a busy machine
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 02:15'
labels:
  - tests
  - flake
  - backup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four tests of the Backup & Restore screen fail now and then on a busy machine, on `dev` as well as on every branch. Each one reads a result before it is there, because the screen does that work on a worker thread. At least four sessions have spent time comparing these failures with `dev`.

In `Tests/UI/test_backup_restore_screen.py`:
- `test_replacement_omissions_require_explicit_review_after_untouched_abort` (seven cases)
- `test_later_rollback_reviews_native_plan_then_preserves_new_safety_copy`
- `test_actual_archive_inspection_survives_navigation`

In `Tests/ProductionApp/test_backup_restore_composition.py`, which the nightly runs:
- `test_mounted_isolated_restore_uses_reviewed_local_destination_slots`

A fifth test failed this PR's own CI on 2026-12-27: `test_later_credential_omissions_remain_visible_during_keyboard_review`, in the screen test file. It reads a position before Textual has scrolled.

CI also runs `Tests/ProductionApp/test_console_radio_portraits.py` for this change, because that file imports a script from the composition test. It has not been able to pass on `dev` since PR 4035 was merged on 2026-12-10, so this PR cannot turn green until it is repaired.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the start delayed, all nine cases that press Start fail before the change and pass after it
- [x] #2 All nine cases also pass when the operation starts on time but the screen is told about it late
- [x] #3 With the archive summary slowed down by 8 seconds, the archive inspection test fails before the change and passes after it
- [x] #4 With a pending record that stays empty for 0.3 seconds, the isolated restore test fails before the change and passes after it
- [x] #5 Ten repeats of the ten cases of the first four tests pass without a delay
- [x] #6 No assertion is removed or loosened, and the tests still fail when the product misbehaves
- [x] #7 It is measured how long the whole screen test file takes, so the owner can decide whether a CI job should run it
- [x] #8 The radio portraits test passes, also when dialogs open late and every screen builds its widgets one second late
- [x] #9 A failure inside the radio portraits script shows its error, not only a time limit
- [x] #10 In the screen tests changed here, a second Enter on a button that has just refused a press is not lost, and what the app does on a key press or a changed input (the refusal, a new operation, a preview, a moved focus, a ticked box, leaving the screen, a cleared acknowledgement) is checked only once it shows
- [x] #11 With the scroll to a newly focused box 0.3 seconds late, the later credential review test fails before the change and passes after it, and it still fails when the app never scrolls
- [x] #12 With every key press taking effect 0.3 seconds late, the later rollback and later credential review tests fail before the change and pass after it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Delay each start from a scratch pytest plugin, record which thread makes the call, and see which cases fail and where.
2. Wait for the started operation at the places that read too early.
3. Repeat with the delay on both sides of the start, then without a delay, then with the product broken on purpose.
4. Do the same for the archive inspection and isolated restore tests, which the user added to this task.
5. Time the whole screen test file.
6. Trace the radio portraits test, find every place where it stops, and repair the test only.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Only tests changed; the product code did not.

**What changed**
- **Reading the operation too early.** Both Starts in the omissions test, and the Start in the later rollback test, now wait up to 15 s for the new operation before reading it. PR 4078 already had this fix as two commits. They are cherry-picked here unchanged, so either PR can land first without a conflict. The isolated restore test had the same race and now waits within its existing 35 s limit.
- **Credential review not shown yet (omissions test).** The worker also tells the screen which restore it started, and the credential review appears only after that. When this came later than the end of the restore, the test failed at `assert len(boxes) == 1` with `0 == 1`, also with PR 4078's fix. The test now waits up to 10 s for the review.
- **Half-written record (isolated restore test).** The test polled `service.status()`, which reads the pending records on disk. The restore writes a record in place, on purpose: an incomplete one blocks the next start. In 1 of 18 runs the poll met an empty record and failed with `JSONDecodeError`. The test now polls `service.current()`, as the screen does, and reads `status()` once at the end. If the start is refused, it fails at once and prints the screen's reason.
- **Slow first summary (archive inspection test).** The test looked for the archive summary 100 times, 10 ms apart. The first summary in a process imports about 100 modules on its worker thread, which took 2 s at load 36 and 7 to 12 s at load 70 to 108 (ten processes). The test now looks up to 3000 times. In this test the screen cannot lose the summary: it already counts as mounted when that thread starts.
- **Position read before the scroll (later credential review test).** Textual scrolls a newly focused box into view in a later callback, but the test read the box's position after a single pause. PR 4078 already had this fix too, and its commit is cherry-picked here unchanged. The test now waits up to 5 s until the box is fully visible and then makes the same check.

**Two more gaps in the screen tests, found in review.** Neither has made a normal run fail; both are closed now in the tests changed here. They also concern one more test, `test_actual_recovery_copy_requires_confirmation_and_displays_tombstone`.
- **Second Enter ignored (later rollback, and deleting a recovery copy).** Both tests press the same button twice, and the first press must be refused. Textual ignores Enter for 0.2 s after a press. In a small test app the second Enter came 69 to 122 ms after the first and was lost in 12 of 12 tries. Both tests now wait until the button takes Enter again.
- **Result read right after a key press or a changed input.** The abort and the deletion start straight from the button handler, on the UI thread, so no worker thread can lag behind. But on a busy machine the key press itself can return before the app has acted on it. The tests now wait for the new operation, for the deletion's preview, for the screen to close after Escape (archive inspection test), for the acknowledgement to be cleared after an input has changed (omissions test), and for the focus after Tab and the tick after Space (later credential review test). The refused first press had the same problem: "nothing has started" could hold only because the app had not acted yet, and then an app that no longer refuses the press would go unnoticed. Both tests with two presses now wait for the refusal message first. In the later rollback test, the Enter that selects the recovery copy could even land on the button focused next. The test now waits until the copy is selected.

**Radio portraits test**
- **Key press on the wrong button.** When a portrait action ends, the app gives the focus back to that action's button after the next refresh. The test had already moved on to Apply, so its Enter started Regenerate again, and the open dialog then blocked the end of the test. The test now lets the screen refresh twice before it focuses a button. Then it waits until an action has started and checks that it is the right one, so a slow or misdirected key press can no longer pass unnoticed.
- **Fake sound device in the wrong module.** Since 2026-12-10 the app creates `StreamingPcmSink` in `TTS/audio_output_runs.py`. The helper still replaced the name in `tts_events`, so the fake received no sound and the sample check failed. The helper now replaces it in the new place and first asserts that the module still holds the real class.
- **Dialog used before its widgets exist.** A new screen is on the stack a moment before its widgets. One of 8 runs at load 40 hung between the two Applies. Repeating those steps showed why, in 1 of 21 rounds: the test found no confirm button (`NoMatches`), and the unanswered dialog then blocked the end of the test. The test now waits until each screen it opens is mounted.
- **Chat started while the Console was still opening.** The app then loads the portrait, drops it because the screen is not mounted yet, and never loads it again. The same wait covers this. In the same window, the test's press on the Character section, meant to open it, could leave it closed, because the app also opens it by itself. The test now uses the shared helper `open_rail_section`.
- **Hidden errors.** Leaving `run_test()` waits for an open dialog, so most of these failures showed only as a time limit. The script now prints the error and ends at once.

The wrong button and the lost portrait come from small bugs in the app, which are not fixed here:
- After a portrait action, the focus jumps back to its button even when the user has moved on to a text field. The next key goes to the button.
- The Console can lose a character's portrait for good when the first load is dropped, fails or is cancelled (`_refresh_avatar_request` in `UI/Console_Modules/character.py`).

**What did not need a change**
- The archive inspection test, where it reads `service.current()` for an operation id. It does so only after the operation has reported in.
- The other tests that press one of these Start buttons. Each waits for the worker to end or for the new operation.
- The key presses in the omissions test. After each Enter its helper waits twice for all queued messages. With Textual's idle wait removed completely, it passed in seven of seven runs. Only a key press that is itself held back for 0.3 s stops it, at its first step, before and after the change.

**Evidence** (Mac at load 11 to 108; for the screen test file, "after" is the final version, except for the ten repeats and the runs with the app broken on purpose, which are from before the two gaps found in review were closed)

| Check | Before | After |
| --- | --- | --- |
| Start 1 s late, 8 screen cases | 8 failed | 8 passed |
| Start 5 s late, isolated restore | failed | passed |
| Screen told 6 s late, 9 cases | omissions test failed (`none`; with only PR 4078's two commits for the Starts `none` and `source`) | 9 passed |
| Summary 8 s slower, archive inspection | failed | passed |
| Pending record empty for 0.3 s, isolated restore | failed | passed |
| Button effect lasts 2 s instead of 0.2 s, later rollback and deletion | failed | passed |
| First press on Delete held back for 3 s and never refused, as in an app that no longer asks | passed, so it went unnoticed | failed, as it should |
| Scroll to a focused box 0.3 s late, later credential review | failed, with the same error as in CI | passed, also at 2 s |
| Every key press takes effect 0.3 s late, later rollback and later credential review | failed | passed, also at 1 s |
| Ten repeats without a delay, the ten cases of the first four tests | | 100 of 100 passed |
| Whole screen test file, 25 tests | | 6 of 6 runs passed, one of them on throttled cores |
| Radio portraits test | failed in CI and in 5 of 5 local runs | 7 of 7 passed, and 2 of 2 in CI |
| Dialogs pushed 0.5 s late, and every screen builds its widgets 1 s late, radio portraits | failed | passed |
| Pauses that never wait for an idle process, radio portraits | failed | passed |
| Steps between the two Applies repeated in one app session, radio portraits | failed in 1 of 21 rounds | 12 of 12 passed |

For the last three rows, "before" is the test with its other problems already repaired. Putting back only the old key press or only the old fake makes the test fail again. With only the old press on the Character section it still passed, once.

With the product broken on purpose in nine ways (for example: the restore never starts, starts as another kind, or ends without validation; the review or the summary never shows), the tests failed each time.

**How long the whole screen test file takes:** 54 to 60 s in CI (two runs). On the Mac 55 to 68 s at load 14 to 17, 94 to 111 s at load 25 to 40 (50 to 54 s of CPU time), and 151 to 205 s at load 55 to 70. A `dev` PR runs it when it changes this test file or, in some cases, a test helper it imports, but not when it changes the Backup screen or the recovery code. No nightly runs it at the moment: Nightly Deep would, but it is switched off (last run 2026-09-27). The comprehensive workflow `test.yml` (releases and manual runs) runs all of `Tests/UI`, this file included, and stops a shard at its first failure.

**Still unreliable, not changed here:** The author of PR 4078 saw the later rollback test fail once at a load above 100, probably inside its 40 s wait for the rollback (the output was not kept). Ten repeats here at load 38 to 108 did not show it, so that limit is unchanged.

With Textual's idle wait removed completely, four other tests of the file can fail: those for a password mismatch, an invalid file name, the narrow lists and the retention review. They check a result right after a press or a pause. They passed in every run that kept the wait.

The `reinspect` case of the omissions test does not wait for the result of its second inspection. If the screen closes while it is still filling in that result, the app ends with `NoMatches`. That is a bug in the app, and PR 4465 changes the check that lets it through. It showed up in a run where Textual's wait for an idle app always ended after 20 ms.
<!-- SECTION:NOTES:END -->
