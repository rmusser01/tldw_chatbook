---
id: TASK-43700
title: >-
  Backup: an unsaved draft fails Backup as 'could not pause background work in
  time' instead of asking to save or discard
status: Done
assignee: []
created_date: '2026-11-30 13:24'
labels:
  - backup
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found live during TASK-33621.110.1 review (2026-11-29), and present on dev. A Backup or Restore started while the Console composer holds any text, including text dictation just inserted, never asks the user to save or discard it. It waits out the whole pause deadline and then fails with the generic "The application could not pause background work in time. Review the recovery status, let active work finish, then retry." The user is told nothing about the draft, so the obvious retry fails the same way.

The refusal is computed and then dropped: `settle_producers` raises `needs_user_save_discard` (`Backup_Recovery/runtime_maintenance.py` ~311/583), and `monitor_app` stores it in `app._backup_maintenance_error` (~755-759), but no production code reads that attribute. The capturer's own admission wait times out instead, `issue_code` maps that to `admission_timeout` (`recovery_service.py` ~413) and the view shows its copy (~196). The recovery-restart path already pre-checks and says "Save or discard unsaved work..." (`app_lifecycle.py` ~126-128); Backup and Restore have no equivalent.

The same unread attribute carries one more actionable refusal once TASK-33621.110.1 lands: `speech_model_in_use`, whose holder-named reason is in `resident_speech_models.refusal` (e.g. "A meeting is still transcribing; run Backup after it ends.").

The monitor records that reason next to the code, in `app._backup_maintenance_detail`.

One caveat for that reader: when a hands-free voice child is never confirmed gone, its parent keeps the model lease for the life of the process, and the holder keeps reporting "Hands-free voice is running; run Backup after it ends." even though hands-free has ended. Do not show that text in that state; it needs its own copy (restart Chatbook to release the model).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Backup or Restore started with unsaved editor content names the unsaved work and asks the user to save or discard it, without first waiting out the pause deadline
- [x] #2 With the draft saved or cleared, the same Backup completes and verifies
- [x] #3 A genuine background-work timeout keeps today's "could not pause background work in time" copy
- [x] #4 A Backup refused because a resident speech model is in use shows that holder's reason instead of the timeout copy, except for a hands-free child that was never confirmed gone, which gets its own restart copy rather than "Hands-free voice is running"
- [x] #5 A test drives a real Console composer draft through Backup and asserts the save-or-discard outcome
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that the monitor's refusal is stored and never read, and that the capturer then waits out its 60 s admission and reports `admission_timeout`.
2. Let the in-process monitor hand an actionable refusal (`needs_user_save_discard`, `speech_model_in_use`) to a waiting capture: a small process-local registry the capture registers its cancel event in, so the wait ends at once and is reported as that refusal rather than a timeout. Any other refusal still waits out the deadline and keeps the timeout copy.
3. Carry a plain reason with the refusal: name the unsaved editors (their app-owned labels) or the speech-model holder's reason; give the two codes their own issue copy and show the reason under the status line on the Backup screen. Name the unsaved work in the recovery-restart pre-check too.
4. Give a hands-free voice child never confirmed gone its own restart copy instead of "Hands-free voice is running".
5. Tests: registry and real-admission child tests, the stranded hands-free holder, and an end-to-end test that drives a real Console composer draft through a real Backup (refused, named, then succeeds once cleared). Show it failing on origin/dev code.
6. Update Docs/Backup-and-Recovery.md for the new messages.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause (confirmed on dev 82280a724f).** The monitor's refusal was stored on the app and never read. The capture kept waiting out its own 60 s admission, the app kept its producers closed meanwhile, and the screen showed the `admission_timeout` copy. The new end-to-end test on dev code: both cases failed `admission_timeout` after a 60.0-60.1 s wait.

**Fix.**
- New `Backup_Recovery/pause_refusals.py`, a process-local registry. `capture_service.capture` registers its admission wait (`refusable_pause(cancel)`). When `monitor_app` refuses with `needs_user_save_discard` or `speech_model_in_use`, it calls `refuse_pause`, which records the refusal and sets that wait's cancel event. The wait then leaves as `RecoveryRequired(code)` carrying `.detail`, not as a cancel or a timeout. A user's own cancel, a timeout with no refusal, and every other refusal (for example `runtime_work_not_settled`) pass through unchanged, so a genuine timeout keeps today's copy.
- `monitor_app` imports `pause_refusals` only in its refusal branch (burn-down rebase onto dev 4b2bd65944, 2026-12-17). The monitor starts before `_ui_ready`, and with the import at its top `test_ui_ready_module_census_stays_at_the_pinned_size` failed at 1043 against dev's 1042/1042, naming `pause_refusals`; with the import moved it is 1042/1042 again.
- `settle_producers` now raises the unsaved refusal with a detail naming the editors by their app-owned labels ("Unsaved work: Console drafts and attachments, Console composer."). Only save-or-discard reasons (both spellings, `needs-user-save-discard` and `needs_user_save_discard`) count as unsaved work. An owner whose state is unknown, or an unqualified RAG source, is named separately ("Could not check for unsaved work in: Console."), since there may be nothing to save. The two labels for one Console draft come from different owners (the session store and the mounted composer) and can differ, so both stay.
- `recovery_service` maps both codes to their own issue copy and keeps the detail as `result["pause_refusal"]`. The Backup screen's status line shows it above the issue.
- The recovery-restart pre-check (Replace restore and later rollback) names the unsaved work too. When it found only owners it could not check, it asks the user to check them, not to save or discard (`recovery_restart_notice`). That notify passes `markup=False`; the `app_lifecycle.py` change is line-neutral.
- `ConsoleVoiceProcess`: when teardown ends without confirming the child gone, the kept lease now reports `HANDS_FREE_SPEECH_MODEL_STRANDED` ("Hands-free voice ended, but its voice process was not confirmed stopped. Restart Chatbook, then run Backup.") instead of "Hands-free voice is running". The copy and the `speech_model_in_use` issue line are short enough to fit the 5-line status box at 80x24.
- The `needs_user_save_discard` issue copy is "Chatbook cannot pause while work may be unsaved. Save or discard it, or close any open dialog, then try again." With its code it takes 2 lines of the status box's 76 columns, so a draft plus an unchecked owner still fits the 5 lines. The longer copy took 3 lines and clipped that case. A detail longer than 2 lines (many owners at once) can still push the code line out.
- Docs/Backup-and-Recovery.md describes the named refusals. `Docs/User_Guide/lab.md` (speech models) and `Docs/User_Guide/settings.md` (Settings unsaved edits) quote the new status instead of the timeout copy or a bare **Failed: capturing** (review r1, 2026-12-17).

**Scope notes.**
- Isolated restore never pauses the bound app, so it cannot meet this refusal.
- The registry is process-local: a Backup run from the CLI while the TUI is open still waits out the deadline.
- A hands-free lease whose `close()` failed (child confirmed gone) still reports "running". That is unchanged and out of this task's scope.
- A retry within about 1 s of a refusal still waits the full 60 s: `monitor_app`'s `refused` latch resets only when a poll sees no pending request. Not fixed here (review item, 2026-12-11).

**Tests.**
- `Tests/Backup_Recovery/test_backup_pause_refusal_names_work.py` runs the real app from the installed wheel, as `test_first_note_backup.py` does, with a real Console composer, Backup screen and recovery service.
  - `[draft]` (at 80x24): types a draft. Backup is refused as `needs_user_save_discard` within about 1 s; the detail is exactly "Unsaved work: Console drafts and attachments, Console composer." and the status says save or discard; the `(needs_user_save_discard)` line is in the exported screenshot. The app's pause is gone within 10 s. The draft is intact, and the recovery-restart pre-check names the work. After Ctrl+U the same Backup succeeds with `archive_verified`.
  - `[speech]` (at 80x24): the meeting holder's reason is shown, then a stranded hands-free child shows the restart copy. Both times the issue line `(speech_model_in_use)` is in the exported screenshot, so the status box clips nothing. The screenshot is taken after a `pilot.pause()`: without it, it showed the layout from before the poll's update (a one-row box).
  - Both cases fail on dev code and pass with the fix.
  - A Partial review keeps Create disabled. The review helper now stops waiting as soon as a review is Partial and fails with the blocking rows, the inventory issues and the classification rows, instead of waiting out 180 s and printing only "To create a Partial backup…" (review r1, 2026-12-17). On the rebased head the `[speech]` case's second review came back Partial once in 5 full-file runs at load ~80-145 (it passed when rerun alone), and that run's log could not say why. With the new helper the file passed twice more (`-n 4`). Negative control: with `inventory.BLOCKING` temporarily widened to `included`, the `[draft]` case failed 42 s into its call, naming 12 of 133 blocking rows, `['dependency_unavailable', 'included']` and "Archive classification: Partial — acknowledgement required to Create".
- `Tests/Backup_Recovery/test_pause_refusals.py`: registry rules, plus a real `Admission` wait in a child process for each refusal kind, a genuine timeout and a user cancel. The reasons test pins the unsaved/unchecked split and the recovery-restart notice for saveable-only, unchecked-only, mixed and unlabelled input.
- `Tests/Audio/test_voice_child_stranded_speech_model.py`: the stranded hands-free holder, plus a precedence pin (a cleared lease reports nothing, whatever the stranded flag says).
- `Tests/UI/test_backup_pause_refusal_status_fits.py`: the Backup screen at 80x24 with a real recovery service, for a plain draft, a draft plus an unchecked owner, and the stranded hands-free copy. Each checks the code line is in the exported screenshot. With the old unsaved-work copy the draft-plus-unchecked case failed (the box was 5 rows and the code line was cut off); the other two passed. It is in the UI PR gate census (`scripts/ui_pr_gate_census.txt`), so the PR UI lane runs it.

**Other checks (Windows, 2026-12-11).**
- 593 of 615 related module tests passed. The 22 that failed also fail on unchanged dev code here: Windows `signal.SIGKILL`, a shared private-profile `home\data` folder, and an xdist worker crash in `test_recovery_service`.
- `Tests/UI/test_backup_restore_screen.py`: 9 nodes fail identically on dev code (`credential_format_unreadable`, rollback kind).
- `test_rag_definition_settlement.py` stubs `unsaved_editors()` with plain strings, so `unsaved_work_detail` skips anything without a text label. 450 passed in the final rerun of the registry, RAG settlement, unsaved-editor, stranded-holder and size-ratchet tests.
- After the review fixes (2026-12-12): 268 of 269 passed in the registry, stranded and managed speech-model, RAG settlement, runtime-maintenance and size-ratchet files. The one failure was the copy pin for the shortened speech-model copy; after updating it, 13 of 13 registry tests passed. The end-to-end test passed both cases (513 s) against a wheel built outside the fixture, because the fixture's own build overran the test's 1200 s timeout on a loaded machine. That wheel was built from a copy of the working tree taken at 00:10 on 2026-12-12. No product file changed between that copy and commit ee53b2c3d5, so its product code is ee53b2c3d5's; the installed `runtime_maintenance.py` held the new "Could not check for unsaved work" text. The installed tree was deleted afterwards, so there is no hash. It does not cover the pass-2 changes below.
- Pass-2 review fixes (2026-12-12): shorter unsaved-work copy, the unchecked-only recovery-restart notice, and the draft case at 80x24. 249 of 249 passed in the new 80x24 screen test, the registry, stranded speech-model, RAG settlement, runtime-maintenance and size-ratchet files. The end-to-end test was not run on this head: the fixture's wheel build overran its timeout again. It runs for the final head in CI's Dev smoke (Linux, through `native_package`) after the push.
- The size ratchet and the ruff gate pass.
- Preflight fails only the Canvas Mermaid check, which is expected on Windows.
<!-- SECTION:NOTES:END -->
