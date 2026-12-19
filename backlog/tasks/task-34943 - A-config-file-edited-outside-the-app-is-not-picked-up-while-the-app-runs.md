---
id: TASK-34943
title: A config file edited outside the app is not picked up while the app runs
status: Done
assignee:
  - '@claude'
created_date: 2026-10-12 05:26
labels:
- config
- correctness
priority: medium
updated_date: 2026-12-17 19:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The app decides whether its cached settings are still current by looking at the config file's identity (which file it is, its type, mode, owner and link count) and never at its size or modification time. An edit that keeps the same file, which is what many editors do, is therefore never noticed: the old provider, model or key stays in effect until a restart or an in-app settings save. A second, separate check that does compare modification time and size is defeated by its own throttle: the first of two reads inside one throttle window uses up the window and the second answers from the cache. Both were verified on a scratch profile while investigating flaky tests for TASK-34789 (an in-place edit was served stale on four reads over five seconds; four reads 1.2 seconds apart after an edit each returned the old value). A third route was inferred and not run: on a filesystem that hands freed inode numbers back, two replace-by-rename saves in a row can leave the file with its old identity. The existing hot-reload tests patch the throttle to zero or to an hour, so they see none of this.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A config file edited in place outside the app is read again by the next settings read after the throttle window
- [x] #2 A config file replaced twice by rename, ending with the identity it had before, is read again
- [x] #3 The external-edit check answers the same for every read inside one throttle window
- [x] #4 A test runs each case at the production throttle value and fails before the fix
- [x] #5 Settings reads that find nothing changed do no more file I/O than today
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Group g20 (config-read correctness), 2026-12-11, base dev 647f3e6484. Fixed together with TASK-34700.

1. AC#1: the config file's settings-cache posture leaf also records `st_mtime_ns` and `st_size`, which the leaf `lstat` already returns (no extra I/O); update `_is_plain_owned_file`'s leaf length and the created-file stamp. A settings rebuild whose posture shows a file the CLI bootstrap stamp does not match forces the bootstrap re-read, so it cannot rebuild from the stale bootstrap cache. Check that an in-app save causes no phantom rebuild afterwards.
2. AC#2: the deterministic rename recipe (rename config aside keeping inode X0, write a new config, edit the aside in place with a size change, rename it back) is re-read.
3. AC#3: the same window-verdict mechanism as TASK-34700.
4. AC#4: new `Tests/test_config_external_edit_in_place.py`; every case runs in a subprocess at the production 1.0 s throttle through the `_run` harness, RED on dev first.
5. AC#5: count `os.stat`/`os.lstat` calls per warm `get_cli_setting` and per warm `load_settings` in a subprocess, on dev and on the fix; pin them equal.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-10-14 (review of PR #3101): this overlaps TASK-34700, which covers the throttle half (the warm-cache check consumes the 1 s window, so the bootstrap's own check inside it serves the stale cache; pinned by the strict xfail Tests/test_config_hot_reload.py::test_external_edit_is_picked_up_at_the_shipped_throttle). This task adds the identity-only cache check as a second cause. PR #3101 measured the effect on [web_security] allowed_hosts: an in-place save and a rename save were both still refused on five checks 1.2 s apart; clearing the caches (what a restart does) admitted the host. Fix the two together.
2026-11-28 (burn-down plan): group g20 (config-read correctness) fixes this task together with TASK-34700 and TASK-34100.43.

**g20 implementation, 2026-12-12 (branch fix/task-34100.43-config-read-correctness, base dev 647f3e6484). All five ACs done.**

- **AC#1.** `_config_file_posture`'s leaf for the config file now carries `st_mtime_ns` and `st_size` from the `lstat` it already made, so an in-place edit misses the settings warm hit. `_is_plain_owned_file` checks the 8-field leaf (the created-file stamp uses it unchanged). A rebuild of a plain owned file whose posture (mtime, size) no longer matches the bootstrap's `_CONFIG_FILE_STAMP` forces the bootstrap re-read, so it cannot rebuild from the stale bootstrap cache and stamp that with the new posture (shown by mutation: without it, settings read inside the bootstrap's window stayed `fixture` while `get_cli_setting` moved on). Anything but a plain file is left to the guarded checks as before: forcing on a symlink swap broke `test_failed_forced_settings_reload_preserves_pre_operation_cache`, which pins the warm view in that case. `test_an_in_app_save_is_not_read_back_as_an_external_edit` shows no phantom rebuild or re-read after the app's own save.
- **AC#2.** `test_a_file_renamed_back_with_its_old_identity_is_read_again`: rename the config aside (inode X0), write a new config (X1), edit the aside in place with a size change, rename it back (X0 again): both `load_settings` and `get_cli_setting` return the new content.
- **AC#3.** TASK-34700's window verdict (`_CONFIG_EDIT_VERDICT`): `test_the_edit_check_answers_the_same_for_a_whole_window` (three checks in one window, all True; dev: True, False, False).
- **AC#4.** New `Tests/test_config_external_edit_in_place.py`; every case runs in a subprocess at the production 1.0 s throttle through `Tests/Backup_Recovery`'s `_run` harness and edits the file straight to disk, never through the save path. Settings cases: in-place edit read settings-first, cli-first and inside the window, plus an atomic replace read inside the window (TASK-34100.5.3.2.7's route). RED on 647f3e6484: `.worktrees/setup-wizard-ux-qa/evidence/g20v6-red/03-external-edit-subprocess-cases-pre-fix.txt` and `04-all-new-config-cases-on-base-647f3e6484.txt` (`settings_stale: seen=['fixture', 'fixture']`, `renamed_back_stale`); green: `g20v6-green/02-external-edit-cases-branch.txt`. Mutation: dropping mtime/size from the posture turns 4 settings cases red.
- **AC#5.** `test_reads_that_find_nothing_changed_do_no_more_file_io` counts `os.stat`/`os.lstat` in a subprocess: per warm `load_settings` 16 (one `lstat` per component of the 16-component test path), per warm `get_cli_setting` 0 inside a window and 1 after it, identical on dev and the fix (`g20v6-red/03-...pre-fix.txt`, `g20v6-green/01-stat-counts-post-fix.txt`); the test pins them.
- **Live:** the in-place `[tools]` edit picked up by a running app is in TASK-34700's notes (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-external-edit/`). That flow does not separate the fix from dev 647f3e6484; see review r1 below.
- **Files:** `tldw_chatbook/config.py` (posture, rebuild), `Tests/test_config_external_edit_in_place.py`. Windows note (lessons-testing-evidence: ctime does not show a rewrite there): this stamp uses mtime and size, not ctime.

**Review round r1, 2026-12-12 (on de20c0e090). The in-window tests are stall-proof (F6, test-F4); the rebuild's forced re-read is narrowed for a broken file; the live pointer is qualified (live-F1). All ACs stay ticked.**

- **Rebuild change (with TASK-34700's F1 fix).** A settings rebuild forces the bootstrap re-read only when there is a warm bootstrap cache to bypass. A broken file's cold cache re-reads unforced, so it keeps TASK-34700's failed-parse short cut and is not parsed again on every `load_settings`. Mutation `reload = False` still turns exactly the two inside-the-window cases red (`settings_stale: seen=['fixture', 'fixture']`, `inside=True`).
- **Inside the window, proven (F6, test-F4).** At load 40 a stall over 1.0 s could let the bootstrap's own throttled check pass `settings_inside_the_window` and `atomic_replace_inside_the_window` silently, so they no longer guarded the rebuild's forced re-read. They now record `_CONFIG_EDIT_VERDICT` before the reads and assert it is the same object after; every throttled stat writes a new one. With the mutation and a simulated 1.1 s stall the case fails as `not_inside_the_window (inconclusive)` (it passed before); on the fix with the same stall it passes. The stat-count case (AC#5) measures inside a window proven the same way and retries a stalled attempt (TASK-34700's r1 note). Template placeholders are now bracketed, because `EDIT` also matched `_CONFIG_EDIT_VERDICT`.
- **Live (live-F1).** The re-run setup ▸ Tools flow is not a discriminating check on 647f3e6484, because the wizard's per-step draft save reloads config. This task's settings route is proven by the subprocess cases at the shipped throttle, as the brief says. The live in-place edit that separates branch from base (Settings ▸ Splash Screen duration: branch 3.25, base 7.0) goes through `get_cli_setting` and is in TASK-34700's r1 note.
- **Evidence classes (test-F1).** `test_reads_that_find_nothing_changed_do_no_more_file_io` and `test_an_in_app_save_is_not_read_back_as_an_external_edit` pass on dev as well. They are no-regression guards backed by mutation, not RED tests.
- **Files:** `tldw_chatbook/config.py`, `Tests/test_config_external_edit_in_place.py`.

**Review r2 finisher (2026-12-12).** Two TASK-34700 review r2 fixes reach this task's settings route. All ACs stay ticked; full detail is in TASK-34700's r2 note.
- **The rebuild's re-read no longer forces.** The settings rebuild's posture check (a content change the bootstrap's own throttled check may not have seen yet) now passes `external_edit` instead of `force_reload`. A broken save read first by `load_settings` therefore keeps the running config, as one read first by `get_cli_setting` does. Before, it emptied the cache, and `get_user_data_dir()` raised `RecoveryRequired`.
  - Pinned by `test_a_broken_save_while_running_keeps_the_running_config[settings]`. It is RED on 302f166b1d, and red under the mutation that forces the re-read again, which left every earlier case green (b27c63c954, 96f859583d).
- **The bootstrap stamps before it reads (8a55b7385e).** The stamp the posture check compares with is now taken before the bootstrap reads the file, as the posture itself always was. A save that lands during the read is therefore seen as a change in the next window.
- **AC#5 unchanged.** `stat_counts in_window=0 first_after_window=1 warm_settings=16 components=16`.
**Code review (2026-12-13).** The settings route takes the same code-review fixes as TASK-34700; its Code review note has the detail. All ACs stay ticked.
- The rebuild's `external_edit` re-read refuses an edit that moves the profile's data until next launch (6228e53fb2), and takes an edit only once the file holds still (39f2214d62).
- Both are pinned with `load_settings` as the first reader: `test_a_broken_save_while_running_keeps_the_running_config[settings-*]`.
- The settings rebuild retries an unsettled file on its next `load_settings`, because it does not consult the window's verdict.
- AC#5 is unchanged. The re-read adds one stat; a warm `load_settings` still does one `lstat` per path component.
**Queue eviction (2026-12-17, rebased onto dev 0416b4abdb).** UI Fast Lane (4) failed twice on `Tests/UI/test_settings_saved_lists_follow_file.py::test_config_reload_reads_an_in_place_edit_into_the_saved_lists[*]` (run 49805262631): with the republish stubbed off, it expected the saved lists to stay stale after an in-place edit, which is the identity-only blindness AC#1 removes. Its last assertion now expects the edited list (`["None", "m-five"]`); the hedged reload line is still asserted. Red on dev 0416b4abdb with the new assertion (`['None', 'm-one', 'm-four'] == ['None', 'm-five']`), green on the branch (both sites).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
