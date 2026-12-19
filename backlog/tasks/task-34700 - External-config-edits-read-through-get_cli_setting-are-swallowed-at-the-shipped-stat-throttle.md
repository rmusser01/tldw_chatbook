---
id: TASK-34700
title: >-
  External config edits read through get_cli_setting are swallowed at the
  shipped stat throttle
status: Done
assignee:
  - '@claude'
created_date: '2026-10-10 10:15'
labels:
  - config
  - bug
dependencies: []
priority: medium
updated_date: '2026-12-17 22:08'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Why: TASK-26038 promised that an external edit to the config file is picked up on the next read after the 1 s stat throttle. At the shipped throttle it never is when read through get_cli_setting / load_cli_config_and_ensure_existence. The warm path (_warm_config_cache_hit, TASK-32804.1) calls the throttled _external_edit_detected first; when it sees the edit it returns True and restarts the throttle window, so the guarded bootstrap's own check a moment later is inside the window, returns False, and serves the stale cache. _CONFIG_FILE_STAMP is never refreshed, so every later window repeats this and the edit stays invisible until something forces a reload. Tests/test_config_hot_reload.py zeroes the throttle, which hides it (two stats both run).

Evidence (found in the PR #3059 / TASK-33620.15.1 pre-merge review, verified 2026-10-10 on fix/task-33620.15.1-run-start-off-ui): Tests/test_config_hot_reload.py::test_external_edit_is_picked_up_at_the_shipped_throttle, an isolated-profile subprocess (TLDW_CONFIG_PATH bound under tmp_path), edits users_name and reads after each of two 1.1 s windows; observed 'seen=[fixture, fixture] stamp_updated=False'. The same script with the throttle set to 0.0 passes. The test is checked in as an xfail(strict=True) pin naming this task.

Impact: the Console context-policy cadence work stacked on TASK-33620.15.1 refreshes on config generation changes, so it depends on external edits being detected; until this is fixed an externally edited [console] setting never reaches it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At the shipped 1.0 s throttle, the first get_cli_setting read after the throttle window following an external edit returns the edited value
- [x] #2 After an external edit has been read, the recorded config stamp matches the file, so the same edit is not re-detected (and re-read) in every later window
- [x] #3 A warm read with no external edit still serves the cache without the locked bootstrap and stats the file at most once per throttle window
- [x] #4 test_external_edit_is_picked_up_at_the_shipped_throttle passes with its xfail marker removed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Group g20 (config-read correctness), 2026-12-11, base dev 647f3e6484. Fixed together with TASK-34943.

1. AC#1/#2: keep the throttle window's verdict inside config.py instead of answering True once. `_external_edit_detected` records what its one stat per window found, tied to the stamp it compared against; every caller inside that window (the warm hit, the guarded bootstrap's own check, `config_read_would_wait`, `console_context_policy`'s and `console_spend_projection`'s `_warm_config_cache_hit()` probes) gets the same answer, so the bootstrap's forced re-read runs and re-stamps `_CONFIG_FILE_STAMP`, which retires the verdict. No call-site changes; `config_read_would_wait()`'s return contract is kept (#4070 depends on it).
2. AC#3: no new stat and no lock on a warm hit without an edit. Re-run `test_throttle_suppresses_the_stat_within_the_window` and `test_cache_hit_read_takes_no_file_lock` on the fix.
3. AC#4: remove the strict xfail and the `ExternalEditSwallowed` scaffolding from `Tests/test_config_hot_reload.py`; `test_self_write_is_not_a_phantom_external_edit_across_throttle` stays green. New subprocess cases at the shipped 1.0 s throttle (in TASK-34943's new file) also show that a probe inside the window no longer swallows the edit, and that the stamp matches the file after the read.
4. Live: with the app running, edit a `[tools]` gate in place (same inode), wait 2 s or more, re-run setup's Tools step: the row shows the edited state.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Setup-wizard evidence, from TASK-34100.45 (closed as a duplicate of this task, 2026-11-28).** Found in TASK-34100.13's review (finding V2, 2026-10-27). config.toml was edited outside the running app, and the first-run wizard, opened 13 s later, still showed the old value. Only the wizard's own first save reloaded the file. Evidence (setup-wizard-ux-qa): `.worktrees/setup-wizard-ux-qa/evidence/g13v5-vr-a120/config-08-external-gate-edit.toml`, `41-rerun-tools.txt` and the app log at 18:22-18:23. TASK-34100.45 read the same cause as this task: the warm hit (`_warm_config_cache_hit`, config.py:4617/:4645) uses up the throttled `_external_edit_detected()`, and the bootstrap's own check (:5023) falls in the same 1 s window and returns the cached config. TASK-34100.13 only stopped the setup steps from writing a stale value back; the stale read itself is this task's.

In the 2026-11-28 burn-down plan, group g20 (config-read correctness) fixes this task together with TASK-34943 and TASK-34100.43.
**g20 implementation, 2026-12-12 (branch fix/task-34100.43-config-read-correctness, base dev 647f3e6484; fixed with TASK-34943). All four ACs done.**

- **Approach.** `_external_edit_detected` keeps its window's verdict: the one stat per window records `(stamp compared, differed)` in `_CONFIG_EDIT_VERDICT` before the window opens, and every call inside the window returns that verdict while `_CONFIG_FILE_STAMP` is still the same object. So the warm hit, the guarded bootstrap's own check, `config_read_would_wait()` and the Console probes (`console_context_policy`, `console_spend_projection`) all get one answer; the bootstrap's forced re-read runs and its new stamp retires the verdict (AC#1, AC#2). The fix is inside config.py only; no call site changed, and `config_read_would_wait()`'s return contract is unchanged (#4070). `_CONFIG_EDIT_VERDICT` joins `Backup_Recovery/config_participants._STATE_NAMES`, beside the stamp and window time it belongs to.
- **A failure path this made reachable.** With external edits re-read, a mid-edit break (invalid TOML saved while the app runs) reached TASK-26036's failure branch: the first read served the last good config, emptied the cache, and every later read served built-in defaults (`users_name` became `default_user`) while re-parsing and logging a traceback each time. On dev the break was simply never seen. A new `_CONFIG_LAST_GOOD` (path, config), set on every good load and write-path install, is what a failed read now serves when there is no cache to retain. The designed broken state is otherwise kept: config stays cold (TASK-36511; review r1 below stopped the parse on every read), `_CONFIG_CACHE_INSTALLS` does not move (TASK-38949), `get_config_load_failure()` stays set until a good load. A first attempt that re-installed the cache broke `test_only_a_successful_config_load_counts_as_a_cache_install` and `test_a_finite_checked_reader_leaves_a_core_push_release_window` and was dropped. Pinned by `test_a_mid_edit_break_keeps_the_last_good_config_until_it_is_repaired`; lesson added to `backlog/docs/lessons-testing-evidence.md`.
- **Tests.** The strict xfail and the `ExternalEditSwallowed` scaffolding are gone from `Tests/test_config_hot_reload.py`; `test_external_edit_is_picked_up_at_the_shipped_throttle` passes (AC#4). New `Tests/test_config_external_edit_in_place.py`, every case a subprocess at the shipped 1.0 s throttle through the `_run` isolated-profile harness, editing the file straight to disk: the first read after the window returns the edit, the stamp then matches the file, a second read in the same window and a read in the next window keep the same installed config (AC#1, AC#2); `config_read_would_wait()` and `_warm_config_cache_hit()` asked first no longer swallow the edit; `_external_edit_detected` answers True three times in one window.
- **AC#3.** No stat or lock added to a warm read. `test_throttle_suppresses_the_stat_within_the_window`, `test_cache_hit_read_takes_no_file_lock` and `test_self_write_is_not_a_phantom_external_edit_across_throttle` pass on the fix (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-green/03-task-34700-named-pins.txt`). `test_reads_that_find_nothing_changed_do_no_more_file_io` counts `os.stat`/`os.lstat` per warm read in a subprocess: 0 for 20 reads inside a window and 1 for the first read after it, on dev and on the fix (`g20v6-red/03-...pre-fix.txt`, `g20v6-green/01-stat-counts-post-fix.txt`).
- **RED proof.** `.worktrees/setup-wizard-ux-qa/evidence/g20v6-red/03-external-edit-subprocess-cases-pre-fix.txt` and `04-all-new-config-cases-on-base-647f3e6484.txt`: `edit_swallowed: first='fixture' ... stamp_matches=False`, `probe_swallowed_the_edit`, `verdict_used_up: verdicts=[True, False, False]`. Mutations: returning False inside the window (the old behaviour) turns 6 cases red including the old xfail test; a verdict not tied to its stamp turns `re_read_inside_the_window` red.
- **Live.** `.worktrees/setup-wizard-ux-qa/evidence/g20v6-external-edit/`: app running on an isolated profile; Settings ▸ Diagnostics ▸ Run Setup Wizard ▸ Full ▸ Tools showed List directory off (01); setup exited at that step; `[tools] list_directory_enabled = true` added with Python `open(p, "r+")`, same inode 4242391683 (02); after 3 s, re-run setup ▸ Tools showed **List directory on**, Read file and Write file unchanged (03, decoded from the switch colours in 04); the app log shows the CLI config re-read in the second of the edit (05). This flow does not tell the fix from dev 647f3e6484, which shows the edited state too (review r1 below has the discriminating check); TASK-34100.45's stale evidence (`g13v5-vr-a120/41-rerun-tools.txt`) came from an older dev.
- **Related, not in this group:** TASK-34100.5.3.2.7 (another process's save is never seen) is the same root cause; this change covers its in-place and atomic-replace routes in tests here, but its ACs are left for its owner to verify.
- **Files:** `tldw_chatbook/config.py`, `tldw_chatbook/Backup_Recovery/config_participants.py`, `Tests/test_config_hot_reload.py`, `Tests/test_config_external_edit_in_place.py`, `Tests/Architecture/test_module_size_ratchet.py` (config.py row 9263 -> 9301, the exact size: dev measured 9253, +48 for the three tasks).

**Review round r1, 2026-12-12 (on de20c0e090). Fixed F1 and live-F2, corrected the live claim (live-F1), made the window tests stall-proof (F6, test-F4), filed F2. All ACs stay ticked.**

- **Fixed: a broken file was parsed and logged on every read (F1, live-F2).** A failed parse now records `(path, (mtime_ns, size), config served)` in `_CONFIG_FAILED_PARSE`. While the file keeps that stamp, an unforced cold read serves the same config after one `stat`, and does not open, parse or log the file again. Config stays cold: nothing is installed, so `_CONFIG_CACHE_INSTALLS` and `get_config_load_failure()` behave as before and TASK-36511/TASK-38949 hold. A new broken save, or the repair, is parsed on the next read. An explicit `force_reload` still parses. The settings rebuild forces the bootstrap re-read only when there is a warm bootstrap cache to bypass. `_CONFIG_FAILED_PARSE` joins `config_participants._STATE_NAMES`.
  - **Test.** `test_a_mid_edit_break_keeps_the_last_good_config_until_it_is_repaired` now asserts (opens, parse errors) = (1, 1) after 50 `get_cli_setting` and 5 `load_settings` reads of one broken save, and (2, 2) after a second broken save. Its `broken_opens` was computed but never asserted. RED on de20c0e090: (55, 55) and (77, 77). Removing the settings guard gives (6, 6).
  - **Probe, same host** (`setup-wizard-ux-qa/scratch/g20/probe/broken_cost_probe.py`; fresh 2,646-line profile, last header broken in place). With the short cut disabled: 100 `get_cli_setting` took 1,286 ms with 401 records (703,579 chars), and 10 `load_settings` took 188 ms with 90 records. With it: 179 ms, 5 records (7,411 chars); 27 ms, 50 records. The 5 records per `load_settings` are the settings rebuild's own lines, as on dev for a file broken at launch.
  - **Test changed.** `test_a_finite_checked_reader_leaves_a_core_push_release_window` held a real reader inside its locked read by hooking the parse ERROR, which no longer repeats. It now hooks the settings rebuild's own log in the same read, and its own assertion that the reader holds the rebuild lock passes.
  - **Live** (`setup-wizard-ux-qa/evidence/g20v6-r1-break/`): app on a seeded isolated profile; Settings ▸ Splash Screen. A valid in-place edit (duration 7.0 -> 3.25, same inode) shows 3.25 (02-03). A broken in-place save (04) shows the last good 3.25 (05). Over about 45 s, including 15 s on Console (06-07), the log gained 73 lines with **1** `Error decoding CLI TOML` and 1 corrupt aside (08). The earlier run gained 3,582 lines with 169 errors in 35 s (`g20v6-lv-break/04`). The repair in place (3.25 -> 2.75, 09) is read at once with one load and no further errors (10-11). One `change_review: retention pass failed` warning while broken is a background pass that reads the broken file; this round does not change it.
- **Live claim corrected (live-F1).** Re-running setup ▸ Tools after an in-place `[tools]` edit does not tell the fix from 647f3e6484. The wizard saves its draft on every step advance, and that save reloads config before the Tools step renders (`g20v6-lv-ext/15-BASE-why-tools-rerun-check-is-not-discriminating.txt`). The check that does separate them is Settings ▸ Splash Screen after an in-place edit of `duration` 7.0 -> 3.25. The branch shows 3.25 (`g20v6-lv-ext/12-13`, and again in `g20v6-r1-break/02-03`); base shows 7.0 at +3 s and +25 s (`09-11`). The branch log re-reads the CLI config 0.3 s after the edit (`14`).
- **Window tests made stall-proof (F6, test-F4).** Every throttled stat writes a new `_CONFIG_EDIT_VERDICT` object, so the same object before and after a set of reads proves none of them left the window. The stat-count script measures inside such a window and retries a stalled attempt; after 5 stalled attempts it fails as inconclusive. A simulated 1.1 s stall on every attempt gave `in_window 1` each time (the false red F6 predicted) and the inconclusive failure; with the stall on the first attempt only, the retry passes. The two inside-the-window settings cases assert the same thing: see TASK-34943's r1 note.
- **Declined here, filed as TASK-34700.1 (F2).** An external re-read does not move `current_config_identity()`, so views cached on it keep the pre-edit view until an in-app write. This is not a regression: on dev both were stale. Both fixes reach past this group's config-local scope. Advancing `_CONFIG_GENERATION` meets `raw_participants`' `config_directory_generation_changed` refusal, the optimistic generation fences and `_published_runtime_config_snapshot()`. A third identity element breaks `console_spend_projection`'s `before == after == request[2][0]`, which compares it with the 2-tuple `checked_config_identity()`.
- **Evidence classes (test-F1).** `test_an_in_app_save_is_not_read_back_as_an_external_edit` and `test_reads_that_find_nothing_changed_do_no_more_file_io` pass on dev too. They are no-regression guards backed by mutation, not RED-verified tests: a stale save-path stamp turns the first red, and an extra `os.stat` in `_config_file_posture` turns the second red (`warm_settings=17`). Equal stat counts on both trees are AC#3's proof.
- **Files:** `tldw_chatbook/config.py` (+25; size row 9,301 -> 9,326, exact), `tldw_chatbook/Backup_Recovery/config_participants.py`, `Tests/test_config_external_edit_in_place.py`, `Tests/UI/test_console_projection_reads_off_loop.py`, `Tests/Architecture/test_module_size_ratchet.py`; new `backlog/tasks/task-34700.1`.

**Review r2 finisher (2026-12-12).** Fixed the two Majors on 302f166b1d: g20-r2-F1 in b27c63c954 and 96f859583d (test), and g20-r2-A in 8a55b7385e. TASK-34100.43 has the Minor. All ACs stay ticked.

- **F1: a broken save crashed the running app.** Because external edits are now re-read, an invalid config.toml saved while the app ran (an editor's autosave half-way through an edit) emptied the config cache. Raw-participant profile selection reads `_CONFIG_CACHE` directly, so every `get_user_data_dir()` raised `RecoveryRequired('config_directory_selection_unavailable')`. Console showed "This screen failed to load", then a Console worker raised and the app exited.
  - **Fix.** `_load_cli_config_bootstrap(_unlocked)` take `external_edit`, passed by the warm hit's throttled check and by the settings rebuild's TASK-34943 posture check (that check used to force). Such a re-read parses before it gives up the installed config. On `TOMLDecodeError` it refuses, as Diagnostics' Reload refuses an invalid file:
    - the warm cache stays installed and unchanged;
    - the failure is recorded once: `get_config_load_failure()`, one error and one corrupt aside;
    - `_CONFIG_FILE_STAMP` moves to the broken file, so the file is read again only when its stamp next moves.
  - **What the refused read returns.** It reports `succeeded=False`, so that settings rebuild installs nothing. The next rebuild installs settings from the unchanged config.
  - **What did not change.** Launch-time and forced failures keep TASK-36511/TASK-38949's cold contract. Any other failure of the re-read (strict decryption, an unexpected error) still leaves config cold. A raised error is rolled back by the guarded `operation()`, as before.
- **`_CONFIG_LAST_GOOD` removed, with its `_STATE_NAMES` entry.** It served a cold cache after an external edit's failed read, and that read no longer empties the cache. The only cold caches left are:
  - a launch-time failure, where no good load exists;
  - a forced failure, which serves the retained config on that read and, through r1's failed-parse short cut, while the file is unchanged.

  A further broken save after a forced failure serves built-in defaults, as dev does from the next read on.
- **A: the stamp was taken after the read.** The stamp was taken after the success path read the file, and (since b7a2b444c6) after a failed parse, behind the error log and the aside copy. A save that landed in between made the stamp describe the finished file while the cache held the earlier read, so the edit was missed. Or a now-valid file kept serving the last good config and reporting a failure. One stamp is now taken before anything is read: the r1 short cut's existing stat, moved ahead. It is used for `_CONFIG_FILE_STAMP`, `_CONFIG_MIGRATION_SETTLED` and `_CONFIG_FAILED_PARSE`, and a file the load creates is stamped as written. No stat is added to a warm read: `stat_counts in_window=0 first_after_window=1 warm_settings=16 components=16`, as before.
- **Tests and RED** (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-r2fin-red/`, `-green/`).
  - **`test_a_broken_save_while_running_keeps_the_running_config[cli|settings]`.** A subprocess at the shipped throttle on a bound profile. A truncated save is read first by either reader. Then `get_user_data_dir()`, `get_model_cache_dir()` and `load_settings` serve the last good values for two windows, the cache object is unchanged, (errors, asides) is (1, 1), and the repair is read in the next window. RED on 302f166b1d: `'user_dir': 'raised RecoveryRequired: config_directory_selection_unavailable'` (01, 06).
  - **`Tests/App/test_console_after_a_broken_config_save.py`.** A real `TldwCli` on a private profile: Home, a truncated save, then Console composes with its composer, the app stays on Console, and the repair is read. RED on 302f166b1d: "This screen failed to load ... RecoveryRequired" and `WorkerFailed` (03).
  - **Mutations.** `keep_running = False` turns both red the same way (04). Making the settings rebuild force its re-read again left the 15 earlier cases green. That is why the `[settings]` case was added, and it goes red under that mutation (05).
  - **`test_a_save_that_lands_during_a_read_is_read_in_the_next_window[saved_after_a_good_read|finished_after_a_failed_parse]`.** A save injected after the parse, or after the failed parse, is read in the next window. RED on 302f166b1d and on item 1 alone: `edit_missed_for_good: first='edited-in-place' later=['edited-in-place', 'edited-in-place']` and `finished_save_never_read: later=['fixture', 'fixture']` (01).
  - **Gates.**
    - Gate A: 85 files, namely `Tests/test_config*`, the splash, serve, TTS, call-shape and backup-inventory tests, and every test naming the config participants or the bootstrap. 1,231 passed, 23 failed. All 23 fail on dev 647f3e6484 by id: `test_console_native_pause_probe` (7), the splash playback/fixes files (9), `test_console_cost_config_source_retry` (3), `test_console_keystroke_work_census` (2, the same `trace GC pass os_opens: 116 > ceiling 110 x 1.05` on dev), `test_console_readiness_config_projection` (1) and `test_mobile_service` (1).
    - Wave CI-only list: 2,886 passed, with only the 2 inherited `test_app_string_lookup_census` reds.
    - Preflight green; `ruff --select F` clean.
- **Live** (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-r2fin-live/`; real app, isolated HOME, a seeded profile starting on Home; HEAD ff4c58b52f, whose code is the final head's).
  - **The break.** config.toml was truncated in place part-way through the `[splash_screen]` header: 41,348 to 2,707 bytes, same inode (02).
  - **While broken.**
    - Console opened and composed (03).
    - Settings ▸ Diagnostics: Validate said "invalid - Expected ']' at the end of a table declaration" (04), and Reload said "failed" for the same reason (05).
    - Settings ▸ Splash Screen showed the last good 3.25 (06).
    - Over the roughly 40 s broken, the log gained 32 lines: 1 `Error decoding CLI TOML`, 1 corrupt aside, 0 `RecoveryRequired`, 0 unhandled (07).
  - **The repair.** The seed was written back in place with duration 2.75 (08) and read once:
    - Validate said "valid" (09);
    - Splash Screen showed 2.75 (10);
    - Console opened again (11);
    - the log shows 1 load and 0 errors (12).
  - **The run.** The app ran throughout and exited 0 on Ctrl+Q.
- **Item 1b: a save that ends without a parse error (coordinator follow-up, same day).** An unfinished save need not raise `TOMLDecodeError`. Before this branch these files were never re-read while the app ran; with the re-read they took the "any other failure leaves config cold" branch, so F1's crash still happened.
  - **Probed** (`tomllib`, Python 3.12):
    - a save cut inside a multi-byte character, or holding one or two bytes of a byte order mark, raises `UnicodeDecodeError`;
    - an empty file, or one holding only the template's opening comment lines (the shipped template starts with 3), parses to `{}`, so a re-read installed built-in defaults (`users_name` became `default_user`, and profile selection then refused with `config_directory_selection_changed`);
    - the other truncations tried (inside a string, key, escape, date, datetime, array or inline table; a whole BOM) raised `TOMLDecodeError`, including the TOML layer's date `ValueError`. A bare `ValueError` only came from a >4,300-digit integer, which truncation cannot create.
    - **Corrected by the code review (2026-12-13):** that does not cover every truncation. A cut at a line boundary, inside a comment or inside a number is valid TOML, and item 1b installed such a save. See the Code review paragraph below.
  - **Fix.** In the `external_edit` path only, both shapes raise a private `_UnfinishedConfigEdit(ValueError)`. It is caught with `TOMLDecodeError`, so the save is refused the same way: the cache stays installed, the failure is recorded once (one error, one aside) and the stamp moves. Launch-time and forced loads keep their handling, and the catch is not widened to `Exception`: strict decryption and other failures keep their contract.
  - **Test.** `test_a_broken_save_while_running_keeps_the_running_config` now runs 5 save kinds × each reader first: `truncated`, `cut_multibyte`, `partial_bom`, `empty`, `header_only`. On e194e60589: 8 failed, 2 passed (only `truncated`). `cut_multibyte` and `partial_bom` served `default_user` while `get_user_data_dir` raised `RecoveryRequired: config_directory_selection_unavailable`; `empty` and `header_only` installed defaults and raised `config_directory_selection_changed`. GREEN after the fix: the external-edit, hot-reload and fast-path suites pass 43/43 with the AC#5 counts unchanged. Mutations: letting the decode error through turns exactly the 4 decode cases red; dropping the no-settings check turns exactly the 4 empty/header cases red (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-r2fin-1b/`).
  - **Gates on item 1b.** The cold-contract Console pins, protect-step fakes, participant lifetimes and the app test: 102 passed. CI-only list: 2,886 passed, with only the 2 inherited `test_app_string_lookup_census` reds. Preflight green; `ruff --select F` clean.
- **Filed, not fixed (TASK-34700.2).** A forced read while the file is broken still empties the running config. Examples are the briefing's call-time read, Settings ▸ Web Search's discard and the wizard's protect and summary steps; the review kept forced semantics. The multi-byte case first filed there is fixed by item 1b.
- **Lesson.** Added a review r2 follow-on to the TASK-34700 entry in `backlog/docs/lessons-testing-evidence.md`.
- **Files:**
  - `tldw_chatbook/config.py` (+57; size row 9,326 to 9,383, exact, in three steps);
  - `tldw_chatbook/Backup_Recovery/config_participants.py`;
  - `Tests/test_config_external_edit_in_place.py`;
  - `Tests/App/test_console_after_a_broken_config_save.py` (new);
  - `Tests/Architecture/test_module_size_ratchet.py`;
  - `backlog/docs/lessons-testing-evidence.md`;
  - new `backlog/tasks/task-34700.2`.

**Code review (2026-12-13).** g20's separate review of 647f3e6484..59adc89783 returned "With fixes": one Important and six Minors. Each is fixed with RED first, except Minor 6, whose premise did not hold. All ACs stay ticked.

- **Important 1: an unfinished save that still parses was installed.** Item 1b refused only saves that do not parse or hold no settings. A cut at a line boundary, inside a comment or inside a number is still valid TOML. Re-measured on `CONFIG_TOML_CONTENT`, cutting at every 7th byte: 11,586 of 16,978 cuts parse to a non-empty config, and 64 of those drop `users_name`, matching the review's 64. The review's total of 2,698 of 16,723 did not reproduce on this file. Installed, such a save moved the running profile:
  - a bound profile then refused every `get_user_data_dir()` and `load_settings()` with `RecoveryRequired('config_directory_selection_changed')`;
  - an unbound one silently moved its data to `default_user`.

  Both fixes from the ruling are in:
  - **(a) Refuse a profile move (6228e53fb2).** An external edit's re-read compares `_storage_selection` (the user data directory, every `profile_paths.DATABASE_PATHS` database and the embedding model cache) for the edited and the running config. If they differ, or either raises `ValueError` (a non-string name or path), the edit is refused: the running config stays, the stamp moves, and the failure reads "... profile and storage changes apply on next launch, so the running settings were kept until then", matching Settings' storage rule ("Changes apply on next launch"). A deliberate rename of `users_name` or `data_dir` is refused the same way.
  - **(b) Re-read only a file that holds still (39f2214d62).** The re-read stats the file again right after reading it, in the parse's `finally`, so a failed parse is covered too. If the stamp moved, nothing is installed, recorded or logged, and the stamp is left. The window's verdict becomes "no edit" for the current stamp, so through `get_cli_setting` the rest of the window reads nothing and the next window retries. A settings rebuild does not consult that verdict, so it re-reads on each `load_settings` until the file holds still (corrected in the re-review below). This adds one stat per re-read only; a warm read's AC#5 counts are unchanged (`in_window=0 first_after_window=1 warm_settings=one lstat per path component`).
  - **User-visible notice.** There is none for a refused external edit while the app runs. `get_config_load_failure()`, the parse-failure channel, is read:
    - by app.py once at boot;
    - by `doctor` in a fresh process;
    - by the raw participants' drain readiness;
    - by the Console's unreadable-config chip, but only after an episode of refused core pushes (TASK-39145), which a warm config does not produce.

    The profile refusal uses that same channel (one warning plus `get_config_load_failure()`), as ruled. Settings ▸ Diagnostics ▸ Validate checks TOML syntax only and calls such a file valid.
  - **Tests.**
    - The broken-save case adds `after_general_header`, `before_paths`, `inside_number`, `inside_comment`, `renamed_user` and `non_string_name`, with each reader first, and asserts that no new `default_user` folder appears in the sandbox.
    - A new unbound-profile variant covers the five that move the profile.
    - The real-app test runs on a `g20user` profile with a cut after `[general]`.
    - `test_a_file_still_being_written_is_read_once_it_holds_still[a_good_save|a_broken_save]` covers (b).
  - **RED.**
    - (a) on ebcf627a58: 16 failed (bound: `selection_changed`, or `users_name` became `default_user`/`renamed`; unbound: the data folder moved; app: "the broken save was not read").
    - (b) on 6228e53fb2: `took_an_unsettled_read` and `recorded_an_unsettled_read`.
  - **Mutations.**
    - Counting a `ValueError` as no change turns exactly the two `non_string_name` cases red.
    - Dropping (b)'s window verdict re-reads inside the window (`loads_in_window=2`), and both (b) cases go red.
  - **Existing tests changed.** The external-edit and hot-reload tests used `users_name` as the value they edit. They now edit a separate `[general]` key, because an external `users_name` edit is refused while running by design.
- **Minor 2: queued readers (2a13bec1f3).** This did not reproduce. The guarded wrapper's `operation()` takes both config locks before the bootstrap body runs its own throttled check, so a queued reader checks after the first install and finds the verdict retired.
  - `test_readers_queued_on_one_edit_read_it_once` (8 readers, the first re-read held 0.3 s) reported `queued=8 merges=1 installs=1` before any code change. Untying the verdict from its stamp gives `merges=8 installs=8`.
  - The ruled guard is added as defense in depth: when `external_edit`, the cache is warm and the stamp already matches the file, the installed config is returned. With the same mutation plus the guard, the test reports `merges=1 installs=1`.
- **Minors 3 and 5: reporting (ebcf627a58).** On the re-read path a refusal logs one warning that says what was saved and that the running settings were kept, and it makes no `.corrupt-<ts>` copy. The save stays on disk, and an in-app write reads it first. The empty-save wording is now "The saved config.toml is empty or incomplete (no settings); the running settings were kept until it is saved again." Validate calls such a file valid because it checks TOML syntax only; the running app keeps its settings because the save holds nothing yet. The not-UTF-8 detail names a byte position, never a byte. Launch-time and forced failures keep their error, copy and cold contract. RED on 59adc89783: 10 failed (`failure_not_recorded`). The diagnostic inventory gains the one warning, reviewed with `--statements`.
- **Minor 6: the comment was accurate.** A probe on 2026-12-13 found both config locks owned at the settings rebuild's INFO log, on a worker thread and on the main thread, because the guarded operation takes them before `_load_settings_guarded`'s body runs. The comment now says why.
- **Minor 7: the lesson.** The TASK-34700 lesson no longer describes `_CONFIG_LAST_GOOD` as the fix, and it gains a code-review follow-on: a claim about every input needs a sweep of the input space.
- **Live** (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-cr-live/`; real app on an isolated `g20user` profile; HEAD 162e4ed04d, whose code is the final head's).
  - **The cut.** config.toml was cut in place just after `[general]`: 41,343 to 37 bytes, same inode, valid TOML without `users_name` (02).
  - **After the cut.**
    - Console composed (03).
    - The log gained one warning, "The saved config.toml changes the profile or where it keeps its data (...); profile and storage changes apply on next launch, so the running settings were kept until then." There were 0 `RecoveryRequired`, 0 unhandled and no `.corrupt` copy (07).
    - The data folders were `g20user` before and after, with no `default_user` folder anywhere under the home (02, 06, 12).
    - Settings ▸ Diagnostics ▸ Validate said "valid" (04).
  - **The repair** (duration 2.75) was read once: Splash Screen showed 2.75 (09) and the log shows one load (11). The app exited 0 (13).
- **Gates.** The touched test files plus the fast-path suite, the protect-step fakes and the participant lifetimes: 576 passed, 0 failed. The external-edit, hot-reload and fast-path suites: 63 passed at the last code change. CI-only list: 2,886 passed, with only the 2 inherited `test_app_string_lookup_census` reds. Preflight green. `ruff check tldw_chatbook --select F` is clean. The optional-imports check finds 0 unguarded imports. `Tests/Utils/test_startup_polish_regressions.py` (touched since round 0) carries an unused `SimpleNamespace` import (F401) that is in dev's copy too. The branch touches none of `test_first_run_wizard_live_contract.py`, `test_focus_mode.py` or `test_notes_sync_cutover.py`. It does touch `Tests/Architecture/test_module_size_ratchet.py` (config.py's row only).
- **Filed, not fixed (TASK-34700.3).** After a refused profile move, an in-app save of any setting, or a forced read, installs it mid-run: `users_name` became `renamed` and `get_user_data_dir()` moved to `data/renamed` (probe at 162e4ed04d). Dev has the same in-app route.
- **A local slip, no change made.** One check of a test module's prefix imported `tldw_chatbook.config` without isolation. It read the real `~/.config/tldw_cli/config.toml` and ensured `~/.local/share/tldw_cli/default_user/chat_dicts`. Neither changed: the folder dates from 2025-08-14 and the file was last modified 2026-09-29.
- **Files:**
  - `tldw_chatbook/config.py` (+81; size row 9,383 to 9,464, exact, in four steps);
  - `tldw_chatbook/Web_Server/serve.py`;
  - `Docs/security/production-diagnostic-inventory.json`;
  - `Tests/test_config_external_edit_in_place.py`;
  - `Tests/test_config_hot_reload.py`;
  - `Tests/App/test_console_after_a_broken_config_save.py`;
  - `Tests/Web_Server/test_serve_reads_configured_bind.py`;
  - `Tests/UI/test_console_projection_reads_off_loop.py` (comment only);
  - `Tests/Architecture/test_module_size_ratchet.py`;
  - `backlog/docs/lessons-testing-evidence.md`;
  - new `backlog/tasks/task-34700.3`.
**Code review re-review (2026-12-13).** The re-review of 59adc89783..386a912c23 said "Ready to merge: Yes".
- **Withdrawn.** It confirmed that (a) and (b) each go red without their fix, and that no secret reaches the refusal logs. It withdrew Minors 2 and 6.
- **The 16% figure.** It came from the raw `Config_Files/default_config.toml`, which does not parse past line 411 (checked: `Invalid value (at line 411, column 12)`; 117,055 bytes give the review's 16,723 cuts). The 68% on `CONFIG_TOML_CONTENT` stands.

Its last items, fixed RED first:
- **The Workflows and vector stores were not compared (7a5e1e3404).** An external edit of `[database] workflows_db_path` was installed mid-run while every other database path was refused. It is read through `_get_custom_database_path` but is not in `profile_paths.DATABASE_PATHS`. A sweep found it is the only such name. The Chroma vector store's persist directory (`[AppRAGSearchConfig.rag.vector_store|chroma].persist_directory`) is the other config-selected store. Both are now compared as raw values. The rest of the backup system's `CONFIG_LOCATION_KEYS` are working or asset folders read per use (notes sync, Console workspace root, model download, TTS voices), so they stay live settings. RED on 386a912c23: `running_config_lost` (the Workflows path moved) and `cache_not_kept`.
- **An OSError while working out the selection was not caught (43e80db9b8).** It fell to `except Exception`, which emptied the cache. `_moves_the_profile` now catches `(ValueError, OSError)`. RED on 7a5e1e3404, with a `PermissionError` or `NotADirectoryError` injected into the default data-folder lookup: `get_user_data_dir()` raised `config_directory_selection_unavailable` and no failure was recorded.
- **The settings route re-reads an unsettled file (nit).** Consulting the verdict there is not clean. A rebuild that skipped the re-read would install settings built from the old config under the new file's posture, and those settings would stay stale after the bootstrap's next re-read. So only the comment and this note are corrected: each such re-read is one parse while the editor is still writing.
- **TASK-34700.3** now also records that a profile-move refusal keeps `get_config_load_failure()` set for the session. The config participant's drain readiness therefore stays false, and later saves that keep the moved value are refused whole.
- **Lesson.** It gains the cause of the review's 16%.
- **Gates.** The touched test files plus the config suites, the protect-step fakes and the participant lifetimes: 582 passed, 0 failed. CI's dev-smoke selection (`ci_selection.sh`, plain pytest, scratch HOME): 21 targets, 579 passed, 0 failed. Preflight green. `ruff check tldw_chatbook --select F` is clean. The optional-imports check finds 0 unguarded imports.
**PR #4198 review r1 (burn-down, 2026-12-17, rebased onto dev 0416b4abdb).** "With fixes": three exits of an external edit's re-read still emptied the cache or installed defaults, each ending in `RecoveryRequired`. Fixed RED first; first launch and every non-`keep_running` path are unchanged.
- **Strict decryption fails** (a value this session's password cannot open): refused with `_RefusedConfigEdit` ("could not be decrypted with this session's password; the running settings were kept…"), recorded once like a parse failure. It installed built-in defaults.
- **Any other failure of the load pipeline** (a top-level `encryption = 5` raises `AttributeError`): the generic `except Exception` now shares the refusal path under `keep_running` ("could not be loaded (AttributeError); …", type name only). It emptied the cache. The old "anything else leaves config cold" block is gone: no `keep_running` outcome reaches it now. This supersedes the r2 note above that the catch was not widened to `Exception`: launch-time and forced loads still route exactly as before.
- **The file is missing at open** (an unlink-and-create save read between the two): never created mid-run; the same early return as a file still being written, and the save is read once it is back. It wrote and installed the default template (`default_user`). The `FileNotFoundError` and `missing_parent` creation branches are merged (identical bodies), which also keeps config.py under its row.
- **Test.** Three saves join `test_a_broken_save_while_running_keeps_the_running_config` (bound profile, shipped throttle, each reader first): `undecryptable`, `encryption_not_a_table`, `missing_at_open`. RED on 379b067a70: `undecryptable` served defaults (`last_good_not_served: seen=None`, `KeyError: 'edited'`), `encryption_not_a_table` lost the running config (`RecoveryRequired: config_directory_selection_unavailable`), `missing_at_open` raised `RecoveryRequired: config_directory_selection_changed`. GREEN: 32/32.
- **Minors.** `_RefusedConfigEdit`'s docstring lists every refusal; the profile-move message names the vector store; `refresh_providers_models` and `_adopt_config` no longer say an in-place edit keeps the settings cache stale (TASK-34943).
- **Diagnostic inventory (read before `--write`).** config.py 115 -> 113 calls: the merged creation branches drop one copy each of the two "CLI Config file not found" / "Created default CLI config file" info logs (one of each remains); the generic "An unexpected error occurred" error only moved one level in (same text and arguments, `--statements` reports it re-indented only).
<!-- SECTION:NOTES:END -->
