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
updated_date: '2026-12-12 01:45'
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
- **A failure path this made reachable.** With external edits re-read, a mid-edit break (invalid TOML saved while the app runs) reached TASK-26036's failure branch: the first read served the last good config, emptied the cache, and every later read served built-in defaults (`users_name` became `default_user`) while re-parsing and logging a traceback each time. On dev the break was simply never seen. A new `_CONFIG_LAST_GOOD` (path, config), set on every good load and write-path install, is what a failed read now serves when there is no cache to retain. The designed broken state is otherwise kept: config stays cold and is parsed per read (TASK-36511), `_CONFIG_CACHE_INSTALLS` does not move (TASK-38949), `get_config_load_failure()` stays set until a good load. A first attempt that re-installed the cache broke `test_only_a_successful_config_load_counts_as_a_cache_install` and `test_a_finite_checked_reader_leaves_a_core_push_release_window` and was dropped. Pinned by `test_a_mid_edit_break_keeps_the_last_good_config_until_it_is_repaired`; lesson added to `backlog/docs/lessons-testing-evidence.md`.
- **Tests.** The strict xfail and the `ExternalEditSwallowed` scaffolding are gone from `Tests/test_config_hot_reload.py`; `test_external_edit_is_picked_up_at_the_shipped_throttle` passes (AC#4). New `Tests/test_config_external_edit_in_place.py`, every case a subprocess at the shipped 1.0 s throttle through the `_run` isolated-profile harness, editing the file straight to disk: the first read after the window returns the edit, the stamp then matches the file, a second read in the same window and a read in the next window keep the same installed config (AC#1, AC#2); `config_read_would_wait()` and `_warm_config_cache_hit()` asked first no longer swallow the edit; `_external_edit_detected` answers True three times in one window.
- **AC#3.** No stat or lock added to a warm read. `test_throttle_suppresses_the_stat_within_the_window`, `test_cache_hit_read_takes_no_file_lock` and `test_self_write_is_not_a_phantom_external_edit_across_throttle` pass on the fix (`.worktrees/setup-wizard-ux-qa/evidence/g20v6-green/03-task-34700-named-pins.txt`). `test_reads_that_find_nothing_changed_do_no_more_file_io` counts `os.stat`/`os.lstat` per warm read in a subprocess: 0 for 20 reads inside a window and 1 for the first read after it, on dev and on the fix (`g20v6-red/03-...pre-fix.txt`, `g20v6-green/01-stat-counts-post-fix.txt`).
- **RED proof.** `.worktrees/setup-wizard-ux-qa/evidence/g20v6-red/03-external-edit-subprocess-cases-pre-fix.txt` and `04-all-new-config-cases-on-base-647f3e6484.txt`: `edit_swallowed: first='fixture' ... stamp_matches=False`, `probe_swallowed_the_edit`, `verdict_used_up: verdicts=[True, False, False]`. Mutations: returning False inside the window (the old behaviour) turns 6 cases red including the old xfail test; a verdict not tied to its stamp turns `re_read_inside_the_window` red.
- **Live.** `.worktrees/setup-wizard-ux-qa/evidence/g20v6-external-edit/`: app running on an isolated profile; Settings ▸ Diagnostics ▸ Run Setup Wizard ▸ Full ▸ Tools showed List directory off (01); setup exited at that step; `[tools] list_directory_enabled = true` added with Python `open(p, "r+")`, same inode 4242391683 (02); after 3 s, re-run setup ▸ Tools showed **List directory on**, Read file and Write file unchanged (03, decoded from the switch colours in 04); the app log shows the CLI config re-read in the second of the edit (05). Dev's stale state for the same flow is TASK-34100.45's evidence (`g13v5-vr-a120/41-rerun-tools.txt`).
- **Related, not in this group:** TASK-34100.5.3.2.7 (another process's save is never seen) is the same root cause; this change covers its in-place and atomic-replace routes in tests here, but its ACs are left for its owner to verify.
- **Files:** `tldw_chatbook/config.py`, `tldw_chatbook/Backup_Recovery/config_participants.py`, `Tests/test_config_hot_reload.py`, `Tests/test_config_external_edit_in_place.py`, `Tests/Architecture/test_module_size_ratchet.py` (config.py row 9263 -> 9301, the exact size: dev measured 9253, +48 for the three tasks).
<!-- SECTION:NOTES:END -->
