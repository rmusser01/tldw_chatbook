---
id: TASK-50917
title: >-
  A settings save empties the running config for a moment, so a reply may not be
  read aloud
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 21:45'
updated_date: '2026-12-26 23:16'
labels:
  - config
  - speech
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every save of a setting empties the in-memory config after the file is replaced and fills it again a little later. Measured on 2026-12-26 on a busy Mac: mostly 3 to 150 ms, up to 400 ms. Code that looks at the config without the lock takes the empty moment for a missing profile.

What a user notices: in a new profile with Speak replies on, the first reply is often not read aloud. The app saves that the first send worked just when it looks up the voice, and the voice store is refused. Either nothing is said and nobody is told, or automatic speech is paused for that chat and the "Use global voice?" question opens. Any other save at that moment can do the same, for example the saved rail state.

Found while repairing the speech tests of TASK-49943 (PR 4507), whose long end-to-end test runs into it. The voice store check came with PR 2642 (b5251e9a6e). TASK-34700 closed the same gap for edits made outside the app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 While settings are saved on another thread, the voice store is never refused; the test for this fails on dev 183d6a5712
- [x] #2 The running config is never empty while a save or a forced reload runs. Turning encryption on or off, or changing its password, still empties it on purpose
- [x] #3 After a failed reload, config ends as it does on dev: settings from before the save are not kept any longer than there, and a forced read that loads nothing leaves config cold (TASK-36511, TASK-38949)
- [x] #4 Settings of one config file are never served for another config file
- [x] #5 A Send pressed while a save reloads the config still waits for that save and is sent
- [x] #6 The existing config tests pass, including those for failed reloads and outside edits
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the refusal on dev, and measure the empty moment for each way config is written or reloaded.
2. Write the failing tests: the voice store while a save is held between its file and its reload, and every write or reload route watched line by line.
3. Repair it at the source in `config.py`: a write and a forced reload keep the running config until the new one is installed. Failed loads and a config of another file still clear it.
4. Keep the one reader that relied on the empty config: the direct Send route left such a Send to the dispatch that waits for the save.
5. Check by mutation that the tests notice each part, and measure the race again.
6. Run the config, recovery, voice and Console tests that read this state, against a clean dev checkout.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A save, a refresh and a forced reload now keep the running config until the new one is installed. Readers that skip the lock see the old settings and then the new ones, never an empty config.

**The change:**
- `config.py::_invalidate_config_caches(keep_config_of=path)`: a write passes the file it wrote, and the installed config of that file stays. A config of any other file and the derived settings cache are still dropped at once. Without the argument everything is dropped, as before.
- `config.py::_load_cli_config_bootstrap_unlocked`: a forced reload empties the config only when it has loaded nothing. Before, it emptied it first. This is TASK-34700's rule for outside edits (`keep_running`), now for every reload.
- A save whose callback fails, or whose publication is refused before it starts, empties the config itself, so the next read loads the new file.
- `UI/Console_Modules/wiring.py::receive_console_visible_intent`: the one reader that relied on the empty config. A Send pressed in that moment took the ordinary dispatch, which waits for the save. The direct route would now capture the old settings, and the save's new generation would refuse the Send. It asks `config_read_would_wait()` instead.

**What stays as it was:**
- After a failed reload, config ends as on dev. When the reload after a save fails, the recovery layer puts the config from before the save back, and the next file check, at most a second later, tries the new file again (`test_decrypt_failure_publish_reports_committed_write_and_recovers`).
- A forced read that loads nothing leaves config cold.
- Turning encryption on or off, or changing its password, empties the config on purpose. The voice store can still be refused in that moment.

**A side effect:** a setting read on another thread while a save runs may get the value from before that save at once, instead of waiting for it.

**Measured** (2026-12-26, macOS, scratch profiles):

| | dev 183d6a5712 | with the change |
|---|---|---|
| Voice store refused during 16 saves | 459 of 7,430 requests | 0 of 6,594 requests |
| Ways to save or reload with an empty moment | 10 of 10 (1.5 to 292 ms) | 0 of 10 |
| New test cases for the gap | 6 of 6 fail | pass |
| 28 success and failure paths: result, end state, next reads | | the same as dev |

In the running app (new profile through the real first-run setup, Speak replies on) the first reply was read aloud while the app saved that the first send worked. PR 4507's end-to-end test passed with the change.

**Rebased on 2026-12-27** onto dev e78891a8fa, where `config.py` had used up its size limit (9,632 lines). The comments and docstrings of this change were shortened, so the limit stays as it is. The code did not change. On that base 1,095 tests in 55 files pass (changed tests, config, Send path, voice store, size limits, saves of view state), and the running app read the first reply aloud again.

**Red on plain dev 183d6a5712 too, so not from this change:** `Tests/App/test_console_after_a_broken_config_save.py[inside_a_header]`, and 15 tests in seven other files, listed in PR 4524.

**Files:** `tldw_chatbook/config.py`, `tldw_chatbook/UI/Console_Modules/wiring.py`, `Tests/test_config_read_fastpath_task21124.py`, `Tests/test_config_last_known_good.py`, `Tests/TTS/test_profile_configured_source_maintenance.py`, `Tests/UI/test_console_received_route_wrapped_collaborators.py`. Only comments, because a plain save no longer empties the config: `Tests/Backup_Recovery/test_canvas_policy_worker.py`, `Tests/Backup_Recovery/test_console_canvas_config_order.py`, `backlog/docs/lessons-archive/lessons-testing-evidence-archive.md`.
<!-- SECTION:NOTES:END -->
