---
id: TASK-49460
title: Console stop transcript repaints once the app has stopped
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 14:55'
labels:
  - console
  - bug
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console tests fail now and then with `DuplicateIds: 'console-transcript-empty-state'` from the transcript's `refresh_messages`. In `test_installed_activation_rejects_stale_or_failed_owner_and_preserves_visit`, the `open-failure`, `transcript` and `overlay` cases failed 9 of 12 runs on unchanged `dev` under load. PRs that did not cause it get red checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is shown by a trace, and it is known whether the shipped app can reach it
- [x] #2 Repaints that run after the app has stopped leave the transcript's rows alone and raise nothing
- [x] #3 A deterministic test fails on the old code and passes on the new code
- [x] #4 The three cases pass over repeated runs on a loaded machine, with no `DuplicateIds`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the transcript's reconciles, removals and mounts, and the app's state, through the failing cases.
2. Write a deterministic test that repaints twice in the window the trace shows.
3. Make the smallest fix where every reconcile step already checks that it may change the DOM.
4. Repeat the three cases and run the related transcript files.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ConsoleTranscript._can_mutate_widget` now also requires `self.app.is_running`. The transcript's refresh, recompose, scrollback loading and pruning all check it before they start and after their own awaits. A local review found neighbours that did not go through it, so these have the same condition now:

- `RecomposeCaptureGuard.recompose` (the empty panel, and every other widget with that mixin) and `TranscriptCompositionMixin.recompose` (the message header). These rebuild themselves from their own queue. An error needs one rebuild running and a second one queued when the app stops: the first mounts children that never start, and the second cannot remove them.
- `ConsoleActivityDisclosure.replace_detail_widgets`, which could mount detail rows that never start.
- `ConsoleTranscriptSurface.project`, which could mount a second transcript that never starts when the chat changes after the stop. It returns `False`, which callers already treat as "not shown".

**Cause.** Refreshes do not overlap: `_refresh_lock` holds. A trace of the reconciles, removals and app state showed the repaints running after the app had stopped. The rejected activation rolls the chat back to empty just as the test ends. `run_test` teardown calls Textual's `App._shutdown`, which sets `_running = False` but not `_exit`, so `is_attached` stays true. It prunes the top screen first (the switcher or overlay), and the Console below keeps repainting. Textual starts no message pump for a widget mounted then. The first repaint mounted a dead empty panel, and the check after the mount stopped tracking it but could not remove it from the DOM. The queued second repaint mounted another panel with the same ID. TASK-39072.1 found the same window in the workspace tray.

**Shipped app.** `TldwCli._shutdown` sets `_exit` before Textual closes screens, so a normal quit does not reach this. A crash exit has a brief gap before `_shutdown` runs, which the new check also covers.

**Tests.** `test_repaints_after_the_app_stopped_do_not_mount_a_dead_empty_panel` repaints twice from a modal's unmount during teardown, and asserts that the app had stopped and the transcript was still attached. On `dev` `fadf070af2` it fails with the reported error through the same three lines; with the fix it passes. Four more cases (three tests) cover the empty panel's and the header's own rebuild, the detail rows and the chat switch in the same window. Each fails without its condition.

**Repeat runs of the three cases (load average 95 to 155).**

- With only the repaint fix: 12 runs, 6 passed and 6 failed. None raised `DuplicateIds`. All 6 failures were `TimeoutError` from the test's own fixed waits: 3 on the 5 s wait for the switcher's results, 3 on the 3 s wait for the open to start. The same kind of `TimeoutError` also showed up once on `dev`.
- The limits now only stop a hang (30 s), for every timed wait and hold in the file and in the two files that import `_until` from it. A hold shorter than the wait around it could fail the open for the wrong reason. In `test_token_preparation_is_off_loop_before_activation_and_fences_settings`, three cases expect a refused open, so a hold that ran out would have passed them; the test now asserts that the hold was released. A probe timed the switcher wait at 2.8 to 5.9 s of wall time and about 0.5 s of CPU, so it is slow, not stuck.
- With both changes: 6 runs, 6 passed (these carried the probe, which waits up to 60 s for the switcher; the longest wait was 5.9 s). The trace showed repaints reaching the stopped app in every one of them.

**A second flake in the same file.** `test_ordinary_caller_cannot_claim_underlay_and_source_consumes_once` still timed out at 30 s, in CI and locally. It hangs on `dev` `a475cb983f` too (2 of 6 repeats). A refused first open puts the prior chat back, so the switcher reloads its list twice. When Enter lands between the two, the second reload overtakes the refresh that Enter started, and `_query_submitted` drops the Enter without a message. The test now waits for any reload to finish, then refreshes the list itself, before it presses Enter. The refresh also covers a refused open that changed the database without a reload, which would otherwise leave the switcher with a revision that the next open refuses. The dropped Enter in the switcher itself is not changed here; it is TASK-50118.

**Final runs.** On the final code: the activation file (30 passed, and the second flake's test 6 of 6), the switcher file (17), the rename file (17), the transcript region file (28) and the size limits pass. The store-offload scan timed out at 300 s while the machine was loaded and passed alone (20). The review's probe, which stops the switcher's 0.2 s poll, failed the second flake's test before the added refresh and passes now. The five cases for the stopped app fail on `dev` `a475cb983f`, two of them with `DuplicateIds`.

**Transcript region file in CI.** Twelve older tests in `test_console_transcript_region.py` had no `bootstrap_profile` marker, so they failed with `raw_source_selection_changed` once CI ran the file on its own. The throwaway plugin below had hidden that locally. The whole file now carries the marker and is run without the plugin. Its quote test also read the composer after one pause; a probe found the quote needed a second pause in 1 of 15 repeats and was never dropped, so the test now waits for it.

**Character section tests in CI.** `test_opening_shows_progress_counts_without_waiting_for_the_sweep` failed once in the UI lane. The test asserts that its own refresh call did the reload, but a Console background check can take the change first, and the call then rightly returns `False`. All six such calls in `test_console_character_section_collapsed_render.py` now go through one helper that holds new checks and lets a running one finish, as TASK-49221 did for the avatar test. Two tests in that file also required a painted frame at once, or 0.1 s after the new rows existed, although the opening mounts them while paints are held. Both now wait for the frame itself, with the hold's 1 s safety timer removed so that only the opening's own release can produce it. This fix does not change the app.

Other tests that use the changed guard or files were run with the `bootstrap_profile` marker added by a throwaway plugin. Every failure was compared with `dev`:

- Fail on both: three inspector and bounded-section tests, two in `test_console_chat_store.py`, and `test_selecting_a_windowed_out_message_reveals_it_contiguously`.
- Watchlists files: 24 failures in the first, heavily loaded runs. Rerun on both trees, the failures vary from run to run at about the same rate (the 18 in the pane files: 9 on `dev`, 8 here; two others repeated five times each: 8 of 10 on `dev`, 9 of 10 here).

**Live app** (scratch profile, local fake model): empty chat, message and reply, new empty chat, back to the first chat, then quit straight after opening another empty chat. The panel and rows were right each time and the app exited 0.

Files: `console_transcript.py`, `console_assistant_turn.py` and `console_background_effect.py` in `tldw_chatbook/Widgets/Console/`, `tldw_chatbook/Widgets/recompose_capture_guard.py`; `test_console_transcript_poll_stop_removal.py`, `test_console_transcript_region.py`, `test_console_character_activation_presentation.py`, `test_console_character_section_collapsed_render.py`, `test_console_rename_consistency.py` and `test_console_switcher_reuse_and_modes.py` in `Tests/UI/`; `backlog/docs/lessons-textual.md`.
<!-- SECTION:NOTES:END -->
