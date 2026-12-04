---
id: TASK-45086
title: >-
  A facet result during the Media page repaint leaves a return visit's focus on
  the Library pane grip
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-04T17:23:00Z'
updated_date: '2026-12-04T19:50:00Z'
labels:
  - library
  - focus
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the TASK-43527 and TASK-43528 sessions (2026-12-03 and 2026-12-04), which measured it and left it unfixed; paths are under `tldw_chatbook/` unless they start with `Tests/`.

**Why.** Returning to Library ▸ Media from another rail row should leave the keyboard on the list's first row. Now and then it ends on the Library pane grip (`#library-browse-library-grip`) instead, where Space collapses the pane and ↑/↓/Enter do nothing for the list. Nobody has to touch anything for it to happen: it depends only on when the Media type list (the facet result) comes back relative to the page of items.

**Symptom in the suite.** Three cases of `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py::test_each_library_switch_lands_on_its_first_row_never_a_grip` fail now and then with focus on that grip: `notes-press-resident-media`, `notes-press-resident-media-rows-held` and `notes-press-resident-media-rows-and-page-held`. They make no user input.

**Measured before this task.** On dev 26fe383c42 with pull request 3985's head ecc729f4e5, those three cases alone, 72 runs a round at four pytest processes at once: 5 to 14 failures in 144 on that code and 6 to 10 with pull request 3993 on top. The plain case also failed two serial whole-file runs. The TASK-43527 session measured about 8 % at six processes on dev bacc7da38f, with and without its own change, and saved 12 failing histories. TASK-43528's third acceptance criterion is unticked because of it.

**What those histories showed, and what they left open.** The request's own first-row follow-up focuses row 0 of the rows Media kept from the earlier visit. The page result's repaint removes that row and Textual's reset moves focus to the Library grip. The facet result's sync arrives while that repaint is running. The grip's focus event then ends the list entry, and nothing puts focus back on a row. The histories did not record which follow-up was replaced or dropped; this task establishes that first.

**Related.** TASK-42422's notes already named the mechanism in passing ("unless a later Media sync queued its own follow-up, which `queue_after_recompose` lets replace it"). TASK-42473 is why the grip's focus event ends the entry once a row has landed, and stays as it is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A forced-order run on unchanged code records every focus write, the list entry's disarm and each follow-up queued on the Media canvas, and the notes name the follow-up that is replaced or dropped
- [x] #2 A return visit to Media whose facet result arrives while the page result's repaint is running ends on the first row; a test forces that order and fails on the current code
- [x] #3 A Media sync that names a control of its own still replaces a queued follow-up; tests pin both halves and each fails under its own mutant
- [x] #4 The three resident-Media cases of the rail-switch first-row test pass in repeated runs under parallel load, compared with unchanged code in interleaved rounds with the load recorded
- [x] #5 No timeout is lengthened, no retry is added and no test node is skipped
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check whether pull requests 3985 (TASK-43527) and 3993 (TASK-43528) have merged, and choose the base: both edit this seam.
2. Reproduce with a forced order on unchanged code. A scratch probe holds the page result until the retained first row holds focus and the facet result's sync is in hand, then runs that sync at the moment Textual's reset parks focus on a pane grip. It records every focus write with its caller, the entry's arm and disarm, every follow-up queued on the Media canvas with what it replaced or joined, and each follow-up that runs.
3. Fix it where that record shows the first-row restore is dropped. No longer timeout, no retry, no skipped node.
4. Pin it in `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`: the forced order (red on unchanged code), and each half of the seam (the armed entry's sync joins a queued follow-up; a sync with a control of its own still replaces it). One mutant run per condition.
5. Compare the three resident-Media cases with unchanged code in interleaved rounds, with the CPU load sampled, and read the histories of the failures on unchanged code against the forced one.
6. Run the rail-switch file, the test files that reach a Media browse sync, `Tests/Architecture`, ruff and preflight. Size-ratchet rows by the exact growth. Notes, lesson, criteria.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Branch `fix/library-resident-media-return-visit-grip`, cut from pull request 3993's head fa4d33177b (TASK-43528, which sits on pull request 3985's head ecc729f4e5, TASK-43527, on dev 26fe383c42). Neither had merged on 2026-12-04. Both edit this seam (`_sync_library_media_browse_state` and the rail-switch test file), and dev had not touched either file since their base, so a branch cut from dev alone would have conflicted with both. This task's own change is the commits after fa4d33177b; the branch has to be rebased when those two land. Everything ran on 2026-12-04 on Windows 10 (Python 3.12.10, Textual 8.2.8, 20 logical CPUs) under the private test profile. Nothing ran on Linux; the pull request's CI is the only Linux evidence.

**What was established first (criterion 1).** A scratch probe (not committed; saved with its histories in the session's shared notes folder) wrapped `set_focus`, `_reset_focus`, the entry's arm and disarm, `on_descendant_focus`, the Media browse sync, and `queue_after_recompose` on the Media canvas, naming each queued follow-up and whether it carried the one before or replaced it. It held the page result until the retained first row held focus with the entry still armed and the facet result's sync in hand, then ran that sync from `loop.call_soon` at the moment Textual's reset landed on a pane grip. On unchanged code (fa4d33177b) it ended on `#library-browse-library-grip` in 3 of 3 runs, each with this record:
1. The request's own follow-up focuses `#library-media-row-0` on the rows kept from the earlier visit (`Widget.focus`, so the write comes from the app's pump). The row's focus event marks the entry as having landed a row. The entry stays armed.
2. The page result's sync finds focus on that row, so it restores it by identity: it queues `_media_restore('#library-media-row-0', focus_first_row_or_arm_entry)` and the canvas repaints.
3. The repaint removes the row. Textual's `_reset_focus` moves focus to the Library grip.
4. The facet result's sync runs before the grip's focus event has reached the screen (in these three runs 2.0 to 4.1 ms after the reset, and 1.8 to 2.5 ms before the screen's handler). The entry is still armed and the sync names no control, so it passes the entry's re-request (`focus_pending_entry`) to `_sync_library_canvas` as an explicit `then`. `queue_after_recompose` puts `_media_restore(None, focus_pending_entry)` **in place of** the follow-up from step 2. This is the write that loses focus.
5. The grip's `DescendantFocus` reaches `on_descendant_focus`. A row has landed, so this is not a reset to wait out (TASK-42473), and the entry is disarmed.
6. The repaints end and the queued follow-up runs: the entry's re-request twice (its generation is superseded, so both do nothing) and `_restore_library_media_focus(None)` (nothing was captured, because a grip never is). Focus stays on the grip.

So the hand-over's unmeasured reading was right about which follow-up goes: the facet sync's `focus_pending_entry` replaces the page result's first-row restore, and it is a no-op once the entry has been disarmed. The disarm in step 5 is TASK-42473's rule working as written. The restore it relies on ("after that, repaints restore focus by identity") is what step 4 had removed.

**The same step in failures nobody forced.** Two interleaved pairs at six pytest processes ran with a lighter in-memory plugin that writes a history only for a failed test. Unchanged code failed 11 of 216 runs of the three cases, and all 11 histories hold the step-4 line (`_media_restore(None, focus_pending_entry) REPLACES default_then_pending(_re_request_armed_list_entry_focus, _media_restore('#library-media-row-0', focus_first_row_or_arm_entry))`) followed by the grip's disarm with a row landed.

**Fix.** The entry's re-request is tied to the entry's generation: it does nothing once the entry is disarmed. A follow-up like that cannot stand in for one that will act, so it now joins the follow-up already queued and runs ahead of it, as the default follow-ups do.
- `UI/Library_Modules/canvas_sync.py`: `_sync_library_canvas` takes `then_composes` (default False). With it, an explicit `then` is queued through `queue_default_after_recompose` (run first, then whatever was queued) and not through `queue_after_recompose` (replace).
- `UI/Library_Modules/library_media_controller.py`: `_sync_library_media_browse_state` passes `then_composes=True` exactly when its `then` is the armed entry's re-request. Every other `then` (a pager control, the first-row request, a focused control's identity) replaces as before, and so does every other caller of `_sync_library_canvas`.
- The same sync already queued the re-request once more as a default (`_re_request_armed_list_entry_focus`, TASK-21242); only the copy passed as `then` replaced.
- With the fix the forced order ends on the first row in 3 of 3 probe runs: the entry's dead re-request runs, then the page result's restore puts focus back (`_restore_library_media_focus('#library-media-row-0')`, marked as the system's own write). `focus_pending_entry` still runs, which is what clears `_library_notes_restoring_focus`.
- No timeout was lengthened, no retry added and no node skipped (criterion 5).

**Tests (criteria 2 and 3).** Three nodes in `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`, which is in the pull request lane's census as a whole file:
- `test_a_facet_result_at_the_page_repaints_reset_keeps_the_first_row` forces the order as the probe did and asserts the state at the held sync (entry armed, focus on a grip, canvas repainting), so a changed hop order fails it instead of passing it. Its entry window is 30 s so that a loaded host cannot close the window before the forced state is reached; the three cases above keep the product's own 2 s.
- `test_only_a_media_sync_with_its_own_control_replaces_a_queued_follow_up[armed-entry]`: an armed entry's sync leaves a queued follow-up in place and still clears the restore guard. `[own-control]`: a sync that names a control still replaces it.
- One run per variant with the final test code: unchanged product code fails the first two and passes `[own-control]`; so do a mutant where the controller never asks and a mutant where the canvas sync ignores the request; a mutant where every explicit `then` composes fails `[own-control]` only; the fix passes all three.

**Under parallel load (criterion 4).** The three resident-Media cases alone, six repeats per process, unchanged product code and the fix in alternating rounds (a script swaps the two product files between rounds; the test file is the same). CPU load of the whole machine sampled every 2 s.

| Pair | Tree | Processes | Failed | CPU % median (min to max) |
| --- | --- | --- | --- | --- |
| 1 | unchanged | 4 | 2 of 72 | 9 (2 to 26) |
| 1 | fix | 4 | 0 of 72 | 11 (3 to 38) |
| 2 | unchanged | 4 | 3 of 72 | 12 (1 to 95) |
| 2 | fix | 4 | 0 of 72 | 31 (14 to 99) |
| 3 | unchanged | 4 | 5 of 72 | 29 (7 to 87) |
| 3 | fix | 4 | 0 of 72 | 25 (10 to 98) |
| 4 | unchanged | 6, event plugin | 6 of 108 | 28 (12 to 54) |
| 4 | fix | 6, event plugin | 0 of 108 | 38 (14 to 93) |
| 5 | unchanged | 6, event plugin | 5 of 108 | 29 (8 to 71) |
| 5 | fix | 6, event plugin | 0 of 108 | 42 (18 to 97) |

Unchanged code: 21 of 432. The fix: 0 of 432. The load was not the same in every round: another session ran pytest on the machine from about the second pair on, at times this session did not control, and the fix's rounds had the higher median in four of the five pairs. On unchanged code the failures were 7 of the plain case, 5 of rows-held and 9 of rows-and-page-held. The whole file, serially, with the fix: 51 of 51, twice.

**Status.** All five criteria are met on Windows. The task is left In Progress: nothing has run on Linux yet, and the pull request's CI will be the first run there.

**Other checks.**
- Covering run: the 72 test files that name a Media browse seam (the rail's Media row, `library-media-row`, `library-media-canvas`, the browse controller or its sync), eight xdist workers, fixed tree, CPU median 46 %: 2,524 passed, 819 failed, 3 skipped. Most of the failures are `RecoveryRequired: raw_source_selection_changed`, which tests without the profile marker raise in a multi-file run before any Library code. All 819 nodes were then rerun with the two product files as the base commit has them: 801 failed there too. The 18 that did not were rerun on both trees, three alternating rounds at four workers: 27 failures with the fix and 26 without, the same count per node for 16 of them. `test_library_phase_c_switch_residency.py::test_library_rail_mode_switch_does_not_rebuild_the_screen` failed 1 of 3 with the fix and 2 of 3 without. `test_library_media_reader_match_nav_t22209.py::test_multi_megabyte_document_match_navigation_timings` failed 3 of 3 and 1 of 3; it reads `#library-media-reader-find` right after the reader's session settles and fails with `NoMatches` on both trees. Alone, in six alternating pairs, it failed 2 of 6 with the fix and 3 of 6 without.
- `Tests/Architecture`, whole directory, four workers: 68 failed, 1,530 passed, 6 skipped on the fixed tree. The same 68 nodes fail with the two product files as the base commit has them (recovery entry points 31, backup owner inventory 19, six `test_module_size_ratchet.py` rows for files this branch does not touch, and 12 in eight other files). The two rows this task moves pass, and so does `test_library_media_wiring.py`.
- Size rows, by the change's own lines (+8 each, in the commit that adds the lines): `library_media_controller.py` 11252 -> 11260 in `test_library_modules_size_ratchet.py`; `canvas_sync.py` 1330 -> 1338 in `test_module_size_ratchet.py` (the file measures 1332).
- `ruff check tldw_chatbook --select F` and `Tests/lint/ruff_gate.py` pass with ruff 0.16.6.
- `./scripts/preflight.sh`: 12 of 13 checks pass. "Canvas Mermaid generated assets" fails on this machine only: it needs Python 3.12.11 and this machine has 3.12.10.
- `Docs/User_Guide/library.md` is unchanged. It already says that entering a list from the rail focuses its first row, which is what now holds on a return visit.

**Found on the way, not changed.**
- A first Media visit can leave `_library_notes_restoring_focus` set. The new forced test's last assertion caught it once in a node that never armed the entry. Forced (the page result applied in the loop pass after the facet result's sync), it stays set in 6 of 6 runs with this change and 5 of 6 without; unforced, in 1 of 6 and 0 of 6. It is the opposite replacement: the page result's explicit first-row follow-up replaces the entry's re-request, the only thing that clears the flag. Real input clears it (`_mark_library_notes_user_interaction`, TASK-32171): in all 12 runs that left it set, a Down key then moved to the second row, selected it and cleared the flag. No user-visible effect was found. Code-driven focus in a test would read as programmatic until then; that was not run.
- Two more follow-ups in the same queue are tied to the entry's generation and still replace. Neither was run. `_sync_library_canvas` queues its own armed re-request with `queue_after_recompose` when the sync has no other follow-up (a Conversations, Prompts or Skills sync without a `then`). The Media exact-return branch (`arm_exact_return`) passes a generation-guarded `then` too; it clears focus first, so the reset that ends this task's entry has no row to remove there.
- With the fix, a follow-up queued before an armed entry's sync now runs after the entry's re-request where it used to be dropped. In the flows read (a rail press, the deep-link Back, a bulk delete or undo that arms the entry) that follow-up is the first-row request or a default restore, and the first-row request keeps TASK-43528's guard. The covering run above is the check that nothing else relied on the drop.

**Files.** `tldw_chatbook/UI/Library_Modules/canvas_sync.py`, `tldw_chatbook/UI/Library_Modules/library_media_controller.py`, `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`, `Tests/Architecture/test_library_modules_size_ratchet.py`, `Tests/Architecture/test_module_size_ratchet.py`, `backlog/docs/lessons-textual.md`, this file.
<!-- SECTION:NOTES:END -->
