---
id: TASK-45086
title: >-
  A facet result during the Media page repaint leaves a return visit's focus on
  the Library pane grip
status: Done
assignee:
  - '@claude'
created_date: '2026-12-04T17:23:00Z'
updated_date: '2026-12-11T00:50:00Z'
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
- [x] #6 The every-route resume walk clears focus only after the route it selected has finished arriving, so a landing still owed when the row is selected (Prompts' sort control, Notes' filter, Media's empty-page Import) cannot fail its set-up; compared with the current walk in interleaved rounds under parallel load with the load recorded, and still failing when route entries never land
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check whether pull requests 3985 (TASK-43527) and 3993 (TASK-43528) have merged, and choose the base: both edit this seam.
2. Reproduce with a forced order on unchanged code. A scratch probe holds the page result until the retained first row holds focus and the facet result's sync is in hand, then runs that sync at the moment Textual's reset parks focus on a pane grip. It records every focus write with its caller, the entry's arm and disarm, every follow-up queued on the Media canvas with what it replaced or joined, and each follow-up that runs.
3. Fix it where that record shows the first-row restore is dropped. No longer timeout, no retry, no skipped node.
4. Pin it in `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`: the forced order (red on unchanged code), and each half of the seam (the armed entry's sync joins a queued follow-up; a sync with a control of its own still replaces it). One mutant run per condition.
5. Compare the three resident-Media cases with unchanged code in interleaved rounds, with the CPU load sampled, and read the histories of the failures on unchanged code against the forced one.
6. Run the rail-switch file, the test files that reach a Media browse sync, `Tests/Architecture`, ruff and preflight. Size-ratchet rows by the exact growth. Notes, lesson, criteria.
7. (2026-12-06, after CI failed the every-route resume walk on 34dc24ee7f; the owner chose to fix it in this pull request.) Check whether this change acts in the failing group, compare the walk on the CI-like trees with and without it, snapshot what is in flight when the walk clears focus, make the walk wait for that, and compare the old and new walk in alternating rounds, with a negative control.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Branch `fix/library-resident-media-return-visit-grip`, cut from pull request 3993's head fa4d33177b (TASK-43528, which sat on pull request 3985's head ecc729f4e5, TASK-43527, on dev 26fe383c42). Neither had merged on 2026-12-04. Both edit this seam (`_sync_library_media_browse_state` and the rail-switch test file), and dev had not touched either file since their base, so a branch cut from dev alone would have conflicted with both. Later that day dev merged its own fix for TASK-43527's subject (TASK-43743), both pull requests were reworked onto it, and this branch was rebased onto pull request 3993's new head 5bb9c5f893 (on pull request 3985's 2808cf7e4e, on dev de9ca3f02b), then on 2026-12-05 onto its next head 69f14e9090 (on pull request 3985's review-pass-5 head 09a6f71d79). The owner replayed it onto c3e8b82049 on 2026-12-06, and on 2026-12-07 it was rebased onto b197881396 (both below). "After dev merged TASK-43743" below says what was run again on those two; everything else in these notes was measured on the first base. This task's own change is the commits after pull request 3993's head, and the branch has to be rebased again when those two land. Everything ran on 2026-12-04 and 2026-12-05 on Windows 10 (Python 3.12.10, Textual 8.2.8, 20 logical CPUs) under the private test profile. Nothing here ran on Linux. On the first push the draft pull request got four checks (F-rule gate, Ratchet gate, merge queue tick, UI latency guardrails) and 22 were skipped; which lanes those were was not read.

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

**After dev merged TASK-43743 (2026-12-04, later).** Dev 39ab807a1e gained its own fix for a loading first page (pull request 3990): an armed Media entry waits for the page inside its window, and stays armed past the window's close while the page loads (about 10 s at most). It does not touch the follow-up queue this task changes, and dev has not changed `canvas_sync.py` or `library_media_controller.py`. The conflict GitHub then reported on this pull request was one row of `Tests/Architecture/test_screen_size_ratchet.py`, from pull request 3985's commits.
- **The race on dev alone.** The three cases on dev 39ab807a1e with no stacked pull request, six processes, six repeats each: 4 of 108 failed (an archive copy of dev, CPU median 39 %) and 1 of 108 (this worktree with dev's two product files, 48 %), all five on the Library grip. With only this task's change on dev: 0 of 108 (38 %). The product diff applies to dev unchanged. On dev alone the new tests and their mutants behave as under **Tests** above, and the rail-switch file passes 34 of 34 (local branch `wip/task-45086-on-dev-alone`, not pushed; the tests there carry their own repaint helper, because `_media_canvas_repainted` comes from pull request 3985).
- **The first stack on the new dev was not pushed.** Rebased as it was, before the two pull requests were reworked, it failed tests of TASK-43527 and TASK-43528 that dev's new rule contradicts: two every time, two more in one of two serial runs of the rail-switch file. One pair at six processes on that tree: unchanged product code 5 of 108, all on the grip (CPU median 56 %); the fix 2 of 108 (82 %, the round took twice as long), neither on the grip. Both were in the test's own set-up visit to Notes: its entry window closed with nothing focused, and no Media sync ran in that window. Cause not established. It did not occur in any other round on any base. Other sessions were running tests on the machine during these rounds.
- **On the reworked stack (5bb9c5f893).** The three commits rebased without a conflict, and the fix commit and the test-comment commit are patch-identical to the ones first pushed. Unchanged product code fails the forced-order test and the armed-entry pin, the mutant where the controller never asks and the one where the canvas sync ignores the request fail the same two, the mutant where every follow-up composes fails the own-control pin only, and the fix passes all three. The rail-switch file, serially: 53 of 53. The three cases in alternating rounds, six repeats per process, the machine otherwise quiet:

| Pair | Tree | Processes | Failed | CPU % median (min to max) |
| --- | --- | --- | --- | --- |
| 1 | unchanged | 4 | 2 of 72 | 9 (2 to 25) |
| 1 | fix | 4 | 0 of 72 | 10 (3 to 24) |
| 2 | unchanged | 4 | 5 of 72 | 10 (2 to 33) |
| 2 | fix | 4 | 0 of 72 | 9 (2 to 26) |
| 3 | unchanged | 6, event plugin | 5 of 108 | 15 (4 to 36) |
| 3 | fix | 6, event plugin | 0 of 108 | 14 (1 to 36) |

  Unchanged code: 12 of 252, all on the grip. The fix: 0 of 252. All five histories the event plugin saved hold the step-4 replacement.
- **Size rows on 5bb9c5f893.** `library_media_controller.py` measures 11260 and its row is 11260 (pull request 3993's 11252 plus this change's 8); `canvas_sync.py` is as before. In the size-row and wiring files the rows this task moves pass; seven `test_module_size_ratchet.py` rows fail, for files this branch has exactly as dev de9ca3f02b has them, under rows it does not change.
- **Lint and preflight on 5bb9c5f893.** `ruff check tldw_chatbook --select F` and `Tests/lint/ruff_gate.py` pass with ruff 0.16.6 (the gate takes `ruff` from PATH; with this machine's global 0.4.5 it reports rules the baseline does not know). `./scripts/preflight.sh`: 12 of 13, the same local-only Mermaid check.
- **Not run again on 5bb9c5f893:** the covering run of the 72 Media test files and the whole `Tests/Architecture` directory.
- **On pull request 3993's next head (this branch's base now, 69f14e9090, 2026-12-05).** Between 5bb9c5f893 and 69f14e9090 pull request 3985's review pass 5 added two key cases to the rail-switch file (`test_a_key_that_leaves_focus_nowhere_is_followed_by_the_late_landing[empty|failed]`) and reworded one comment in `library_media_controller.py`; no other product line changed. The four commits rebased without a conflict, all patch-identical. Unchanged product code fails the forced-order test and the armed-entry pin, the two mutants that never ask fail the same two, the mutant that always composes fails the own-control pin only, and the fix passes all three. The rail-switch file, serially: 55 of 55. One pair of the three cases at six processes with the event plugin, six repeats per process: unchanged code 13 of 108, all on the grip (CPU median 19 %, 3 to 37); the fix 0 of 108 (20 %, 2 to 38). All 13 histories hold the step-4 replacement, after the grip reset and before the grip's focus event disarms the entry. Pull request 3985's two new key cases, one pair at four processes, six repeats: 48 of 48 on unchanged code (CPU median 20 %) and 48 of 48 with the fix (22 %). `library_media_controller.py` measures 11260 against its row of 11260; the size-row, lint and preflight results are as on 5bb9c5f893, with the same seven dev rows failing and the same local-only Mermaid check. Not run on this base either: the covering run and the whole `Tests/Architecture` directory.
- **Replayed by the owner onto pull request 3993's head c3e8b82049 (2026-12-06).** The owner force-pushed these five commits, patch-identical, onto c3e8b82049 (pull request 3993's review fix, on pull request 3985's 8174e6e23b, on dev de9ca3f02b) as 34dc24ee7f, and armed it. Dev's seven stale size rows had been fixed by pull request 3973 and passed.

**The every-route resume walk (criterion 6, 2026-12-06).** CI's run on 34dc24ee7f (merged with dev 280c422607) failed one node, `Tests/UI/test_library_resume_focus_every_route.py::test_every_library_route_lands_its_entry_or_own_row[0]`, in its set-up: `_clear_focus` reported "a parked restore re-landed focus on 'library-prompts-sort'". The walk selects each rail row, disarms the list entry, clears focus and asserts that nothing lands again, then opens and closes F1 and judges where the resume lands. Pull requests 3985 and 3993 passed it at their heads, and no other failed run of that workflow since 2026-12-03 failed it.
- **Not this change in that group.** A probe counting the Media syncs that ask to compose found no Media sync at all in groups 0, 2 and 3, three composing calls in group 1, and two in the forced-order test (the positive control). The walk imports nothing this branch changes.
- **But this change makes Media reach the same set-up race.** Local merges with dev 984335b29e (pull request 3993 + dev, and this branch + dev, built with `git merge-tree`, not pushed), two alternating pairs at three processes, two repeats: the walk failed 5 of 48 without this change, all in group 3 on `library-notes-filter`, and 12 of 48 with it, 9 in group 3 and 3 in group 1 on `library-media-empty-import` (CPU median 38 and 39 %). The Media one is the rail press's owed first-row landing (TASK-43528: owed until the user's own input withdraws it). On the walk's empty library it arms the entry, which lands Import. The walk's disarm and clear are code, not input, so the landing still arrives after the clear. Before this change the facet sync's dead re-request replaced it: the drop this task removes.
- **What was in flight at each clear.** A probe snapshotting state at every `_clear_focus` caught two failures: Prompts' page load still running (`library-prompt-browse`, status `loading`) and Notes' trash load still running (`library_notes_trash`, with the Notes canvas holding a follow-up). In every other clear nothing was running and no canvas held a follow-up, except once on Skills, which passed.
- **Change.** `_walk_routes` now waits, after a row is selected and before the disarm and the clear, until `_route_settled`: no list entry armed, no unfinished worker, and no widget holding a post-recompose follow-up. `_clear_focus` is unchanged and still fails closed on anything that lands after that. The wait is `_until` with its existing 15 s; no timeout lengthened, no retry, no node skipped.
- **Old and new walk in alternating rounds** on this branch + dev 984335b29e, the four nodes, two repeats per process. One process per side at six processes failed at boot with `RecoveryRequired: raw_resources_not_retired`, before any Library code ran (old 6 nodes, new 4); those nodes are left out of the counts.

| Pair | Walk | Processes | Focus re-landed | CPU % median (min to max) |
| --- | --- | --- | --- | --- |
| 1 | current | 3 | 1 of 24 (Notes) | 18 (4 to 43) |
| 1 | waits for its route | 3 | 0 of 24 | 19 (7 to 57) |
| 2 | current | 3 | 1 of 24 (Notes) | 18 (8 to 43) |
| 2 | waits for its route | 3 | 0 of 24 | 18 (4 to 41) |
| 3 | current | 6 | 3 of 42 (Notes) | 33 (9 to 45) |
| 3 | waits for its route | 6 | 0 of 44 | 31 (6 to 43) |

  The current walk: 5 of 90. The new walk: 0 of 92. Rounds take about 3 % longer with the wait (186 to 193 s against 177 to 186 s per process at three processes).
- **Negative control.** With `_land_route_entry` returning False at once (no route entry ever lands), the new walk fails all four nodes and names each miss (for example `(hub): 'library-rail-collapse' is rail chrome`).
- **Other checks.** The whole walk file on this branch + dev: 14 of 14. `ruff check` and `Tests/lint/ruff_gate.py` pass with ruff 0.16.6; `ruff format --check` reports the same 20 lines on the file before and after this change, none of them changed here. `./scripts/preflight.sh`: 12 of 13, the same local-only Mermaid check. The walk's nodes are unchanged in `scripts/ui_pr_gate_census.txt`.

**On pull request 3993's head b197881396 (2026-12-07; this branch's base now).** Pull request 3985 resolved its own conflict with dev in `backlog/docs/lessons-backlog-hygiene.md` (both sections kept) and moved to cccccca41f on dev 75bd08d2d1, with the owner's commit that re-arms a late page only on the list view. Pull request 3993 replayed onto it as b197881396 (its review fix is now 4e73bab901). The seven commits rebased without a conflict, all patch-identical. Checked on the branch merged with dev e45fecf761, as CI tests it, against pull request 3993 merged with the same dev:
- Size-row and Media wiring files: 311 passed. `library_media_controller.py` measures 11260 against its row of 11260 (3993's 11252 plus 8); `canvas_sync.py` 1332 against 1338. Dev's size-row commit since 75bd08d2d1 (6646aa20a0) moves neither row.
- New tests and mutants as before: 3993's code and the two mutants that never ask fail the forced-order test and `[armed-entry]`; the mutant that always composes fails `[own-control]` only; the fix passes all three.
- The rail-switch file serially: 55 of 55. The route-walk file serially: 14 of 14.
- The three resident-Media cases, one pair at six processes, six repeats, event plugin: 3993 + dev 11 of 108, all on the Library grip, all 11 histories with the step-4 replacement (CPU median 19 %, 6 to 87); the fix 0 of 108 (19 %, 3 to 39).
- Pull request 3985's two key cases, one pair at four processes, six repeats: 48 of 48 on both trees (CPU median 21 %).
- The route walk, current and new, one pair at six processes, two repeats: the current walk re-landed 2 of 44 (Notes; one process failed its four nodes at boot with `RecoveryRequired` and is left out; CPU median 32 %), the new walk 0 of 48 (34 %).
- `ruff check tldw_chatbook --select F`, ruff on the four touched files and `Tests/lint/ruff_gate.py` pass with ruff 0.16.6. `./scripts/preflight.sh`: 12 of 13, the same local-only Mermaid check.

**CI at 56c5bd0f3b (2026-12-07).** "Dev smoke and affected contracts" failed pull request 3985's new `test_a_clicked_pane_grip_keeps_focus_when_a_late_page_has_no_row[empty]`: nothing focused right after the test clicked the Library grip. This change was ruled out. It differs from 3993 only when the entry's re-request meets a queued follow-up, and the two follow-ups it then keeps cannot clear focus. Forcing the worst order (the kept first-row follow-up run right after the click) left the grip focused. In interleaved rounds at six processes (CPU median 53 to 56 %), 3993 + dev and this branch + dev each passed 144 of 144; the re-request met a queued follow-up in 83 and 67 of them. Rerunning the failed jobs passed (run 47894880472, attempt 2). Pull request 3985 later made that test wait until the grip can be hit (c4a90900b1, and bf24a2263a here).

**Merged (2026-12-10).** Pull request 4003 merged into dev as dd2ef076d9, head bf24a2263a. The merge queue had rebased it onto dev, so it also carried pull request 3993's TASK-43528 commits into dev. Its CI ran on Linux (run 48549354822; attempt 1 was only the queue's approval hold). "Dev smoke and affected contracts" and "UI Fast Lane (8)" ran the rail-switch file, including the forced-order test, both seam cases and the three resident-Media cases. "Dev smoke", "UI Fast Lane (1)" and "UI Fast Lane (11)" ran the every-route walk. All passed.
- Before that, the queue's run at 250c988980 (dev 9b42222cbc, then still without pull request 3985) failed twice. `test_library_media_side_by_side.py::test_compact_media_viewer_back_survives_targeted_reorder` failed both attempts with focus on `library-browse-library-grip`. `test_library_media_return_settlement.py::test_old_media_deadline_cannot_cancel_new_prompts_list_focus_arm` failed once. Pull request 4002 then changed that reorder test and Media's reorder focus code (387821fcd8, merged 2026-12-09 06:57Z), and the next two heads passed. Whether this change took part in those two failures was not traced. On dev ad87944714 locally, the three reorder variants passed 4 of 4 each.
- `test_old_media_deadline_cannot_cancel_new_prompts_list_focus_arm` fails on this Windows machine without this change. Dev just before the merge (6a4765b199) failed it 3 of 4; the merge (dd2ef076d9) failed it 3 of 4. The Prompts arm is gone after the stale Media callback and one pause: pending False, generation one higher. It passed on Linux at the merged head.

**Status.** Done (2026-12-10, the owner's call after the merge). All six criteria are met. The interleaved rounds under load ran on Windows only; on Linux the evidence is the CI runs above.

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

**Files.** `tldw_chatbook/UI/Library_Modules/canvas_sync.py`, `tldw_chatbook/UI/Library_Modules/library_media_controller.py`, `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`, `Tests/UI/test_library_resume_focus_every_route.py`, `Tests/Architecture/test_library_modules_size_ratchet.py`, `Tests/Architecture/test_module_size_ratchet.py`, `backlog/docs/lessons-textual.md`, this file.
<!-- SECTION:NOTES:END -->
