---
id: TASK-43528
title: >-
  A Media page result pulls focus to the first row from a control the user moved
  to outside the list while the page loaded
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-30T05:40:00Z'
updated_date: '2026-12-07T17:15:00Z'
labels:
  - library
  - focus
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-43527 (2026-11-29), measured on dev 3fd4756b9f; paths are under `tldw_chatbook/` unless they start with `Tests/`.

**Why.** Pressing the Library rail's Media row starts the Media page and asks for focus on the first row once it arrives. When the list entry is no longer waiting at that moment and focus is on a control outside the Media canvas, the page result still takes focus to the first row. A user who clicked the rail's search box while the page was loading is pulled out of it: focus ends on the first row, so the search box no longer has the keyboard. (What a key typed next then does was not run.) Focus on a control inside the Media canvas is kept.

**Measured on dev.** With the first Media page held 0.6 s and 2.6 s, after a real click and a real Enter on the rail row, a click on `#library-search-input` during the load ended on `#library-media-row-0` in 4 of 4 runs, and in 4 of 4 with TASK-43527's change.

**One more gesture since TASK-43527.** Before it, the list entry put focus on `type:` about 0.13 s into a slow first load, so Tab moved on inside the canvas and was kept. With it, nothing is focused while the page loads, so Tab or Shift+Tab lands outside the canvas and the page result overrides it: 16 of 16 runs with the page held 0.6 s or 2.6 s. The key ends the list entry itself in every run; it is the page result's own first-row request that moves focus.

**Corrected 2026-12-03.** The paragraph above first said the key lands on "the top bar or the navigation bar", and that in 4 more runs Shift+Tab landed on a control inside the canvas and was kept. At 170x48 from a fresh Library both keys land on the rail's Import… button (`#library-ingest-top-button`): Tab 8 of 8 and Shift+Tab 6 of 6 in this task's own probe on 2462f328db. The review of TASK-43527 reported the same button in 4 of 4 runs (one Tab, three Shift+Tab). From Notes, Tab lands on `#library-row-browse-conversations` (2 of 2). A Shift+Tab landing inside the canvas did not reproduce: 0 of 6 here, and 0 of 3 as that review reported.

**Related copy.** `Docs/User_Guide/library.md` says, for a page that empties under the Reader, that focus you had put elsewhere, such as the rail's search box, stays where it is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A click or a key that moves focus to a control outside the Media list while its page is loading is not overridden when the page arrives; tests show it for the rail's search box and for Tab, and fail on the current code
- [x] #2 A first visit that the user leaves alone still lands on the first row, including when the page arrives after the list-entry window has closed
- [x] #3 The rail-switch first-row tests pass in repeated runs under parallel load, with the load recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a forced order on unchanged code: hold `LibraryMediaBrowseController._search`, make the user's move during the hold (a real `pilot.click` on `#library-search-input`, a real `pilot.press("tab")`), release, and record every focus write and where focus ends. Vary the press (code, click, Enter), the start (fresh Library, a visit from Notes) and whether the entry window has closed.
2. Decide the rule from what the probe and the code show, and check both callers that pass `#library-media-row-0` (the rail press and `_load_library_media_list_if_needed`).
3. Fix it in `_sync_library_media_browse_state`'s own branch for that identity, with the request's state in `LibraryMediaState` and its withdrawal at the screen's existing real-input sites.
4. Pin it in `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`: the user's move kept (red on unchanged code), and an untouched visit still landing on the first row after the window has closed. One case per withdrawal site, and a mutant run per condition.
5. Run the rail-switch file, repeated runs of the first-row tests under parallel load with the load recorded, the Tests/UI files that reach the Media list entry, the size ratchets and wiring pins, ruff and preflight. User Guide, notes, ACs, lesson if one generalises.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Branch `fix/library-media-page-result-keeps-outside-focus`, stacked on TASK-43527's branch (`fix/library-media-entry-focus-settles-on-filter`, pull request 3985), because this task file and the Media controller follow-up this guard sits in are not on dev yet. Seven bases so far, and each section says which one its numbers are from:
- 2462f328db (dev bacc7da38f): where the change was built and probed, 2026-12-03.
- ecc729f4e5 (dev 26fe383c42): pull request 3985's review-round head, 2026-12-04.
- 2808cf7e4e (dev de9ca3f02b): pull request 3985 reworked after dev merged its own fix for TASK-43527's defect (TASK-43743, pull request 3990), 2026-12-05.
- 09a6f71d79 (dev de9ca3f02b): pull request 3985 after its review pass 5, a fast-forward from 2808cf7e4e, 2026-12-05. Between the two bases the product files differ in one reworded comment of 3985's (five lines for five), so this branch's product code is the same on both; see "The replay onto 09a6f71d79".
- 8174e6e23b (dev de9ca3f02b): the owner's TASK-43527 review commit on 09a6f71d79 (the re-arm in 3985's step also needs the screen attached; two test waits tightened), 2026-12-06. The owner rebased this branch onto it and added a review commit of their own (`c3e8b82049`, see "The owner's review commit").
- 293a98e261 (dev 27776ffd51): pull request 3985 rebased onto dev after the merge queue evicted it, the owner's commit included, 2026-12-06. This branch was replayed onto it on 2026-12-07; see "The replay onto 293a98e261".
- cccccca41f (dev 75bd08d2d1): pull request 3985 rebased onto a newer dev, plus the owner's commit that re-arms its late-page landing only in the list view (`view == "list"` in place of `view != "trash"`), 2026-12-07. This is the base of the code as pushed; see "The replay onto cccccca41f".

Everything ran on Windows 10 (Python 3.12.10, Textual 8.2.8) under the private test profile. The one Linux result is a CI run of the previous head (see "Linux").

**Status.** Criteria 1 and 2 are met on this branch. Criterion 3 is met on this branch together with TASK-45086's fix of the resident-Media race (draft pull request 4003, stacked on this branch), not on this branch alone. On 2026-12-04 the owner decided that criterion 3 waits for that fix and is not accepted on a matched comparison with the base; on 2026-12-05 the owner had the rounds run here on this branch with the fix applied, and it was ticked on those (see "With TASK-45086's fix"). So it holds once pull request 4003 merges. The rounds were repeated on 293a98e261 and, one round each, on cccccca41f, with the same result (see the two replays). The task stays In Progress; whether it is Done is the owner's call.

**What dev's own fix changed for this task (read on dev de9ca3f02b, then measured).** TASK-43743 keeps a Media list entry waiting while its first page loads: inside the 2 s window, and past its close for a bounded number of ticks (about 10 s) when nothing holds focus or only a pane grip does. It does not touch the Media controller's own first-row follow-up, and a key or a focus move still ends the entry. So the defect of this task is still on dev: with dev's three product files in place of this branch's, the four "user's move" nodes fail and the other five pass (1 run, the same result as on 2808cf7e4e).
- The rebase conflicted in one place, the `LibraryScreen` size row. This branch's four `library_screen.py` hunks applied to dev's file unchanged.
- One pin had to change. `...lands_on_the_first_row_after_the_window[fresh]` closed the window with `_expire_library_list_entry_focus()` and then expected the entry to be over. On dev that call keeps a fresh visit's entry armed while the page is held, and the node failed 1 of 1 on the rebased tree ("The entry window never closed"). The test now makes the call the entry's last tick makes, `_expire_library_list_entry_focus(loading_retries=0)`, and is named `...after_the_entrys_wait`. The other eight nodes are unchanged.

**The replay onto 09a6f71d79 (2026-12-05).** Pull request 3985's review pass 5 added `test_a_key_that_leaves_focus_nowhere_is_followed_by_the_late_landing[empty | failed]` (a key with nothing focused ends the entry, and a page with no row still lands its recovery control) and reworded the comment above its own step in the follow-up this guard sits in front of.
- One textual conflict: the User Guide sentence both branches changed. The paragraph now has 3985's wording, then this task's sentence.
- The size rows did not move: `library_media_controller.py` is still 11252 lines and `library_screen.py` 33642 lines and 1317 methods (measured; the pins pass).
- Read before running: in 3985's new nodes the key withdraws the request, so the guard asks `library_focus_is_held`; with nothing focused that is False, and 3985's step runs unchanged.
- Red/green, the nine nodes plus 3985's two, serial, one run a tree: with the fix 11 of 11. On 09a6f71d79's product files the four "user's move" nodes fail and the other seven pass. On dev de9ca3f02b's product files the same four fail, 3985's two fail too (dev has no step of 3985's for a page with no row), and the other five pass.
- The whole file (52 nodes), serial, fix and base alternated, two runs a tree (CPU median 6 % in all four): 52 of 52 with the fix both times; on the base the four nodes red by design failed and the other 48 passed, both times. No run lost nodes to the profile error.
- Not repeated on this base: the mutants, the load rounds, the resident-Media rounds and the covering runs. They ran on 2808cf7e4e, where this branch's product code is the same.

**The owner's review commit (`c3e8b82049`, 2026-12-06; `4e73bab901` after the replay onto cccccca41f).** In `get_focusable_widget_at`, a pending list entry is now disarmed for the Media row as it already was for Notes, so a click during a Media entry's wait ends the entry before Textual moves focus. One line, 101 characters; the ruff gate passes with it. Measured on 293a98e261: with that line alone reverted, the rail-switch file passed 52 of 52 (one serial run), so no test there pins it.

**The replay onto 293a98e261 (2026-12-07).** The owner's head `c3e8b82049` (this branch's five commits rebased onto 8174e6e23b, plus the owner's review commit) was replayed with `git rebase --onto 293a98e261 8174e6e23b`: six commits, no textual conflict. Between de9ca3f02b and 27776ffd51 dev changed the Media controller's return-to-the-list receipts (`5f40a74499`, net zero lines) and the ChatScreen size row; the size rows of this branch's files did not move (11252; 33642 lines, 1317 methods). The machine was busier than in earlier rounds (other work running), so CPU medians below are higher; fix and base were alternated as before.
- Red/green, the nine nodes plus 3985's two, serial, one run a tree: with the fix 11 of 11; on 293a98e261's product files the four "user's move" nodes fail and the other seven pass; on dev 27776ffd51's product files those four and 3985's two fail, the other five pass.
- The seven mutants, one run each: each fails only its own node(s), as on 2808cf7e4e.
- The whole file (52 nodes), serial, alternated: first round 52 of 52 with the fix (CPU median 8 %) and the four by-design failures on the base (20 %). Second round (30 % on both): with the fix 50 of 52, on the base 47 of 52. Both trees failed `test_media_item_survives_a_rail_round_trip` ("Library sources did not answer · waited 5 s", the Notes tree never mounted); it then passed 2 of 2 more runs on each tree. The fix run also failed `notes-press-resident-media-rows-and-page-held` on the Library grip, the race of TASK-45086.
- Pins: 393 passed, 1 failed. The seven module-size rows dev had over budget pass on 27776ffd51. The one failure, `test_the_way_back_to_a_deleted_origin_warns_and_writes_nothing`, failed with the same "sources did not answer" message and then passed 2 of 2 more runs on each tree.
- Dev's changed `Tests/UI/test_library_media_reader_shell.py` plus the owner's tightened `test_library_media_complete_facets_commit_during_initial_recovery`, four workers (CPU median 44 %): 45 of 45 with the fix, 44 of 45 on the base. `test_compact_reader_keeps_every_toolbar_action_inside_reader` failed 1 of 3 runs on each tree, each time with `#library-media-reader-more` outside the reader's region: a layout assertion, not focus.
- Criterion 3 again, this branch with and without pull request 4003's two product files (its change `c3e8b82049..7449fd6ff0`, the same lines as before, applied as a patch; nothing committed), alternated:
  - First-row nodes (44 a process), two processes, two rounds: 176 of 176 with the race fix (CPU median 34 %, 30 %) and 176 of 176 without (32 %, 33 %).
  - Four processes, two rounds: with the race fix 315 passed and none failed on Library code; one process lost 37 nodes to `RecoveryRequired: raw_resources_not_retired` after 7 had passed (38 %, 41 %). Without it 351 of 352 (40 %, 42 %), the one failure `notes-press-resident-media-rows-and-page-held` on the Library grip.
  - The three resident-Media cases alone, four processes x 6, two rounds of 72: 144 of 144 with the race fix (37 %, 23 %); 139 of 144 without (44 %, 33 %), all five on the Library grip.
- `ruff check tldw_chatbook --select F` clean; ruff gate `RATCHET OK` with the pinned 0.16.6; `./scripts/preflight.sh` 12 of 13 (the Mermaid check, as before). Not repeated on this base: the 18-file covering run and all of `Tests/Architecture`; nothing ran on Linux.
- Not pushed: before it was, pull request 3985 moved to cccccca41f.

**The replay onto cccccca41f (2026-12-07).** The owner chose "Push the replay". Pull request 3985 had meanwhile been rebased onto dev 75bd08d2d1 (its six commits unchanged as patches) and gained the owner's commit `cccccca41f`, one line in 3985's own step after this task's guard: the late-page re-arm now needs `view == "list"`. The 37 dev commits between 27776ffd51 and 75bd08d2d1 change none of this branch's files. The scratch branch was replayed with `git rebase --onto cccccca41f 293a98e261`: seven commits, no textual conflict, size rows unchanged. CPU median 7 % for the serial runs, 13 to 21 % for the rounds.
- Red/green, the eleven nodes, one run a tree: 11 of 11 with the fix; the four by design on cccccca41f's product files; those four and 3985's two key nodes on dev 75bd08d2d1's.
- The seven mutants, one run each: each fails only its own node(s).
- The whole file serial, one run a tree: 52 of 52 with the fix; on the base only the four by design.
- Pins: 394 of 394.
- Criterion 3, one round each, with and without pull request 4003's patch: first-row nodes at four processes 176 of 176 on both; the three resident-Media cases alone (four processes x 6) 72 of 72 with the race fix and 68 of 72 without, all four on the Library grip. No run lost nodes to the profile error.
- Ruff gate `RATCHET OK`; `ruff --select F` clean. The first run straight after the rebase reported two F811 in `Chat/console_agent_bridge.py`, a file this branch does not touch; a second run and a `--no-cache` run were clean, and dev's copy is clean, so it was taken for a stale cache. Preflight 12 of 13 (Mermaid).
- Pushed with a lease on the owner's head `c3e8b82049`. Pull request 4003 (head 7449fd6ff0, on `c3e8b82049`) needs its own replay after it.

**Forced order on unchanged code (2462f328db).** A scratch probe (not committed) held `LibraryMediaBrowseController._search`, logged every `set_focus` with its caller, each disarm of the list entry and each call of the screen's input funnel, made one move during the hold and released the page. 62 runs, varying the press (code, real click, real Enter), the move, the start (fresh Library, a visit from Notes) and whether the 2 s entry window was left to close:
- A real click on `#library-search-input` during the load ended on `#library-media-row-0` in 9 of 9 runs where the click hit the box. Tab ended there in 10 of 10 (it lands on `#library-ingest-top-button` from a fresh Library and on `#library-row-browse-conversations` from Notes), Shift+Tab in 6 of 6.
- Left alone, the visit ended on the first row in 10 of 10, 7 of them with the page released after the window had closed by itself.
- The trace names the write: the page result's own follow-up calls `_focus_library_control("#library-media-row-0")`. The user's move had already ended the list entry (`on_descendant_focus` for a click, `on_key` for a key).
- `/` goes to Media's own filter, inside the canvas, and was kept (4 of 4). F6 moved nothing during the load (4 of 4).
- Back from a deep-linked item, the second caller (`_load_library_media_list_if_needed`): a click on the search box and a Tab (onto `#nav-console`) were pulled to the first row the same way (1 run each).

**Where the press leaves focus, which decided the rule (2462f328db).**
- Fresh Library: nothing is focused while the page loads, after a code press, a real click and a real Enter alike (49 of 49 runs). The rail press repaints the rail, the pressed row is removed, and Textual's reset leaves focus unset.
- From Notes: the pressed rail row keeps focus (13 of 13), and a page that arrives after the window lands on the first row from there (2 of 2 probe runs, and the pin).
- Back from a deep-linked item: focus sits on `#nav-home`, and the late page lands from there (1 run).

**Rule.** The first-row request is a landing that waits on a load. The user's own input after the request withdraws it, as it ends the list entry and as it withdraws the Notes landings that wait on a load. A withdrawn request leaves alone focus that is held on a live control. It still lands when nothing holds focus, and when only a pane grip does that no click or Tab chose.

Why not the rule of `_land_library_media_emptied_page` (leave alone any focus outside Media's panes): the pressed rail row and `#nav-home` are outside Media's panes too, on visits nobody touched, and Textual's own reset moves focus to the previous control in the focus chain when the focused one is removed (`Screen._reset_focus`, read from the installed source). Where focus sits does not say whether the user moved it. The screen already records real input in one place for landings that wait on a load, `_withdraw_library_notes_pending_focus_handoffs` (keys, mouse, wheel, the priority focus actions, suspend), under the ruling that it is never fed from `on_descendant_focus`. The grip clause is TASK-41600's rule for Notes: a grip counts as chosen only when it is the control the user's click or Tab put focus on (`_library_input_focus`).

**Fix.**
- `LibraryMediaState.first_row_landing_owed`: set in `_request_library_media_browse` when the request carries `#library-media-row-0` (both callers go through it), replaced by any newer request.
- Cleared at the real-input funnel, and in `get_focusable_widget_at`, which Textual calls only while forwarding a mouse press, before it moves focus (pinned by `test_textual_calls_get_focusable_widget_at_only_to_forward_a_press`). A click's `on_mouse_down` reached the screen 31 to 47 ms after the focus write in three traces.
- `_sync_library_media_browse_state` guards that identity's follow-up, pull request 3985's `focus_first_row_or_arm_entry`: this task's guard runs first, then 3985's step, unchanged. The guard reads the flag after the repaint, so an input that arrives while the canvas repaints still counts. Every other identity keeps its branch unchanged.
- The guard covers the request's own landing only. With focus on the first row itself, every Media sync takes that row's identity to put focus back after the repaint, and that restore always runs (`restores_focused_control`).
- One host member, `library_focus_is_held`, wired like the other 43 shell services: nothing focused is not held, and a pane grip is held only when the user's click or Tab chose it.
- No timeout was lengthened, and no test was retried or skipped.

**Red/green on 2808cf7e4e (repeated on 09a6f71d79, see the replay).** Nine new nodes in `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`.
- `test_a_users_move_while_the_media_page_loads_is_kept_when_it_arrives[search-click | search-click-ahead-of-its-mouse-down | tab | click-on-a-pane-grip]`: the page is held and a real `pilot.click` or `pilot.press` is made during the hold. After the move every focus write is recorded, and none may hit a Media row. The first row must be mounted and reachable, so the landing was possible.
- `test_a_media_visit_left_alone_lands_on_the_first_row_after_the_entrys_wait[fresh | from-notes | fresh-then-a-key-that-moves-nothing | fresh-then-a-key-and-a-grip-nobody-chose]`: the entry is ended as its last tick ends it, then the page is released.
- `test_a_repaint_restores_a_focused_first_row_after_the_users_input`: after a key, a repaint with the first row focused puts focus back on it, with the Library grip made unfocusable so that Textual's reset lands on a rail control.
- On 2808cf7e4e the four "user's move" nodes fail and the other five pass: they pin what must not change. On dev de9ca3f02b's product files, the same.
- With the fix: 9 of 9.
- One mutant per condition, each failing only the nodes named (one run each):
  - the funnel does not withdraw: `tab`;
  - `get_focusable_widget_at` does not withdraw: `search-click-ahead-of-its-mouse-down`;
  - the landing ignores the input and keeps any held focus (the location rule): `from-notes`;
  - a withdrawn request never lands: both `fresh-then-a-key-...` nodes;
  - a grip Textual parked counts as held: `...-a-grip-nobody-chose`;
  - no grip ever counts as held: `click-on-a-pane-grip`;
  - the guard also applies to a restore: the repaint node.
- The scratch probe with the fix was last run before the first rebase (33 runs on 2462f328db): click on the search box kept 4 of 4, Tab kept 4 of 4, left alone on the first row 4 of 4, a second press of the Media rail row on the first row 4 of 4; Back from a deep-linked item: left alone on the first row, click kept, Tab kept.

**A gap in this task's own guard, found by reading the merged function (ecc729f4e5).** At first the guard also ran when the follow-up restored a focused first row. After any key or click of the user's it would have skipped that restore whenever Textual's reset had left focus on a control other than a pane grip. No run showed it: at 170x48 the reset lands on the Library grip, which the guard does not count as held. The ninth node makes the grip unfocusable to stand for a layout without one. Whether a shipped layout has no grip before the canvas was not checked.

**What a user sees change beyond the criteria.** A key that moves nothing (F6 found no pane to go to during the load; a letter), pressed while focus sits on the pressed rail row on a visit from Notes, now leaves focus on the rail row when the page arrives (4 of 4 probe runs on 2462f328db). On unchanged code it went to the first row (3 of 3). This follows the list entry's own rule, where any key ends the pending landing, and matches Notes, Prompts and Skills, which have no second landing. It is not pinned by a test. By the code the wheel and a click on empty space withdraw the request the same way; neither was run. On a fresh Library the same key leaves nothing focused, and the row still lands (the `fresh-then-a-key-that-moves-nothing` pin).

**Under parallel load (criterion 3), on 2808cf7e4e (this branch's product code as pushed).** CPU load sampled every 2 s over each round; fix and base alternated.
- The file as a whole (50 nodes with the fix), serial with the lane's flags (`--timeout=180`, no xdist): four runs with the fix passed 50 of 50 (CPU median 5 % in the three that were sampled). Two more runs with the fix, and one of two on 2808cf7e4e, lost every later node to `RecoveryRequired: raw_resources_not_retired` once an older test early in the file had finished (47, 45 and 44 nodes): a test-profile error of this machine, raised before any Library code. The other base run failed only the four nodes that are red there by design.
- The file's first-row nodes, each process running all of them (42 with the fix; 38 on the base, which leaves out the four that are red by design): two processes at once 84 of 84 with the fix (8 %) and 76 of 76 on the base (9 %); four at once 167 of 168 with the fix (15 %) and 152 of 152 on the base (15 %). The one failure is `notes-press-resident-media-rows-and-page-held`, ended on the Library grip.
- Both tasks' new nodes (19 a process), six processes at once: 114 of 114 (28 %).
- The three resident-Media cases of `test_each_library_switch_lands_on_its_first_row_never_a_grip` alone (`notes-press-resident-media`, `-rows-held`, `-rows-and-page-held`), 72 runs a round at four processes, four rounds a tree (CPU median 8 to 9 %): 271 of 288 with the fix (5, 4, 4 and 4 failures) and 275 of 288 on 2808cf7e4e (2, 2, 5 and 4). Every failure ends on the Library grip; `-rows-held` never failed.
- Whether the guard can act in those cases was measured, not argued: a scratch probe ran them 72 more times with the fix and logged every write of the flag and every time the guard asked whether focus is held. 4 of the 72 failed. In all 72 the flag was set at the two rail presses and never cleared, and the guard never asked (it asks only once the request has been withdrawn). In these cases the fix runs the same follow-up as the base.
- That race has its own task and fix: TASK-45086, draft pull request 4003, stacked on this branch. Criterion 3 waited for it by the owner's decision.

**With TASK-45086's fix (criterion 3), 2026-12-05, on 69f14e9090.** The fix was taken from commit c96472e4a2, pull request 4003's rebase onto this branch's 69f14e9090, which was its session's local commit when the rounds started and is pull request 4003's head since. It changes two product files, the Media controller and `canvas_sync.py`. For each "race fix" round those two files were put in from c96472e4a2, and every other file stayed as this branch has it, the test file included; nothing was committed. "This branch" rounds ran the branch unchanged. Same nodes on both, rounds alternated, CPU load sampled every 2 s:

| Run | With the race fix | This branch alone |
|---|---|---|
| The first-row nodes (44 a process, the three resident-Media cases among them), two processes, two rounds | 176 of 176 (CPU median 10 % and 9 %) | 176 of 176 (9 %, 9 %) |
| The same, four processes, two rounds | 352 of 352 (16 %, 16 %) | 352 of 352 (17 %, 16 %) |
| The three resident-Media cases alone, four processes x 6, two rounds of 72 | 144 of 144 (10 %, 8 %) | 137 of 144 (3 and 4 failures; 10 %, 9 %) |

- All seven failures ended on the Library grip (`#library-browse-library-grip`), six of them in the plain `notes-press-resident-media` case and one in `-rows-and-page-held`. No run lost nodes to the profile error.
- The 44 nodes are the 42 first-row nodes of the earlier rounds plus pull request 3985's two new key nodes.
- Not run with the fix: pull request 4003's own new nodes (its session ran them, on its own tree), anything on Linux, and the combined tree merged with a newer dev.

Earlier bases, for the record:
- ecc729f4e5, final code of that round: the whole file serial 48 of 48 twice; the first-row nodes at two processes 80 of 80 and at four 160 of 160; both tasks' 17 new nodes at six processes 102 of 102; the three resident-Media cases alone, 72 runs a round at four processes, 138 of 144 with the fix and 139 of 144 without.
- 2462f328db: two processes 186 of 186 with the fix and 106 of 108 without; four processes 215 of 217 with the fix, plus one process that lost 23 nodes to `RecoveryRequired: raw_resources_not_retired` (a test-profile error raised before any Library code), and 216 of 216 without; the three resident cases alone 142 of 144 and 140 of 144. A scratch probe logged every write of the flag over 72 runs of the resident cases with the fix: set at the two rail presses, never cleared.

**Covering runs.**
- 2808cf7e4e, eighteen files at `-n 6`: the sixteen from the earlier base that call the input handlers or build the screen without its constructor, plus `Tests/UI/test_library_shell.py` and `Tests/UI/test_destination_shells.py`, which dev or pull request 3985 changed. With the fix 1,366 passed, 150 failed, 1 skipped, 1 error (15 min, CPU median 31 %); on the base 1,362 passed, 154 failed, 1 skipped, 1 error (16 min, 28 %). 146 nodes fail on both trees, 123 of them from this machine's trap for tests without the `bootstrap_profile` marker (`RecoveryRequired: raw_source_selection_changed`).
  - Five nodes failed only with the fix. Run three more times on each tree, alternated, none is this change's: `test_library_shell_blank_note_autosaved_then_emptied_still_gcs_on_back` failed 3 of 3 with the fix and 2 of 3 on the base; `test_library_ingest_progress_tick_updates_only_reserved_line_in_place` 1 of 3 on each; `test_a_genuine_conflict_offers_a_working_refresh` 0 of 3 with the fix and 2 of 3 on the base; `test_items_opened_beside_an_open_artifact_take_the_stage[size2]` and `test_library_media_durable_mutation_gates_and_refreshes_applied_scope[False]` did not fail again on either.
  - Nine nodes failed only on the base: six by design (the stand-in assertions this branch adds) and three `test_library_shell.py` nodes that were not run again.
- 2808cf7e4e, all of `Tests/Architecture` at `-n 4` with the fix: 1,529 passed, 68 failed, 6 skipped. The eleven files that hold the 68 were then run on both trees: the same 68 nodes fail on the base, none differs. Seven are the module-size rows below; why the other 61 fail here was not looked into.
- 2462f328db, 73 `Tests/UI` files that enter the Media list, name the changed sites or are `test_library_media*.py`, at `-n 6` (72 min, CPU median 48 %): 2,466 passed, 539 failed, 1 skipped; 516 of the 539 fail on unchanged code too, most from this machine's trap for tests without the `bootstrap_profile` marker (`RecoveryRequired: raw_source_selection_changed`). Four nodes were this change's doing: `test_input_on_key_never_sees_withdraws_a_pending_down[action_focus_next | action_focus_previous | on_mouse_scroll_down | on_mouse_scroll_up]` (`Tests/UI/test_library_notes_filter_fast_path_and_draft_extended.py`, in the PR gate census) hands a stand-in screen with no Media state to the handlers that call the funnel. The stand-in now carries it and the test asserts that each of the four sites clears the flag. The two stand-ins in `Tests/UI/test_library_notes_riders_trash.py` got the same. Not repeated on a later base. Of the 249 test files dev changed between 26fe383c42 and de9ca3f02b, four name `LibraryScreen` and none calls those handlers or the funnel (searched by their names; the only matches are notes in the size-ratchet file).

**Checks, code as pushed (09a6f71d79; the same results on 2808cf7e4e).**
- The screen, Library-modules and module size ratchets, the Media wiring pins, the stand-in host test and the two edited Notes test files (7 files): 387 passed, 7 failed. The seven are `test_module_size_ratchet.py` rows for files this branch does not touch (`agent_service.py`, `console_provider_gateway.py`, `AgentRuns_DB.py`, `ChaChaNotes_DB.py`, `LLM_API_Calls.py`, `notes_sync_runtime.py`, `Personal_Context/repository.py`); all seven are over budget on dev de9ca3f02b.
- `ruff check tldw_chatbook --select F` passed; `Tests/lint/ruff_gate.py` with the pinned ruff 0.16.6: RATCHET OK. The gate runs whichever `ruff` is first on PATH; this machine's PATH has 0.4.5, which reports rules the baseline does not list, so the pinned one has to be put first.
- `./scripts/preflight.sh`: 12 of 13 checks pass. "Canvas Mermaid generated assets" fails on this machine only (it needs Python 3.12.11; this machine has 3.12.10).

**Size (on dev de9ca3f02b).** `library_screen.py` 33621 (dev's row) -> 33642 lines, 1316 -> 1317 methods; `library_media_controller.py` 11224 (pull request 3985's row) -> 11252 lines. Both ratchet rows are raised by exactly that, each with a dated note. The replay onto 09a6f71d79 left both counts as they were. `LibraryMediaState` has 90 fields (was 89), the media host 44 shell services (43), the controller 87 bound names (86); each pin is raised by one.

**Lane time.** Nine nodes in a whole-file census entry, so `scripts/ui_pr_gate_census.txt` is unchanged. The nine nodes took 49 s as one filtered serial run here, start-up included; the whole file took about 250 s here with 50 nodes on 2808cf7e4e, and about 360 s with 52 nodes (pull request 3985's twelve) on 09a6f71d79, the same on the base as with the fix (four runs, 358 to 361 s). Where the extra time went was not looked into.

**Linux.** One result, from before this rebase: the CI run of head fa4d33177b (run 47304313626, 2026-12-04) ran the rail-switch file alone in its "Dev smoke" job and passed 48 of 48. That run was cancelled from the owner's account with nine UI shards unfinished, and its three failed checks were dev's: seven module-size rows, and one Study flashcards test that is still red on dev de9ca3f02b (pull request 3998 is open for it). Since dev a68a410b68 the test workflow skips its jobs on a draft pull request, so the code as pushed gets the Lint and Perf Guard workflows only and has no Linux run of these tests.

**Docs.** `Docs/User_Guide/library.md`: one sentence after pull request 3985's, in the keyboard section. Lesson in `backlog/docs/lessons-textual.md`, with one bullet added on 2026-12-05 about the pin that dev's fix made stale. The description's sentence on where a Tab lands was corrected (see "Corrected 2026-12-03" there).

**Not verified.**
- Linux, for the code as pushed (see "Linux").
- The real app against a real media database. The evidence is the mounted Library screen under the test harness with the page held.
- The wheel, Shift+F6 and a dialog opened over Library during the load. They reach the same funnel by the code; none was run in the mounted app. A unit test covers the two wheel handlers and the two focus actions on a stand-in.
- The deep-link Back caller has probe runs only (3 on each tree, on 2462f328db), no committed test.
- A grip reached through the narrow-terminal Tab path in `on_key` is not recorded in `_library_input_focus`, so it would count as nobody's. Not run; the Notes rule this copies has the same gap.
- A user's move made while dev's longer entry wait is still running after the window has closed (2 s to about 12 s into a slow load). By the code it is the same path as a move inside the window: the key or the focus move ends the entry and withdraws the request. The pins make their move inside the window.

**Same shape elsewhere, not changed.**
- A page asked for by the pager or the filter box takes focus back from the rail's search box, on unchanged code and with this change alike (1 probe run each, on 2462f328db): after Next, focus ends on `#library-media-next` when page 2 arrives; after typing in the Media filter, focus is written back to `#library-media-filter` before the page arrives. Filed as TASK-45013.
- Two cases TASK-43527's notes record from its review, in this seam and not changed here either: a return visit by a real click whose page has no row and settles after the entry's wait leaves focus on the Media rail row; and Library's resume re-check lands on `type:` over a Media list that is still loading. Neither was run here.

**Files.** `tldw_chatbook/UI/Library_Modules/library_media_controller.py`, `tldw_chatbook/UI/Library_Modules/library_media_state.py`, `tldw_chatbook/UI/Screens/library_screen.py`, `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`, `Tests/UI/test_library_notes_riders_trash.py` and `Tests/UI/test_library_notes_filter_fast_path_and_draft_extended.py` (stand-in screens gain the Media state the funnel now writes), `Tests/UI/test_library_media_controller_stand_in_host.py`, `Tests/Architecture/test_library_media_wiring.py`, `Tests/Architecture/test_screen_size_ratchet.py`, `Tests/Architecture/test_library_modules_size_ratchet.py`, `Docs/User_Guide/library.md`, `backlog/docs/lessons-textual.md`, and the TASK-45013 task file.
<!-- SECTION:NOTES:END -->
