---
id: TASK-43743
title: "The Library Media grip-disarm test is red two nightlies running in UI shard 33, and green alone"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:42'
updated_date: '2026-12-03 22:29'
labels:
- follow-up
- ci
- library
- flaky
priority: medium
references:
- Tests/UI/test_library_rail_switch_keeps_reader_and_note.py
- tldw_chatbook/UI/Screens/library_screen.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (2026-11-30, TASK-43741) while reading why the nightlies failed. `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py::test_a_users_own_move_to_a_grip_disarms_the_list_entry[tab-media]` failed in UI Fast Lane shard 33 on both the 2026-11-29 nightly (run 46248510745, job 141304791643) and the 2026-11-30 one (run 46395676822, job 141777363486): "AssertionError: media entry never settled: Button(id='library-media-type-filter' ...". Each was the shard's only red, so it made "UI Fast Lane result: failure" and failed the required aggregate.

On plain dev a1e85a8fc9 the whole function (4 params) passed 4 of 4, twice, serially under the scratch-profile wrapper at load ~19. So it depends on what ran before it in the shard, or on CI speed. TASK-42473 (Done 2026-11-23) changed this focus handler.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is found with evidence: the shard's earlier files (replay that shard's order locally) or a timing budget
- [x] #2 The test or the product is fixed and the node passes in its shard order several times in a row
<!-- AC:END -->

## Implementation Plan

1. Fetch both nightlies' shard 33 logs (read-only `gh run view --log`), rebuild the shard's entry list from the census at the nightly's head, and replay its order locally.
2. Read the failure state (focus on `#library-media-type-filter`, the empty Media page's fallback) back to the entry-focus code; reproduce with a forced delay.
3. Fix where it lives, add a regression test red first, and replay the shard order several times.

## Implementation Notes

Round 31 (ci stream). **Cause: a product race, not the shard's earlier files.**

- **Shard replay (AC#1).** Both nightlies' shard 33 logs (runs 46248510745 / 46395676822, read with `gh run view --log`) failed the same way: `media entry never settled: Button(id='library-media-type-filter' ...)`, after waiting the full 15 s (call 16.4 / 16.95 s), so focus had landed on the type filter and stayed. The 11-30 shard's 71 entries were rebuilt from that nightly head's census (9a352cf608) with its own checker; the node is the 25th item of the rail-switch file, the 4th entry. Replaying the first four entries in order, serially, with the shard's flags, on this branch at load ~30: 36 passed. So nothing earlier in the shard leaks into it here.
- A leaked grip choice is not it either: `[click-media]` does persist `items_open = false`, and the conftest's bootstrap-config restore (TASK-36478) puts it back; forcing the leak makes the next test fail with focus `None`, not on the type filter.
- **The race.** `_focus_library_list_entry` treats a Media list with no rows mounted as empty and lands on `_library_media_empty_list_fallback_target()`, whose last candidate, the toolbar's `type:` filter, is always present. Notes waits for its rows while they load (TASK-41129); Media did not. When the first page arrives after the entry's first attempt (a slower `search_media` on a CI runner), focus lands on the filter, which counts as a landing, and when the rows arrive nothing moves it. Forced reproduction: a 1 s delay in `LibraryMediaBrowseController._search` (temporary, reverted) gives the nightly's exact message.
- **Fix (product).** While the Media browse controller is still loading its page, the entry retries within its armed window (`_retry_library_list_entry_focus_while_armed`), as Notes does; a page that loads empty still lands on the fallback. `tldw_chatbook/UI/Screens/library_screen.py`, +9 lines (see review round 1 for the size row).
- **Test.** `test_a_media_entry_waits_for_a_slow_first_page` (same file): a 1 s slower first page; red before the fix with the nightly's message, green after.
- **AC#2.** The shard's first four entries in order, serially, with the shard's flags (`--timeout=180 --durations=0 --durations-min=0 --tb=short`): 37 passed, three runs in a row (236.6 / 252.9 / 251.7 s) at load 17-21; the node took 4.6-4.75 s each time.
- Covering run (16 Library Media and Architecture files, `-n 2`, load ~18): 403 passed, 132 failed; plain dev 6b4da075a2 with the same command: 402 passed, the same 132 failed (123 of them the known local `RecoveryRequired: raw_source_selection_changed` trap), so no new red; the one extra pass is the new test.
- Added test time: see review round 1 (the new tests now take about 4 s each).

Files: `tldw_chatbook/UI/Screens/library_screen.py`, `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`.

**Review round 1 (2026-12-03).**
- **An empty page later than the window left nothing focused.** With the entry waiting for a loading page, an empty page that settled after the window closed ended at `None` (Lens A's probe; before this task it ended on the type filter). `_expire_library_list_entry_focus` now does for Media what it does for Notes: while the Media page is still loading at the close it keeps the entry armed, one 0.05 s tick at a time, and once the page has settled it lands the entry itself through `_focus_library_list_entry` (first row, or the empty page's fallback), so the page's own later repaint cannot find the entry already disarmed.
- New test `test_an_empty_media_page_later_than_the_window_still_lands`: no media, a 2.5 s first page, a 0.25 s window. Red before the change (`landed on: None`), green after (3.9 s).
- Mutations, each run on that test:
  - without the keep-armed branch: red 2 of 2;
  - without the direct landing: red 2 of 4. The other two passed because the repaint's own re-request won the race the landing closes; a third clause (retry ticks after the page settles) was dropped for that reason, as no test could tell it apart.
- `test_a_media_entry_waits_for_a_slow_first_page` now uses a 0.5 s page and a 2 s window (4x), not a 10 s window it idled through: 3.8 s instead of about 16 s.
- **Size row.** Superseded by review round 2 below.
- Checks: the rail-switch file plus the screen ratchet, `-n 2`: 55 passed.

**Review round 2 (2026-12-03).**
- **The round-1 close still raced the repaint.** Its one direct landing often happened while the empty page's repaint was replacing the fallback target. `_focus_library_list_entry` then handed off to the retry chain, which does nothing past the deadline, and the close disarmed: `None`, about 40% of soaked runs (both lenses).
- **The fix.** Once the page has settled, the close lands the entry and checks on the next tick that the landing held (focus not `None` or a grip). It keeps re-landing, at most `retries` ticks (about 1 s), the Notes branch's bound.
- **Load bound.** The wait while the page loads is now bounded too: `LIBRARY_LIST_ENTRY_FOCUS_LOADING_RETRIES`, about 10 s of ticks. Before, a page that never settled kept the entry armed forever.
- **New test** `test_a_media_entry_stops_waiting_for_a_page_that_never_settles`: search held forever, 0.25 s window, 4 loading ticks; the entry disarms and its timer stops.
- **Mutations:**
  - an unbounded load wait: that test red ("kept the entry armed");
  - no hold check (land once, then disarm): the empty-page test red 13 of 20 at `-n 4`, load 36.
  - A third clause, treating a focused target that is being replaced as not landed, survived its mutation 20 of 20 and was dropped.
- **Soaks** (`-n 4`, process count 1,140-1,180):
  - the empty-page test 100/100 at load 14-19;
  - with the slow-page test, 100/100 (50 each) at load 19-28;
  - the final code (without the dropped clause) 100/100 at load 23-29.
- The stale `ponytail:` comment on `_retry_library_list_entry_focus_while_armed` now says Media and Notes land from the window's close, and only the other list canvases land nowhere past the window.
- **Size row** (same owner rule, dev's row + growth): 33,568 + 52 = 33,620 lines; methods unchanged at 1,315. After rebasing onto dev bacc7da38f (whose TASK-41049 row is 33,569 / 1,316): 33,569 + 52 = 33,621, methods 1,316.

