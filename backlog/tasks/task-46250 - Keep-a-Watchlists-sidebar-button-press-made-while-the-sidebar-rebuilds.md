---
id: TASK-46250
title: Keep a Watchlists sidebar button press made while the sidebar rebuilds
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 19:05'
updated_date: '2026-12-13 08:35'
labels:
  - watchlists
  - ux
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlists sidebar (the left rail) is rebuilt whenever the watchlist tree reloads: after a source check, a read mark, a create, rename or delete. A press on one of its buttons queued just before a rebuild is lost with the old button, because `Button.press` posts `Pressed` to the button itself. A click on New, Rename, Delete, Add source or a tree entry then does nothing, and the user has to click again.

The local review of the Watchlists follow-ups reproduced it on 2026-12-12 with `#wl-tree-new`: the dialog opens when the sidebar is quiet, and not when a rebuild is queued. It is the same fault TASK-45540 and TASK-46020 fixed for the section tabs, and it predates them. The tests work around it (`_press_rail` in `Tests/Watchlists/test_watchlists_collections_screen.py` waits for the rebuild to finish).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A press on a sidebar button made while a sidebar rebuild is pending has its normal effect, shown by a test that fails on the current product
- [x] #2 The sidebar keeps its expansion, tag filter and selection across a reload, as today, and focus stays on the entry that had it (today it falls back to the sidebar itself)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first: a press queued just before the tree is replaced (and before its own recompose), a press on an entry the rebuild removed or disabled, a tag press after the tag list moved, focus across a replacement, focus the user moved meanwhile; plus the same press and focus on the real screen.
2. In `watchlist_tree.py` only (the screen file's size is pinned): a tree button posts its press straight to the tree, which outlives its own recompose; a press or focus caught by something being removed is handed to the same entry in the rebuilt tree, on the queue the rebuild runs on.
3. Drop the `_press_rail` test workaround, run the Watchlists suites on Linux against dev, gates, review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All product changes are in `UI/Watchlists_Modules/watchlist_tree.py`. The screen file's size is pinned exactly, and it is untouched.

- **Where the press was lost.** Textual's removal (`App._prune`) marks the whole removed subtree as pruning, and `display` reads false for it. `Button.press` returns early on a widget that isn't displayed. A `Pressed` that was already queued is still dispatched, but bubbling stops at a parent that is closing. A click queued on the old button was lost at either point. The same applies to the tree's own recompose (expand, tag filter, write switch); a press got through there before only because of message ordering.
- **`_TreeButton`** (every button in the tree) posts `Pressed` straight to its tree, which outlives its own recompose.
- **Replay during a replacement.** When the tree itself is being replaced, the guard at the top of `on_button_pressed` hands the press to `_on_twin`, and so does `press()` when the tree has stopped taking messages. `_on_twin` presses the button with the same id in the rebuilt tree.
  - It is queued on the queue the rebuild runs on: the tree's for a recompose, the screen's for `_drain_surface_refresh`. So it runs after the new buttons are mounted.
  - Tag buttons are matched by their text, because their ids are list positions.
  - A gone entry, or one the rebuild disabled, is not pressed.
  - A rebuild run from anywhere else could finish first; the press is then dropped, as before.
- **Focus.** `on_blur` on a button being removed returns focus to its twin, using `screen.set_focus`. That happens only if the removal took focus to an ancestor (the rail body), and only if focus is still there afterwards. Focus the user moved before or during the rebuild stays where they put it. The expander also keeps focus when its own toggle recomposes the tree.
- **Tests.**
  - Eleven new tree tests in `Tests/Watchlists/test_watchlist_tree.py`, using `_RailApp`, which replaces the tree the way the screen's drain does.
  - Two new screen tests in `test_watchlists_collections_screen.py`: the New dialog opens through a queued reload, and focus, expansion, tag filter and selection survive `_load_tree_data`.
  - Red first: 4 tree tests and both screen tests fail on dev. Every later guard was mutation-checked.
  - `_press_rail` no longer waits out rebuilds. It now skips only a button that is being removed.
- **Linux** (Ubuntu container, Python 3.12.3, against dev `cad94fb818`):
  - Tests/Watchlists: 1090 passed calm; under a load of 28 to 38, two runs, one with a single failure in a test that mounts only the sources pane. dev 1077 passed calm.
  - The Watchlists UI files fail the same 367 tests on dev and here: dev's config red, `RecoveryRequired`.
  - The other failures varied from run to run, on both trees. One Runs Inspector test failed 3 times in 8 here and never in 7 on dev. It never has focus in the sidebar, and on dev one probe run in six never showed its result: filed as TASK-46630.
- **Review.** Two Opus passes. Five Minor findings in all, every one fixed: `set_focus` instead of the deferred `focus()`; the tree passed explicitly when a detached button replays; a stale comment; and tests for focus moved before the removal and for the press replay through the tree.
<!-- SECTION:NOTES:END -->
