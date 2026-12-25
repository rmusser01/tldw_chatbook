---
id: TASK-49342
title: >-
  Console: the rail's Character search box drops letters typed while its
  section redraws
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 22:30'
labels:
  - console
  - left-rail
  - bug
dependencies:
  - TASK-49221
  - TASK-49281
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Typing at a normal speed in the "Search chats" box of the Console left rail's Character section loses letters. Seen in the running app on 2026-12-25: "lantern" typed with 120 ms between keys left "la" in the box on commit 63bd975dd8 and "lat" on d87f145a91. The whole word sent in one burst kept every letter.

Each letter starts a search, and each search redraws the section at least twice ("Searching…", then the result). A redraw replaces the search box itself, and until the new one is focused a typed letter reaches no input. It can run a Console shortcut instead.

TASK-33622.6 fixed the same defect for the Conversations filter by keeping that one input across redraws. TASK-38010 covers the Workspaces box and is not part of this task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Letters typed while the Character section redraws all stay in the search box, in order, and none of them runs a screen or app shortcut
- [x] #2 Typing "lantern" at normal speed in the running app leaves "lantern" in the box and shows the results for it
- [x] #3 A redraw that ends after the user moved focus into the search box leaves the focus there
- [x] #4 A background refresh still keeps the text, focus and next key, and Escape still clears a box that holds only spaces
- [x] #5 Clearing a search with Escape still returns to the browse position it was opened from
- [x] #6 Deleting the search back to empty keeps focus in the box, so the next letters typed stay there
- [x] #7 The section grows and shrinks to fit the results when they arrive while the box has focus
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a Pilot test that holds a redraw open and presses letters meanwhile.
2. Keep the mounted search box through a redraw and rebuild only what is below it, as TASK-33622.6 did for the Conversations filter.
3. Run the Character suites and preflight, then type at normal speed in the running app on a scratch profile.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Character section keeps its one search box through every redraw and rebuilds only what is below it, so typed letters always reach the box.

- `Widgets/Console/console_character_context.py`: `recompose` removes and remounts everything except the mounted search box, and a render no longer drops focus while the box has it. A focused box is never written from state, which can be a key behind; an unfocused one still shows the state's query.
- Two causes, both reproduced first. (1) Each redraw replaced the box: with a redraw held open, "l", "a", "n" left "l", and the other two letters ran app shortcuts. (2) Deleting the search back to empty moved focus to the group used before it, so everything typed next ran shortcuts. Now only Escape moves focus back to the list.
- The rail measured the new rows only because refocusing the new box fired a focus event. A kept box fires none, and the section stayed one result high. The browser now asks its section to measure again after each redraw (TASK-33622.6 met the same trap).
- One existing test started a search through the controller while the empty box had focus, which nothing in the app does. It now types into the box.

The Workspaces box (TASK-38010) is unchanged: it belongs to another widget.

Verified on 2026-12-25, on top of d87f145a91 (TASK-49281), because neither PR #4438 nor that branch had merged:

- Running app, scratch profiles, 150 character chats, 120 ms between keys and one round at 250 ms: "lantern" was kept, with its full result list, in 4 of 4 rounds. The base commit kept it in 1 of 4 ("lante", "lalntean" and "lallnteanantern" in the others). Spaces then Escape, and deleting to empty then retyping, also work.
- The new tests fail without the fix and pass with it.
- `test_console_character_context.py`: 85 of 85 pass.
- The other Character suites, run on the fix and the base commit: every failure left on the fix also occurs on the base with the same tests, or did not repeat (`test_character_open_under_quit_question…[owned-enter-size2]` failed once in three runs). They are five teardown-lifetime tests, two of `test_installed_activation_rejects_stale…`, `test_history_reuse…[native-prefix]`, two geometry sizes, and the seven screen-reuse and four rail-content tests that cannot start in a scratch profile (`raw_source_selection_changed`).
- `test_character_shapes_and_controls_settle…[source_size0-pixels]` did start to fail with the fix. On the base it ended before the new rows were measured. Now they are, the portrait shrinks from 42 to 19 rows so everything fits, and the background check had time to replace the state the test pushed. The test holds that check off; all six cases pass.
- `./scripts/preflight.sh` passes.
<!-- SECTION:NOTES:END -->
