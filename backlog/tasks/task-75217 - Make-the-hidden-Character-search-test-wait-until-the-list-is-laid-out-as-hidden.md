---
id: TASK-75217
title: Make the hidden Character search test wait until the list is laid out as hidden
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 21:40'
updated_date: '2026-12-30 21:40'
labels:
  - console
  - tests
  - flaky
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_a_search_refreshed_while_hidden_shows_its_results_on_opening` failed once with 0 result rows instead of 8. The Console's Character list does not draw while it is hidden and catches up when Textual sends it a Show event. Textual sends none when the list is hidden and shown again before a layout, so the list stays as it was. It had to be settled whether the app can hide and show the list that fast, or only the test. ADR required: no. Reason: test-only change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 It is recorded whether the app itself can leave the Character list undrawn by hiding and showing it before a layout
- [x] #2 The conditions that gave 0 rows are reproduced: the old test fails under them and the new one passes
- [x] #3 The app's behaviour is unchanged: only the test and this task change
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hide and show the list on the real Console with no layout in between, by each route the app has
2. If the app always draws the list, make only the test wait for the layout after hiding
3. Force the failure in the old test, then run the new one the same way
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The app cannot do it, so only the test changed.** Textual sends Show only to a widget that is missing from its last layout map. Only two things hide the Character list: collapsing its section and closing the left rail. Both also hide the section's body, and `ConsoleLeftRail.apply_section_open` draws the waiting snapshot itself when it opens a hidden body. It does not wait for Show.

Checked on the real Console, with a new snapshot arriving while the list was hidden:

- Section collapsed and opened, and rail closed and opened, with no layout in between: the newest chats are drawn.
- The same two with a dialog over the Console, where layouts still run: drawn.
- Rail closed when Console starts, opened later: drawn, because the first sync after start hides the body too. At 90 columns the section body itself stayed hidden under an open header. That is a separate, older bug: Character became open while the rail was closed, and opening the rail restores the body's saved hidden state.
- Rail hidden and shown by setting `display` directly, which no app code does: not drawn. This is what the test did with the list.

**How the test got 0 rows.** It takes two things at once. The search's last render is still running when the list is hidden, and draws "Refreshing…" between the refresh's two snapshots. Then no layout runs before the list is shown, so the result is never drawn. With both forced, the old test failed 8 of 8 times with `0 == 8`, and the new one passed 8 of 8. A missing layout alone did not fail the old test: the search had already drawn 8 rows, so the row count could not tell that the refreshed list was never drawn.

**The test** now waits, after hiding the list, until it has left the layout map and no render is running. It also asserts that a snapshot is waiting before the list is shown, and that none is left afterwards.

- Changed: `Tests/UI/test_console_character_context.py` only.
- That file (84) and `test_console_character_section_collapsed_render.py` (11) pass.
<!-- SECTION:NOTES:END -->
