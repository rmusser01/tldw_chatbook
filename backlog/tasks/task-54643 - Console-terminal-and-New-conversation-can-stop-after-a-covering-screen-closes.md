---
id: TASK-54643
title: Console terminal and New conversation can stop after a covering screen closes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 22:45'
updated_date: '2026-12-28 22:45'
labels:
  - console
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console terminal asks for one redraw at a time, and the left rail puts its "New conversation" control back after each rebuild. Both wait for the next refresh. If another screen covers the Console at that moment and closes at once, the wait can be lost. The terminal then shows no more output, and the control stays missing until the rail is rebuilt.

Work on TASK-54610 (PR 4573, open when this was written) found both by reading.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 It is shown, with the order forced on dev, whether each of the two is lost, and what the user then sees
- [x] #2 The terminal shows output that arrives under a covering screen and after that screen closes
- [x] #3 "New conversation" is back after a rail rebuild under a covering screen
- [x] #4 The existing terminal and left rail tests pass, or are shown to fail the same way on dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the order on unmodified dev for both, under a full screen and under a dialog.
2. Queue both waits on the Console's own screen, still after its refresh.
3. Run the forced and neighbouring tests and preflight, check the running app, then a local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both were lost on dev (`51c7766b23`), with the Console in view or hidden under the covering screen.

**Cause.** `call_after_refresh` hands its callback to the screen on top. If that screen closes before it is next idle, the callback goes with it.

- **Terminal.** The controller allows one waiting redraw at a time, so one lost redraw stopped every later one. The shell kept running. Leaving the terminal and opening it again brought it back. In the running app, with a shell printing a counter and the command palette opened and closed again and again, dev froze in 4 of 4 tries, each time within 10 openings. With the fix the counter was still moving after 50.
- **"New conversation".** The control stayed missing until the left rail was next rebuilt. This was forced in a test only.

**Fix.** Both now wait on the Console's own screen, still after its refresh (`wiring.py`, `chat_screen.py`). The two copies of the "New conversation" wait became one.

**Tests.** `Tests/UI/test_console_covered_terminal_and_new_chat.py` forces the order for both.

**Not changed.** The terminal's button labels are fitted with the same kind of wait. If that is lost, a label can stay cut off until the next output or resize. The `OwnScreenRefresh` mixin in PR 4565 fits there once it is on dev.

**Already red on dev.** All 7 tests in `test_console_rail_width_budget.py` stop at start-up (`raw_source_selection_changed`), because the file lacks the `bootstrap_profile` marker. With the marker added, 5 pass and both sizes of `test_session_rows_fit_inside_the_rail` fail, on dev and with this change alike.
<!-- SECTION:NOTES:END -->
