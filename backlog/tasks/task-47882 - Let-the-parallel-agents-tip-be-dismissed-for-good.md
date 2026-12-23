---
id: TASK-47882
title: Let the parallel-agents tip be dismissed for good
status: Done
created_date: 2026-12-19 21:23
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'Each tab runs its own agent — up to 3 in parallel …' stayed pinned above every chat. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Dismissing the tip keeps it dismissed across tabs and restarts
- [x] #2 Regression test covers dismissal persistence
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace (before any change): click ✕ at 235x52, switch tabs, open a third tab, then reload the config from disk and boot a fresh app. Record whether the dismissal persists and where the tip's lifetime is decided.
2. Regression test in Tests/UI/test_console_fleet_discoverability.py (bootstrap profile, 235x52, real mouse click). The tip's dismiss control says in words that it hides the tip for good. After the click the tip stays hidden on the other tab, on a new tab, and after a restart that reads the persisted flag from disk.
3. Fix: the dismiss control reads "Don't show again", not a bare 3-cell "✕" (`console_session_surface.py`). The persistence path is unchanged.
4. Update the User Guide (console/sessions-tabs-workspaces.md).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause, traced on base 64e6b4b137 before any change: the dismissal already persisted. A real mouse click on ✕ at 235x52 hid the tip. It stayed hidden after switching tabs and on a third tab. `[console.onboarding] fleet_coachmark_seen = true` reached disk, and a fresh app booted from that config never showed it. So the tip stayed pinned for a different reason: by design it stays until it is dismissed explicitly (`chat_screen.py:12012-12020`, `_record_console_fleet_coachmark_dismissed`: "only an explicit acknowledgement makes it gone for good"), and the only control that did that was a bare 3-cell "✕" with a "Dismiss" tooltip at the far right of a 180-cell row (`console_session_surface.py:474-479`, `CONSOLE_FLEET_COACHMARK_DISMISS_WIDTH = 3`).

Fix: the control now reads "Don't show again" (tooltip "Hide this tip for good"), so the way to dismiss it for good is visible and says it is permanent. Its width is derived from the label (`CONSOLE_FLEET_COACHMARK_DISMISS_WIDTH = len(label) + 2`, class `w-auto`). Persistence is unchanged.

- `tldw_chatbook/Widgets/Console/console_session_surface.py`: label, tooltip, width.
- `Tests/UI/test_console_fleet_discoverability.py::test_fleet_coachmark_says_it_hides_for_good_and_stays_hidden`: bootstrap profile, 235x52. It checks the label, that the control is painted whole inside the row, a real mouse click, the tip hidden after Alt+1 back to the first tab and on a new third tab, the flag read back from disk by a fresh app, and the tip hidden after that restart. Red on base on the label.
- `Docs/User_Guide/console/sessions-tabs-workspaces.md`.

Verified 2026-12-19 on fix/console-ux-E-chrome, comparing base and branch by node id (fleet discoverability + tab-strip budget + css class coverage): base had 12 failures plus the new test; the branch has the same 12, with the new test passing. The 12 are environmental or pre-existing: the five non-bootstrap fleet tests raise `RecoveryRequired: raw_source_selection_changed` in `_build_test_app` under the scratch runner, five tab-strip budget tests fail, and the css coverage list has 19 unrelated tokens. Session tab strip, glyphs and rail sections pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
