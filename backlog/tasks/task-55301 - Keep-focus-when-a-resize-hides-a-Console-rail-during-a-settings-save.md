---
id: TASK-55301
title: Keep focus when a resize hides a Console rail during a settings save
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 20:10'
updated_date: '2026-12-29 00:05'
labels:
  - console
  - keyboard
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the window changes width, a Console rail may close or open, and keyboard focus is meant to move between the rail's collapse button and the button that reopens it. If a settings save holds the config lock at that moment, the resize handler waits, 0.2 s at a time. Another part of the Console can swap the rail during that wait. The focused button is then hidden with nothing to follow it, focus is lost, and the handler finds nothing left to move. The notice that names a rail closed by a narrow window is lost the same way. Seen as a rare failure of the live-resize test in a CI run, and reproduced on `dev`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Narrowing the window while a settings save holds the config lock leaves focus on the button that reopens the closed rail
- [x] #2 Widening it the same way leaves focus on the reopened rail's collapse button
- [x] #3 The notice naming a rail that the narrow window closed still appears in that case
- [x] #4 Closing or opening a rail by hand still leaves focus unset, so typing reaches the draft, and shows no notice, also while a resize is waiting
- [x] #5 A Console behind another tab shows no notice over that tab
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both directions with the config lock really held and the control bar's own sync swapping the rail, and pin that closing by hand is unchanged.
2. Move the resize handler's focus handover and collapse notice into one helper that wraps the rail swap.
3. Use it in the shared rail sync too, only while a width change is still waiting for the handler.
4. Break each condition on purpose to prove the tests notice, then run the Console rail, focus and architecture suites.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The resize handler's focus handover and collapse notice moved into one helper, `rail_width_handoff` in `UI/Console_Modules/frame.py`, which wraps the rail swap. The resize handler uses it too. When a width change still waits for that handler (`rail_resize_pending`), the shared rail sync in `chat_screen.py` now does all of the handler's work: it uses the helper, records the width band as handled and asks for the header refresh. The late handler then has nothing left to do, and a second resize during the same save counts as a new one. After a swap the user asked for, no width band is recorded, so the handler still runs. The handler records the band of its own event, last: in a quick drag the screen may already have the next width.

- Handing over on every rail change would have been simpler and wrong: after closing a rail by hand, focus stays unset so that typing reaches the draft. Changes the user asked for, and the return to a character, which places focus itself, pass `asked_for=True` and are left alone. A section toggle is not such a change, because the width may be what closes the rail there.
- A Console kept alive behind another tab hands nothing over and announces nothing, also when the late handler runs there. Its notice would show over that tab, and it is given only once per session. A dialog on top does not count as another tab: the Console's own focus follows the rail underneath, so the keyboard is on the reveal button, with its focus cue, once the dialog closes. For that the cue's blur handler reads the Console's own focus too.
- A resize that changes only the height, or stays within one width band, does not count as a width change, so a rail closed for another reason is not blamed on the width. Before the first handled resize after a screen rebuild there is no band to compare with, and any postponed resize counts, as it always did for the handler.
- The notice now also checks the stored preference, as its docstring already said: a rail the user had not kept open, such as an Inspector opened by the app for running sub-agents, closes without a notice, also in ordinary resizes. Otherwise a rail that closes for that reason while a resize waits would be blamed on the width.
- Below 84 columns the Console has no reveal button, so focus still has nowhere to go there. That is unchanged.
- Not covered: a sync within the few milliseconds between a resize and its event, when no resize has been handled since a screen rebuild or since a swap the user asked for. There is no earlier width to compare with then.
- The tests hold the real config lock. Each condition above was removed in turn and a test failed each time. In the real app, with the lock held, focus followed the rail in both directions.

The User Guide's Console page now says that an Inspector the Console opened by itself closes without a notice.

Modified: `Docs/User_Guide/console.md`, `UI/Console_Modules/frame.py`, `UI/Console_Modules/workspace.py`, `UI/Screens/chat_screen.py`, `Tests/UI/test_console_edge_rail_geometry.py`, `Tests/UI/test_console_shell_regions.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`.
<!-- SECTION:NOTES:END -->
