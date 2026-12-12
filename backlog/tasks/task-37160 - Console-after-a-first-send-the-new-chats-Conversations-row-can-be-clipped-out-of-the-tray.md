---
id: TASK-37160
title: >-
  Console: after a first send the new chat's Conversations row can be clipped
  out of the tray
status: In Progress
assignee: []
created_date: '2026-10-27 22:28'
updated_date: '2026-12-11 20:00'
labels:
  - console
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while verifying TASK-33620.15.20 live (2026-10-27, 160x45, Anthropic claude-haiku-4-5, fresh profile, origin/dev 0923ec0ca2). After the first send in a new chat, the Conversations section's Chats list shows its "Today" divider and then a blank line where the chat's row should be: the renamed row ("In one short sent…  💬") is not painted. The selected-chat summary above the filter has just wrapped to two lines, which moves the list down one row, and the tray keeps its old height, so the row falls outside the tray's box. Typing in the filter (a rebuild) brings it back.

Live, the row was missing after the first send in 7 of 10 origin/dev launches, and in 3 of 7 launches of the TASK-33620.15.20 branch (a pre-existing race; that branch does not change the fit). Headless, through the Console send harness, the tray ended one row short in 1 of 4 origin/dev runs.

What a trace of `_fit_height_to_content` showed (headless, both arms): during startup a fit pass ran while only some children had a layout (child bottoms 5, 0, 0). The TASK-2154.3 guard only waits when every bottom is 0 (content bottom 1), so that pass pinned an explicit height of 5, and the next pass pinned 13. With an explicit height the tray no longer grows with its content. After the first send's rebuild, the last fit pass measured the summary before it wrapped (13 rows), and nothing fits again afterwards: the run's end is now patched in place (TASK-36012) rather than rebuilt and refitted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After the first send in a new chat, the chat's row is visible in the Conversations list in every live launch of a paired round against origin/dev (at least 10 launches per arm, 160x45)
- [ ] #2 A fit pass that runs while the tray's children are only partly laid out does not pin a height smaller than the settled content
- [ ] #3 A deterministic headless test reproduces the clipped row on origin/dev and passes on the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on origin/dev headlessly before changing anything: trace every `_fit_height_to_content` pass of `#console-workspace-context` through the Console send harness at 160x45, at startup and after a first send, and hit-test the new chat's row the way 1e2b22eb92's `_unpainted_rows` does.
2. Only once a test is red on origin/dev: make the fit wait whenever a displayed child has no layout yet. That generalises the TASK-2154.3 "every bottom is 0" check and the TASK-33622.6 kept-row flag. Then AC#2/#3, then the live paired round (AC#1).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Investigation only (2026-12-11, origin/dev 647f3e6484 and 2ea33145bc; the tray module and the screen's alias sync are identical in both). There is no fix, because no headless run on origin/dev reproduced the clipped row.

- Trace method: a scratch test patched `_fit_height_to_content` to log every pass. Each line records the region, `styles.height` before and after, `_fit_waits_for_layout`, and each child's display and virtual region. Runs went through `_console_host`/`_send_turn` from `Tests/UI/test_console_send_transition_layout_requests.py`, at 160x45.
- Startup only, 6 reps (48 passes): the tray never pinned a height and stayed `height: auto`. Every child was laid out in every pass. The region went from 12 to 13 when the out-of-band "New conversation" button landed.
- Startup plus first send, 5 completed reps (2 more stopped inside the harness's own `_send_turn` with "no first chunk", before the tray check): still no pin. After the send the selected-chat summary wraps to two lines, the list moves down one row, and the auto-height tray grows from 13 to 14. The new chat's row hit-tests as painted.
- The only partial-layout pass seen was the post-send rebuild that keeps the filter row. In it the search row was laid out and the new children were 0x0. `_fit_waits_for_layout` (1e2b22eb92) made that pass wait, as designed.
- The description's startup trace (child bottoms 5, 0, 0) was taken at 0923ec0ca2. That predates the kept-row rebuild (af5a7eab81), so what produced it there is unknown. On today's tray, only two paths mount tray children in more than one step: the kept-row rebuild (guarded) and the screen's alias button. The alias button is mounted above the list, so it adds height; it cannot leave a laid-out bottom short of the region.
- Seen only in a scratch host, never on a product path in these runs: once the tray has an explicit height, mounting the alias button pushes the list down a row, no fit follows, and the last row is clipped. That is the symptom's second half, and it needs a pinned tray first.
- AC#1 needs live launches (not run). AC#2 and AC#3 need a reproducible partial-layout pass first.
<!-- SECTION:NOTES:END -->
