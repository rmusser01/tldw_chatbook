---
id: TASK-75319
title: Canvas card and Retry buttons end the app when the Canvas cannot open
status: Done
assignee:
  - '@claude'
created_date: '2026-12-31 05:35'
labels:
  - console
  - canvas
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
"Open revision" and "Follow latest" on a Canvas card in the Console transcript, and "Retry opening" on the recovery card, end the whole app when the Canvas cannot open. The buttons stay enabled while Canvas is turned off, so turning Canvas off and pressing one is enough. A Canvas that is not on the current branch does the same, and so does an automatic open that fails.

Found with TASK-74633, which covers only "Open in Canvas" on a code block.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With Canvas turned off, pressing either card button or Retry gives a short notice and the app stays open
- [x] #2 With an unknown Canvas, the same buttons give a short notice and the app stays open
- [x] #3 A failed automatic open gives a notice and does not end the app
- [x] #4 No Canvas source reaches the notice or the log
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check in the mounted `TldwCli` whether the buttons stay enabled while Canvas is off, and what a press does.
2. Tests for Canvas off, an unknown Canvas, Retry and the automatic open.
3. One shared guard around the open for all callers that catch nothing.
4. Guide, diagnostic inventory, preflight, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Checked first in the mounted `TldwCli`: with Canvas turned off both card buttons stay enabled, and a press ends the app. That makes this high priority.

- `canvas_open_failure_notice` in `Widgets/Console/console_canvas_card.py` wraps the open for the card, for Retry and for the automatic open, the three callers of `_open_console_canvas_selection` that caught nothing. It shows a `CanvasServiceError` text as it is, any other failure as one fixed text, and logs only the class and the place. The guard for the automatic open also covers its policy read.
- The fourth caller is "Open in Canvas" on a code block. It must still see the error to offer a repair, so it is left to TASK-74633 (PR 4686).
- The buttons stay enabled. Canvas can be turned off after the card is drawn, so the press has to be safe anyway.
- The size pin of `console_canvas_card.py` rises from 259 to 295 lines, the exact size. A new module would have raised the UI-ready module count, which never rises.
- One new row in the diagnostic inventory, for the new log call.

Tests: `Tests/UI/test_console_canvas_open_failures.py` presses the real buttons in the real app with Canvas off and with an unknown Canvas in a saved chat, and checks each caller for both kinds of failure. All eight fail without the guard.

Red on dev before this change, with the same errors: `test_reconciled_canvas_card_posts_its_current_render_session` and the three `test_late_canvas_compile_refusal_cannot_replace_stale_draft` cases (repaired in PR 4684).

Local review on Opus: two important findings (the size pin, and an unknown-Canvas test that stopped before the lookup) and three minor ones, all fixed.
<!-- SECTION:NOTES:END -->
