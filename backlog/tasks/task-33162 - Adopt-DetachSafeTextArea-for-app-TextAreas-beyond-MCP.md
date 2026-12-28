---
id: TASK-33162
title: Adopt DetachSafeTextArea for app TextAreas beyond MCP
status: In Progress
assignee:
  - '@claude'
created_date: '2026-09-28 02:11'
updated_date: '2026-12-28 08:00'
labels:
  - ci-throughput-3-candidate
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-33115 (PR #2866) swapped every TextArea construction site under tldw_chatbook/UI/MCP_Modules/ for DetachSafeTextArea, closing the text-area--gutter detach-race KeyError there. The spec scoped that fix (D) to the five MCP sites only. About 127 other TextArea( constructions across the app still use the stock widget and remain exposed to the same detach race (see also TASK-32456/TASK-32298, the Library Notes canvas instance). Candidate for CI throughput sub-project 3.

2026-12-28: reproduced on dev in 3 of 3 runs. A click focuses a text area, which marks it as to be painted. If the page around it is rebuilt right after, the screen's paint timer paints the removed text area before the next layout and the KeyError ends the whole app: `_handle_exception` keeps the app alive only for errors in a widget's own message handler. The task was to swap every site; one guard for all widgets does it instead, so the criteria below were rewritten to match.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A text area that was clicked, then removed and painted before the next layout, no longer ends the app; the same test fails on stock Textual
- [ ] #2 Every text area of the app is covered, subclasses and ones added later included, without a change at each site
- [ ] #3 Every other Textual widget is checked for the same failure, and a test notices when an upgrade adds one that paints itself
- [ ] #4 Nothing else changes: a wrong component name or a lookup before mounting still raises, and start-up still does not import `TextArea`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: a guard against a defect of the pinned Textual, beside the ones `tldw_chatbook/__init__.py` already installs; no new boundary, storage or dependency.

1. Find every place where Textual paints a removed widget, and which widgets raise there.
2. Test first: click a text area, remove it, let the paint timer run before the layout. Red on dev.
3. One guard for all widgets, installed with the other Textual shims.
4. Run the tests of the places that already had this crash (MCP, ingestion, Notes).
<!-- SECTION:PLAN:END -->
