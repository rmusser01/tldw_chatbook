---
id: TASK-47895
title: Summarize workspace tool permissions instead of listing raw tool ids
status: Done
created_date: 2026-12-19 21:27
labels:
- workspaces
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings ▸ Workspaces showed about 30 snake_case permission rows.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Workspace permissions are grouped and named in plain words, with raw ids available on demand
- [x] #2 Regression test pins the grouping
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. TDD: pin a pure summary of the posture rows (one plain line per state, deciding layer when one layer decides, degrade row unchanged) and, in the mounted Workspaces card, the summary line plus the raw rows behind a collapsed fold.
2. Add `summarize_posture_preview` beside `compose_posture_preview` (Workspaces/assistant_defaults.py); build the two widgets in a small Settings_Modules helper so settings_screen.py shrinks rather than grows (stream B also edits the Workspaces pane).
3. Keep the raw rows' widget id (`settings-workspace-posture-preview`) so existing tests and readers still find them.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Settings ▸ Workspaces' tool-permission preview now leads with one plain line per state, and the raw per-tool rows sit in a collapsed **Tool ids** fold.

Cause: `compose_posture_preview` (Workspaces/assistant_defaults.py) returns one `<tool_id>: <state> — <layer>` row per tool in the catalog (about 30), and settings_screen.py rendered them all in one Static (settings_screen.py:22279-22291 on base).

Changes:
- `Workspaces/assistant_defaults.py`: `summarize_posture_preview(lines, shown=3)` groups those rows by state, in the order "Can use without asking", "Asks you first", "Limited per turn", "Off". Each line carries the count, the deciding layer when one layer decides the whole group, and up to three names (underscores to spaces) with "and N more". The degrade row (no tool rows) passes through. It reads the rows `compose_posture_preview` already returns, so the two cannot disagree.
- `UI/Settings_Modules/workspace_posture.py` (new): the summary Static (`#settings-workspace-posture-summary`) and a collapsed Collapsible "Tool ids" (`#settings-workspace-posture-ids`) holding the raw rows under their old id `#settings-workspace-posture-preview`, so existing readers still find them. Both Statics use `markup=False` (tool names come from MCP servers).
- settings_screen.py: the Static becomes `yield from posture_preview_widgets(...)`, 3 lines shorter (35046 to 35043).
- Docs/User_Guide/settings.md (Workspaces): a paragraph on the preview.

Tests: Tests/UI/test_settings_workspace_assistant_defaults.py, three pure tests of the grouping (`test_posture_summary_groups_tools_by_state_in_plain_words`, `test_posture_summary_names_the_layer_only_when_one_decides`, `test_posture_summary_passes_the_degrade_line_through`; ImportError before the change), and `test_section_renders_effective_status_and_pickers` now also checks the summary line and the collapsed fold. 20 passed.


Related: the four workspace assistant/profile UI journeys, tool-profile bind handoff and Tests/Workspaces/test_workspace_assistant_defaults.py, 45 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
