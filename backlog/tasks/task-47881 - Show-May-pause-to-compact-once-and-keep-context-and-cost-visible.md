---
id: TASK-47881
title: Show 'May pause to compact' once and keep context and cost visible
status: Done
created_date: 2026-12-19 21:22
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The status strip showed 'May pause to compact' twice (run chip, chat_screen.py:17517-17521; context chip, console_context_controls.py:802-806) and overflowed at 211 and 235 columns, hiding context and cost. Pinned by Tests/UI/test_console_compaction_hold_flow.py and test_console_compaction_forecast.py.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The note appears once
- [x] #2 Context and cost stay visible at 211x44 and 235x52 with a long model name
- [x] #3 Pinned tests are updated deliberately; chat_screen.py does not grow past its budget
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce: a full Console at 211x44 and 235x52 with a 39-character llama.cpp model name and an agent chat over its trigger. Base shows "May pause to compact" in the header badge, in the idle run segment and as the Context segment's lead; the line is 243 cells wide, so the Context/cost segment is past the edge at both sizes.
2. New regression test Tests/UI/test_console_status_strip_fit.py (red on base): the badge reads the note, the strip line does not, the Context segment starts with "Context " and ends inside the viewport, and the Context tooltip still explains the note.
3. Fix by deleting the repeats, not by adding layout code: the idle run segment no longer repeats a compaction forecast (chat_screen.py `_console_active_run_copy`, net-negative lines), and the Context segment no longer leads with the forecast notes that the header badge already shows (console_context_controls.py). The tooltip keeps the explanation. Inspect's Run line is unchanged.
4. Update the pinned tests in test_console_compaction_forecast.py and test_console_compaction_hold_flow.py on purpose, update the User Guide (console.md, console/context-and-rag.md), and re-run the screen size ratchet.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause (reproduced on base 64e6b4b137 with a full Console, a 39-character llama.cpp model name and an agent chat over its trigger): the note was said three times. The header badge (`console_workbench_state.py`, the readiness-word slot), the idle run segment (`chat_screen.py:17509-17521` on base, `_console_active_run_copy`, which also repeated "Pauses for compaction") and the Context segment's lead (`console_context_controls.py:789-806` on base). The strip line was 243 cells wide at both 211 and 235 columns; the Context/cost segment comes last, so it sat past the edge.

Fix: delete the two repeats. The header badge keeps the note, as TASK-33005.3 intended ("the badge is the status row's readiness word, so the strip below keeps its width for the context/cost chip"). Narrow widths already show its short word ("Pauses", "May pause", "May not fit") since the 2026-11-23 owner decision. Inspect's Run line is unchanged.
- `chat_screen.py`: the idle run segment no longer returns a compaction forecast; the unused `COMPACTION_PAUSE_RUN_COPY` import is gone. Net -9 lines (24710 -> 24701; the budget is 24690, and base was already +20).
- `console_context_controls.py`: the Context label and compact label no longer lead with any of the four forecast notes. The tooltip still explains each one, with the same words.
- `console_context_budget_copy.py` (F1 help) and `context_spend.py` docstring: the run chip is no longer named as a surface.
- With the repeats gone the line is 197 cells, so Context and cost fit at 211 and 235 columns with the long model name.

Tests:
- New `Tests/UI/test_console_status_strip_fit.py::test_may_pause_is_said_once_and_context_and_cost_fit[size0|size1]` (211x44, 235x52). It is red on base: the line held the note twice and the cost span ended at 243.
- Pinned tests updated deliberately. In test_console_compaction_forecast.py: `test_automatic_forecast_matches_real_preflight_with_overhead_and_cap`, `test_an_agent_chats_tool_cost_counts_and_is_never_a_false_ready[cannot-fit|may-not-fit]`, `test_an_agent_chat_reads_ready_below_the_trigger_and_may_pause_above` (an idle run copy is now ""), and `test_the_context_chip_leads_with_the_forecast_and_explains_it`, renamed `..._explains_the_forecast_without_repeating_it`. In test_console_compaction_hold_flow.py: `test_a_held_send_reads_blocked_and_after_cancel_the_pause_is_forecast` and `test_a_default_agent_chat_reads_ready_then_may_pause_and_the_send_holds`.
- User Guide: console/context-and-rag.md.

Not done: the model segment is not capped. A model name about 14 cells longer than the test's would overflow 211 columns again. Left for a follow-up if real names run that long.

Verified 2026-12-19 on fix/console-ux-E-chrome: forecast + hold flow + strip fit: 53 passed, 1 failed. The failure was `test_compact_action_compacts_and_the_next_send_no_longer_pauses`, a badge settle timeout under shared-machine load. It passed in the earlier run and passed alone. Spend projection, geometry, mode bar, received intent, cost chip and budget-copy suites: 97 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
