---
id: TASK-47876
title: Offer a 'Build something' exit from first-run setup
status: Done
created_date: 2026-12-19 21:21
labels:
- first-run
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). First-run finish actions are Start chatting / Add your first document / Write your first note / Explore Home / Review settings (first_run_summary_step.py:159-172) — nothing for a user who wants to build in a folder.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 First-run offers an exit that opens the Console's folder/workspace setup for building
- [x] #2 Existing exits and their routes are unchanged
- [x] #3 Regression test covers the new route
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests: the Summary's exit ids/labels gain "Build something" (others unchanged); the button finishes setup to Console asking it for a workspace (or opens provider review when setup is incomplete); Console opens New workspace only after it lands the first chat, and a stale request never fires.
2. A one-shot `PendingHandoffStore` channel (`console_workspace_setup`) staged by the Summary's exit; `ConsoleSessionController.consume_pending_console_first_chat_intent` claims it with the first-chat intent and calls ChatScreen's existing `action_new_console_workspace` after refresh. No new dialog.
3. Update the 80x24 live contract pins and the First-run guide's Summary exits.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

Summary gains a "Build something" exit that finishes setup into Console and opens its existing New workspace dialog.
- `UI/Wizards/first_run_summary_step.py`: the button sits on a third docked actions row (at 80x24 either existing row clipped a third label: the live contract caught "Build something" missing from the frame when it joined row one). `_exit_build` finishes to TAB_CHAT like Start chatting; with no provider/model it opens provider review, as Start chatting's "Review provider setup" does. `_finish` stages the ask, or clears a stale one when another exit is chosen.
- `UI/Navigation/pending_handoff_store.py`: one-shot channel `CONSOLE_WORKSPACE_SETUP` (value must be True).
- `UI/Console_Modules/session.py::consume_pending_console_first_chat_intent`: after landing setup's first chat it clears the ask and calls ChatScreen's existing `action_new_console_workspace` after refresh; with no first chat to land it drops the ask, so it never fires later. A released (retry) claim leaves it pending for the retry. +3 lines (6975/6980 budget); chat_screen.py untouched.
- Existing exits keep their ids, labels, rows and routes (AC#2); the pinned id/label lists gain the new exit at the end.
- Tests: `Tests/Wizards/test_first_run_setup_wizard.py::test_summary_build_exit_asks_console_for_a_workspace[complete|incomplete]`, `Tests/Wizards/test_first_run_setup_integration.py::test_build_exit_opens_new_workspace_once_console_lands_the_chat[finished|stale]`; pins updated in `test_summary_primary_first_run_exit_buttons_set_expected_routes`, `test_summary_primary_rerun_complete_actions_start_chatting`, `Tests/UI/test_first_run_wizard_live_contract.py::test_summary_five_actions_visible_and_focused_on_full_track` (80x24 and 120x40) and `Tests/Wizards/test_first_run_step_modules.py` (handler census).
- Docs: `Docs/User_Guide/First_Run_Setup.md` (Summary exits).
- Review r1: incomplete, Build something's tooltip says it needs a provider and model first and where it goes, as the primary's does (literal copy, markup census clean). Asserted in `test_summary_build_exit_asks_console_for_a_workspace`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
