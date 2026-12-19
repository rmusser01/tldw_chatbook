---
id: TASK-47883
title: Word the hidden-turn toast for a turn in another Console tab
status: Done
created_date: 2026-12-19 21:23
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'A Console turn failed while hidden. Return to Console to review.' appeared while the user was on the Console (the turn was in another tab); copy at Chat/console_runtime.py:1810, trigger deliberate (TASK-34100.5 AC#8). Pinned by Tests/UI/test_console_turn_attention.py::test_terminal_notice_is_sanitized_severity_aware_and_retries_after_failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the Console is on screen the toast names the other tab instead of 'Return to Console'
- [x] #2 Pinned test is updated deliberately
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests first. In Tests/UI/test_console_turn_attention.py, a new unit test: Console on screen, the receipt's conversation open in a tab that is not active, so the toast names that tab. The pinned sanitized test still asserts "Return to Console" for the off-screen case, and now also that the toast is sent with markup=False, since a title is interpolated. In Tests/UI/test_console_visible_turn_attention.py, the background-tab end-to-end test is updated on purpose to expect the named-tab copy.
2. Fix: move the wording into a small new module, Chat/console_terminal_notice.py. console_runtime.py has 3 lines of size-ratchet headroom, so it only calls the module and passes markup=False. Off screen: the copy is unchanged. On screen with the tab open: 'A Console turn failed in the "<title>" tab. Switch to it to review.' On screen with no open tab: point to the rail.
3. Run the turn-attention suites. No User Guide page quotes this toast; check that with grep.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The terminal-attention toast now depends on where the user is. With Console on screen and the turn finished in another open tab, it reads 'A Console turn failed|completed in the "<title>" tab. Switch to it to review.' The title is sanitized to one line and capped at 40 characters, ending in "…" when cut. With Console on screen and the conversation in no open tab, it reads "... in another chat. Open it from the rail." With Console off screen the copy is unchanged ("... while hidden. Return to Console to review."). When the toast fires is unchanged (TASK-34100.5 AC#8).

- New `tldw_chatbook/Chat/console_terminal_notice.py` (`terminal_notice_copy`). The wording lives outside `console_runtime.py` because that file had 3 lines of size-ratchet headroom (7226/7229; now 7228). It imports only Utils, so it stays within the layer rules.
- `console_runtime.py` `_notify_terminal_receipt`: calls the helper and passes `markup=False` (a title is user text; CLAUDE.md markup rule).
- Tests:
  - New `Tests/UI/test_console_turn_attention.py::test_terminal_notice_names_the_other_tab_while_console_shows`, red on base.
  - The pinned `test_terminal_notice_is_sanitized_severity_aware_and_retries_after_failure` keeps "Return to Console" for the off-screen case and also asserts markup=False. Its `_App.notify` double accepts `markup`.
  - `Tests/UI/test_console_visible_turn_attention.py::test_a_turn_finishing_in_a_background_tab_notifies_once_while_console_shows` now expects the named-tab copy.
- `Docs/User_Guide/console.md`: the hidden-notice paragraph.

Verified 2026-12-19 on fix/console-ux-E-chrome: test_console_turn_attention.py 44 passed; test_console_visible_turn_attention.py 5 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
