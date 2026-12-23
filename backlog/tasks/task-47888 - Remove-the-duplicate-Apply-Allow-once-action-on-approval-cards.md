---
id: TASK-47888
title: Remove the duplicate 'Apply Allow once' action on approval cards
status: Done
created_date: 2026-12-19 21:25
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). With More options open, the card shows both 'Allow once' and 'Apply Allow once'. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each approval decision has one control
- [x] #2 Regression test pins the controls
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a mounted single-call card that loads the shipping CSS. Trace why both "Allow once" and "Apply Allow once" show.
2. Record the cause (file:line) before changing anything.
3. Fix: while More options is open on a single-call card, hide the quick Allow once / Deny buttons, because the decision list and its Apply button carry every choice. Put the rule in _console_approvals.tcss next to the rule that shows Apply, then regenerate the bundle.
4. Regression test: the painted decision controls show each decision once, closed and open, including after picking Deny, and Escape restores the quick buttons.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause (traced on the base): a single-call card mounts two quick buttons, Allow once and Deny (Widgets/Chat_Widgets/chat_approval_card.py:1848-1863, `fast_approve`/`fast_deny`). `_set_options_open` (chat_approval_card.py:2043-2048) only reveals the decision Select and `#approval-submit` when More options opens. The submit button is labelled "Apply " + the selected decision (chat_approval_card.py:1101-1111), and the default is Allow once. css/features/_console_approvals.tcss:152-154 shows `#approval-submit` while options are open, and nothing hid the quick buttons. So the card painted Allow once, Deny and Apply Allow once, and picking Deny gave Deny next to Apply Deny.

Fix: one CSS rule in css/features/_console_approvals.tcss. `.approval-single.approval-options-open` hides `.approval-row-fast-approve` and `.approval-row-fast-deny`, so with More options open the list and Apply are the only decision controls. Closing More options (the toggle or Escape) brings the quick buttons back. Batch cards never mount quick buttons, so they are unchanged. The bundle (tldw_cli_modular.tcss) was regenerated with tldw_chatbook/css/build_css.py; check_bundle_sync passes.

Test: Tests/UI/test_approval_interaction.py::test_more_options_shows_each_decision_once (_PaintedCardHarness, shipping CSS). Closed, it shows Allow once and Deny once each. Open, it shows ["Allow once"], and ["Deny"] after picking Deny. After Escape it shows the closed set again. On the base CSS it failed with ['Allow once', 'Deny', 'Allow once'].

Docs: Docs/User_Guide/console/agent-runs-and-tools.md (single-call paragraph).

Approval suites with the change (approval_interaction, console_mcp_approval, approval_details, approval_details_privacy, approval_review_repairs, console_approval_compact_layout, chat_approval_card, console_approval_ux_journeys, console_headless_approval, approval_row_information_budget, approval_argument_budget, approval_action_ownership, console_approval_first_open_render, approval_context_lines, approval_feedback, console_denial_reasons, css_class_coverage_contract), -n 3: 436 passed, 1 failed. The failure is test_css_class_coverage_contract::test_every_composed_class_is_styled_or_registered, which already failed on the base. Its 42 unstyled tokens do not include any class this task touches.
Rebased onto dev 3be33fae3c (2026-12-23): dev's TASK-45500.1 now labels a single call's submit by its decision, so with More options open and Deny chosen the card shows "Deny call". The test now expects that label. It still checks that each decision is shown once.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
