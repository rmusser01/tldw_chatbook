---
id: TASK-47880
title: Plain-language Console header and labelled toolbar buttons
status: Done
created_date: 2026-12-19 21:22
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Console header reads 'Console — Chat, source handoffs, live runs, and control actions.' and the toolbar has an unlabeled ⚓ button.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The header states what the Console is for in plain words
- [x] #2 Every toolbar button has a visible label or an accessible tooltip
- [x] #3 Regression tests pin the copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin the header subtitle and the top-strip action labels in Tests/UI/test_console_workbench_contract.py (every action has a letter in its label and a tooltip); watch them fail on the old copy.
2. Change the subtitle in Widgets/Console/console_workbench_state.py to plain words and give the hooks button a visible "Hooks" label beside the ⚓ glyph (the tooltip already existed).
3. Re-run the workbench contract and hooks review suites (the 80x24 fit check); update Docs/User_Guide/console.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The Console header subtitle now reads "— Chat with a model, add sources, and let it use tools." (was "— Chat, source handoffs, live runs, and control actions."). The hooks button keeps its ⚓ glyph and adds a visible label: "⚓ Hooks", or "⚓ Hooks 2" while hooks need review; its tooltip is unchanged. Every other top-strip button already had a word label and a tooltip.

- `tldw_chatbook/Widgets/Console/console_workbench_state.py`: subtitle and hooks label.
- `Tests/UI/test_console_workbench_contract.py`: new `test_console_header_and_toolbar_use_plain_words[0|2]` (exact subtitle, every action label has a letter and a tooltip, hooks label with and without a count); `test_console_header_carries_inline_class_and_dash_subtitle` now pins the exact subtitle. Both red on the old copy.
- `Docs/User_Guide/console.md`: H1, header description, control-bar list and table row.
- The hidden `#console-purpose` compat static in chat_screen.py is left as it is (never displayed; chat_screen.py is over its size budget).

Verified on fix/console-ux-E-chrome (base 64e6b4b137), 2026-12-19: test_console_workbench_contract.py + test_console_hooks_review.py 92 passed, 4 failed. The 4 (`test_next_send_cancel_keeps_draft_then_allow_resumes_once[True|False]`, `test_escape_during_approval_keeps_send_cancelled`, `test_partial_approval_keeps_review_open_and_settings_cancels_send`) fail identically with the base source restored ("Send cancelled; draft kept." WorkerFailed); they are not caused by this change. The 80x24 hooks fit check passes with the longer label. test_console_send_acknowledgement.py 24 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
