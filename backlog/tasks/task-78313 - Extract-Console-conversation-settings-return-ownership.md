---
id: TASK-78313
title: Extract Console conversation settings return ownership
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-36947.4
labels:
- refactor-2026-12-31
- phase-2c
- ui
priority: medium
references:
- tldw_chatbook/UI/Screens/chat_screen.py
- tldw_chatbook/UI/Console_Modules/provider_return.py
- Tests/State/test_conversation_settings_navigation.py
- Tests/UI/test_console_settings_unsaved_guard.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/303-settings-commit-models-three-honestly-labeled.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Claims, stale destinations and suspended modal cleanup are spread across ChatScreen. A late return must never overwrite a newly selected conversation. Exclude the ADR-385 off-screen poll work already tracked by TASK-51256, TASK-51258 and TASK-51259 on their branches.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-36947.4. Keep the new return owner independent of the outgoing controller app reference.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A directly testable state owner handles claim, reject, consume and discard of a settings return. Screen-specific event and focus operations remain in ChatScreen.
- [ ] #2 Success restores the intended conversation, draft and focus once. A changed session, stale claim or second completion cannot apply old settings.
- [ ] #3 A mounted case unmounts or navigates during a suspended return, completes the worker and checks focus and draft on the new screen after settlement.
- [ ] #4 Keep existing route payloads and public actions. TASK-38721 owns PR-lane inclusion. No change to provider-return semantics or Settings commit models.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
