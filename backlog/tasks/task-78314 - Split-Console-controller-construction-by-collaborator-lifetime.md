---
id: TASK-78314
title: Split Console controller construction by collaborator lifetime
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78313
- TASK-36951.1
- TASK-36951.2
labels:
- refactor-2026-12-31
- phase-2c
- ui
priority: medium
references:
- tldw_chatbook/UI/Console_Modules/wiring.py
- tldw_chatbook/UI/Screens/chat_screen.py
- Tests/Architecture/test_console_controllers_define_their_self_attributes.py
- Tests/Architecture/test_bare_chat_screen_shells_wire_their_controllers.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The wiring function spans nearly two thousand lines. New collaborators should be constructible and reviewable without copying the entire ChatScreen setup. The existing bare-screen and slot guards from TASK-23144 and TASK-28029 remain in force.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-78313, TASK-36951.1, TASK-36951.2. The return, interrupt and compaction owners must have stable dependencies before their construction moves.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The existing build_console_controllers entry delegates coherent creation groups with explicit inputs. The new owners are directly testable without a mounted ChatScreen.
- [ ] #2 Compare the identities, initialization order, installed hook slots and number of registrations for a cold screen and a reattach. Teardown removes exactly what was attached.
- [ ] #3 A missing collaborator trips the bare-screen guard. A late worker cannot reach a detached screen through newly retained callbacks.
- [ ] #4 Existing boot, ownership and screen guards pass. Compare total callbacks across all builders so relocating the same dependency list cannot count as decoupling.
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
