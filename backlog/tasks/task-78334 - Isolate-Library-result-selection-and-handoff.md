---
id: TASK-78334
title: Isolate Library result selection and handoff
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78315
labels:
- refactor-2026-12-31
- phase-4a
- library
priority: medium
references:
- tldw_chatbook/UI/Library_Modules/library_rag_search_controller.py
- tldw_chatbook/UI/Screens/library_screen.py
- Tests/Architecture/test_library_search_rag_wiring.py
- Tests/UI/test_library_rag_handoffs.py
- Tests/UI/test_library_rag_select_evidence_keeps_place.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The screen and the Search controller share responsibility for RAG result selection and handoff. Separate the local decision from the shell so it can be tested with a real controller and a small typed host. The primary controller construction in LibraryScreen contains 20 lambdas at the review head. Count the live subset for this behavior before moving it.

Roadmap section 4A at dev 8a51e84cb6. Requires TASK-78315. Use the same domain-built evidence as initial send and retry.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Identify each remaining screen callback for RAG result selection and handoff, including current patch targets. A real controller exercises the selected behavior without constructing or faking LibraryScreen.
- [ ] #2 An out-of-order search cannot replace the active query or selected evidence. The same selected result reaches the Console with the same source and scope.
- [ ] #3 A mounted test covers the same interaction and checks the final selection and focus after callbacks settle. A deliberate stale delivery is observable in the test.
- [ ] #4 Eliminate the obsolete callbacks and unbound fake calls for this behavior across the whole wiring path. Update the applicable inventories with no added equivalent accessors. Reuse the domain evidence builder. The shared handoff payload contract and retrieval ranking stay unchanged.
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
