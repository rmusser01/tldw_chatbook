---
id: TASK-78315
title: Build Library retrieval evidence outside the UI
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- library
priority: high
references:
- tldw_chatbook/UI/Views/RAGSearch/search_handoff.py
- tldw_chatbook/Chat/console_library_preparation.py
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Library/library_rag_answer_service.py
- Tests/Library/test_library_rag_answer_service.py
- Tests/UI/test_library_rag_handoffs.py
- Tests/Chat/test_console_automatic_library_preparation.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/024-rag-citation-provenance-and-source-resolution.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat preparation, dispatch retry and grounded answers import the same evidence builder from a view. A headless caller should be able to preserve evidence without importing the presentation layer.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 One domain owner provides build_library_rag_evidence_bundle with the existing query and result contract. The two view payload builders remain presentation concerns.
- [ ] #2 Initial sends, retries and grounded answers compare equal field by field on local and server rows, missing scores, stale workspace membership and unknown provenance. Preserve the excerpt behavior of TASK-44146.
- [ ] #3 A fresh import of the builder loads no screen. A controlled wrong source or eligibility change is detected through the production handoff tests.
- [ ] #4 All three runtime dependencies on UI.Views.RAGSearch.search_handoff and their allowlist rows disappear. The layer guard reports no replacement upward edge. Recheck PR #4502 for overlap.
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
