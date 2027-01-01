---
id: TASK-78353
title: Separate agent reply execution from reply-end cleanup
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78303
- TASK-78309
labels:
- refactor-2026-12-31
- phase-6c
- console
priority: medium
references:
- tldw_chatbook/Chat/console_agent_reply.py
- tldw_chatbook/Chat/console_agent_bridge.py
- Tests/Chat/test_console_agent_bridge.py
- Tests/Chat/test_console_agent_bridge_cancel_all.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The agent reply wrapper spans over a thousand lines. Keep the shared request contract and make cancellation and attempt retirement observable independently of preparation.

Roadmap section 6C at dev 8a51e84cb6. Requires TASK-78303, TASK-78309. Use the separated dispatch path and established native cleanup ordering.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Preparation consumes the immutable reply request through the existing bridge. The reply wrapper owns one execution lifecycle without reconstructing the legacy keyword bundle.
- [ ] #2 Success, provider failure, cancellation before the first event and cancellation after a partial event each produce the expected output, cleanup and terminal event count.
- [ ] #3 An older attempt finishing late cannot release the newer attempt's live resources. Tests observe the actual reply-end path and check the durable and visible results.
- [ ] #4 Compare hook order, token usage and reply text with the base. Do not duplicate the native observer, plugin or child ownership work.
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
