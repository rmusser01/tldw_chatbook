---
id: TASK-78348
title: Separate chat conversation requests from shared HTTP transport
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-5b
- api
priority: medium
references:
- tldw_chatbook/tldw_api/client.py
- Tests/Architecture/test_server_service_client_protocols.py
- Tests/tldw_api/test_chat_conversation_client.py
- Tests/tldw_api/test_chat_conversation_schemas.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/008-sync-v2-client-m1-contract-alignment.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The server client has narrow consumer protocols already. Start decomposing its internal implementation with the conversation API and leave common transport and lifetime in the existing client. Limit this change to conversation CRUD and paging. Share links and unrelated chat resources remain separate.

Roadmap section 5B at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The conversation endpoints delegate request construction and response translation to a focused owner. Public client signatures, consumer protocols and call-time defaults are unchanged.
- [ ] #2 A recording transport compares method, path, parameters, omission versus null, page cursors and payload for representative reads and mutations. No live credentials are required.
- [ ] #3 Success, malformed responses, remote errors, cancellation and a retryable failure preserve exception mapping and request counts. The same transport handles authentication, retry and close.
- [ ] #4 The server protocol guard passes without adding interface members. Record the next endpoint families by churn and existing coverage. Keep construction latency work in TASK-33277.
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
