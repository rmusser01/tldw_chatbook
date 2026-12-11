---
id: TASK-45922
title: Check whether a traced Console send that drops its oldest message is refused
status: To Do
assignee: []
created_date: '2026-12-11 13:24'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - console
dependencies:
  - TASK-45920
priority: medium
references:
  - Tests/Benchmarks/test_console_trace_growth.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45920 (2026-12-11), not yet verified. Since 0077b872f1 (2026-09-16), request preparation budgets a model with no listed context window against the application fallback window (32,000 tokens since ee8d2b22f0). A long conversation then drops its oldest message from the prepared request. With trace capture on, the trace planner refuses that front drop as `unsupported_surface_change` (ADR-337 decision 17). That is how the trace growth gate went red at turn 104. If an ordinary user can reach this state outside compaction (a long chat with an unlisted model and tracing on), their send may be refused instead of going through with a trimmed history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The notes say, with a reproduction, whether a user can reach a refused send this way, and which product setting and conversation length do it
- [ ] #2 If a user can reach it, the send is no longer refused for an ordinary history trim, or it explains to the user what to do; a test reproduces the old refusal and passes after the change
- [ ] #3 If a user cannot reach it, the notes name the guard that prevents it and a test pins that guard
<!-- AC:END -->
