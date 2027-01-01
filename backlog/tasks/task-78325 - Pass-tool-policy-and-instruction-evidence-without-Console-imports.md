---
id: TASK-78325
title: Pass tool policy and instruction evidence without Console imports
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- agents
priority: medium
references:
- tldw_chatbook/Agents/tool_catalog.py
- tldw_chatbook/Agents/local_tool_provider.py
- tldw_chatbook/Agents/library_tool_provider.py
- tldw_chatbook/Chat/console_library_policy.py
- tldw_chatbook/Chat/console_project_instructions.py
- Tests/Agents/test_local_tool_provider.py
- Tests/Architecture/test_agents_chat_boundary.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/317-console-project-instruction-local-state-and-preflight.md
- backlog/decisions/325-workspace-assistant-defaults.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tool catalog and provider code read Console implementation names for library permissions, block reasons and project instruction evidence. Preserve the existing admission decisions at a narrower boundary.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Library access values, ephemeral-origin metadata, block reasons and locator identity consumed outside Chat no longer require the corresponding Console implementation imports.
- [ ] #2 Differential tests compare visible schemas and decisions for unavailable, read-only, writable and excluded targets. Existing consent, refusal and disclosure policies never broaden.
- [ ] #3 Tests exercise the real catalog and both providers with and without project instructions. Ephemeral instruction bodies remain absent from normal persisted metadata.
- [ ] #4 Affected frozen pairs are retired only after the last call site has moved. New shared types remain independent of UI, live application services and credential lookup.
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
