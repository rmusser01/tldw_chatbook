---
id: TASK-78356
title: Group local tool declarations without changing the advertised catalog
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6c
- agents
priority: low
references:
- tldw_chatbook/Agents/local_tool_provider.py
- tldw_chatbook/Agents/tool_catalog.py
- Tests/Agents/test_local_tool_provider.py
- Tests/Architecture/test_agents_chat_boundary.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/174-workspace-binding-exclusions.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The default local tool declaration function spans 1,015 lines. Make each existing tool family independently reviewable while retaining one authoritative catalog.

Roadmap section 6C at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The same local tool families are composed once in deterministic order. Compare each name, description, argument schema, required field, implementation and permission classification with the base.
- [ ] #2 No binding, scratch, read-only, excluded path and supported SSH cases advertise and admit exactly the original tools. No new aliases, provider or permission default is introduced.
- [ ] #3 Duplicating, dropping or reordering a declaration trips a named catalog test. Exercise both schema projection and real dispatch to a disposable fixture.
- [ ] #4 Show that family ownership improves reviewability without a second registry or new runtime imports. Preserve any declarative section that is already cohesive.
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
