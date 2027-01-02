---
id: TASK-78321
title: Resolve shared provider endpoints below the Console
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- providers
priority: high
references:
- tldw_chatbook/provider_registry.py
- tldw_chatbook/Chat/console_provider_endpoints.py
- tldw_chatbook/LLM_Calls/LLM_API_Calls.py
- Tests/Chat/test_provider_endpoint_contract.py
- Tests/Chat/test_console_provider_endpoints.py
- Tests/Architecture/test_agents_chat_boundary.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/179-generic-hosted-provider-engine-and-preset-registry.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five LLM call modules reach back into Console for builtin endpoint lookup. Make the data usable independently of chat using the existing provider registry. Keep provider preset ownership with TASK-36946.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 DeepSeek, Groq, Mistral, OpenRouter and the general API handler resolve builtin endpoints without importing Chat.console_provider_endpoints. No new parallel provider table is introduced.
- [ ] #2 Recording tests cover builtin defaults, aliases, explicit overrides, custom endpoints and unknown providers. Request URLs and fallback decisions match the base.
- [ ] #3 The pure lookup imports no application config or UI. Runtime configuration continues to be supplied by the existing caller. Tests use no real credentials or network.
- [ ] #4 The five resolved pairs are removed from the frozen boundary test. Provider registry and layer checks pass without moving the dependency into another Console module.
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
