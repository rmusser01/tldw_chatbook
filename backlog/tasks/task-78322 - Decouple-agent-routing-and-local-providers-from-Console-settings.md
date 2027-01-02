---
id: TASK-78322
title: Decouple agent routing and local providers from Console settings
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78321
labels:
- refactor-2026-12-31
- phase-3
- providers
priority: high
references:
- tldw_chatbook/Agents/agent_models.py
- tldw_chatbook/Agents/agent_routing.py
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Chat/console_provider_support.py
- tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py
- Tests/Chat/test_custom_endpoint_engine_swap.py
- Tests/Chat/test_console_provider_support.py
- Tests/Agents/test_agent_routing_integration.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/179-generic-hosted-provider-engine-and-preset-registry.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Agent routing, generation readiness and local model normalization rely on Console helpers. Reuse pure provider identities and pass runtime selections explicitly. Preserve the setup predicate work in PR #4113.

Roadmap section 3 at dev 8a51e84cb6. Requires TASK-78321. Provider routing consumes the shared endpoint lookup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Agent model defaults, routing and local handlers use explicit provider data for readiness, generation keys, effective endpoints and local thinking fields. Runtime configuration stays outside pure records.
- [ ] #2 Golden cases exercise missing configuration, custom engine substitution, normalization, model-family selection and local URL handling. Existing refusal paths and fallback selection remain identical.
- [ ] #3 Import checks prove the affected Console support, gateway and session settings dependencies have actually disappeared. Retire only cleared rows in the boundary inventory.
- [ ] #4 The provider selection shown in the UI agrees with the actual request. Do not duplicate setup-readiness work under TASK-34100.20.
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
