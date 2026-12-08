---
id: TASK-44625
title: Reduce repeated schema tokenization when a Console tool catalog fits
status: To Do
created_date: 2026-12-02 20:47
labels:
- performance
- agents
priority: medium
references:
- tldw_chatbook/Agents/tool_catalog.py
- tldw_chatbook/Agents/agent_service.py
- backlog/decisions/104-token-budgeted-agent-tool-disclosure.md
updated_date: 2026-12-03 21:16
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
At run start, a fully fitting allowed tool catalog is rendered and measured again for every cumulative prefix. The path through build_first_request_schema_plan and probe_initial_catalog visits 136, 528 and 2,080 schema entries for 16, 32 and 64 tools in the counting probe. With a budget of five units, a 64-tool catalog stops at prefix six. Preserve the early stop and the complete provider-visible token budget while reducing repeated work. This is the catalog observation in the description of TASK-33274, whose five acceptance criteria have been implemented. Review finding CON-08. A second counting run on dev 6d60c2b7b124a284f626d459535521943c7704ac reproduced all four workloads.
<!-- SECTION:DESCRIPTION:END -->
## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Stock fully fitting native and fenced catalogs show bounded per-schema work as catalog size increases. A reproducible comparison reports total provider-rendering and tokenization work at 16, 32 and 64 or more tools.
- [ ] #2 Each supported prefix produces the same disclosure decision as the current complete provider-visible measurement, including delimiters, prompt overrides, token boundaries and invalid estimates. The first refused prefix stops further schema loads.
- [ ] #3 Opaque custom estimators retain their observable callback order, arguments and failure behavior. Tests distinguish optimized stock paths from compatibility fallbacks.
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
