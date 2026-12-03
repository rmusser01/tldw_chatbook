---
id: TASK-44659
title: Send standalone local chat requests to the admitted canonical endpoint
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - providers
dependencies: []
references:
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:110-140'
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:182'
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:289-300'
  - 'tldw_chatbook/Provider_Contract/provider_endpoint_contract.py'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-05 (P1) on dev f6f6e6c5a4.

The shared standalone/OpenAI-compatible transport validates the configured endpoint with the provider contract and then builds the POST target independently from the raw string. A recording Session showed an admitted bare local host produced a scheme-less target and a mounted models URL produced a path with a second v1 suffix. The shared route affects local and Custom adapters outside Console.

Source evidence

- tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:110-140,182,289-300
- tldw_chatbook/Provider_Contract/provider_endpoint_contract.py

Existing work checked

TASK-41131 covers refusal, TASK-367 covers discovery and TASK-39042 covers Console settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Shared local and Custom dispatch actually posts to the contract's canonical chat URL for accepted bare hosts, complete endpoints and mounted roots or model URLs.
- [ ] #2 Endpoint refusal continues to occur before any POST and route-owning providers keep their documented wire paths.
- [ ] #3 Tests assert actual request URLs at the transport boundary through normal dispatch.
<!-- AC:END -->
