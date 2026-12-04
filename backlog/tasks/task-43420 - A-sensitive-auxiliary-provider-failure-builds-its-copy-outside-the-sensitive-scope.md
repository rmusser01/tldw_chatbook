---
id: TASK-43420
title: A sensitive auxiliary provider failure builds its copy outside the sensitive scope
status: To Do
assignee: []
created_date: '2026-11-30 01:00'
labels:
  - console
  - privacy
  - errors-recovery
dependencies: []
references:
  - >-
    backlog/tasks/task-33621.26 -
    Console-automatic-work-runs-still-blame-the-model-when-a-provider-rejects-a-tool-definition.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in review of TASK-33621.26 (2026-11-29). It is pre-existing and also on dev d7bab8ee25.

`ConsoleProviderGateway._complete_auxiliary` makes its provider call inside `with sensitive_llm_request():`, but its `except Exception` leg (`console_provider_gateway.py`, the `_gateway_sentence(ChatProviderError(_error_copy_for(safe_provider_error_copy, ...)))` raise) runs after that block has exited. TASK-33621.26 made `provider_reason_for_exception` read no provider text for a sensitive request, but that check sees no sensitive scope here. So a provider failure on a sensitive side-call, whose chain still holds the HTTP response, still gets its copy built with the provider's own text. An example is an OpenAI 5xx raised through `raise_for_http_error`, which keeps its `__context__`: the copy reads "… OpenAI says: “…”", echoed prompt and all.

The reviewer found that all five current callers discard the message, so the leak is latent today. Any caller that shows or stores it would publish provider text that the sensitive policy exists to keep out.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A sensitive auxiliary request's failure copy carries none of the provider's response text, whether or not its exception chain still holds the response
- [ ] #2 A test drives a real auxiliary request whose provider answers a 5xx carrying a sentinel (through the real gateway, chat_api_call and adapter; only the HTTP answer is local) and finds the sentinel in neither the raised error's message nor its copy; it is red before the fix
- [ ] #3 A non-sensitive request's failure copy still shows the provider's allowlisted reason
<!-- AC:END -->
