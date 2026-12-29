---
id: TASK-56389
title: Keep the llama.cpp endpoint override after applying Chat settings
status: To Do
created_date: 2026-12-28 23:30
labels:
- console
- settings
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With llama.cpp, an environment or [console] endpoint override decides which server a chat with no Endpoint of its own sends to. Chat settings shows the configured provider URL in the Endpoint field as a default, and applying settings without touching that field stores the shown URL on the chat. Later sends then go to the configured server and the override is silently ignored. Seen in a test on 2026-12-28 (override port 9931, configured port 8080, chat with no Endpoint): the draft submitted by Apply carried the port 8080 URL. That it survives the commit was read from code, not exercised. Picking llama.cpp in Chat settings for a chat on another provider does the same. The same behaviour is on dev, so TASK-47850 did not introduce it. Chat settings' Reasoning effort list and Max tokens row read the server Apply stores (PR #4333 review round 3), so they show the configured server too; once Apply stops storing an unedited default, they must read the chat's own Endpoint, else the override, else the configured URL, as the send does.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Applying Chat settings without editing the Endpoint, including after picking llama.cpp for a chat on another provider, leaves a chat that had no Endpoint without one
- [ ] #2 With a llama.cpp endpoint override set, a send after such an Apply reaches the override's server
- [ ] #3 An Endpoint the user types and applies is still stored on the chat and used by its sends
- [ ] #4 Chat settings' Reasoning effort list and Max tokens row read the server the chat sends to after Apply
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
