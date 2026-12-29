---
id: TASK-47859
title: Ask for project-instruction consent once per workspace and destination
status: To Do
created_date: 2026-12-19 21:13
labels:
- console
- workspaces
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'Send project instructions?' appears before every new chat, even when there is nothing to send ('No root file found · 0 bytes'), and shows a raw session UUID; it appeared 6 times in one walkthrough. Required today by ADR-317 (backlog/decisions/317-console-project-instruction-local-state-and-preflight.md:140; per-session key at Chat/console_project_instructions.py:52-58, compared at Chat/console_chat_controller.py:2266). The owner approved amending ADR-317 on 2026-12-19: ask once per workspace + folder + destination.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 ADR-317 is amended: an acknowledgement is remembered per workspace, bound folder set and provider destination, and the prompt returns only when one of those changes
- [ ] #2 When no instruction file exists the prompt uses short copy and no session id
- [ ] #3 Tests pinning the per-session prompt (test_no_root_still_confirms_before_first_provider_call, test_notice_key_reprompts_for_provider_or_endpoint_not_model) are updated to the amended rule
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
