---
id: TASK-48663
title: Do not credit an unrelated API key in the first-launch readiness notice
status: To Do
created_date: 2026-12-24 20:44
labels:
- console
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On first launch the Console said "Found OPENAI_API_KEY — you're ready to chat with Custom OpenAI-compatible · fake-model" (Chat/console_onboarding_state.py, unchanged from dev). That reads as if the OpenAI key made a different provider ready, which misleads the user about the credential new chats will use.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When no found key belongs to the provider new chats use, the notice does not credit that key with readiness
- [ ] #2 The notice still says that new chats are ready
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found in A1 review round 14 / live UAT, 2026-12-24
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
