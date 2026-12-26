---
id: TASK-47869
title: Clear the 'Not sent' banner once the message is sent
status: To Do
created_date: 2026-12-19 21:17
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). After a pre-send refusal ('Your message was not sent …'), the 'Not sent … Restore / Discard' banner stayed above the composer after the same text was later sent successfully. The cause named here is the walkthrough's reading of a symptom; it has not been traced to code yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The banner clears when the draft it refers to is sent or discarded
- [ ] #2 Regression test covers refuse-then-send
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
