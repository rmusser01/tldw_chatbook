---
id: TASK-47872
title: Keep model-switcher search and Recent rows on ready, current entries
status: To Do
created_date: 2026-12-19 21:19
labels:
- console
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Searching 'Qwen' put the cursor on a Not-ready Command Code row instead of the only ready match; the Recent row still showed the previous model after the llama.cpp endpoint changed; a typed-model-id row offered to send 'Qwen' to PolyStrata. The cause named here is the walkthrough's reading of a symptom; it has not been traced to code yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Search places the cursor on the best ready match
- [ ] #2 Recent rows reflect the provider's current endpoint/model
- [ ] #3 Typed-model-id rows are offered only for providers that accept free model ids and are ready
- [ ] #4 Regression tests cover each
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
