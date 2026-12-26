---
id: TASK-47879
title: Say when the default model isn't one the server lists
status: To Do
created_date: 2026-12-19 21:22
labels:
- settings
- providers
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Readiness read 'Ready · reachable' while the default model did not exist on the new endpoint (harmless for llama.cpp, which ignores the name, but misleading elsewhere). The cause named here is the walkthrough's reading of a symptom; it has not been traced to code yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When the server lists models and the default is not among them, readiness says so without blocking servers that ignore model names
- [ ] #2 Regression test covers listed, unlisted and name-ignoring servers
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
