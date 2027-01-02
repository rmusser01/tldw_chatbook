---
id: TASK-50179
title: Show which setting each sub-agent run's provider, model and budget came from
status: To Do
created_date: 2026-12-26 16:27
labels:
- console
- agents
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. A child run's parameters follow a six-layer precedence that nothing in the UI shows (critique, power-user persona). A power user combining several APIs cannot tell why a child used the model or reply budget it did, so they cannot fix a wrong route without reading the code. Routing a child to another provider from Settings is TASK-50175.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A child run's card or log line shows the provider, model and reply budget it actually used
- [ ] #2 Each of those values says which setting it came from (for example the call, the Persona, the workspace, the parent chat or the global default)
- [ ] #3 A test pins the card naming each value's source for a child whose values come from different layers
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
