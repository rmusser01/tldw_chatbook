---
id: TASK-50175
title: Route a sub-agent to another provider without editing config.toml, and show
  what a child run uses
status: To Do
created_date: 2026-12-26 15:53
labels:
- console
- agents
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. A power user who combines several APIs can only route an ad-hoc sub-agent to another provider after setting spawn_override_enabled in config.toml, and a child run's parameters follow a six-layer precedence that nothing in the UI shows (critique, power-user persona). They cannot set up the harness they came for from the app, or tell why a child used the model it did.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The sub-agent provider override can be turned on from the app's Settings, with copy that says what it allows
- [ ] #2 A child run's card or log line shows the provider, model and reply budget it actually used and which setting each came from
- [ ] #3 Tests pin the Settings switch writing the same setting config.toml did, and the child card naming each value's source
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
