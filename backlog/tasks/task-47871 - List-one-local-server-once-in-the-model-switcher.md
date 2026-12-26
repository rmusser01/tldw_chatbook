---
id: TASK-47871
title: List one local server once in the model switcher
status: To Do
created_date: 2026-12-19 21:18
labels:
- console
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). One server on 127.0.0.1:8080 appeared as Ready under llama.cpp, PolyStrata, Strata and TabbyAPI, because untouched shipped defaults share :8080 (Config_Files/default_config.toml:1174,1181,1282) and are probed by design (TASK-33005.6 AC#3; Widgets/Console/console_model_popover.py:1587-1630). First-run already merges one server per port (Chat/local_server_discovery.py:784).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Untouched shipped-default providers that resolve to the same probed endpoint collapse into one row showing host:port
- [ ] #2 A provider the user configured is never hidden
- [ ] #3 Regression tests cover the collapse and the configured exception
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
