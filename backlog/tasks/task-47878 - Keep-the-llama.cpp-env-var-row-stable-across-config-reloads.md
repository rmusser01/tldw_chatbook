---
id: TASK-47878
title: Keep the llama.cpp env-var row stable across config reloads
status: To Do
created_date: 2026-12-19 21:21
labels:
- settings
- providers
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Env var row read 'No credential required · not used' then later 'LLAMA_CPP_API_KEY · not set': a keyless save deletes api_key_env_var (Chat/provider_setup_persistence.py:1315) but a reload merges the template's api_key_env_var back (config.py:3976-4000; default_config.toml:1186-1187).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The row reads the same before and after a config reload for a keyless llama.cpp setup
- [ ] #2 Env-var detection via the registry's candidates still works
- [ ] #3 Regression test covers save then reload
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
