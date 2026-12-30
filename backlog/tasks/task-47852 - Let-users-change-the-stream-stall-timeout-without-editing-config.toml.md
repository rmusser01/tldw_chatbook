---
id: TASK-47852
title: Let users change the stream stall timeout without editing config.toml
status: To Do
created_date: 2026-12-19 21:10
labels:
- settings
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The stall failure says 'raise chat_defaults.stream_stall_timeout_seconds in config.toml' (Chat/provider_failures.py:145-149); no Settings control exists.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The stall timeout can be changed in Settings with a plain explanation
- [ ] #2 The stall failure copy points at that Settings control instead of config.toml
- [ ] #3 Regression tests cover the setting round-trip and the copy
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
