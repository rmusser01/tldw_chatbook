---
id: TASK-47893
title: Resolve overlapping write tools and starter tool defaults
status: To Do
created_date: 2026-12-19 21:27
labels:
- agents
- tools
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Two write paths exist (write_file gate vs fs_write via Full agent tools); Read file / List directory default off while Multi-model code review defaults on (Agents/tool_catalog.py _GATEABLE_BUILTINS). The cause named here is the walkthrough's reading of a symptom; it has not been traced to code yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Overlapping file tools are consolidated or clearly differentiated in the gate copy
- [ ] #2 Default gate choices are recorded with reasons; any changed default has a migration note
- [ ] #3 Regression tests cover the defaults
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
