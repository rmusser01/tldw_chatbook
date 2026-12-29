---
id: TASK-47901
title: Let a folder binding cover listing and reading that folder
status: To Do
created_date: 2026-12-19 21:29
labels:
- agents
- security
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). After binding a folder, the first fs_list of that folder still raised 'Approval required · List directory · may read private local data'. The file list and read tools carry no risk tags (Agents/local_tool_provider.py, tags=()); they ask because the permission default is Ask. Decide with an ADR whether binding a folder can grant read/list inside it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An ADR records whether a binding grants read/list, with the security reasoning
- [ ] #2 If granted, reads inside a bound folder no longer prompt while writes still do; tests cover both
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
