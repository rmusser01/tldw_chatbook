---
id: TASK-47892
title: Move agent tool gates out of the MCP server detail
status: To Do
created_date: 2026-12-19 21:26
labels:
- mcp
- agents
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Full agent tools and the built-in tool gates live in Settings ▸ Tools & MCP ▸ Servers ▸ the built-in MCP server's detail (UI/MCP_Modules/mcp_servers_mode.py:1459-1520, docstring calls it an accepted UX trade-off), under '◦ Off (opt-in) … Turned off — open to enable', which refers to exposing the MCP server to external clients.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Agent tool gates have their own clearly named place, separate from the external MCP server's on/off
- [ ] #2 Existing deep links and docs point to the new place
- [ ] #3 Pinned tests are updated deliberately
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
