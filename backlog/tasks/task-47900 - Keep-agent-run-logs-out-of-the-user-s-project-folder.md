---
id: TASK-47900
title: Keep agent run logs out of the user's project folder
status: To Do
created_date: 2026-12-19 21:29
labels:
- agents
- workspaces
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Once the folder became writable, the app created .agent-runs/ inside the user's project folder (Agents/run_log.py:33-35, TASK-1270 sandbox fallback). It gitignores itself but is clutter in a user's folder. Check the original reasons first.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Run logs live in the app's data directory by default, or the reason they must live in the folder is recorded in an ADR and surfaced to the user
- [ ] #2 Existing run-log reading keeps working (migration if needed)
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
