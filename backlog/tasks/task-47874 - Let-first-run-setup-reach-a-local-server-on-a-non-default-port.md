---
id: TASK-47874
title: Let first-run setup reach a local server on a non-default port
status: To Do
created_date: 2026-12-19 21:20
labels:
- first-run
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). First-run auto-detect probes a fixed port list; it found a server on :8080 but would not find one on :9931. The cause named here is the walkthrough's reading of a symptom; it has not been traced to code yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 First-run setup offers a plain way to enter a local server address when auto-detect finds nothing suitable, and checks it
- [ ] #2 Regression test covers a non-default port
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
