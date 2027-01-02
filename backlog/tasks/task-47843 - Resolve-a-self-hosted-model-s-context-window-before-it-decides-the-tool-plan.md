---
id: TASK-47843
title: Resolve a self-hosted model's context window before it decides the tool plan
status: To Do
created_date: 2026-12-19 20:37
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A 2026-12-19 live UX walkthrough (Console, llama.cpp serving a 262,144-token Qwen 27B) found every Console send planned against the unverified 32,000-token fallback and the 4,096-token unverified self-hosted plan: the window is probed only in the background after a send and a successful probe is kept for 60 s, so plain chat sent zero tools and full-tools chats got a compact find/load surface with a 3,072-token input ceiling that failed two rounds later with 'request exceeds model context budget'. Settings showed 'override · nothing detected' while the server reported n_ctx. A user running a local model cannot get tools or a working agent run without hand-entering a context window.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A context window the server reported stays in effect for later sends after the probe cache's freshness window passes, while a refresh still runs in the background (no send waits on metadata)
- [ ] #2 Choosing a provider/model for a chat or opening a session starts the context-window probe, so the first send after selection can use the server-reported window
- [ ] #3 With a llama.cpp server reporting n_ctx, a Console send made after selection advertises the direct tool surface instead of the 4,096-token compact or empty plan (regression test)
- [ ] #4 Existing behaviour that a send never waits on metadata stays pinned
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
