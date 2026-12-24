---
id: TASK-47877
title: Trim first-run setup for a first build
status: To Do
created_date: 2026-12-19 21:21
labels:
- first-run
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Quick setup has no Tools step and the Summary buries the tool gates path (first_run_setup_state.py:1323-1330); the Model step shows a saved-model-list note mid-setup (Chat/provider_catalog.py:101-105); a keyless profile still gets a full 'Nothing to protect' Protect step (deliberate stable step count, TASK-21148); the opener says 'chat, notes, documents' only; 'Skip setup' vs 'Exit setup' differ.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Quick setup lets a user turn on workspace file tools or says in one line how, without a five-level path
- [ ] #2 The saved-model-list note is behind a disclosure
- [ ] #3 A keyless Protect step reads as skipped without breaking the stable step count
- [ ] #4 The opener mentions building; skip/exit wording is consistent
- [ ] #5 Pinned copy/step-order tests are updated deliberately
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
