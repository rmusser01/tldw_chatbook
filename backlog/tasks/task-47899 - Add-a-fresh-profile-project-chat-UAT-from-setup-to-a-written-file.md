---
id: TASK-47899
title: Add a fresh-profile project-chat UAT from setup to a written file
status: To Do
created_date: 2026-12-19 21:28
labels:
- qa
- console
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Tests/QA/test_project_chat_uat.py preconfigures provider, onboarding, read permissions and Full agent tools, so CI never walks the friction this review hit (context window unknown, tools off, folder read-only, consent prompts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A UAT starts from a fresh profile, configures a scripted local model through the UI path a user takes, and ends with a file written into a bound folder
- [ ] #2 The UAT fails if any step needs a config.toml edit
- [ ] #3 It runs in an existing CI lane or is registered in one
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
