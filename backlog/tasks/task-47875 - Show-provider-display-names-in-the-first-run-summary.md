---
id: TASK-47875
title: Show provider display names in the first-run summary
status: To Do
created_date: 2026-12-19 21:20
labels:
- first-run
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Summary shows 'Provider — llama_cpp' (raw key) because build_summary_rows writes chat_defaults.provider (UI/Wizards/first_run_setup_state.py:2558-2569); the raw key is read back by mark_unchecked_listing_keys (first_run_key_check.py:271-290). Pinned raw by Tests/UI/test_first_run_model_skip_summary.py tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The summary shows the provider's display name
- [ ] #2 Key-check behaviour is unchanged (provider passed explicitly instead of parsed from the row text)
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
