---
id: TASK-47875
title: Show provider display names in the first-run summary
status: Done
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
- [x] #1 The summary shows the provider's display name
- [x] #2 Key-check behaviour is unchanged (provider passed explicitly instead of parsed from the row text)
- [x] #3 Pinned tests are updated deliberately
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests: the Summary's Provider row reads the display name (llama.cpp, OpenRouter); the key-check marking keeps working when the row no longer holds the raw key.
2. `build_summary_rows` writes `provider_display_name`; `mark_unchecked_listing_keys` takes the provider key explicitly (the Summary step passes it) instead of parsing the row text.
3. Update the pinned tests deliberately.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

The Summary's Provider row shows the provider's display name; the key check gets the provider key passed in.
- `UI/Wizards/first_run_setup_state.py::build_summary_rows`: `provider_display_name(raw, app_config)` for the row detail.
- `UI/Wizards/first_run_key_check.py::mark_unchecked_listing_keys`: `provider` is now a required keyword (no parsing of `row.detail`); the "(key not checked)" suffix joins after a display name that ends in ")".
- `UI/Wizards/first_run_summary_step.py`: passes the provider key (the skip overlay's provider, else `chat_defaults.provider`).
- Pinned tests updated deliberately: `Tests/UI/test_first_run_model_skip_summary.py` (three "✓ Provider — <key>" pins now use the display name), `Tests/Wizards/test_first_run_key_check.py` (rows carry display names; provider passed), `Tests/Wizards/test_first_run_setup_state.py` (one-click server row reads "llama.cpp").
- Docs: `Docs/User_Guide/First_Run_Setup.md` (the NVIDIA NIM example read "Provider — nvidia").
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
