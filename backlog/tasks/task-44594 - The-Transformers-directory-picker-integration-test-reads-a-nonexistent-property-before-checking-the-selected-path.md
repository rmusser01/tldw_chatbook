---
id: TASK-44594
title: The Transformers directory-picker integration test reads a nonexistent property
  before checking the selected path
status: Done
created_date: 2026-12-02 18:30
priority: low
references:
- Tests/ProductionApp/test_llm_destination_actions.py
- tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events_transformers.py
- tldw_chatbook/Third_Party/textual_fspicker/select_directory.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-10 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

The test reaches the picker after the handler successfully resolves a Hugging Face cache or fallback directory. The test raises AttributeError at the first start-directory assertion and never verifies the remaining cache fallback, field updates or selected path behavior. The real picker is constructed with the correct starting directories.

Reached through The production-app test presses the real Transformers Browse button and captures the vendored SelectDirectory supplied to app.push_screen.. Affected code is test_transformers_browse_and_list_preserve_provider_cache_and_selected_root at lines 1485, 1496 and 1506.

Evidence (measured). The instrumented test failed at line 1485 with SelectDirectory object has no attribute location. systems-transformers-picker.py independently drove the real handler with an existing cache, missing cache with existing parent, and missing parent. All three real widget starts matched the expected directories. None of those widgets exposes .location. The mounted dialog sets its path input from DirectoryNavigation.location.

Smallest improvement. Assert the user-visible directory in a mounted picker or the real widget contract, then continue through the existing callback and list checks.

Related work. TASK-32811.1 fixes the production handler’s old external import; the active handler already opens the vendored dialog and satisfies that task’s picker criteria. Done TASK-2101 concerns a different action-census test in the same module. Searches for this test name, HF_HUB_CACHE and the stale .location assertions found no matching repair task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The production-app test reaches its selection and list assertions with the actual vendored picker.
- [x] #2 All three cache fallback cases verify the starting directory using a real picker behavior or public mounted state.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise the three actual Transformers Browse fallback locations at the mounted picker surface and preserve the selected provider cache/list assertions.

ADR required: no
ADR path: N/A
Reason: Update shipped examples and tests to use their current public widget APIs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The private-profile production-app scenario mounted each real SelectDirectory and read its visible path input for an existing cache, an existing parent and the home fallback. The selected folder, preserved unrelated inputs and Transformers listing assertions all passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
