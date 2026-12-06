---
id: TASK-44286
title: Keep the Watchlists disposition contract test aligned with the missing-parser
  error
status: Done
created_date: 2026-12-02 17:21
priority: low
references:
- Tests/Subscriptions/test_watchlist_noise_not_volume.py
- tldw_chatbook/Subscriptions/local_watchlists_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:54
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. The key-set regression fails unconditionally on the supported, specific error reason before it can guard against drift.

Reached through Watchlists local result accounting → dispositions table → regression test. Affected code is test_disposition_count_keys_are_bound_to_the_real_constants and _disposition_count_keys.

Evidence (measured). The stock targeted node showed one extra mapping: DISPOSITION_ERROR with the shared BeautifulSoup installation hint. The live mapping intentionally supports it per completed TASK-21230; this table exists irrespective of the library being installed.

Smallest improvement. Include this error/reason pair in the test and assert it maps to the error counter.

Related work. Completed TASK-1394 describes the generic error pair. TASK-21230 added the supported specific reason. Searched the exact node and dispositions test tasks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The existing URL dispositions and the install-hint error map to their correct counter.
- [x] #2 A misspelled, removed or misclassified error reason still fails the regression.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Verify all Watchlists disposition-counter entries including the missing parser with its shared installation hint.

ADR required: no
ADR path: N/A
Reason: Repair regression fixtures while preserving production behavior and the existing ownership contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The reason table check covers the parser hint and the generic error. Changing the new mapping to skipped failed its counter assertion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
