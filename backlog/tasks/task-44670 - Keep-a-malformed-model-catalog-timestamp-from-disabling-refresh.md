---
id: TASK-44670
title: Keep a malformed model catalog timestamp from disabling refresh
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - model-catalog
dependencies: []
references:
  - 'tldw_chatbook/LLM_Provider_Catalog/model_discovery_disk_cache.py:39-54'
  - 'tldw_chatbook/LLM_Provider_Catalog/model_discovery_disk_cache.py:319-325'
  - 'tldw_chatbook/app_feature_glue.py:543-554'
  - 'tldw_chatbook/app_feature_glue.py:574-575'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-16 (P3) on dev f6f6e6c5a4.

A cache timestamp can parse successfully but overflow during conversion to UTC, outside the per-entry error handler. A pinned load with a valid row retained one result, then returned no rows and raised after adding the malformed first entry. Startup discards the store on that error and exits its auto-refresh scheduling path.

Source evidence

- tldw_chatbook/LLM_Provider_Catalog/model_discovery_disk_cache.py:39-54,319-325
- tldw_chatbook/app_feature_glue.py:543-554,574-575

Existing work checked

Prior model catalog audit addressed fsync. Searched invalid timestamp, corrupt cache and auto-refresh recovery tasks. ADR-020 applies.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A bad entry including a UTC boundary overflow is discarded while other valid entries load.
- [x] #2 A malformed cache record cannot disable opted-in refresh on future launches.
- [x] #3 Tests cover mixed valid and invalid entries and continued startup scheduling.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/020-automatic-model-catalog-refresh.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/LLM_Provider_Catalog/model_discovery_disk_cache.py and add or run the focused regression before modifying production code.
2. A bad entry including a UTC boundary overflow is discarded while other valid entries load.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Tests cover mixed valid and invalid entries and continued startup scheduling.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 30 cache tests passed. Real disk loads preserve healthy providers beside timestamps that overflow UTC at either date bound. [Implementation PR #3932](https://github.com/rmusser01/tldw_chatbook/pull/3932).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/LLM_Provider_Catalog/test_model_discovery_disk_cache.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
