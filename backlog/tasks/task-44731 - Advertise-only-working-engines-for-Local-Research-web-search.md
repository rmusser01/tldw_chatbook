---
id: TASK-44731
title: Advertise only working engines for Local Research web search
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:48'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Research_Interop/local_research_search_service.py:13'
  - 'tldw_chatbook/Research_Interop/local_research_search_service.py:176'
  - 'tldw_chatbook/Web_Scraping/WebSearch_APIs.py:2289'
  - 'tldw_chatbook/Web_Scraping/WebSearch_APIs.py:2841'
  - Tests/Research/test_local_research_service.py
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit baidu (P3).

list_supported_websearch_engines advertises Baidu, but search_web_baidu is an empty function and its response parser also does nothing. A scoped Local Research call returned zero results and an unrelated configuration warning without any upstream request.

Derive the selectable local list from implemented dispatch, or explicitly report this engine unavailable until an adapter exists.

Related work and boundaries

The server adapter has a separate capability boundary. Keep local exposure aligned with local execution.

Evidence locations

- tldw_chatbook/Research_Interop/local_research_search_service.py:13
- tldw_chatbook/Research_Interop/local_research_search_service.py:176
- tldw_chatbook/Web_Scraping/WebSearch_APIs.py:2289
- tldw_chatbook/Web_Scraping/WebSearch_APIs.py:2841
- Tests/Research/test_local_research_service.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A placeholder engine cannot be selected as a working local provider or return an ordinary empty-result response as if a search ran.
- [x] #2 A capability/dispatch contract test distinguishes unsupported engines, genuine zero results and operational provider failures. Server-provided capabilities retain their own owner.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/315-local-research-execution-engine.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Research_Interop/local_research_search_service.py and add or run the focused regression before modifying production code.
2. Derive the selectable local list from implemented dispatch, or explicitly report this engine unavailable until an adapter exists.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A capability/dispatch contract test distinguishes unsupported engines, genuine zero results and operational provider failures. Server-provided capabilities retain their own owner.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Ten Local Research and scope cases passed, including the scoped catalog and Brave dispatcher/parser. The larger Research/Web selection passed 86 tests with three skips using the admitted profile fixture. [Implementation PR #3957](https://github.com/rmusser01/tldw_chatbook/pull/3957).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Research/test_local_research_search_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
