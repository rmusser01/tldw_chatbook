---
id: TASK-44731
title: Advertise only working engines for Local Research web search
status: To Do
assignee: []
created_date: '2026-12-03 01:48'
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
- [ ] #1 A placeholder engine cannot be selected as a working local provider or return an ordinary empty-result response as if a search ran.
- [ ] #2 A capability/dispatch contract test distinguishes unsupported engines, genuine zero results and operational provider failures. Server-provided capabilities retain their own owner.
<!-- AC:END -->
