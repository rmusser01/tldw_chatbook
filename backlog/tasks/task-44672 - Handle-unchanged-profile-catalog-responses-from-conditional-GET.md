---
id: TASK-44672
title: Handle unchanged profile catalog responses from conditional GET
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - api-client
dependencies: []
references:
  - 'tldw_chatbook/tldw_api/client.py:1347-1354'
  - 'tldw_chatbook/tldw_api/client.py:3496-3506'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-18 (P3) on dev f6f6e6c5a4.

The public profile catalog method accepts If-None-Match and sends it, but the common request handler converts HTTP 304 to APIResponseError. A real HTTPX MockTransport observed the header then reproduced the error. Existing redirect or stubbed tests do not exercise the real conditional response.

Source evidence

- tldw_chatbook/tldw_api/client.py:1347-1354,3496-3506

Existing work checked

Searched profile catalog ETag, conditional GET and HTTP 304 tasks. The current UI uses nonconditional reads.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A conditional 304 has an explicit documented unchanged outcome accessible to the caller.
- [ ] #2 A conditional 200 continues to return the catalog and ETag behavior remains compatible with existing callers.
- [ ] #3 HTTP transport coverage verifies both statuses and preserves redirect credential handling.
<!-- AC:END -->
