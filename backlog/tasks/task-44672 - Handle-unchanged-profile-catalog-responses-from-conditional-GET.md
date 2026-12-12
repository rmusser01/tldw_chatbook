---
id: TASK-44672
title: Handle unchanged profile catalog responses from conditional GET
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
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
- [x] #1 A conditional 304 has an explicit documented unchanged outcome accessible to the caller.
- [x] #2 A conditional 200 continues to return the catalog and ETag behavior remains compatible with existing callers.
- [x] #3 HTTP transport coverage verifies both statuses and preserves redirect credential handling.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/tldw_api/client.py and add or run the focused regression before modifying production code.
2. A conditional 304 has an explicit documented unchanged outcome accessible to the caller.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: HTTP transport coverage verifies both statuses and preserves redirect credential handling.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All seven account-client and redirect tests passed. HTTPX MockTransport exercised conditional 200, conditional 304, unconditional 304 and the server-scope result. [Implementation PR #3946](https://github.com/rmusser01/tldw_chatbook/pull/3946).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/tldw_api/test_auth_user_client.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
