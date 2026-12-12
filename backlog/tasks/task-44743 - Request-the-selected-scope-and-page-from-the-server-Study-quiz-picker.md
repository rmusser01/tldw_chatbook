---
id: TASK-44743
title: Request the selected scope and page from the server Study quiz picker
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 02:17'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/Study_Modules/quizzes_handler.py:368'
  - 'tldw_chatbook/Study_Interop/quiz_scope_service.py:144'
  - 'tldw_chatbook/Study_Interop/quiz_scope_service.py:199'
  - 'tldw_chatbook/Study_Interop/server_quiz_service.py:129'
  - 'tldw_chatbook/tldw_api/client.py:11436'
  - 'tldw_chatbook/Study_Interop/server_study_service.py:233'
  - 'Tests/Study_Interop/test_typed_quiz_and_deck_contract.py:71'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev 06f4dec310ff · audit server-quiz-page (P2).

Study → Quizzes sends only q, limit and offset; the companion server defaults to global records. Against the real FastAPI route at server commit 43d7acde473f, backed by its normal query on disposable SQLite, an explicit workspace request returned quiz ID 2 while the Chatbook picker returned none. For 500, 1,000 and 5,000 global quizzes the normal 100-row first page took 6, 11 and 51 HTTP requests and still displayed 100. The client gathers all pages, then filters and slices in Python. For N global quizzes and B requested items this costs floor(N/B)+1 HTTP calls for a single page and O(N) retained client rows.

Pass workspace/global scope, search, limit and offset through the public Quiz adapter and typed HTTP client. Request the selected page directly and retain the scoped normalized list shape. The server deck adapter already follows this contract.

Related work and boundaries

TASK-44245 and PR #3878 fix typed response normalization. Their AC1 also requires the workspace list to populate; the test fixture ignores the outgoing scope, leaving that requirement unmet with the companion server. TASK-44246 fixes the flashcard deck picker, and TASK-44250 handles the QuizBackend enum. This task owns the newly verified request and full-roster cost for quizzes.

Evidence locations

- tldw_chatbook/UI/Study_Modules/quizzes_handler.py:368
- tldw_chatbook/Study_Interop/quiz_scope_service.py:144
- tldw_chatbook/Study_Interop/quiz_scope_service.py:199
- tldw_chatbook/Study_Interop/server_quiz_service.py:129
- tldw_chatbook/tldw_api/client.py:11436
- tldw_chatbook/Study_Interop/server_study_service.py:233
- Tests/Study_Interop/test_typed_quiz_and_deck_contract.py:71
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With global records and records in two different workspaces, the production client request for one workspace returns its quizzes and excludes other scopes. Global mode returns only global quizzes. The test checks the actual outgoing query and server scope semantics.
- [x] #2 With at least 500 and 5,000 quizzes, requesting a 100-item first or later page performs one scoped list request at the requested offset and deserializes at most 100 items. Search, ordering and last-page behavior are preserved.
- [x] #3 Local Study behavior and the typed question, attempt and write results from TASK-44245 keep their existing contracts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/033-application-session-state-ownership.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Study_Modules/quizzes_handler.py and add or run the focused regression before modifying production code.
2. Pass workspace/global scope, search, limit and offset through the public Quiz adapter and typed HTTP client. Request the selected page directly and retain the scoped normalized list shape. The server deck adapter already follows this contract.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Local Study behavior and the typed question, attempt and write results from TASK-44245 keep their existing contracts.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Six regression cases and 92 Study tests passed. A live companion FastAPI and SQLite service returned the selected workspace. The picker made one request at 500, 1,000 and 5,000 quizzes. [Implementation PR #3922](https://github.com/rmusser01/tldw_chatbook/pull/3922).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Study_Interop/test_quiz_scope_service.py`, `Tests/Study_Interop/test_typed_quiz_and_deck_contract.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
