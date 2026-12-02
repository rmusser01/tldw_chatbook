---
id: TASK-44245
title: Accept typed server responses in the Study quiz workflow
status: Done
created_date: 2026-12-02 17:15
priority: high
references:
- tldw_chatbook/Study_Interop/quiz_scope_service.py
- tldw_chatbook/Study_Interop/quiz_normalizers.py
- tldw_chatbook/Study_Interop/server_quiz_service.py
- tldw_chatbook/tldw_api/client.py
- tldw_chatbook/UI/Study_Modules/quizzes_handler.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:19
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding INT-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Use the server-backed Study screen with at least one quiz, create a quiz, or start an attempt and receive a valid server response. Both global and workspace pickers fail to load. Successful writes are reported as failures and the create draft is preserved, so retrying can create a duplicate. Successful attempt starts can likewise be hidden.

Reached through Study → Quizzes → StudyQuizzesController.refresh_quizzes/create_quiz/start_attempt → QuizScopeService → ServerQuizService → TLDWAPIClient. Affected code is QuizScopeService._filter_quiz_scope (quiz_scope_service.py:137), create_quiz (276), quiz_normalizers._require_mapping (quiz_normalizers.py:8).

Evidence (measured). interop-study.py passes normal JSON through the production typed HTTP client. Both lists raised AttributeError because QuizResponse has no get method. Create and Start rejected QuizResponse and QuizAttemptResponse as non-mappings after one successful POST each. A mounted full Study screen with the same client displayed “Failed to create quiz.” and retained the submitted draft. Offline transport was substituted immediately below the typed client.

Smallest improvement. Convert the typed server records to mapping data at one Quiz adapter boundary, including nested questions and answers, before scope filtering and result normalization. Follow the neighboring ServerStudyService conversion pattern.

Related work. Searched task, archive and draft records for QuizResponse, QuizAttemptResponse, _filter_quiz_scope, typed server quiz responses, mapping-like quiz records and failed quiz creation. TASK-36099 preserves later drafts after an earlier create, TASK-36899 protects Start across a scope change and TASK-34000.6 fixed caller keyword mismatches. None covers typed return values.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A typed response from TLDWAPIClient populates global and matching workspace quiz lists and excludes the other scope.
- [x] #2 The mounted Create and Start flows publish the successful server result once, preserve the returned identifiers and leave no retry invitation after success.
- [x] #3 Typed questions and nested attempt answers round-trip through the same server adapter; local mapping responses still render.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/033-application-session-state-ownership.md. This restores compatibility with the existing Study routing and HTTP boundaries. Reproduce the normal typed HTTP client through the Quiz adapter and mounted create/start controls. Normalize the actual typed responses and verify nested questions and answers with mapping compatibility.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ServerQuizService now converts typed records and list envelopes before normalization, retaining nested attempt answers and questions. The mounted Create and Start flows each made one POST and retained the returned identifiers. The scoped adapter, routing and mounted regression run passed 110 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
