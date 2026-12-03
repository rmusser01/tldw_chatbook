---
id: TASK-44250
title: Accept the exported QuizBackend enum wherever the Quiz scope accepts a backend
status: Done
created_date: 2026-12-02 17:17
priority: low
references:
- tldw_chatbook/Study_Interop/__init__.py
- tldw_chatbook/Study_Interop/quiz_scope_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:20
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding INT-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Pass the package’s public QuizBackend enum instead of its identical underlying string value. Both enum members raise ValueError before dispatch. Programmatic callers cannot use the companion type exported with QuizScopeService. The mounted controller passes strings.

Reached through Public Study_Interop.QuizScopeService APIs including list_unsupported_capabilities(mode=QuizBackend.SERVER). Affected code is QuizScopeService._resolve_backend (quiz_scope_service.py:55), QuizBackend (quiz_scope_service.py:17).

Evidence (measured). interop-facade-gaps.py called mode resolvers for all 31 public Interop backend enums at the pinned commit. The other 30 accepted their own enum and text identically. For QuizBackend, both enum values failed. interop-enum.log records the actual public method accepting local/server strings and rejecting the corresponding enums.

Smallest improvement. Return a supplied QuizBackend instance unchanged or normalize its value. Retain existing case and whitespace handling for strings and reject unknown modes.

Related work. Searched QuizBackend, backend enum, _resolve_backend, invalid quiz backend and Study scope compatibility through task, archive and draft records. No existing enum-resolution defect was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every QuizScopeService entry accepting mode treats QuizBackend.LOCAL/SERVER and their string values identically.
- [x] #2 Unknown text remains rejected, and an omitted mode continues to use the established local default.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/033-application-session-state-ownership.md. This restores compatibility with the existing Study routing and HTTP boundaries. Exercise the exported enum against each routing entry and compare strings, local default and invalid modes. Reuse the sibling backend convention.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
QuizScopeService accepts the exported enum for all backend-resolved operations. Both enum members match their string routes; omitted and invalid mode behavior remain covered. The scoped adapter, routing and mounted regression run passed 110 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
