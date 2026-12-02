---
id: TASK-44248
title: Align the public Study document operations with the configured server adapter
status: Done
created_date: 2026-12-02 17:16
priority: low
references:
- tldw_chatbook/Study_Interop/study_scope_service.py
- tldw_chatbook/Study_Interop/server_study_service.py
- tldw_chatbook/tldw_api/client.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:30
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding INT-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Call any public server Study document operation, including listing documents or inspecting a job. All ten operations fail on missing adapter attributes before a client method runs. Programmatic consumers cannot use the advertised facade; the current Study Guides pane does not call this surface.

Reached through Public exported StudyScopeService → app.study_scope_service → configured ServerStudyService; the Study Guides pane currently displays an availability notice. Affected code is StudyScopeService.generate_study_document through get_study_document_statistics (study_scope_service.py:1854–1974), ServerStudyService.

Evidence (measured). interop-facade-gaps.py called each shipped operation against a real ServerStudyService. All ten raised AttributeError with the missing method name. The existing scope tests use a fake that implements all ten. The typed client exposes matching chat-document endpoint families starting at client.py:13441. Product-level compatibility of all payloads still needs to be checked.

Smallest improvement. Match each documented public capability to a real adapter operation with the verified request/result schema, or explicitly report unavailable operations before dispatch when the product contract does not support them.

Related work. Searched for list_study_documents, generate_study_document, get_study_document_job_status, study.guides.observe and Study document parity. TASK-19041 documented the availability notice in the current Study screen. No matching task for the concrete adapter contract was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the ten methods either reaches a verified production adapter/client method or reports a deliberate unsupported capability.
- [x] #2 A test exercises the exported scope with the actual ServerStudyService for listing and representative job, document and prompt operations.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/033-application-session-state-ownership.md. Exercise the exported Study scope against its actual adapter and match each document/job/prompt operation to an existing HTTP method or identify its unsupported capability before dispatch.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The concrete adapter now implements all ten exported Study document operations through the existing typed chat-document routes and request schemas. A real TLDWAPIClient over a local transport fixture verified listing, generation, job status/cancellation, document get/delete, saved prompts, bulk, statistics and server-owned results.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
