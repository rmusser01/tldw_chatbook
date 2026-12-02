---
id: TASK-44249
title: Give server Skills count and directory import explicit capability behavior
status: Done
created_date: 2026-12-02 17:17
priority: low
references:
- tldw_chatbook/Skills_Interop/skills_scope_service.py
- tldw_chatbook/Skills_Interop/server_skills_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:30
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding INT-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Call count_skills() with its documented default server mode, or request a directory import in server mode. Both calls leak AttributeError from the configured adapter, while list_unsupported_capabilities(server) returns an empty list. Local Library directory imports are unaffected.

Reached through Public app.skills_scope_service → configured ServerSkillsService; Library directory-import callers explicitly select local mode. Affected code is SkillsScopeService.count_skills (skills_scope_service.py:234,259) and import_skill_directory (340).

Evidence (measured). interop-facade-gaps.py reproduced both exceptions using the shipped scope and concrete server adapter with no transport. The same scope correctly binds the two local methods. Tests/Skills/test_skills_count_seam.py covers the local backend. The server adapter exposes list_skills with a typed total, while directory import has only local callers.

Smallest improvement. Define the server count against the correct managed-skill visibility policy or report it as unsupported, and explicitly restrict directory import to its implemented source unless an actual remote contract is present.

Related work. Searched count_skills, import_skill_directory, server Skills count, server directory import, scope capability and local-only import. TASK-18705 covers project skill discovery/local import, and TASK-26989 only formatted the existing tests. No server facade capability defect was tracked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The documented default count returns the agreed total or a deliberate unsupported-capability result.
- [x] #2 A server directory import reports its source restriction before touching a local path or adapter attribute. Existing local counts and directory import behavior pass.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/009-local-skill-trust-boundary.md. Verify the server total includes hidden registered skills and read it without transferring the collection. Restrict filesystem directory imports to the selected local backend. Exercise the two source contracts and existing local flows.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The default server count reads the all-managed registry total including hidden skills in one one-row request. A remote directory import identifies local-only ownership before inspecting its path. Existing local count and import suites and the new typed-client regressions passed. The combined verified batch passed 27 targeted cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
