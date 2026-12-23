---
id: TASK-48401
title: Remote Models search fails for every query
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-22 18:35'
updated_date: '2026-12-22 18:35'
labels:
  - models
  - bug
dependencies:
  - TASK-48371
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every free-text search in Remote Models ends with "This repository cannot be safely inspected." Hugging Face no longer includes the access-gating field in its default search response, and one entry without it makes the app refuse the whole response. Found while checking TASK-48371 live.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A free-text search lists matching repositories with their access, gating, downloads, likes and update date.
- [ ] #2 A search still makes one metadata request, with the same result limit and size bound.
- [ ] #3 An entry that cannot be used is left out without hiding the others.
- [ ] #4 A response with no usable entry is reported as a failed search, not as "no matching repositories", and the message does not blame a repository.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
Reason: same endpoint and trust boundary; only the requested fields change.

1. Ask for the fields the parser reads, by name, and read the repository from `id`.
2. Leave out unusable entries; fail when none is usable.
3. Give a failed search its own message.
4. Test against the current response shape and check a live search in the app.
<!-- SECTION:PLAN:END -->
