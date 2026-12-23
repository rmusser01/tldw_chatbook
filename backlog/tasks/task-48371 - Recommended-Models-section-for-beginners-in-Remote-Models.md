---
id: TASK-48371
title: Recommended Models section for beginners in Remote Models
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-22 17:45'
updated_date: '2026-12-22 17:45'
labels:
  - models
  - ui
dependencies:
  - TASK-20938
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote Models explains which file of a repository to choose, but a first-time user must already know which repository to search for. Show a short list picked by Chatbook, so a beginner can reach a sensible model file without inventing a search. Use only the metadata requests Remote Models already makes, and keep installing an explicit choice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Before any search, Remote Models shows a "Recommended Models" section with one starting pick and Lightweight, Coding and Reasoning alternatives; each entry states its purpose, repository, file type, download size and licence.
- [ ] #2 The section is shown without any network request and stays usable after a failed request.
- [ ] #3 Choosing an entry opens the existing repository inspection with one metadata request, and marks and selects the exact main GGUF file or the complete shard set, never an auxiliary GGUF.
- [ ] #4 If the recommended file or a shard is no longer in the repository, the screen says so and selects nothing.
- [ ] #5 Nothing downloads until the user reviews and confirms the install.
- [ ] #6 After search results replace the section, the user can bring it back.
- [ ] #7 Choosing another repository after a completed install offers its own install action.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
Reason: four static entries in one module; no new provider contract, request, storage or trust boundary.

1. Add the four entries as plain data, with a helper that finds the exact file set among a repository's candidates.
2. Render the entries in the results pane whenever there are no search results, using the existing repository button handler.
3. On resolution, pin, mark and select the recommended file set in the existing variant list.
4. Clear a completed install when another repository is chosen from the list.
5. Test the data, the entry-to-inspection step and shard-set selection; update the User Guide; check the app live.
<!-- SECTION:PLAN:END -->
