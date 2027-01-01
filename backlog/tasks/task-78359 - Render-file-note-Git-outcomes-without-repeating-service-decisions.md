---
id: TASK-78359
title: Render file-note Git outcomes without repeating service decisions
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78358
labels:
- refactor-2026-12-31
- phase-6c
- notes
priority: low
references:
- tldw_chatbook/Widgets/Library/library_file_notes_workspace.py
- Tests/UI/test_library_file_notes_workspace.py
- Tests/UI/test_library_file_notes_git.py
- Tests/UI/test_library_file_notes_git_diff.py
- Tests/UI/test_library_file_notes_git_push.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/038-file-notes-guarded-session-commit.md
- backlog/decisions/039-file-notes-guarded-session-push.md
- backlog/decisions/150-design-token-system-and-design-language.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workspace widget should display reviewed service results and preserve focus while a job settles. It should not infer permission or success from incidental process output.

Roadmap section 6C at dev 8a51e84cb6. Requires TASK-78358. The service must supply a stable outcome before the view stops making its own decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The widget renders the service's review, decline, cancellation, no-change, success and failure outcomes without duplicating repository or write decisions.
- [ ] #2 A delayed completion after switching file, workspace or screen cannot overwrite another editor, steal focus or relabel the current operation.
- [ ] #3 Mounted tests verify review before writes, no operation on decline, cancellation recovery and the existing keyboard and focus behavior on success and error.
- [ ] #4 The widget adds no subprocess, credential read, hard-coded style or route. Service and mounted UI checks pass together.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
