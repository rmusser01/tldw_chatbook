---
id: TASK-78358
title: Isolate file-note Git operation outcomes from the view
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6c
- notes
priority: medium
references:
- tldw_chatbook/Notes/file_notes_git_service.py
- tldw_chatbook/Widgets/Library/library_file_notes_workspace.py
- Tests/Notes/test_file_notes_git_service.py
- Tests/Notes/test_file_notes_git_commit.py
- Tests/Notes/test_file_notes_git_push.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/038-file-notes-guarded-session-commit.md
- backlog/decisions/039-file-notes-guarded-session-push.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The file-note Git service and workspace widget both interpret operation completion. Ensure there is one testable account of each outcome before reducing rendering responsibilities.

Roadmap section 6C at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The service can express existing review-required, declined, cancelled, no-change, success and failure outcomes in a headless test without a widget or application reference.
- [ ] #2 Disposable repository and recording-process tests show the same command selection, review order, consent and result semantics for diff, commit and push. Declining or cancelling cannot cause an unapproved write.
- [ ] #3 Cancellation and errors retain the previous cleanup and recovery behavior. Sanitized result details do not expose secrets or private workspace contents.
- [ ] #4 The current UI consumes the same outcomes through a compatible entry point. Any changed cross-module outcome contract has its ADR review before implementation.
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
