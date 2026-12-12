---
id: TASK-46126
title: Clarify Starter, capture scope, counts and loaded item state
status: In Progress
assignee: [codex]
created_date: 2026-12-11 22:00
labels: [library, ux]
dependencies: []
---

## Description

Address the December 11 Library review so users can verify what happened and continue their work.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Starter orientation fits compact terminals and avoids unnecessary duplication.
- [x] #2 Capture grouping, unavailable counts and row activation communicate their actual scope.
- [x] #3 Validate the entry and reader paths with agent and Pilot checks.
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: N/A
Reason: Presentation fixes and tests preserve existing contracts including ADR-212, ADR-299 and ADR-371.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

Updated Library landing and rail, Collections reader, prompt labels, Notes and Media reader cues. Added checks for unknown totals, unavailable actions, Starter steps and keyboard access. The access agent reported 116 distinct targeted cases passing across runs. No CSS change.

See Docs/QA/library-ux-agent-validation-2026-12-11.md for limitations and outstanding validation.
