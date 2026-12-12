---
id: TASK-46125
title: Show actual Library search coverage, outcomes and available actions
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
- [x] #1 Word search names its supported families and exclusions. Generation and staging have distinct consequences.
- [x] #2 Compact searches show the outcome and reachable evidence while preserving query and source selection. Footer reflects action gates.
- [x] #3 Verify with agent walkthroughs and focused regressions.
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: N/A
Reason: Presentation fixes and tests preserve existing contracts including ADR-212, ADR-299 and ADR-371.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

Updated library_shell_state, library_rag_state, LibraryScreen, LibrarySearchRagPanel and the search controller. Clarified keyword scope and provider action, added a first-hit jump and restored the search outcome on resize. Verified the empty footer, scope order and live evidence controls. Kept the existing paired inputs at large sizes and protected answer entry on short screens.

See Docs/QA/library-ux-agent-validation-2026-12-11.md for limitations and outstanding validation.
