---
id: TASK-46129
title: Provide an optional task-oriented Library entry and explicit handoffs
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
- [x] #1 Offer Find, Continue and Add paths using existing owners and preserve direct navigation, old keys and pane choices.
- [x] #2 Clarify Study and Console handoffs and document the migration and agent validation limits.
<!-- AC:END -->

## Implementation Plan

ADR required: yes
ADR path: backlog/decisions/376-library-entry-and-evidence-return.md
Reason: Cross-route return and optional entry affect durable interaction conventions.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

Added a collapsible set of task-oriented routes to library_entry_canvases using existing gated actions. Clarified what moves to Study and what is staged in Console. X-ref ADR-376. Verified mounted search entry, Study handoff copy and local and server Console staging using test doubles. Kept the existing default and all direct destinations.

See Docs/QA/library-ux-agent-validation-2026-12-11.md for limitations and outstanding validation.
