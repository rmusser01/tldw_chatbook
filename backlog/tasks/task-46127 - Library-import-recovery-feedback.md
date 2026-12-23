---
id: TASK-46127
title: Explain import availability and validate recovery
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
- [x] #1 Import feedback distinguishes storage from semantic retrieval and analysis.
- [x] #2 Validate skip persistence and recovery across restart with targeted agent checks, including adjacent maintenance workflows.
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: N/A
Reason: Presentation fixes and tests preserve existing contracts including ADR-212, ADR-299 and ADR-371.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

Clarified Media storage versus bookmarks, analysis and semantic readiness in library_ingest_state and library_ingest_canvas. Added 80-column receipt coverage. The receipt sits below the queue rows: it appears when the first file finishes, and above them it moved **Cancel remaining** mid-batch. Verified the existing ADR-371 migration via SQLite reopen and process restart. No additional schema change. The recovery agent reported 42 focused passes including adjacent maintenance checks.

See Docs/QA/library-ux-agent-validation-2026-12-11.md for limitations and outstanding validation.
