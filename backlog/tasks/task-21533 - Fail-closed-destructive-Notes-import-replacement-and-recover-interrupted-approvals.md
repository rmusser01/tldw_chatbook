---
id: TASK-21533
title: >-
  Fail closed destructive Notes import replacement and recover interrupted
  approvals
status: In Progress
assignee:
  - '@codex'
created_date: '2026-08-24 06:13'
labels:
  - notes
  - import
  - safety
  - recovery
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make one-time Notes import safe when reversible content replacement is unavailable, and preserve the exact approved authority when execution is interrupted after durable admission.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Import once never authorizes irreversible replacement of an existing note body; explicit folder-placement-only updates remain available and are labeled truthfully in review, progress, and receipt copy.
- [ ] #2 An interrupted import with a durable session returns a privacy-safe receipt and can retry under the exact original approval identity.
- [ ] #3 A failure before durable admission safely returns to review without claiming that work was applied.
- [ ] #4 New selection cannot supersede unresolved import authority, awaited shutdown joins admitted work, and late recovery from disposed workflow authority cannot republish stale state.
- [ ] #5 Real SQLite and mounted-controller tests prove existing content is preserved, resumed effects are not duplicated, private content is not exposed, and the UI remains responsive.
<!-- AC:END -->
