---
id: TASK-38574
title: 'Console compaction default flips to automatic with config schema v2 migration'
status: To Do
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-10-18 17:40'
labels:
  - console
  - context
  - parity
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap D1 (`qa/hermes-parity-2026-10-18/report.md`): ADR-052's
ask-by-default compaction interrupts exactly the long local sessions the Console
serves, where hermes compacts automatically. This task flips the application and
template default to `automatic` and migrates existing installs whose materialized
`compaction_mode = "ask"` still equals the old factory default, riding the
TASK-26040 config schema version machinery (1 → 2). Micro-compaction cadence stays
0 — its gate is independent and enabling it is a separate future decision.
Conversation-level overrides are untouched by design.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Default compaction mode is AUTOMATIC in `ConsoleContextPolicyDefaults` and the shipped `[console]` template
- [ ] #2 A config with schema version 1 and untouched `compaction_mode = "ask"` migrates to `"automatic"` in-memory on load and persists once at boot; a second load is a no-op
- [ ] #3 Values `off` and pre-existing `automatic` are never rewritten; a version-2 config carrying `"ask"` (deliberate post-migration choice) is never re-flipped
- [ ] #4 Tests asserting the old `"ask"` default are updated (template/default pins flipped; ASK-mode behavioral tests pin ASK explicitly)
- [ ] #5 ADR-237 is accepted, carries the comment-strip cost and the deliberate-ask-flipped edge, and ADR-052 carries an amended-by pointer
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/237-console-compaction-automatic-default.md
Reason: amends ADR-052's ruled default (ask-first stance → automatic).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-console-compaction-automatic-default.md`
(Task 1). Spec: `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md`.
<!-- SECTION:PLAN:END -->
