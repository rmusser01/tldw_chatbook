---
id: TASK-38575
title: 'Per-model compaction thresholds'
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
Close the layer half of hermes-parity gap D1: trigger/target compaction ratios are
global today even though sensible values differ by model class (huge-window models
tolerate later triggers because compaction is lossy; tiny-window models want
earlier ones). Adds a `[console] compaction_model_thresholds` map resolving
conversation > global > per-model > app, with per-entry validation isolation so
one bad entry never reverts the config's other global overrides. Governing ADR-237.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `[console] compaction_model_thresholds` parses with per-entry isolation: an invalid entry is dropped with a logged warning, and the remaining global overrides (budget mode, failure behavior, other ratios) stay effective
- [ ] #2 Resolution order is conversation > global > per-model > app for trigger/target ratios only; the layer never disables compaction and never overrides conversation/global values
- [ ] #3 Keys match the bare model id and the provider/model form, case-insensitively after whitespace strip; send-path resolve sites apply the layer, model-less preview surfaces skip it
- [ ] #4 Existing preview surfaces (Settings Context & memory, Console context controls) render a "per-model thresholds may apply on send" note when the map is non-empty
- [ ] #5 The map is global-scope only — never a `ConsoleContextPolicyOverrides` field, never persisted per-conversation; registered under `_FREEFORM_CONFIG_PREFIXES`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/237-console-compaction-automatic-default.md
Reason: extends ADR-052's resolution chain with a new precedence layer (recorded in ADR-237 decision 6).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-console-compaction-automatic-default.md`
(Task 2). Spec: `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md`.
<!-- SECTION:PLAN:END -->
