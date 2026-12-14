---
id: TASK-45711
title: Surface verification receipts and fresh-verifier pass in Console workflows
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - console
  - agents
  - verification
  - ui
dependencies: []
references:
  - Docs/Architecture/agent-runtime.md
  - Docs/Architecture/console.md
  - backlog/decisions/356-native-phase-orchestration-runtime-ownership.md
  - backlog/docs/design-language.md
  - backlog/docs/component-patterns.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Under ADR-356, native phase workflows already refuse to settle tasks on model prose alone and record structured `WorkflowChildReceipt` and approved verification-wrapper artifacts. Similarly, multi-model code review already implements blinded independent verification (`code_review_verification.py`). However, users reviewing a workflow phase or completed run cannot inspect those concrete proof receipts inline at decision time, nor trigger a fresh, independent verification pass directly from the workflow completion surface.

Make "done means proven" a first-class Console UX by surfacing structured verification receipts on workflow approval and completion views and offering an explicit fresh-verifier check reusing the existing blinded verification machinery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Workflow phase approval and completion surfaces in Console display structured verification receipts (approved check command/wrapper, exit status, digest, and bounded output/diff summary) using existing `$ds-*` design tokens and component patterns, clearly distinguishing verified checks from unverified model claims.
- [ ] #2 Users can launch an explicit independent fresh-verifier pass against a completed or review-ready workflow phase using the existing blinded verification architecture without widening task permissions or mutating workspace files.
- [ ] #3 Missing, failed, or incomplete verification receipts are surfaced honestly with clear status indicators and never presented as passed verification.
- [ ] #4 Keyboard navigation, screen-level tests, and real-app visual verification confirm the receipt display and fresh-verifier handoff work without regressing Console layout or idle storage budgets.
<!-- AC:END -->
