---
id: TASK-32528
title: Preserve reasoning prefill attribution through tool replay and budgets
status: In Progress
assignee:
  - '@codex'
created_date: '2026-09-13 03:21'
updated_date: '2026-09-13 18:07'
labels: []
dependencies:
  - TASK-32521
  - TASK-32525
  - TASK-32526
  - TASK-32527
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep authored seeds distinct from generated reasoning while preserving exact provider-required history and input accounting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Only the primary first model call injects the seed; later tool rounds replay the completed owner record with no extra injection and no child inheritance.
- [ ] #2 Exact adapter echo contracts produce generated-only display thinking; required continuation preserves replay bytes and optional suffix-only replay fails or omits according to policy.
- [ ] #3 Preview, direct and agent requests budget the same projection; seed input is counted once and never manufactured as output; selected-generation ownership survives retry and persistence.
- [ ] #4 Thinking-envelope v2 and persistence capability advertisements agree; v1 history remains readable and ordinary unseeded records round-trip to v1-only peers, while v2 replay-ineligible suffixes cannot be silently downgraded or partially saved.
- [ ] #5 The verified llama.cpp parser may omit authored leading ASCII whitespace from its echoed prefix; only the adapter-declared echo rule removes that prefix from display, while native input and mandatory replay retain the exact original seed. Literal-echo targets never silently retry with a trimming heuristic.
- [ ] #6 Local protected continuation v2 preserves the exact completed assistant/tool owner and requires fresh matching target identity; peers without explicit version support retain incompatible intent without downgrade or partial mutation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: implement accepted provider continuation, generated attribution and versioned exchange contracts. Milestone6a: focused red/green output projection and thinking v1/v2 serializer/backend/actual registration and committed-intent compatibility, followed by independent spec and quality review. Milestone6b: exact primary/child scope, local protected checkpoint v2 with content-free native_target hashes and capability gating, completed tool replay, captured controller routing and common budgets; actual bridge/history/version tests and independent reviews. Reuse prepared native owner and existing protected continuation, preserve ordinary no-seed/v1 behavior, run targeted checks and scoped lint. Task remains In Progress until both milestones and documentation finish; production qualification remains Task8.
<!-- SECTION:PLAN:END -->
