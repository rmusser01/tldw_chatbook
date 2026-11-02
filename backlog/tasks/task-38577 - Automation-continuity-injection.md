---
id: TASK-38577
title: 'Automation continuity injection via Library answer prior_context'
status: To Do
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-10-18 17:40'
labels:
  - scheduling
  - parity
dependencies:
  - TASK-38576
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap F2: chatbook automations are stateless per run, so a
recurring question re-answers from scratch and repeats what it already reported.
Injects a bounded continuity block — the definition's last 3 results (with an
`evidence_only` fallback) plus scratch run-state — into the Library answer request
through a new optional `prior_context` parameter on `generate_library_rag_answer` /
`build_library_rag_answer_prompt`, carrying an avoid-repeating instruction. The
pinned system prompt is untouched; the executor module has no prompt seam of its
own (verified). First-run behavior with no history is byte-identical.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `generate_library_rag_answer` and `build_library_rag_answer_prompt` accept an optional `prior_context` rendered as a labeled block outside the evidence/question fences; the pinned `LIBRARY_RAG_ANSWER_SYSTEM_PROMPT` is unchanged (its pin test still passes)
- [ ] #2 The executor passes the last 3 results for the definition, newest first, each truncated to 2,000 chars with a 6,000-char block cap, followed by scratch run-state keys
- [ ] #3 `evidence_only` results (answer NULL, summary empty) fall back to title + compact source_refs — the block never contains empty-string entries
- [ ] #4 A definition with no prior results and no scratch state passes `prior_context=None` and the request is byte-identical to today's
- [ ] #5 Continuity reads results across owner scopes (server-mirrored results included read-only); the stored scope/rag snapshots are never altered
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: exercises ADR-238's cross-owner continuity-read ruling (decision 3).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 2). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->
