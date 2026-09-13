---
id: TASK-32523
title: Define native reasoning prefill values and reservation state
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:18'
updated_date: '2026-09-13 05:15'
labels: []
dependencies:
  - TASK-32521
documentation:
  - backlog/docs/console-native-reasoning-prefill-feasibility.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Establish exact literal seed validation and one revision-owned lifecycle shared by every Console send path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exact nonblank seeds up to 4000 Unicode code points preserve accepted whitespace; invalid text and malformed versioned values fail without revealing seed bodies.
- [x] #2 Next-send precedence, disable, clear, exclusive reservation, retry retention, and stale completion obey ADR-159 without consuming newer revisions.
- [x] #3 Unknown provider combinations remain Unverified and capability results distinguish native continuation, tools, and simultaneous response prefill.
- [x] #4 Before main feature implementation, at least one explicitly configured candidate has recorded live native-boundary, streaming, non-streaming, echo, and reasoning-to-answer feasibility evidence; missing or failed evidence keeps the gate incomplete.
- [x] #5 Failed submissions permit an explicit retry with a fresh attempt identity; duplicate and delayed attempt callbacks cannot settle the retry or consume newer next-send revisions.
- [x] #6 Invalid-input canaries are absent from public validation exceptions, cause/context chains, structured boundary errors, UI notices, and logs; repr redaction alone is not accepted.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: implement the accepted native provider and turn ownership contract. First build and test the bounded feasibility helper, inventory configured candidates, and record native stream/non-stream, echo, and boundary evidence. Do not proceed to the state foundation or later tasks until at least one candidate passes. Then implement strict values, content-free validation, exact target capability results, and attempt-aware reservations using the linked implementation plan, targeted tests, and review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented strict literal seed values, lossless metadata codecs, exact-target capability checks, and process-memory submission/attempt ownership in Chat/reasoning_prefill.py and reasoning_prefill_state.py. Failed/unknown reservations retain their captured input; explicit unknown discard and terminal retirement preserve newer rearmed revisions.

The standalone QA helper and committed synthetic evidence established native feasibility on the configured llama.cpp b10430 Gemma 4 target in both response modes. This passes the initial gate only; no production target is enabled. Provider inventory includes all 29 registered keys and custom endpoints.

ADR: backlog/decisions/159-console-native-reasoning-prefill.md. Live evidence refined exact echo projection for leading whitespace and added actual served-model identity separately from aliases. The shared target builder moves to Task 3 because admission needs it before transport. The linked plan and downstream acceptance criteria record these refinements.

Validation: 163 combined targeted tests passed before the final helper proof fix; all 52 helper tests passed after that fix, including both-mode whitespace-only continuation rejection. Six-file Ruff lint/format and diff checks pass. Spec and code-quality reviews passed after fixes. Real live stream/non-stream evidence has nonblank generated continuation and all five feasibility flags true. Existing requests dependency and unrelated pytest temporary-directory cleanup warnings remain; no full suite was run. Updated feasibility documentation, evidence, and the incident-backed live-verification lesson.
<!-- SECTION:NOTES:END -->
