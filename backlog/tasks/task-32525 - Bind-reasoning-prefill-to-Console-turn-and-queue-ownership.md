---
id: TASK-32525
title: Bind reasoning prefill to Console turn and queue ownership
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:19'
updated_date: '2026-09-13 07:11'
labels: []
dependencies:
  - TASK-32521
  - TASK-32523
  - TASK-32524
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make accepted submissions use an exclusive frozen seed across queueing, retries, cancellation, and dispatch recovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only one accepted submission owns each next-send revision; enqueue failure and predispatch cancellation release it without changing newer edits.
- [x] #2 Retries use the failed turn seed and settings; regeneration uses the current pin; continue, child, and autonomous work do not claim next-send state.
- [x] #3 Completion and dispatched stop consume the owned revision; failures and unknown delivery preserve recovery ownership; process loss never reconstructs a seed from a changed pin.
- [x] #4 A failed turn can retry and finish under its original seed reservation; old-attempt stop/failure callbacks and duplicate terminal notifications are harmless; unknown delivery cannot begin an automatic retry.
- [x] #5 Closing a chat drains its work and clears its native seed reservations and retained retry contexts without affecting another chat.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: implement accepted submission/attempt ownership and recovery. Add shared exact-target builder and default-Unverified gateway query; carry redacted frozen snapshots through existing custody, queue and prepared contexts. Bind next-send reservations atomically to existing submission identities, settle only actual run terminals with captured attempt identities, retain exact retry inputs, gate changed targets and cold reconstruction, preserve unseeded behavior. Verify real runtime/queue/barrier/recovery paths and targeted regressions, run scoped lint, independent spec then quality review, document and commit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented immutable native reasoning-prefill custody across Console admission, queues, retries, cancellation, recovery and chat closure under ADR-159 (backlog/decisions/159-console-native-reasoning-prefill.md). Queue entries own submission IDs; exact attempts settle reservations, while failed/unknown turns retain their original seed, configuration, target and effective answer-prefill input. Cold recovery cannot reconstruct seed bodies. Reused existing store, preparation, checkpoint and coordinator APIs rather than modifying those owners unnecessarily. Added the shared content-free target builder and narrow gateway/bridge interfaces; provider transport and successful tool replay remain the subsequent planned tasks.

Review fixed accepted answer-prefill drift on retry/queue edit, retry refusal leaving busy state, and attachment-transfer failure leaking reservations. Also corrected the inherited close-path variable ordering necessary to reach canonical cleanup. New lifecycle tests cover actual queue/runtime barriers, SQLite unknown delivery, Capture On/Off cold refusal, stale attempts, independent rearming, routing and close isolation.

Validation: final affected ownership/context/queue run 128 passed; six expanded error-path controls passed. Earlier answer-prefill/context coverage 117 passed; runtime/recovery covering run 259 passed plus one stale inventory assertion corrected with its exact test passing. Four runtime/UI failures reproduced against pre-feature 5d08535082 and excluded from that covering run; no full sweep. New files pass Ruff lint/format; changed-line legacy Ruff has zero findings and diff check passes. Independent spec and quality reviews approved after two fix rounds. Changed controller/runtime/context/queue/gateway/bridge plus shared target module and focused lifecycle/ownership tests. No production qualification or live transport is claimed by this task.
<!-- SECTION:NOTES:END -->
