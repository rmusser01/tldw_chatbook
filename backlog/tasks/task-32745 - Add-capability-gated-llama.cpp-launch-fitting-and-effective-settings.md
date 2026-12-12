---
id: TASK-32745
title: Add capability-gated llama.cpp launch fitting and effective settings
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:34:00Z'
updated_date: '2026-12-12T03:53:25Z'
labels:
  - llamacpp
  - catapult-review
  - tuning
  - feature
dependencies:
  - TASK-32729
  - TASK-32730
  - TASK-32734
  - TASK-32738
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md
  - >-
    Docs/superpowers/specs/2026-12-11-llamacpp-launch-fit-and-profile-comparison-design.md
  - >-
    Docs/superpowers/plans/2026-12-11-llamacpp-launch-fit-and-profile-comparison.md
  - Docs/User_Guide/lab.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-fit-verification.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Help users fit a chosen model and configuration to selected hardware while keeping uncertainty and resulting settings visible.

### Scope

A separate launch-time guidance view and explicit supported runtime-fit controls for the selected binary; reuse model metadata and bounded observations to show configured and effective values.

### Explicit exclusions

No new universal memory formula, automatic profile overwrites, background trial launches, summed GPUs, speculative decoding preset or changes to download ratings.

### Architecture gate

ADR required: yes

ADR path: `backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md`

Reason: The decision governs fitting and effective-state eligibility alongside the existing memory and snapshot contracts. [ADR-390](../decisions/390-llamacpp-launch-fit-and-profile-comparison.md) · [ADR-327](../decisions/327-model-machine-memory-fit-estimation.md) · [ADR-119](../decisions/119-llamacpp-prompt-cache-snapshot-ownership.md)

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_fit.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_runtime_probe.py`
- `tldw_chatbook/LLM_Management/llamacpp_observations.py`
- `tldw_chatbook/LLM_Management/snapshot_admission.py`
- `tldw_chatbook/LLM_Management/llamacpp_profiles.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_fit.py Tests/LLM_Management/test_snapshot_admission.py Tests/Model_Artifacts/test_machine_memory.py Tests/UI/test_llamacpp_fit.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fit controls appear only with compatible selected-runtime evidence and require an explicit action; unsupported/unknown builds retain ordinary manual launch.
- [x] #2 The view names the selected model/runtime/context/cache/slots/devices and labels estimates versus observations without adding dedicated device capacities or double-counting unified memory.
- [x] #3 Effective post-launch values are generation-bound and displayed separately from profile inputs; fit never silently rewrites a saved profile or active Console defaults.
- [x] #4 Missing compatibility-relevant effective values keep snapshot Save/Restore unavailable; changed values invalidate previous compatibility evidence.
- [x] #5 Targeted supported/unknown/OOM/cancel/stale-result tests and mounted controls pass; one opt-in real fit launch records effective settings and snapshot eligibility, with no guarantee inferred from an estimate.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md
Reason: This is direct implementation of the accepted runtime fit and effective snapshot compatibility decision.

1. Admit a one-shot typed fit or manual request from checked help and exact runtime/device evidence. Share validation and argv construction between Preview and Start, then recheck evidence under the owned runtime before spawn.
2. Project selected-model and machine guidance off the UI thread and show requested versus effective values tied to the live launch.
3. Feed only proven, generation-bound values into snapshot finalization and readiness checks. Refuse and invalidate Save/Restore on unresolved or changed compatibility evidence.
4. Exercise capability, conflict, cancellation, OOM and stale-generation cases and mount the normal Lab action path. Run the pinned b13144 Metal gate and record whether the live child proves snapshot eligibility. Update the Lab guide and close this task after scoped verification.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented Track A of [ADR-390](../decisions/390-llamacpp-launch-fit-and-profile-comparison.md). The Lab checks the selected runtime's exact fit syntax and Metal lane, shares one-shot mode validation across Preview and Start, and revalidates the runtime, device and GGUF before spawn. The Launch fit panel reports model and machine facts without summing device pools. The running view shows only owned, generation-bound effective facts beside the captured request.

Snapshot admission and operations use exact listener ownership and required effective compatibility values. Unknown, conflicting or changed evidence disables both actions. Existing explicit manual compatibility and retained sidecars still follow the established matching rules. Changes are in the Lab setup, runtime probe and launch worker, diagnostics, snapshot compatibility/service, and targeted tests.

The isolated pinned b13144 Metal gate passed with zero skips. It recorded native fitting, verified 2,048 tokens and six offloaded layers, completed inference and real Save/Restore, then reaped the child and verified Manual Start. The mounted test widens the Metal probe deadline for the harness only. The standalone check and timeout fixtures use the production limits. [Verification](../../Docs/superpowers/reviews/2026-12-11-llamacpp-fit-verification.md)

Scoped backend, mounted Fit and snapshot tests, focused runtime/refresh reruns, CSS governance, Ruff and the lint ratchet passed. Resolved existing snapshot test fixture profile and timing races encountered during the broader run. Updated Lab, snapshot and architecture documentation.
<!-- SECTION:NOTES:END -->

## Renumbering provenance

Created through Backlog CLI as TASK-32739 at 2026-09-17 17:34 UTC. The final sweep found a concurrent TASK-32739, Preserve model discovery selection and result ownership in Settings, created at 17:35 UTC in the component-pattern-library worktree and already In Progress. This uncommitted planning record voluntarily moved to TASK-32745 after fresh all-ref/all-worktree filename and content checks, preserving the active implementation in the other worktree despite this record being one minute older. Its roadmap links were updated; the original number belongs to that Settings task. This is a local allocation adjustment, not a rewrite of published Git history.
