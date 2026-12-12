---
id: TASK-32738
title: Define llama.cpp launch fitting and profile comparison evidence
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:34:00Z'
updated_date: '2026-12-12T02:53:11Z'
labels:
  - llamacpp
  - catapult-review
  - tuning
  - design
dependencies:
  - TASK-32727
  - TASK-32733
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md
  - >-
    Docs/superpowers/specs/2026-12-11-llamacpp-launch-fit-and-profile-comparison-design.md
  - >-
    Docs/superpowers/plans/2026-12-11-llamacpp-launch-fit-and-profile-comparison.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Set clear limits on launch advice and repeatable measurements before exposing fitting controls or durable comparison results.

### Scope

One ADR and focused tuning spec covering runtime-assisted fit, observable effective settings, snapshot eligibility and explicit fixed-prompt A/B comparison provenance/retention.

### Explicit exclusions

No replacement of ADR-327 download scenarios, summed GPU memory, opaque automatic tuning, default speculative decoding or broad benchmarking framework.

### Architecture gate

ADR required: yes

ADR path: `backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md`

Reason: Runtime-specific fitting semantics and durable comparison evidence are new contracts. [ADR-390](../decisions/390-llamacpp-launch-fit-and-profile-comparison.md)

### Affected areas

- `backlog/decisions/`
- `Docs/superpowers/specs/`
- `tldw_chatbook/Model_Artifacts/machine_memory.py`
- `tldw_chatbook/LLM_Management/snapshot_admission.py`
- `tldw_chatbook/LLM_Management/llamacpp_observations.py`

### Validation contract

Review the ADR/spec against every acceptance criterion and the existing ownership ADRs. Check Markdown links and dependency ordering. The focused executable plan must name concrete module interfaces, test paths/commands and live-evidence gates. This design-only ticket does not need application tests.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The ADR separates provider-neutral advisory RAM scenarios from selected model/runtime/context/cache/slots/device launch guidance; unified memory is counted once and GPU devices stay separate.
- [x] #2 Capability-gated fit semantics, user opt-in, configured-versus-effective values and manual fallback are specified; missing effective compatibility values disable snapshot Save/Restore.
- [x] #3 Comparison protocol fixes a benign prompt, token budget, warmup/repetition count, cache conditions, run order and cancellation/ownership rules, with metric definitions and unavailable-evidence behavior.
- [x] #4 A bounded private result schema records exact runtime/model/profile/effective-settings provenance, cache conditions and timestamps without conversation content, credentials, persistent external paths or hardware identifiers.
- [x] #5 A focused executable plan sets interfaces, storage/retention/deletion, bias controls and targeted/live acceptance evidence; speculation stays an optional measured experiment, never an automatic faster preset.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md
Reason: Runtime-controlled fitting, generation-bound effective values, and private measurement evidence are implementation contracts.

1. Trace the existing memory advisory, runtime probe, launch ownership, observations, profile, and snapshot contracts.
2. Define and review explicit fit controls and the evidence required for effective settings and snapshot compatibility.
3. Specify the fixed A/B workload, process ownership, metrics, retention, and failure handling in the ADR and focused spec.
4. Link the implementation plan, define targeted and native acceptance evidence, and verify all links and task dependencies before closing the design ticket.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Published [ADR-390](../decisions/390-llamacpp-launch-fit-and-profile-comparison.md), the [focused design](../../Docs/superpowers/specs/2026-12-11-llamacpp-launch-fit-and-profile-comparison-design.md), and the [two-track implementation plan](../../Docs/superpowers/plans/2026-12-11-llamacpp-launch-fit-and-profile-comparison.md). The design records one-launch fit, memory attribution, observed settings and snapshot compatibility, a balanced A/B protocol, and device-private bounded retention.

Direct checks of the pinned b13144 bundle and public stories260K fixture on macOS arm64 confirmed a Metal fitter invocation and a CPU warmup/measurement pair with equal prompt counts, 64 generated tokens per request, and zero reported cache reuse. These are protocol feasibility checks. The plan specifies both mounted native acceptance gates for the follow-on implementation work.

Reviewed acceptance criteria and ownership boundaries. Verified new Markdown links, ADR numbering, task dependency order, plan snippets, pinned asset digests, and scoped whitespace. Updated the ADR index, roadmap and existing implementation tickets, including the verified-install prerequisite for both launch lanes.
<!-- SECTION:NOTES:END -->
