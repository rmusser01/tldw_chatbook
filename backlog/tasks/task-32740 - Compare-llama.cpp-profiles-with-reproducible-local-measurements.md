---
id: TASK-32740
title: Compare llama.cpp profiles with reproducible local measurements
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:35:00Z'
updated_date: '2026-12-12T06:33:39Z'
labels:
  - llamacpp
  - catapult-review
  - tuning
  - feature
dependencies:
  - TASK-32728
  - TASK-32730
  - TASK-32738
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md
  - >-
    Docs/superpowers/specs/2026-12-11-llamacpp-launch-fit-and-profile-comparison-design.md
  - >-
    Docs/superpowers/plans/2026-12-11-llamacpp-launch-fit-and-profile-comparison.md
  - >-
    Docs/superpowers/reviews/2026-12-11-llamacpp-profile-comparison-verification.md
  - Docs/User_Guide/lab.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users judge two configurations using measured latency and throughput instead of assuming every tuning flag makes inference faster.

### Scope

An explicit bounded A/B workflow on a Chatbook-owned local runtime using the approved fixed benign prompt protocol and private result retention. Users choose two tuning drafts/profiles; launch and cleanup reuse exact process ownership.

### Explicit exclusions

No production-conversation prompts, external/shared-server benchmarking, automatic replacement of a running user server, optimizer, leaderboard or default speculative-decoding enablement.

### Architecture gate

ADR required: yes

ADR path: `backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md`

Reason: The decision covers measurement semantics, private durable results, and run ownership. [ADR-390](../decisions/390-llamacpp-launch-fit-and-profile-comparison.md)

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_profile_comparison.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_comparison_store.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_profiles.py`
- `tldw_chatbook/LLM_Management/llamacpp_observations.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/server_lifecycle.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_profile_comparison.py Tests/LLM_Management/test_llamacpp_comparison_store.py Tests/UI/test_llamacpp_profile_comparison.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Comparison starts only by explicit user action while no conflicting user-owned run is active; cancellation stops only the exact comparison process and settles its leases.
- [x] #2 Both configurations use the approved equal workload/warmup/repetition/cache protocol and report time to first token, prompt/decode throughput and variation only where actually measurable.
- [x] #3 Results include exact runtime/model/profile/effective settings and cache provenance; failed, unequal-workload, missing-counter and interrupted runs cannot rank a winner.
- [x] #4 Retention/deletion obey the approved bounded private schema and omit external paths, credentials, real chat content and hardware identifiers.
- [x] #5 Deterministic metric/lifecycle/store and mounted tests pass; isolated real A/B evidence exercises the production workflow and preserves uncertainty rather than promising a speedup.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md
Reason: Direct implementation of the accepted local comparison protocol and private evidence contract.

1. Build the typed comparison request, bounded streaming parser, effective settings evidence, and summaries for the fixed four-block workload.
2. Reserve the Lab owner for the full run. Keep the exact reviewed runtime and managed GGUF leased, rotate child pins, and serialize comparison against serving starts. Cancel and settle only that run.
3. Store complete comparable evidence in a bounded device-private catalog with atomic retention and revisioned deletion. Exclude the catalog from portable profile operations.
4. Mount profile selection, confirmation, progress, cancellation, and private history in the Lab. Run focused tests and the mounted b13144 CPU acceptance case with the verified managed model. Document results and scope.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented ADR-390 Track B in the Lab. Select a saved tuning profile or capture the current draft for either arm. The confirmation freezes both arms and their shared checked runtime and managed GGUF. The run uses eight fresh CPU children in AB, BA, BA, AB order, validates the identical warmup and timed workload, and reports medians, min–max ranges and signed B − A deltas for first-token latency and prompt and decode throughput.

The comparison protocol, owner and lifecycle hold exact leases through publication. Cancel and departure retire the live child. The private catalog keeps the newest 20 completed results and supports revisioned deletion. Backup and recovery exclude comparison history. The dedicated panel and Lab guide describe the reviewed b13144 macOS arm64 lane and the measurement limits.

Both mounted tests passed with the reviewed bundle and pinned model, including eight real children, Cancel with a live child, ordinary Start and Stop, remount and deletion. The focused runtime and setup run passed 290 cases with one optional download skipped. Four rollback and listener tests, 20 llama.cpp backup and recovery tests, design-token and CSS guards, and the Ruff rule gate passed. Two broader inventory failures reproduced with pre-task source and fixtures. Changed-file lint and formatting comparison found no new findings. The larger existing projector test uses a separate five-second test-only lease budget so it reaches the closure limit assertion.

[ADR-390](../decisions/390-llamacpp-launch-fit-and-profile-comparison.md) · [Native and regression evidence](../../Docs/superpowers/reviews/2026-12-11-llamacpp-profile-comparison-verification.md)
<!-- SECTION:NOTES:END -->
