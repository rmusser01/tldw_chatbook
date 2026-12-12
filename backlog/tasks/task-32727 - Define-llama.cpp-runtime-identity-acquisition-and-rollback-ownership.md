---
id: TASK-32727
title: Define llama.cpp runtime identity acquisition and rollback ownership
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:26:00Z'
updated_date: '2026-12-10T16:06:01Z'
labels:
  - llamacpp
  - catapult-review
  - runtimes
  - design
dependencies:
  - TASK-32721
  - TASK-32722
  - TASK-32723
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Establish executable provenance and lifecycle rules before adding durable runtime management.

### Scope

One canonical ADR and focused runtime spec covering custom registration, bounded capability probes, managed release acquisition, private executable storage, exact process leases, qualification, selection and rollback.

### Explicit exclusions

No runtime downloader implementation, auto-update service, source builds, broad platform support claims, or generalized launcher framework.

### Architecture gate

ADR required: yes. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. Reason: this decision governs native executable trust, private storage and lifecycle authority.

### Affected areas

- `backlog/decisions/`
- `Docs/superpowers/specs/`
- `tldw_chatbook/LLM_Management/`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/server_lifecycle.py`
- `tldw_chatbook/Model_Artifacts/fetch.py`

### Validation contract

Review the ADR/spec against every acceptance criterion and the existing ownership ADRs. Check Markdown links and dependency ordering. The focused executable plan must name concrete module interfaces, test paths/commands and live-evidence gates. This design-only ticket does not need application tests.

### Execution boundary

This ticket delivers the runtime decision, design and implementation plan. Each dependent ticket owns its feature changes and qualification evidence.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A canonical ADR and linked spec define opaque runtime identity, custom executable path privacy, change detection, installed/executable/model-qualified states and bounded version/help/device evidence.
- [x] #2 The acquisition contract specifies allowed upstream sources and redirects, release/build provenance, publisher verification versus locally computed integrity, archive/path/size limits, interruption recovery and atomic installation.
- [x] #3 The lifecycle contract prevents replacement/deletion of an in-use runtime from first release, retains a last-known-good candidate, defines explicit rollback and preserves exact process/model leases and snapshot compatibility.
- [x] #4 A finite initial OS/architecture/backend support matrix and actual qualification requirements are recorded; unsupported or unavailable combinations have explicit status, never filename-based compatibility claims.
- [x] #5 A focused executable plan names modules/interfaces, storage versions/bounds, tests, migration and recovery behavior, and compares reuse of existing download primitives against a separate runtime store.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: The Lab acquires executable bundles and owns private identity, process leases, qualification and rollback across launches.

1. Compare the roadmap, review, existing launch, model, snapshot and transfer contracts.
2. Record the runtime ADR and spec with trust boundaries, failure recovery, a finite support matrix and evidence gates.
3. Map the contract to TASK-32728 through TASK-32732 in an executable plan and link design dependents.
4. Check the five acceptance criteria, document links, dependency ordering and unique ADR number.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Published [ADR-378](../decisions/378-llamacpp-runtime-ownership.md), the [runtime design](../../Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md) and the [implementation plan](../../Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md). Runtime generations have private locators, immutable owned bundles, bounded evidence, exact process/model pins and two retained qualified builds per model and settings context. The first required native qualification lane is macOS arm64 CPU.

Mapped all five acceptance criteria to implementation and verification tickets. Restored the original roadmap, review and linked milestone evidence from the repository snapshot, and repaired renumbered references. Checked local Markdown targets, ticket documentation, dependencies, consumer statuses, changed-file whitespace and ADR number uniqueness across fetched refs and worktrees. Application and native runs belong to the implementation tickets. Native lifecycle qualification is pending.
<!-- SECTION:NOTES:END -->
