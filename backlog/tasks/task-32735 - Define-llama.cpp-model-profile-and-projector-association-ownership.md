---
id: TASK-32735
title: Define llama.cpp model profile and projector association ownership
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:32:00Z'
updated_date: '2026-12-12T00:41:16Z'
labels:
  - llamacpp
  - catapult-review
  - models
  - design
dependencies:
  - TASK-32727
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md
  - Docs/superpowers/specs/2026-12-11-llamacpp-model-associations-design.md
  - Docs/superpowers/plans/2026-12-11-llamacpp-model-associations.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Decide how exact managed artifacts, reusable tuning and companion projectors relate without making local paths a persistent model identity.

### Scope

One ADR and focused spec for model-to-profile/runtime references and projector companion authority, including source modes, leases, matching evidence, removal and snapshot compatibility.

### Explicit exclusions

No persisted external model/projector paths, automatic filename-based compatibility, changes to Console sampling ownership or file copying during profile selection.

### Architecture gate

ADR required: yes. ADR path: [ADR-385](../decisions/385-llamacpp-model-associations-and-projector-authority.md). Reason: durable associations and companion-artifact ownership extend ADR-025, ADR-119, ADR-165 and ADR-378.

### Affected areas

- `backlog/decisions/`
- `Docs/superpowers/specs/`
- `tldw_chatbook/Model_Artifacts/service.py`
- `tldw_chatbook/Model_Artifacts/leases.py`
- `tldw_chatbook/LLM_Management/llamacpp_profiles.py`
- `tldw_chatbook/LLM_Management/snapshot_admission.py`

### Validation contract

Review the ADR/spec against every acceptance criterion and the existing ownership ADRs. Check Markdown links and dependency ordering. The focused executable plan must name concrete module interfaces, test paths/commands and live-evidence gates. This design-only ticket does not need application tests.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The ADR defines exact managed artifact reference to profile/runtime association, explicit save/remove behavior, invalidation and recovery for missing/deleted references without persisting external source paths.
- [x] #2 A versioned bounded private association store and concurrency/migration policy are specified separately from tuning-only profile payloads.
- [x] #3 Projector selection has its own exact verified identity and managed lease for the entire process lifetime; partial acquisition, failed spawn, stale cleanup and stubborn-process outcomes are defined.
- [x] #4 Explicit repository/bundle/revision evidence may suggest pairing; filename similarity and vision hints never prove compatibility, and uncertain pairing requires explicit selection.
- [x] #5 The spec and focused executable plan pin public interfaces and tests for external session-only selection, raw projector conflicts, snapshot compatibility and measured multimodal qualification.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md
Reason: exact cross-owner references, device-local persistence, projector leases and snapshot admission require a durable contract.

1. Trace existing model, tuning, runtime, lifecycle and snapshot authority. Compare reference-based recall, automatic defaults and saved launch commands.
2. Record the canonical ownership decision and a linked specification. Define the private document, bounded recovery, explicit recall, projector selection, pairing evidence, process settlement and snapshot compatibility.
3. Pin implementation interfaces, targeted commands and the real-image evidence gate for the existing delivery tickets. Cross-check all five criteria and verify ADR numbering, links, dependencies and whitespace.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Defines one explicit remembered setup per exact managed artifact revision and variant. The setup references current saved tuning and an optional exact runtime generation. Recall applies to the next launch after resolution, and missing refs remain recoverable through explicit replacement or forgetting.
- Defines a bounded device-local association document, compare-and-swap writes, validated previous-version recovery and backup exclusion. Projector choices stay in the Lab session and use explicit source authority. Trusted bundle or pinned-revision evidence suggests a companion.
- Extends exact launch ownership to the managed model/projector lease union and a durable process pin, including manual executables. Pins settle after proven child and group exit. The plan preserves the snapshot sidecar formats and requires actual image inference and measured same-image and different-image restart controls.
- Published [ADR-385](../decisions/385-llamacpp-model-associations-and-projector-authority.md), the [design](../../Docs/superpowers/specs/2026-12-11-llamacpp-model-associations-design.md) and the [focused implementation plan](../../Docs/superpowers/plans/2026-12-11-llamacpp-model-associations.md). Linked the documents from the two implementation tickets.
- Reviewed all five criteria against ADR-025, ADR-114, ADR-119, ADR-165 and ADR-378. Verified ADR numbering against the available refs and worktrees, 32 local Markdown links and anchors, 19 task document references, seven ordered dependencies, 17 targeted test paths and scoped whitespace. Design validation only. Implementation and native qualification are tracked by the delivery tickets.
<!-- SECTION:NOTES:END -->
