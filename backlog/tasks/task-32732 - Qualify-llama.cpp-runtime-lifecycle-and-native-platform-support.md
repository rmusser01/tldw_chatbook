---
id: TASK-32732
title: Qualify llama.cpp runtime lifecycle and native platform support
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:30:00Z'
updated_date: '2026-12-11T22:23:16Z'
labels:
  - llamacpp
  - catapult-review
  - runtimes
  - verification
dependencies:
  - TASK-32731
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-native-release-gate.md
  - Docs/User_Guide/lab.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Turn runtime support claims into recorded evidence, including the Windows pipe gap from the first milestone.

### Scope

A reproducible opt-in matrix and evidence report for the platform lanes approved by the runtime ADR: custom/managed launch, inference, install failure, rollback, process/pipe cleanup and model/runtime deletion fences.

### Explicit exclusions

No benchmark ranking, automatic snapshot reuse, claims for unexecuted platforms or downloading large models as an implicit test prerequisite.

### Architecture gate

ADR required: no additional ADR. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. Reason: qualify the required macOS arm64 CPU lane. Windows is unqualified in v1. ADR-114 governs readiness, ADR-025 model leases and ADR-165 diagnostics.

### Affected areas

- `Tests/LLM_Management/test_llamacpp_live_smoke.py`
- `Tests/LLM_Management/test_llamacpp_diagnostics.py`
- `Tests/LLM_Management/test_llamacpp_runtime_live.py (new)`
- `Docs/superpowers/reviews/`
- `Docs/User_Guide/lab.md`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtime_live.py Tests/LLM_Management/test_llamacpp_live_smoke.py Tests/LLM_Management/test_llamacpp_diagnostics.py Tests/LLM_Management/test_server_lifecycle_resources.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A support table names exact OS/architecture/backend/runtime/model combinations and separates passed, failed and not-run evidence; an unexecuted required lane prevents completion or must be explicitly descoped in the ADR and task.
- [x] #2 Supported lanes exercise real health/exact model/inference through production launch and adoption, then Stop and rollback, retaining the old installation after a failing candidate.
- [x] #3 Native Windows child-pipe tests cover large output, cancellation, child exit and monitor failure, or Windows is explicitly left unqualified; POSIX fixtures cannot stand in for this evidence.
- [x] #4 Retained live processes keep runtime/model leases when monitoring fails and release them only after verified death; unrelated servers and user assets remain untouched.
- [x] #5 Harnesses use isolated temporary profiles/ports, explicit asset selection and owned cleanup; guides publish reproducible commands and actual limits without treating skips as successful qualification.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes (existing ADR-378).
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: the ADR defines the native managed lane and the evidence required to advertise it.

1. Review the official b13144 Apple Silicon release, checking release/asset IDs, tag commit, archive digests, Mach-O platform/dependencies and license. Add its finite catalog pin beside b13145 without changing the existing bundle's identity.
2. Add an opt-in native harness using explicit pins and a hash-verified local GGUF. Mount the real Lab and exercise install, Start, health, reserved alias, CPU qualification, Console adoption and Stop in an isolated profile.
3. Inject an actual failed native launch and an observation failure at the monitor boundary. Verify rollback before and after qualifying the second build, live and retained runtime/model deletion fences, renewed inference on the old build and the external custom-registration path.
4. Run the native gate and targeted regressions. Verify side-by-side catalog and packaging. Record the exact passed, failed and unexecuted lanes, supported combinations, reproduction steps and cleanup evidence. Update the guide and ticket only when the required native evidence is complete.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added the reviewed b13144 macOS arm64 asset beside b13145 and preserved b13145's pin and bundle identity. The wheel and source distribution include both pins.
- Passed the mounted Lab gate on macOS 26.5.2 (25F84) arm64 with stories260K-f32.gguf. Both builds produced real CPU completions and were adopted in Console. A corrupt install and failed native start preserved the good b13144 receipt. After switching to b13145, rollback selected b13144 while b13145 served and a fresh b13144 process qualified again.
- A monitor failure retained both claims until exact Stop. An independent server stayed healthy. The Lab removed the exact b13145 bundle after explicit history removal and preserved the external executable and source GGUF.
- Tests/LLM_Management/test_llamacpp_runtime_live.py contains the opt-in harness. Tests/LLM_Management/test_llamacpp_runtime_bundle.py verifies the catalog provenance. The native gate passed with zero skips. Both official-network installs, the older native smoke, targeted backend and mounted regressions, and scoped Ruff and packaging checks passed.
- Updated the Lab guide, spec and plan with the tested support boundary and reproduction steps. Windows, Linux, Metal and other macOS versions remain unqualified. [ADR-378](../decisions/378-llamacpp-runtime-ownership.md) · [Native release gate](../../Docs/superpowers/reviews/2026-12-11-llamacpp-native-release-gate.md)
<!-- SECTION:NOTES:END -->
