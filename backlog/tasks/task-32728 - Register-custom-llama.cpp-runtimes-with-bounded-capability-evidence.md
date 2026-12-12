---
id: TASK-32728
title: Register custom llama.cpp runtimes with bounded capability evidence
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:27:00Z'
updated_date: '2026-12-11T18:58:57Z'
labels:
  - llamacpp
  - catapult-review
  - runtimes
  - feature
dependencies:
  - TASK-32727
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-custom-runtime-verification.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make installed custom binaries selectable with trustworthy identity and evidence instead of relying on a transient executable field.

### Scope

A device-local runtime registry and Lab registration/selection workflow under the approved runtime decision. Collect bounded version/help/device evidence off the UI thread and bind launched processes to the selected runtime identity.

### Explicit exclusions

No managed downloading, automatic probing of arbitrary discovered executables, persistent model paths or model/profile association table.

### Architecture gate

ADR required: no additional ADR. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. Reason: implement its registration, probe and first-launch ownership contract.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_runtimes.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_runtime_probe.py (new)`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`
- `tldw_chatbook/UI/LLM_Management_Window.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/server_lifecycle.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtimes.py Tests/LLM_Management/test_llamacpp_runtime_probe.py Tests/LLM_Management/test_server_lifecycle_resources.py Tests/UI/test_llamacpp_runtime_setup.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explicit registration and selection survive restart through the approved bounded/versioned/private store; corrupt documents and stale writes remain recoverable without silent replacement.
- [x] #2 User-selected executables receive fixed-argv no-shell probes with deadlines, output caps and cancellation; malformed or unavailable results remain unknown.
- [x] #3 Replacing an executable invalidates cached identity/capability/qualification evidence; the next launch revalidates the selected identity.
- [x] #4 The current launch owns its exact runtime claim until process death, including failed monitoring or cancellation; unregistering a custom entry never deletes the user executable.
- [x] #5 UI distinguishes registered, executable and model-qualified evidence, retains Browse/Detect compatibility and keeps paths/raw output out of Console and global logs; store/probe/lifecycle/mounted checks pass.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no additional ADR
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: implement the approved custom registration and first-launch process ownership slice.

1. Add strict private runtime storage, identity revalidation, optimistic writes and explicit recovery.
2. Probe the exact executable with bounded fixed arguments and publish only typed evidence.
3. Bind runtime and exact managed-model pins before spawn. Release them on proven exit and retain them across uncertainty.
4. Add generation-aware snapshot admission and device-local backup handling.
5. Wire registration, probing, selection and unregister through the existing Lab and verify the mounted workflow and targeted regressions.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented private custom runtime registration, next-launch selection, revision checks and explicit recovery under ADR-378. The fixed-argument executable probe reports typed capabilities while bounding both output streams and process cleanup.

The normal Lab Start flow revalidates the exact executable immediately before spawn and persists matching runtime and managed-model process claims. Verified exit releases both claims. Snapshot v2 binds to the runtime generation. The executable picker and portable backups keep private runtime paths and records device-local.

The attached worktree includes the local TASK-32726 transport baseline. Targeted launch, snapshot and Lab regressions passed 310 tests. Registry and managed lifecycle checks, design-token checks, Ruff and whitespace verification passed. The installed macOS arm64 Homebrew build reported version and device evidence. Native inference and managed install qualification are pending. The verification report records baseline failures separately.

Governing ADR: backlog/decisions/378-llamacpp-runtime-ownership.md
Evidence: Docs/superpowers/reviews/2026-12-11-llamacpp-custom-runtime-verification.md
<!-- SECTION:NOTES:END -->
