---
id: TASK-32731
title: Add explicit llama.cpp runtime switching rollback and removal
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:29:00Z'
updated_date: '2026-12-11T21:49:28Z'
labels:
  - llamacpp
  - catapult-review
  - runtimes
  - feature
dependencies:
  - TASK-32730
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - Docs/User_Guide/lab.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-rollback-verification.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Recover from a failed runtime upgrade without losing a known usable installation or deleting files still in use.

### Scope

Select the next-launch runtime, explicitly return to a last-known-good installation, and remove unused Chatbook-owned installations with truthful blocked/recovery states.

### Explicit exclusions

No live binary replacement, automatic process restart, automatic rollback after an uncertain failure, or deletion of custom external executables.

### Architecture gate

ADR required: no additional ADR. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. Reason: implement its selection, qualification, rollback and removal contract.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_runtimes.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_runtime_install.py (new)`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/server_lifecycle.py`
- `tldw_chatbook/LLM_Management/snapshot_admission.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtimes.py Tests/LLM_Management/test_llamacpp_runtime_install.py Tests/LLM_Management/test_server_lifecycle_resources.py Tests/LLM_Management/test_snapshot_admission.py Tests/UI/test_llamacpp_runtime_setup.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Selection changes only the next launch and clearly distinguishes the active runtime; replacing a live process requires ordinary explicit Stop and Start.
- [x] #2 Last-known-good evidence is tied to exact runtime/model/launch qualification and retained across failed installation or qualification; rollback selects the retained identity without claiming all models are compatible.
- [x] #3 Removal is limited to owned unused installations, remains blocked while an exact process lease is retained and cannot escape the runtime store through links or stale identifiers.
- [x] #4 Changing or rolling back a runtime invalidates old readiness and incompatible snapshot evidence without deleting snapshot records or rewriting Console defaults.
- [x] #5 Failed-install, failed-start, stubborn-child, concurrent removal and rollback tests pass; the guide documents recovery and custom-entry unregister versus owned-file removal.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes (already covered by ADR-378).
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: the existing ADR defines the qualification, rollback and deletion authority.

1. Add failing tests for the fixed, bounded request, stale inference evidence and rollback history rotation. Extend the registry to store two distinct receipts per model and effective configuration with revision fencing and readable pre-existing data.
2. Bind the verified owned connection to the exact runtime lease, GGUF bytes, build and effective launch evidence. Require actual completion and exact live claim at acceptance. Keep ambiguous settings/backend ineligible and keep Console handoff and snapshot ownership on their existing paths.
3. Exercise selection, history and process-pin refusal, link substitution, stale revisions and cleanup interruption. Publish a durable deletion tombstone and recover only the exact generation, retaining unknown bytes and reporting residual cleanup.
4. Extend the mounted Lab controls with the explicit qualification action, a history selector and rollback, and confirmed removal/forget actions. Cover A to failed B to A and qualified B to A, including continued service until explicit Stop and fresh readiness/adoption.
5. Verify targeted runtime, launch, snapshot, transfer and mounted flows. Run lint/CSS checks, update the Lab guide and record evidence in the task.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The Lab records a qualification receipt after an explicit inference on the exact registered, verified process and model. It checks the child's listening socket, observed CPU configuration, model bytes and build. Cancellation, stale readiness and Stop are fenced at publication.
- The device-local registry reads older records and retains the two newest distinct qualified generations for each model and settings. Rollback changes the next Start. A running server continues serving through selection changes. A fresh launch requires its own readiness and explicit Console adoption.
- Owned removal requires confirmation, a current revision, an unselected generation, no retained history and no outstanding process claim. Retirement is durable before bytes are touched and cleanup retries only exact stamped members. Custom unregister leaves the external file on disk.
- Verified 346 targeted backend cases, 42 mounted and governance cases, and five scoped localhost cases. The four launcher scenarios also passed after the final error-reporting fix. Ruff gates and diff whitespace passed. A single isolated b13145 CPU qualification passed with the previously verified archive and exact Stop. The [verification report](../../Docs/superpowers/reviews/2026-12-11-llamacpp-rollback-verification.md) records provenance and the separate native release gate.
- Implemented [ADR-378](../decisions/378-llamacpp-runtime-ownership.md) across the registry, qualification connection, server lifecycle, snapshot compatibility, installer recovery and Lab controls. Updated the Lab guide and tracked plan.
<!-- SECTION:NOTES:END -->
