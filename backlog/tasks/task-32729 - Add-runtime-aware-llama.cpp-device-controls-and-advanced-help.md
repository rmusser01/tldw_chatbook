---
id: TASK-32729
title: Add runtime-aware llama.cpp device controls and advanced help
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:28:00Z'
updated_date: '2026-12-11T19:56:30Z'
labels:
  - llamacpp
  - catapult-review
  - runtimes
  - feature
dependencies:
  - TASK-32725
  - TASK-32728
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - Docs/User_Guide/lab.md
  - >-
    Docs/superpowers/reviews/2026-12-11-llamacpp-runtime-capability-verification.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent stale static help and expose device selection supported by the binary the user actually chose.

### Scope

Use selected-runtime capability evidence for existing structured tuning, session-local device selection and searchable help. Keep help parsing bounded and unsupported/unknown capability distinct.

### Explicit exclusions

No universal dynamic flag editor, persistent hardware inventory, automatic multi-GPU policy, tensor-split optimizer, or silent profile rewrites.

### Architecture gate

ADR required: no additional ADR. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. ADR-165 also governs tuning profiles. Device choices and hardware observations stay session-local.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_runtime_probe.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_profiles.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtime_probe.py Tests/LLM_Management/test_llamacpp_profiles.py Tests/LLM_Management/test_llamacpp_launch_contract.py Tests/UI/test_llamacpp_runtime_setup.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Controls/help use evidence for the exact selected binary and invalidate on replacement; known unsupported flags are diagnosed before spawn without deleting saved tuning.
- [x] #2 Unavailable help/device evidence is labeled unknown with a deliberate expert path, rather than fabricated support or an implicit compatibility pass.
- [x] #3 Device selection accepts only current observed admissible device identifiers, stays session-local and rejects conflicts with expert device options.
- [x] #4 Changing runtime/device evidence cannot silently retarget a running launch, reuse a stale device selection or modify Console defaults.
- [x] #5 Searchable bounded help and keyboard controls pass mounted tests for old/new/unknown capabilities; no persisted GPU UUIDs, raw probe output or aggregated VRAM estimates are introduced.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes (covered by existing ADR)
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: ADR-378 defines exact-generation runtime evidence and session-local device controls. ADR-165 governs tuning profiles and expert arguments.

1. Project bounded help and device evidence from the checked executable and invalidate it when its identity or selection changes.
2. Use the same runtime-aware argument validation for Preview and Start, and recheck explicit device choices on the leased executable before spawning the server.
3. Add keyboard-accessible help search and a session-local device selector in the Lab, including states for partial and unavailable evidence.
4. Verify the mounted Lab and launch contract with representative runtimes. Update the Lab guide and record the evidence here.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Lab now searches bounded help for the selected registration. Complete help establishes missing options. Partial and unavailable help retain an explicit expert path. Preview and Start share tuning and device validation. Older Flash Attention spellings keep their native expert path and saved profiles retain their tuning values.

The device selector keeps current backend choices in the Lab session. Start checks the selected device on the exact runtime lease before acquiring model pins. Expert and environment settings that can take over device placement require Runtime default. Runtime or device edits apply to the next launch while the live claim retains its launch arguments and verified target.

Verified 389 backend tests, 13 mounted Lab tests, 8 design-token checks, Ruff and whitespace. An isolated native Homebrew capability check passed. Native model inference remains a release qualification task.

Governing ADRs: backlog/decisions/378-llamacpp-runtime-ownership.md and backlog/decisions/165-llamacpp-tuning-profiles-and-startup-diagnostics.md
Evidence: Docs/superpowers/reviews/2026-12-11-llamacpp-runtime-capability-verification.md
<!-- SECTION:NOTES:END -->
