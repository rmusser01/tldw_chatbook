---
id: TASK-32737
title: Add explicit llama.cpp projector selection with leases and snapshot identity
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:33:00Z'
updated_date: '2026-12-12T02:26:58Z'
labels:
  - llamacpp
  - catapult-review
  - models
  - feature
dependencies:
  - TASK-32734
  - TASK-32735
  - TASK-32721
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md
  - Docs/superpowers/specs/2026-12-11-llamacpp-model-associations-design.md
  - Docs/superpowers/plans/2026-12-11-llamacpp-model-associations.md
  - backlog/decisions/119-llamacpp-prompt-cache-snapshot-ownership.md
  - Docs/User_Guide/lab.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-typed-projector-native-gate.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Provide a safe first-class multimodal setup path instead of requiring raw projector arguments.

### Scope

Managed and session-local external projector selection, pairing suggestions with evidence, exact source admission and dual-artifact process leases integrated with existing snapshots and launch controls.

### Explicit exclusions

No automatic pairing or download from filename guesses, audio-support claims, automatic snapshot reuse or persisted external projector paths.

### Architecture gate

ADR required: yes, supplied by TASK-32735. ADR paths: [ADR-385](../decisions/385-llamacpp-model-associations-and-projector-authority.md) and [ADR-119](../decisions/119-llamacpp-prompt-cache-snapshot-ownership.md). Reason: companion-artifact authority and compatibility identity.

### Affected areas

- `tldw_chatbook/Event_Handlers/LLM_Management_Events/gguf_source_modes.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/server_lifecycle.py`
- `tldw_chatbook/Model_Artifacts/service.py`
- `tldw_chatbook/Model_Artifacts/leases.py`
- `tldw_chatbook/LLM_Management/snapshot_admission.py`
- `tldw_chatbook/LLM_Management/snapshot_models.py`
- `tldw_chatbook/UI/LLM_Management_Window.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_projector_sources.py Tests/LLM_Management/test_gguf_server_sources.py Tests/LLM_Management/test_snapshot_admission.py Tests/UI/test_llamacpp_projector_setup.py Tests/LLM_Management/test_snapshot_live.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users can explicitly select/remove a managed projector or choose a session-only external source; source identity and pairing evidence are shown without presenting heuristics as compatibility proof.
- [x] #2 Managed model and projector leases are acquired before spawn and held by the exact process until death; partial failure, cancel, restart and stale cleanup cannot release a live artifact early.
- [x] #3 Typed projector selection conflicts with equivalent raw flags before spawn; existing explicit raw usage keeps its current behavior when the picker is unset.
- [x] #4 Snapshot admission records and compares the actual projector identity; unknown or changed identity cannot publish/restore incompatible snapshots, and old records remain inspectable.
- [x] #5 Targeted lease/source/snapshot tests and mounted selection pass; isolated real image inference plus save/restart/restore controls qualify one exact runtime/model/projector combination without extending audio claims.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes, supplied by ADR-385 with existing snapshot and runtime ownership contracts.
ADR paths: backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md and backlog/decisions/119-llamacpp-prompt-cache-snapshot-ownership.md.
Reason: a companion artifact adds exact source evidence and process-owned bytes to the existing launch and compatibility contracts.

1. Admit explicit projector imports in the existing artifact store and add typed selection, bounded inspection, and reviewed pairing evidence. Acquire the sorted union of model and projector closure leases and reuse the durable local server marker.
2. Wire that selection through the shared Preview and Start validator, exact process resource owner, and snapshot admission. Preserve raw projector arguments when the picker is unset. Recheck file evidence before spawn and at the existing snapshot boundaries.
3. Mount the Lab picker beside the model source controls. Keep the draft session-local, clear it on model changes, and require a deliberate replacement or clear when selected bytes become unavailable.
4. Verify exact sources, lease lifetime and failure paths, raw argument conflicts, snapshots and the mounted picker. Run the pinned native image gate, record its counters and update the Lab guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added the Lab **Projector** picker. It can import and select an exact managed GGUF companion or bind a session-local external file to the current model. The managed list identifies reviewed bundle and pinned-revision evidence. Changes to a selected file require a fresh choice or **Clear projector**. Preview shows its authority and a placeholder.
- Preview and Start use the same option checks. The worker verifies the selected projector GGUF, including the manifest digest for a managed copy, and rechecks the file stamp just before spawn. A single sorted lease set and path-free claim protect the complete managed model and projector closure across Start, Stop and owner loss. The verified digest follows the claim into Snapshot Save and Restore.
- The pinned b13144 and SmolVLM-500M Instruct Q8 native gate passed twice on macOS arm64. In the final run the Lab made four owned CPU launches, saved and restored the snapshot and cleared both claim stores. Same-image restore reused 146 of 147 prompt tokens. The native and restored different-image controls both reused 10 of 147. [Native report](../../Docs/superpowers/reviews/2026-12-11-llamacpp-typed-projector-native-gate.md)
- Verification passed for 203 launcher, lifecycle and artifact pin tests, the 295-case artifact regression run, 249 snapshot cases, four mounted picker cases, the mounted snapshot mismatch control, 51 Lab setup and GGUF source regression cases, 13 CSS checks and the startup module budget. The targeted non-live runs skipped the original raw-argument and typed native opt-ins and the separate native model-details case. Scoped Ruff found no new findings, the repository Ruff gate passed and `git diff --check` passed.
- The broader diagnostic inventory and metadata guards reproduced on the unchanged worktree. The historical ledger cases depend on the same inherited inventory drift. The changed production files yield identical diagnostic and sink entries. Two existing UI config-fixture failures reproduced on the unchanged worktree. [ADR-385](../decisions/385-llamacpp-model-associations-and-projector-authority.md) · [ADR-119](../decisions/119-llamacpp-prompt-cache-snapshot-ownership.md) · [Lab guide](../../Docs/User_Guide/lab.md#choose-a-projector-for-a-gguf)
<!-- SECTION:NOTES:END -->
