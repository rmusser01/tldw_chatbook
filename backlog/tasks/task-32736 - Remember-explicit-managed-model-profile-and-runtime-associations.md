---
id: TASK-32736
title: Remember explicit managed-model profile and runtime associations
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:32:00Z'
updated_date: '2026-12-12T01:46:26Z'
labels:
  - llamacpp
  - catapult-review
  - models
  - feature
dependencies:
  - TASK-32728
  - TASK-32735
  - TASK-32722
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md
  - Docs/superpowers/specs/2026-12-11-llamacpp-model-associations-design.md
  - Docs/superpowers/plans/2026-12-11-llamacpp-model-associations.md
  - Docs/User_Guide/lab.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let a user recall a preferred tuning profile and runtime for an exact managed model without surprising implicit changes.

### Scope

Implement the approved private association store and explicit Lab remember/recall/remove actions using opaque managed artifact, profile and runtime references.

### Explicit exclusions

No external path-keyed map, automatic server start, executable/model paths inside tuning profiles, automatic Console sampling changes or projector feature.

### Architecture gate

ADR required: yes, supplied by TASK-32735. ADR path: [ADR-385](../decisions/385-llamacpp-model-associations-and-projector-authority.md). Reason: durable cross-owner references need an explicit contract.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_associations.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_profiles.py`
- `tldw_chatbook/LLM_Management/llamacpp_runtimes.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/gguf_source_modes.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_associations.py Tests/LLM_Management/test_llamacpp_profiles.py Tests/UI/test_llamacpp_setup_view.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An explicitly saved association survives restart for the exact managed artifact identity; selecting a different revision or shard group cannot inherit it by filename.
- [x] #2 Recall is visible and does not overwrite an edited draft without an explicit action; it affects the next launch and never starts/restarts a server.
- [x] #3 Missing profiles/runtimes/artifacts produce a recoverable unresolved association and support explicit removal without deleting referenced resources.
- [x] #4 External model/projector paths, credentials, endpoints and Console sampling never enter the association document or tuning profiles; stale concurrent saves do not lose newer changes.
- [x] #5 Persistence, removal and source-switch tests plus mounted remember/recall flows pass; the guide explains association ownership and runtime-default behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes, fulfilled by ADR-385.
ADR path: backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md
Reason: this implements the bounded device-local reference store and explicit recall contract.

1. Add the v1 association repository with strict reference validation, monotonic CAS writes and explicit recovery. Admit its operations under the active profile and classify its private directory as device-local in recovery.
2. Mount Saved setups in the llama.cpp Lab. Resolve the exact managed selection and current owner catalogs, fence stale operations, and delegate next-runtime changes to the existing registry. Confirm replacement, dirty Recall and Forget. Preserve an active launch and the independent launch controls.
3. Verify persistence, corruption, concurrent writes, backup/restore exclusion, mounted remember/recall/forget, source changes, missing references and current-claim isolation. Update the guide and check the acceptance criteria.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The Lab’s **Saved setups** disclosure remembers the selected managed GGUF’s exact identity and saved tuning profile. Including the exact next-Start runtime is opt-in. Recall resolves current owner records, confirms changes and applies them to the next Start. It preserves any running claim. Forget removes only the selected association, including rows whose resources are missing.
- The versioned `llamacpp_associations` store uses private files, bounded reference-only records, a revision check for mutation and explicit previous-revision recovery. Backup inventory, external capture and restore staging exclude the device-local store. The Lab reuses the existing runtime selection and tuning owners. [ADR-385](../decisions/385-llamacpp-model-associations-and-projector-authority.md) · [Lab guide](../../Docs/User_Guide/lab.md#remember-a-setup-for-a-managed-gguf) · [Implementation plan](../../Docs/superpowers/plans/2026-12-11-llamacpp-model-associations.md)
- Verification passed for 98 association, profile, runtime and Lab tests, 11 device-local recovery checks, 13 CSS checks, 5 source UI cases and the existing Lab Start/Stop loopback regression. The source UI run had one opt-in live case skipped. Scoped Ruff lint and formatting, the repository Ruff gate and `git diff --check` passed.
- Two broader backup inventory checks also failed on the unchanged worktree (`test_normal_config_and_pure_resolvers_agree` and `test_fresh_process_discovery_imports_no_bootstrap_or_services_and_changes_nothing`). Warm-boot census runs varied between 1,040 and 1,041 as the existing character-conversation search module loaded before readiness. Paired baseline and changed runs had the same 1,040-module list with the Lab unloaded.
<!-- SECTION:NOTES:END -->
