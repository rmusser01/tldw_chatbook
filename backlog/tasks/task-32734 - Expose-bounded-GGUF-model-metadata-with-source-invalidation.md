---
id: TASK-32734
title: Expose bounded GGUF model metadata with source invalidation
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:31:00Z'
updated_date: '2026-12-12T00:04:06Z'
labels:
  - llamacpp
  - catapult-review
  - models
  - feature
dependencies:
  - TASK-32721
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/025-shared-stt-artifacts-and-runtime-routing.md
  - backlog/decisions/327-model-machine-memory-fit-estimation.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-gguf-model-details.md
  - Docs/User_Guide/lab.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Help users understand a selected model without treating file metadata as runtime compatibility or available serving context.

### Scope

Extend the existing bounded GGUF reader with safe parameter/size metadata, training context and modality hints; show those fields for managed and explicitly selected external models with source-bound ephemeral caching.

### Explicit exclusions

No new parser, remote range-header scanner, durable external path cache, automatic pairing or compatibility claims from names and hints.

### Architecture gate

ADR required: no new ADR. ADR path: backlog/decisions/025-shared-stt-artifacts-and-runtime-routing.md. Reason: bounded structural observations remain within current artifact authority; retain ADR-327 estimation semantics.

### Affected areas

- `tldw_chatbook/Model_Artifacts/gguf_admission.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/gguf_source_modes.py`
- `tldw_chatbook/UI/LLM_Management_Window.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/Model_Artifacts/test_gguf_admission.py Tests/LLM_Management/test_gguf_source_modes.py Tests/UI/test_llm_gguf_source_modes.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Useful parameter/size, training-context and modality fields are shown only when correctly typed and admissible; absent or malformed optional metadata stays unknown without inventing values.
- [x] #2 Total parser budgets remain bounded for keys, strings, arrays and tensors, including useful keys appearing after the first 128 entries.
- [x] #3 Cached observations bind to exact managed artifact or current external source identity and invalidate on file replacement or source selection changes; external paths are not persisted.
- [x] #4 Training context is labeled separately from configured/observed serving context and memory scenarios; modality hints offer setup guidance without asserting successful inference.
- [x] #5 Adversarial GGUF and source-change tests plus mounted model details pass; existing STT structural consumers and managed import remain compatible.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no new ADR. ADR path: backlog/decisions/025-shared-stt-artifacts-and-runtime-routing.md and backlog/decisions/327-model-machine-memory-fit-estimation.md. Reason: this adds ephemeral header observations for the already selected local GGUF, within existing artifact and advisory memory boundaries.

1. Extend the existing GGUF v3 cursor. Keep its header, value, string, array and tensor limits. Retain only typed optional keys for the declared architecture's training context, the publisher size label and explicit image/audio encoder hints. Count tensor elements from bounded dimension products and label them as elements in the selected file. Keep absent, invalid or conflicting optional fields unknown and preserve the existing structural and STT contracts.
2. Inspect an explicit local selection off the UI thread using the current safe GGUF opener. Resolve managed choices through the exact ready artifact and a short shared lease. Keep one in-memory observation with the active source and observed file identity. On selection change, collapse, departure, replacement or deletion, clear the details before allowing a subsequent result. While details are open, use bounded identity checks without reparsing the header. Keep the path private.
3. Mount the details near the llama.cpp model source controls. Separate training context and file bytes from serving capacity and memory scenarios. Show positive modality declarations as projector setup hints. Reuse the Lab's existing disclosure, status and action styles.
4. Verify later keys and adversarial optional fields, unchanged structural bounds, real managed import and STT admission, and mounted source selection, replacement and stale-worker behavior. Record an isolated Lab read of the pinned local fixture, update the guide and close the ticket after targeted checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The llama.cpp Lab reads bounded metadata for the selected managed or external GGUF. The panel displays file size, declared model size, tensor elements in the file, training context and vision and audio hints. It clears on a source change, replacement, deletion, collapse or departure.
- Extended `Model_Artifacts/gguf_admission.py` within its existing budgets. Managed reads hold only the exact ready root lease and use its declared payload. The UI fences late results and uses file identity checks while details are displayed. Neither source authority nor file metadata is saved by the panel.
- Verified 338 parser, source and local server cases, 13 mounted source and details cases, 14 Lab setup cases, 34 STT cases, 3 managed import cases, 13 CSS checks and 5 boot census checks. The opt-in macOS arm64 Lab test passed for both source modes using the pinned real GGUF. Scoped Ruff, the lint ratchet and the Git whitespace check passed.
- Ten existing mounted tests initially hit the process-bound config guard. The failure reproduced on the unchanged tree. Config-sensitive fixtures now use the repository’s bootstrap profile, and the affected cases passed with the new details tests.
- Updated the Lab guide, provider architecture and verification record. [ADR-025](../decisions/025-shared-stt-artifacts-and-runtime-routing.md) · [ADR-327](../decisions/327-model-machine-memory-fit-estimation.md) · [Native verification](../../Docs/superpowers/reviews/2026-12-11-llamacpp-gguf-model-details.md)
<!-- SECTION:NOTES:END -->
