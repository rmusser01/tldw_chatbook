---
id: TASK-32730
title: Install selected llama.cpp releases into an owned runtime store
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:28:00Z'
updated_date: '2026-12-11T20:58:24Z'
labels:
  - llamacpp
  - catapult-review
  - runtimes
  - feature
dependencies:
  - TASK-32728
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/378-llamacpp-runtime-ownership.md
  - Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md
  - Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md
  - Docs/User_Guide/lab.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-pinned-install-verification.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow explicit installation of a supported release while preserving provenance and the currently usable runtime.

### Scope

Release selection, bounded transfer, safe staging/extraction, integrity/provenance recording, crash recovery and atomic publication into the separate executable store approved by the runtime ADR.

### Explicit exclusions

No background updates, source compilation, arbitrary repository/package execution, auto-start after install, or replacement model downloader.

### Architecture gate

ADR required: no additional ADR. ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md. Reason: implement its release trust, installation and recovery contract.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_runtime_install.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_runtimes.py (new)`
- `tldw_chatbook/Model_Artifacts/fetch.py (reuse where compatible)`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtime_install.py Tests/LLM_Management/test_llamacpp_runtimes.py Tests/Model_Artifacts/test_stream_fetch.py Tests/UI/test_llamacpp_runtime_setup.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An explicit selected release/asset can be installed only within the approved source and platform policy; UI records exact release/build/source and the verification actually available.
- [x] #2 Interrupted/cancelled/corrupt downloads and interrupted extraction never publish an executable installation or alter the active/last-known-good runtime.
- [x] #3 Archive traversal, escaping links, decompression/entry limits, insufficient space and unexpected layouts fail safely with bounded diagnostics and owned staging cleanup.
- [x] #4 Published installations are immutable under their identity and cannot overwrite an in-use runtime; executable capability checks do not imply model qualification.
- [x] #5 Fixture transfer/extraction/crash-recovery tests and mounted install/cancel/retry flow pass; an opt-in real supported release install is recorded with exact provenance before shipping the supported lane.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes (covered by existing ADR)
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: the existing ADR defines executable trust, bounded acquisition, atomic publication and recovery.

1. Inspect one official macOS arm64 release archive and record exact upstream identities, SHA-256, layout, licenses, minimum OS and backend evidence in the reviewed catalog. Keep qualification pending until the native lifecycle gate.
2. Extend the shared streaming fetcher with a caller-owned hop policy. Test the pinned GitHub route, HTTPS-only CDN redirects, limits, cancellation, and credential-free requests.
3. Write fixtures for reviewed extraction, interruption, concurrent retry, and publication boundaries. Verify archive and every installed member, publish a fresh immutable generation, bind runtime leases to its full manifest, and recover only identifiable owned data.
4. Add explicit release choice, install progress, cancellation and retry to the Lab. Verify keyboard flow and existing selection and launch authority.
5. Build a wheel, run the native install in an isolated store, and record the exact evidence and track completion.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The Lab offers an explicit install of official b13145 for macOS arm64, with exact source, build, asset and verification details. It shows progress, cancel and retry. Choose Select for Start in Registered runtimes after verifying the executable.
- The installer pins the public GitHub route, verifies the archive and every reviewed file, preserves the upstream MIT license and publishes a sealed side-by-side generation before the registry commit. Recovery removes only identified staging or unreferenced bundles, including after an interrupted rename. Installation grants no selection or launch authority.
- Managed Start uses the verified bundle directory and an admitted environment. Expert input files require absolute paths. Flags that invoke external runtimes require a manual or custom executable.
- 430 targeted backend and 49 UI, preview and CSS cases passed across runs, including scoped loopback reruns. Ruff gates, formatting for new modules, the sdist and wheel validator, native download and executable probing passed. The [verification report](../../Docs/superpowers/reviews/2026-12-11-llamacpp-pinned-install-verification.md) records digests and rerun evidence. Publisher signature verification and model inference qualification remain pending.
- Implemented the existing trust and recovery contract in [ADR-378](../decisions/378-llamacpp-runtime-ownership.md). Updated runtime acquisition, registry and launch paths, shared transfer, Lab controls, packaging, targeted tests and the user guide.
<!-- SECTION:NOTES:END -->
