---
id: TASK-32726
title: Make advanced llama.cpp launch transport readiness explicit
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:26:00Z'
updated_date: '2026-12-10T15:46:44Z'
labels:
  - llamacpp
  - catapult-review
  - foundation
  - feature
dependencies:
  - TASK-32721
  - TASK-32723
documentation:
  - >-
    Docs/superpowers/reviews/2026-12-10-llamacpp-transport-readiness-verification.md
  - backlog/decisions/114-llamacpp-lab-console-connection-authority.md
  - backlog/decisions/119-llamacpp-prompt-cache-snapshot-ownership.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Avoid probing a misleading HTTP root when expert launch options select TLS or an API prefix.

### Scope

Recognize supported transport-changing argument forms during local launch admission. Derive a safe exact readiness target when sufficient evidence exists; otherwise give an explicit unsupported automatic-verification state and the existing endpoint-check recovery route.

### Explicit exclusions

No TLS verification bypass, new certificate store, proxy/router orchestration, or expansion of snapshot management beyond ADR-119.

### Architecture gate

ADR required: no new ADR. ADR path: backlog/decisions/114-llamacpp-lab-console-connection-authority.md. Reason: correct ordinary readiness target selection within the accepted endpoint contract; ADR-119 retains its narrower snapshot transport.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_connection.py`
- `tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`
- `tldw_chatbook/LLM_Management/snapshot_admission.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_launch_contract.py Tests/LLM_Management/test_llamacpp_connection.py Tests/LLM_Management/test_snapshot_admission.py Tests/UI/test_llamacpp_setup_view.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Supported TLS/prefix argument forms never cause automatic verification to silently probe the default HTTP root.
- [x] #2 Supported target derivation keeps the exact prefix, reserved model alias and launch generation; ambiguous or unsupported transport reports a bounded recovery message without claiming readiness.
- [x] #3 HTTPS uses normal certificate verification and exact-endpoint credentials; redirects cannot change the verification target.
- [x] #4 External endpoint verification remains available without gaining local Stop authority; late results and remounts retain current ownership fences.
- [x] #5 Loopback HTTP/prefix and local TLS fixture checks cover success, wrong certificate and stale evidence; snapshots remain unavailable for unsupported transports and the guide states the boundary.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no new ADR
ADR path: backlog/decisions/114-llamacpp-lab-console-connection-authority.md
Reason: implement the existing exact-endpoint readiness contract; ADR-119 still excludes TLS/prefix snapshot management.

1. Work in an isolated checkout of current HEAD, record targeted baseline and preserve unrelated shared-checkout edits.
2. Add bounded pure target derivation for --api-prefix and paired --ssl-key-file/--ssl-cert-file, both separate and attached values, plus corresponding launch environment. Preserve exact canonical prefixes; ambiguous, incomplete or unrepresentable forms return no automatic target. Freeze the child environment so target evidence and spawned options agree.
3. Store the target or unsupported state on the exact process claim. Never rebuild a default HTTP root in the UI. Preserve remount/death/stale-result fences. When automatic verification is unavailable, permit an explicit existing-endpoint check as external authority without transferring Stop ownership.
4. Keep default HTTPS certificate verification and no redirects. Use loopback HTTP/TLS fixtures to prove exact health/models routes, certificate refusal, credential scope and stale evidence; retain snapshot transport exclusions.
5. Add failing-first pure, launcher and mounted UI regressions, then implement only those behaviors. Update Lab and architecture docs. Run targeted tests, scoped lint/format and CSS governance; request independent review and integrate only baseline-verified changed files. No full suite, real-model download, commit or publication.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented exact local TLS/API-prefix readiness in the existing connection helper, launcher and setup pane. Start freezes its child environment, derives a canonical target or an explicit unsupported state, and retains that target on the exact claim. The pane reuses it across launch/remount, offers manual existing-endpoint recovery when needed, and preserves local Stop ownership. HTTPS retains certificate verification, exact-endpoint credentials and no redirects; snapshot TLS/prefix exclusions remain unchanged.

Added transport parsing/Start, real loopback HTTP/TLS and mounted recovery regressions. Independent review identified runtime route decoding/pattern semantics; automatic prefix admission is now conservative and has five failing-first regressions. A final negative-number case ensures GPU layers -1 is not mistaken for a flag. Existing preview fixtures were updated to the current private-profile test protocol after reproducing their isolation failure in the untouched shared checkout; the credential fixture now gets an explicit temporary repository. No production config/recovery safeguards were relaxed.

Validation: final backend selection 310 passed; final transport edge-case module 36 passed. Sixteen distinct UI cases pass across the final runs, including production CSS at 80x28 dark and 160x48 light; the repeated visual capture selection passed 2. All 27 design-token/component-pattern checks passed. Eight changed Python files pass formatting; no added Ruff findings (eight existing launcher findings retained). Scoped whitespace checks pass. Independent review reports no remaining blockers.

ADR required: no new ADR. ADR path: backlog/decisions/114-llamacpp-lab-console-connection-authority.md; preserves ADR-119 snapshot transport restrictions. Updated Lab guide, provider architecture, verification report and an incident-backed testing lesson. The old roadmap/review metadata links are absent in current HEAD; task documentation now points to current evidence and governing ADRs. No full suite, native model qualification, new certificate store, dependency, stylesheet change, commit or publication.

Evidence: Docs/superpowers/reviews/2026-12-10-llamacpp-transport-readiness-verification.md.
<!-- SECTION:NOTES:END -->
