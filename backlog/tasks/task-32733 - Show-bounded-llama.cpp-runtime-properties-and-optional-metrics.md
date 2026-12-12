---
id: TASK-32733
title: Show bounded llama.cpp runtime properties and optional metrics
status: Done
assignee:
  - '@codex'
created_date: '2026-09-17T17:30:00Z'
updated_date: '2026-12-11T23:00:19Z'
labels:
  - llamacpp
  - catapult-review
  - observability
  - feature
dependencies:
  - TASK-32721
  - TASK-32723
  - TASK-32709
documentation:
  - Docs/superpowers/plans/2026-09-17-llamacpp-management-roadmap.md
  - Docs/superpowers/reviews/2026-09-17-catapult-llamacpp-management-review.md
  - backlog/decisions/114-llamacpp-lab-console-connection-authority.md
  - backlog/decisions/052-console-conversation-memory-and-compaction-policy.md
  - Docs/superpowers/reviews/2026-12-11-llamacpp-runtime-observations.md
  - Docs/User_Guide/lab.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make the effective serving configuration and available performance counters visible without collecting prompts or duplicating Console capacity discovery.

### Scope

An exact-target, generation-fenced Lab view of effective context, slots and allowlisted throughput/cache observations. Reuse the existing context resolver contract and add bounded reads of supported optional properties/metrics.

### Explicit exclusions

No automatic enabling of metrics on an existing server, raw slot/prompt bodies, persisted telemetry, monitoring daemon or new Console context precedence.

### Architecture gate

ADR required: no new ADR while observations remain bounded, ephemeral and read-only. ADR path: backlog/decisions/114-llamacpp-lab-console-connection-authority.md. Reason: existing observability privacy plus ADR-052 context provenance; endpoint polling limits must be pinned in the execution plan.

### Affected areas

- `tldw_chatbook/LLM_Management/llamacpp_observations.py (new)`
- `tldw_chatbook/LLM_Management/llamacpp_connection.py`
- `tldw_chatbook/Chat/console_context_window.py`
- `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`

### Validation contract

Primary targeted run after implementing the scoped behavior:

```bash
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_observations.py Tests/LLM_Management/test_llamacpp_connection.py Tests/Chat/test_console_context_window.py Tests/UI/test_llamacpp_setup_view.py
```

New test paths are planned deliverables. Run Ruff on changed Python files, `git diff --check`, and mounted/CSS governance checks for affected UI. Live cases are opt-in with isolated state and explicit assets; skips are not qualification. No full suite without user opt-in.

### Execution boundary

This is a scoped To Do ticket. Read its dependencies and the linked roadmap before starting. Move it to In Progress, then add its detailed Implementation Plan (including the actual governing ADR path) before changing application code. Acceptance criteria and evidence govern completion; this planning pass authorizes no automatic execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The view distinguishes configured context, observed per-slot/total capacity and unknown values; it agrees with the existing server-first Console resolver for equivalent evidence.
- [x] #2 Reads use exact endpoint/model/credential identity, bounded bodies/deadlines, no cross-target redirects and generation fences; remount, replacement, authentication change and cancellation cannot publish stale data.
- [x] #3 Only allowlisted numeric properties/counters are retained; raw server bodies, prompt text, labels that reveal paths and credential material never reach UI, copy, persistence or logs.
- [x] #4 Optional missing/disabled/malformed metrics display unavailable with observation timestamps; counter resets and aggregation semantics do not produce invented throughput or cache-reuse claims.
- [x] #5 Refresh is explicit or bounded while the active view is visible, stops on disposal and does not alter the server; transport/parser/mounted tests cover both supported and unavailable endpoints.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no new ADR. ADR path: backlog/decisions/114-llamacpp-lab-console-connection-authority.md and backlog/decisions/052-console-conversation-memory-and-compaction-policy.md. Reason: the Lab adds ephemeral read-only evidence under the existing exact connection, privacy and Console capacity contracts.

1. Project per-slot context through the same positive-integer parsing used by Console. Capture the requested context from the frozen Lab launch arguments/environment and the observed total from exact-owned startup evidence. Keep unreported capacity unknown. Shared KV context, padding and per-slot caps prevent inferring the total from slot count.
2. Read GET /props and optionally GET /metrics through the exact canonical prefix. If older properties omit the alias, recheck the sole model with a bounded GET /v1/models before accepting them. Send model=<verified alias> and autoload=false. Bind requests to the credential used for verification. Use direct TLS-verifying HTTP, shared egress checks, no redirects, a four-second aggregate deadline, two-second HTTP timeouts and 64 KiB maximum per response. Keep only allowlisted numbers and a local UTC observation timestamp.
3. Use an explicit refresh in the visible Lab observations section with at most one request sequence in flight. Clear or cancel work on collapse, departure, target or credential change, loss of the owned process and replacement. Display server-reported prompt/decode gauges and optional KV occupancy directly. The server may reset its rate bucket on a scrape. Preserve no previous bucket or counter deltas.
4. Exercise parser, transport limits, exact credentials/model, stale results, configured versus observed capacity and both metrics states with targeted tests and an isolated native server. Verify mounted controls, CSS governance and the existing Console resolution path. Update the Lab guide and record the exact native evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added an explicit Runtime observations refresh to the llama.cpp Lab. The panel distinguishes launch-requested context, server-reported context per slot, observed total and slot count. Lab and Console share the same per-slot parser under ADR-052.
- Read exact verified model and credential scoped properties and optional metrics through the existing connection authority. Fenced publication by target generation, current credentials and mounted view. Added bounded single-model verification for legacy properties. Retained only typed values and the check timestamp. Rates are the server's scrape gauges and KV values describe occupancy.
- Native b13144 passed all three configurations on macOS 26.5.2 (25F84) arm64 with stories260K-f32.gguf. Metrics were unavailable when disabled. Enabled runs reported positive prompt and generation rates. A shared KV pool showed 1,024 per slot across two slots with 1,024 total. This build did not expose KV occupancy gauges, which have parser and legacy transport coverage.
- Targeted Lab, lifecycle and Console regressions passed 282 tests. The final observation, connection, download and Console subset passed 146 tests. The opt-in native case passed separately with zero skips. CSS and boot checks, scoped Ruff, the lint ratchet and the Git whitespace check passed.
- Updated the Lab guide and provider architecture. [ADR-114](../decisions/114-llamacpp-lab-console-connection-authority.md) · [ADR-052](../decisions/052-console-conversation-memory-and-compaction-policy.md) · [Native verification](../../Docs/superpowers/reviews/2026-12-11-llamacpp-runtime-observations.md)
<!-- SECTION:NOTES:END -->
