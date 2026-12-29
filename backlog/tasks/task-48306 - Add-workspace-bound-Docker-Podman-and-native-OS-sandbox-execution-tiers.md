---
id: TASK-48306
title: 'Add workspace-bound Docker/Podman and native OS sandbox execution tiers'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 14:16'
labels:
  - harness-200dev
  - gate-2
  - security
  - sandbox
dependencies:
  - TASK-48305
references:
  - backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md
  - tldw_chatbook/Tools/raw_cli_executor.py
  - tldw_chatbook/Agents/code_review_checks.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add real container (Docker/Podman across Win/Linux/macOS) and lightweight native OS sandbox (macOS Seatbelt, Linux `bwrap`, Windows AppContainer/Restricted Job) execution tiers for `shell_exec` and disposable code-review verification checks, unlocking safe sandbox-aware autonomous execution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Workspaces can configure a container sandbox tier (`docker` or `podman`) that bind-mounts only admitted workspace roots (honoring read-only and exclusion flags), enforces `--cap-drop=ALL`, `--security-opt=no-new-privileges`, CPU/memory/PID/disk limits, and defaults to `--network=none` with optional egress proxy config.
- [x] #2 Lightweight native OS sandbox backends confine writes to admitted workspace roots plus scratch on macOS (`sandbox-exec` Seatbelt), Linux (`bwrap`), and Windows (Restricted Token / AppContainer + Job Object).
- [x] #3 When a requested sandbox backend is unavailable or fails preflight, execution fails closed with a clear diagnostic and never silently falls back to host execution.
- [x] #4 Verified active sandbox tiers support an explicit per-workspace `sandbox_auto_allow` policy reducing per-command prompts while keeping Console badges truthful about the active backend.
- [x] #5 The container tier implements `reserve_review_boundary(parent, sources, max_bytes, max_files)` so ADR-281 disposable code-review verification checks execute end-to-end instead of reporting `quota_enforcing_executor_unavailable`.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md
Reason: Defines container and native OS sandbox boundaries, fail-closed posture, and review-check quota enforcement.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Spec: `Docs/superpowers/specs/2026-12-21-container-and-os-sandbox-tiers-design.md`
- Implemented `tldw_chatbook/Tools/sandbox_executor.py`: `build_container_run_argv` (`docker`/`podman` with `--cap-drop=ALL`, `--security-opt=no-new-privileges`, CPU/memory/PID/tmpfs limits, `--network=none` default + optional egress proxy, tmpfs-masked exclusions), `build_seatbelt_profile`/`build_seatbelt_argv` (macOS), `build_bwrap_argv` (Linux), `build_windows_sandbox_limits` (Win32 Job Object limits), fail-closed `preflight_sandbox`, `allows_auto_approval`, and `SandboxExecutor.reserve_review_boundary` (ADR-281).
- Verified: 5/5 passed in `Tests/Tools/test_sandbox_executor.py` (including live macOS Seatbelt confinement blocking writes outside the admitted directory); `ruff_gate.py` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
