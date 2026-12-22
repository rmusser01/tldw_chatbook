---
id: TASK-48313
title: 'Add layered org-managed config and tldw_server policy bootstrap'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 14:52'
labels:
  - harness-200dev
  - gate-2
  - enterprise
  - config
dependencies:
  - TASK-48300
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - tldw_chatbook/config.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Support enterprise provisioning across 200 macOS, Linux, and Windows laptops via a layered read-only org-managed configuration overlay (`/etc/tldw_cli/managed.toml` on POSIX, `%ProgramData%\tldw_cli\managed.toml` on Windows) and optional signed policy bootstrap from `tldw_server` so defaults and locked security floors stay consistent without manual TOML copying.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `config.py` evaluates precedence cleanly: CLI flags -> env vars -> Org Managed Locked Keys -> user `config.toml` -> Org Managed Defaults -> built-in defaults.
- [x] #2 Read-only managed policy files load from `/etc/tldw_cli/managed.toml` (Linux/macOS) and `%ProgramData%\tldw_cli\managed.toml` (Windows), with permission/ownership validation refusing world-writable policy files.
- [x] #3 Locked policy keys (e.g., mandatory `tldw_server` gateway URL, blocked providers/models, required sandbox tier, maximum spend/turn ceilings, approved MCP servers) cannot be widened by user `config.toml` or Settings UI edits, and Settings renders locked fields read-only with clear "Managed by organization" attribution.
- [x] #4 `tldw_server` login can optionally fetch and verify a signed org policy snapshot cached locally for offline continuity.
- [x] #5 Unit tests verify precedence, locked-key enforcement, world-writable refusal, and Settings read-only rendering across POSIX and Windows paths.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Introduces a new enterprise configuration precedence and policy-locking layer in `config.py`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Spec: `Docs/superpowers/specs/2026-12-21-org-managed-config-policy-design.md`
- Implemented `tldw_chatbook/Utils/managed_policy.py`: OS-standard paths (`/etc/tldw_cli/managed.toml`, `%ProgramData%\tldw_cli\managed.toml`), symlink and POSIX world-writable refusal, 6-layer precedence resolver (`CLI -> env -> Org Locked -> user -> Org Defaults -> built-in`), `LayeredConfigResolution` locked-key attribution & mutation refusal, and HMAC-SHA256 signed `tldw_server` policy snapshot caching with tamper detection.
- Verified: 4/4 passed in `Tests/Utils/test_managed_policy.py`; `ruff` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
