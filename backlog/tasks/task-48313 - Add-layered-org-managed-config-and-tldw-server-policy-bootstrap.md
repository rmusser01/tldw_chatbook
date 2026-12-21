---
id: TASK-48313
title: 'Add layered org-managed config and tldw_server policy bootstrap'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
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
- [ ] #1 `config.py` evaluates precedence cleanly: CLI flags -> env vars -> Org Managed Locked Keys -> user `config.toml` -> Org Managed Defaults -> built-in defaults.
- [ ] #2 Read-only managed policy files load from `/etc/tldw_cli/managed.toml` (Linux/macOS) and `%ProgramData%\tldw_cli\managed.toml` (Windows), with permission/ownership validation refusing world-writable policy files.
- [ ] #3 Locked policy keys (e.g., mandatory `tldw_server` gateway URL, blocked providers/models, required sandbox tier, maximum spend/turn ceilings, approved MCP servers) cannot be widened by user `config.toml` or Settings UI edits, and Settings renders locked fields read-only with clear "Managed by organization" attribution.
- [ ] #4 `tldw_server` login can optionally fetch and verify a signed org policy snapshot cached locally for offline continuity.
- [ ] #5 Unit tests verify precedence, locked-key enforcement, world-writable refusal, and Settings read-only rendering across POSIX and Windows paths.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Introduces a new enterprise configuration precedence and policy-locking layer in `config.py`.
<!-- SECTION:PLAN:END -->
