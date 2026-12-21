---
id: TASK-48305
title: 'Add host-mode shell dev-env passthrough, prefix allowlists, PTY, and background processes'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-1
  - tools
  - shell
dependencies: []
references:
  - backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md
  - backlog/decisions/094-raw-and-virtual-cli-execution-boundaries.md
  - tldw_chatbook/Tools/raw_cli_executor.py
  - tldw_chatbook/Agents/raw_shell_tool_provider.py
  - tldw_chatbook/MCP/permission_store.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Upgrade Chatbook's host-mode `shell_exec` runtime so software engineers can run real dev toolchains, corporate proxies, tests, watchers, and interactive CLIs across macOS, Linux, and Windows without breaking toolchains or suffering per-command approval fatigue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `raw_cli_executor.py` passes through standard developer toolchain and proxy environment variables (`VIRTUAL_ENV`, `CONDA_PREFIX`, `SSH_AUTH_SOCK`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `DOCKER_HOST`, `KUBECONFIG`, `GOPATH`, `CARGO_HOME`, `RUSTUP_HOME`, `NVM_DIR`, `JAVA_HOME`, plus configurable `[tools.raw_shell] env_passthrough` globs) while keeping secret-named variables (`*_API_KEY`, `*_SECRET*`, `*_TOKEN`, etc.) scrubbed by default.
- [ ] #2 Reviewed command-prefix allowlist rules (e.g., `pytest`, `git status`, `git diff`, `npm test`, `cargo test`, `ruff`, `mypy`) auto-approve single non-chained commands with zero shell metacharacters while still enforcing the ADR-094 workspace deletion floor, irreversible one-way-door floor, and prohibiting blanket `allow` on `shell_exec`.
- [ ] #3 `shell_exec` supports opt-in PTY allocation (POSIX `pty` on macOS/Linux, ConPTY on Windows) and configurable timeout ceilings up to 3,600 s (default 300 s).
- [ ] #4 Background process tools (`shell_start`, `shell_poll`, `shell_stop`) let agents launch and observe dev servers or watchers with bounded output capture and guaranteed `ExecutorProcessTree` cleanup on stop, session close, or emergency stop.
- [ ] #5 Unit tests verify env secret redaction, metacharacter rejection on prefix allowlists, PTY execution, and background process cleanup on cancel/close.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md
Reason: Amends ADR-094 raw shell environment, permission allowlist, PTY, and background-process boundaries.
<!-- SECTION:PLAN:END -->
