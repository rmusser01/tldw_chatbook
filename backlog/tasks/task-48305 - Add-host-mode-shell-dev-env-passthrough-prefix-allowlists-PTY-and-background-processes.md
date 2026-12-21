---
id: TASK-48305
title: 'Add host-mode shell dev-env passthrough, prefix allowlists, PTY, and background processes'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 13:35'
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
- [x] #1 `raw_cli_executor.py` passes through standard developer toolchain and proxy environment variables (`VIRTUAL_ENV`, `CONDA_PREFIX`, `SSH_AUTH_SOCK`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `DOCKER_HOST`, `KUBECONFIG`, `GOPATH`, `CARGO_HOME`, `RUSTUP_HOME`, `NVM_DIR`, `JAVA_HOME`, plus configurable `[tools.raw_shell] env_passthrough` globs) while keeping secret-named variables (`*_API_KEY`, `*_SECRET*`, `*_TOKEN`, etc.) scrubbed by default.
- [x] #2 Reviewed command-prefix allowlist rules (e.g., `pytest`, `git status`, `git diff`, `npm test`, `cargo test`, `ruff`, `mypy`) auto-approve single non-chained commands with zero shell metacharacters while still enforcing the ADR-094 workspace deletion floor, irreversible one-way-door floor, and prohibiting blanket `allow` on `shell_exec`.
- [x] #3 `shell_exec` supports opt-in PTY allocation (POSIX `pty` on macOS/Linux, ConPTY on Windows) and configurable timeout ceilings up to 3,600 s (default 300 s).
- [x] #4 Background process tools (`shell_start`, `shell_poll`, `shell_stop`) let agents launch and observe dev servers or watchers with bounded output capture and guaranteed `ExecutorProcessTree` cleanup on stop, session close, or emergency stop.
- [x] #5 Unit tests verify env secret redaction, metacharacter rejection on prefix allowlists, PTY execution, and background process cleanup on cancel/close.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md
Reason: Amends ADR-094 raw shell environment, permission allowlist, PTY, and background-process boundaries.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Spec: `Docs/superpowers/specs/2026-12-21-host-shell-ergonomics-design.md`
- Implemented `tldw_chatbook/Tools/raw_shell_host_ergonomics.py`: `build_host_dev_environment`, `is_scrubbed_secret_or_injection_env`, `parse_raw_shell_host_config`, `normalize_prefix_allowlist`, `command_matches_prefix_allowlist`, `run_pty_command`, and `BackgroundShellManager` backed by `ExecutorProcessTree` (`start_new_session=True` on POSIX, Kill-on-Close Job Object on Windows).
- Wired `validate_raw_cli_request(..., max_timeout_seconds=...)` (clamped at 3,600 s, default 300 s preserved) and `build_scrubbed_environment(..., include_dev_toolchains=..., extra_passthrough_globs=...)` in `tldw_chatbook/Tools/raw_cli_executor.py`.
- Wired `RawShellToolProvider(..., prefix_allowlist=...)` in `tldw_chatbook/Agents/raw_shell_tool_provider.py`, honoring prefix auto-approval only after hardline, workspace-deletion, and Off/deny floors pass.
- Verified: 189 passed across `Tests/Tools/test_raw_shell_host_ergonomics.py`, `Tests/Tools/test_raw_cli_executor_contract.py`, `Tests/Tools/test_raw_cli_hardline.py`, and `Tests/Agents/test_raw_shell_tool_provider.py`; 227 passed in layer direction and module size ratchets; `ruff_gate.py` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
