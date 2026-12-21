# Host-Mode Shell Ergonomics Design (`TASK-48305`)

**Date:** 2026-12-21  
**Task:** [TASK-48305](../../../backlog/tasks/task-48305%20-%20Add-host-mode-shell-dev-env-passthrough-prefix-allowlists-PTY-and-background-processes.md)  
**ADR:** [ADR-426](../../../backlog/decisions/426-dual-posture-shell-and-cross-platform-sandboxing.md) (amends ADR-094)  
**Authoritative modules:** `tldw_chatbook/Tools/raw_shell_host_ergonomics.py`, `tldw_chatbook/Tools/raw_cli_executor.py`, `tldw_chatbook/Agents/raw_shell_tool_provider.py`

## Design

1. **Developer environment passthrough with secret/injection denylist (`build_host_dev_environment`):**
   - Preserves baseline OS usability keys plus developer toolchain/proxy variables (`VIRTUAL_ENV`, `CONDA_PREFIX`, `CONDA_DEFAULT_ENV`, `SSH_AUTH_SOCK`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `DOCKER_HOST`, `KUBECONFIG`, `GOPATH`, `GOMODCACHE`, `CARGO_HOME`, `RUSTUP_HOME`, `NVM_DIR`, `NODE_OPTIONS`, `JAVA_HOME`, `TERM`, `COLORTERM`, `GIT_SSH_COMMAND`, `XDG_CONFIG_HOME`, `XDG_CACHE_HOME`) and optional configured `env_passthrough_globs`.
   - Always strips injection variables (`PYTHONPATH`, `PYTHONINSPECT`, `BASH_ENV`, `ENV`, `LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`) and secret-pattern variables (`*_API_KEY`, `*_SECRET*`, `*_TOKEN`, `*_PASSWORD`, `*_PRIVATE_KEY`, `AWS_SECRET_*`, `AWS_SESSION_TOKEN`, `TLDW_*_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN`, `NPM_TOKEN`), with the denylist always overriding passthrough globs.
   - `build_scrubbed_environment(source)` keeps its existing minimal-allowlist default when called without `include_dev_env=True` so ADR-094 contract tests stay untouched.

2. **Reviewed command-prefix allowlists (`command_matches_prefix_allowlist`):**
   - Rejects any command containing shell metacharacters/chaining/redirection (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `<`, `>`, `\n`, `\r`, `&`) or unclosed quotes.
   - Parses argv with `shlex.split` and matches exact leading token tuples against explicitly reviewed allowlist prefixes (e.g., `("pytest",)`, `("git", "status")`, `("git", "diff")`, `("npm", "test")`, `("cargo", "test")`, `("ruff", "check")`, `("mypy",)`).
   - Wired into `RawShellToolProvider(prefix_allowlist=...)` AFTER hardline (`validate_raw_cli_command`) and workspace-deletion (`resolve_checked_workspace_shell_argv`) floors run; never grants blanket `allow` on `shell_exec`.

3. **Configurable timeout ceiling:**
   - Default `MAX_RAW_TIMEOUT_SECONDS = 300.0` remains intact; `EXTENDED_RAW_TIMEOUT_MAX_SECONDS = 3600.0` enables workspaces/runs to configure `max_timeout_seconds` up to 1 hour.

4. **PTY execution (`run_pty_command`) & Background process manager (`BackgroundShellManager`):**
   - `run_pty_command` runs interactive/TTY-aware commands via POSIX `pty.openpty()` (macOS/Linux) with bounded non-blocking reads, timeout enforcement, and `ExecutorProcessTree` cleanup.
   - `BackgroundShellManager` exposes `start(command, cwd, ...) -> proc_id`, `poll(proc_id) -> BackgroundProcessSnapshot`, `stop(proc_id) -> BackgroundProcessSnapshot`, and `close_all()` with bounded ring-buffer output capture and guaranteed `ExecutorProcessTree` process-group / Win32 Job Object teardown on stop, session close, or emergency stop.
