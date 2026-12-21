# ADR-426: Dual-Posture Shell Execution and Cross-Platform Sandboxing

Status: Proposed 2026-12-21
Date: 2026-12-21
Amends: [ADR-094](094-raw-and-virtual-cli-execution-boundaries.md)
Related Tasks: [TASK-48305](../tasks/task-48305%20-%20Add-host-mode-shell-dev-env-passthrough-prefix-allowlists-PTY-and-background-processes.md), [TASK-48306](../tasks/task-48306%20-%20Add-workspace-bound-Docker-Podman-and-native-OS-sandbox-execution-tiers.md)
Related ADRs: [ADR-094](094-raw-and-virtual-cli-execution-boundaries.md), [ADR-099](099-persistent-terminal-session-runtime-boundary.md), [ADR-281](281-multi-model-code-review-workspace.md), [ADR-300](300-local-agent-tool-permission-boundary.md)

## Context

ADR-094 established `shell_exec` as a one-shot, non-interactive host command executor (`stdin=DEVNULL`, `build_scrubbed_environment()` passing only ~20 OS variables, 300 s hard timeout, and `resolve_raw_shell_state` clamping every stored `allow` to `ask`). While conservative, three practical blockers emerged when evaluating Chatbook against Hermes Agent and Pi for 200 software engineers:

1. **Developer toolchains break under the minimal env allowlist:** stripping `VIRTUAL_ENV`, `CONDA_PREFIX`, `SSH_AUTH_SOCK`, `HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`, `DOCKER_HOST`, `KUBECONFIG`, `GOPATH`, `CARGO_HOME`, `RUSTUP_HOME`, `NVM_DIR`, and `JAVA_HOME` breaks routine `pytest`, `git fetch`, `npm`, `cargo`, and corporate-proxy commands.
2. **No PTY or background process management:** agents cannot run dev servers, file watchers, interactive prompts, or long test suites exceeding 300 s.
3. **Approval fatigue vs. real containment:** without a sandboxed execution tier, Chatbook relies purely on per-command/per-session prompts for host commands—whereas Hermes safely reduces approval prompts inside container/OS sandboxes, and Pi allows fast local iteration. Additionally, stock `RawCliRuntime` currently lacks an aggregate byte/file write quota boundary (`reserve_review_boundary`), preventing disposable code-review verification checks from running.

## Decision

Chatbook supports **both** an ergonomic **host execution posture** and a **sandboxed execution posture**, selected explicitly per workspace (or org policy) and clearly badged in the Console control bar and approval cards:

1. **Host execution posture (amending ADR-094):**
   - **Configurable dev-env passthrough:** Replace the hardcoded `_SHELL_ENVIRONMENT_KEYS` whitelist with a layered policy: baseline OS/toolchain/proxy variables (including `VIRTUAL_ENV`, `CONDA_PREFIX`, `SSH_AUTH_SOCK`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `DOCKER_HOST`, `KUBECONFIG`, `GOPATH`, `CARGO_HOME`, `RUSTUP_HOME`, `NVM_DIR`, `JAVA_HOME`, plus explicit `[tools.raw_shell] env_passthrough` globs) pass through while an explicit secret-name denylist (`*_API_KEY`, `*_SECRET*`, `*_TOKEN`, `AWS_SECRET_ACCESS_KEY`, `TLDW_*_TOKEN`, etc.) stays scrubbed by default.
   - **Reviewed command-prefix allowlists:** `resolve_raw_shell_state` continues to forbid a blanket `allow` on `shell_exec`, but explicit, user-reviewed or org-provisioned **argv-prefix rules** (e.g., `["pytest"]`, `["git", "status"]`, `["git", "diff"]`, `["npm", "test"]`, `["cargo", "test"]`, `["ruff"]`, `["mypy"]`) may auto-approve single-command non-chained invocations that contain no shell metacharacters (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, redirects) and pass both the ADR-094 workspace deletion floor and the irreversible one-way-door floor.
   - **PTY / ConPTY and background processes:** Add opt-in PTY allocation (POSIX `pty` on macOS/Linux, ConPTY on Windows) and bounded background process tools (`shell_start`, `shell_poll`, `shell_stop`) owned by the active Console session and torn down via `ExecutorProcessTree` on session close/cancel/e-stop. Raise the configurable timeout ceiling above 300 s (default 300 s, configurable up to 3,600 s).

2. **Sandboxed execution posture (macOS, Linux, Windows):**
   - **Container tier (cross-platform: Docker / Podman):** Bind-mounts only the run's admitted workspace roots (respecting per-binding exclusions and read-only flags), drops all Linux capabilities (`--cap-drop=ALL`), enforces `--security-opt=no-new-privileges`, applies CPU/memory/PID/disk limits, and supports configurable network modes (`none` default, optional corporate egress proxy).
   - **Native OS tier (containerless lightweight fallback):** macOS Seatbelt (`sandbox-exec` profile confining writes to admitted roots + scratch), Linux `bwrap` (bubblewrap mount/PID/network namespaces), and Windows AppContainer / Restricted Token + Win32 Job Object.
   - **Sandbox-aware approval policy:** Inside a verified active sandbox tier (container or native OS sandbox with proven confinement), workspace-scoped `shell_exec` commands may use an explicit `sandbox_auto_allow` workspace profile policy (still respecting destructive/one-way-door and network-egress guards), eliminating per-command approval fatigue without relaxing host-mode safety.
   - **Review check quota boundary:** The container tier implements `reserve_review_boundary(parent, sources, max_bytes, max_files)` so ADR-281 disposable code-review verification checks execute natively without `quota_enforcing_executor_unavailable`.

## Consequences

- Teams can mandate sandboxed execution by default via org policy while letting power users (or specific trusted repos) opt into host execution with prefix allowlists and full dev toolchains.
- Host-mode raw shell remains honestly labeled as host authority; sandboxed mode is labeled with its exact backend (`docker`, `podman`, `seatbelt`, `bwrap`, `windows_restricted`) and fails closed if the requested sandbox backend is unavailable (never silently falling back to host execution).

## Alternatives Considered

- **Sandbox-only (dropping host execution):** Rejected because many enterprise dev workflows require local Docker daemons, hardware/simulator access, or host SSH agents that cannot easily run nested inside containers.
- **Host-only (Pi model without sandboxes):** Rejected for a 200-developer enterprise rollout where autonomous agent loops need real OS/container isolation and disposable verification quotas.
