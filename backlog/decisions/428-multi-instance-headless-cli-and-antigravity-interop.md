# ADR-428: Multi-Instance Profile Safety, Headless CLI Modes, Antigravity Interop, and Org-Managed Fleet Configuration

Status: Proposed 2026-12-21
Date: 2026-12-21
Amends: [ADR-015](015-shell-destination-ia.md), [ADR-069](069-project-skills-folder-convention.md), [ADR-244](244-served-mobile-native-console-projection-and-remote-control.md)
Related Tasks: [TASK-48309](../tasks/task-48309%20-%20Make-AgentRunsDB-orphan-reconciliation-multi-instance-safe-with-per-process-leases.md), [TASK-48310](../tasks/task-48310%20-%20Add-cwd-instant-repo-launch-and-headless-print-json-rpc-CLI-modes.md), [TASK-48311](../tasks/task-48311%20-%20Support-agents-skills-global-AGENTS-md-mcp-json-import-and-MCP-Client-OAuth.md), [TASK-48312](../tasks/task-48312%20-%20Add-agentic-MCP-delegation-tool-and-real-ACP-JSON-RPC-server-for-Antigravity-interop.md), [TASK-48313](../tasks/task-48313%20-%20Add-layered-org-managed-config-and-tldw-server-policy-bootstrap.md), [TASK-48314](../tasks/task-48314%20-%20Add-cross-platform-fleet-packaging-and-managed-update-checks.md)
Related ADRs: [ADR-015](015-shell-destination-ia.md), [ADR-069](069-project-skills-folder-convention.md), [ADR-244](244-served-mobile-native-console-projection-and-remote-control.md), [ADR-317](317-console-project-instruction-local-state-and-preflight.md), [ADR-385](385-ratatui-terminal-client-host-process-and-terminal-handoff.md)

## Context

Operating Antigravity (Google models) and Chatbook (Claude, DeepSeek, ChatGPT) together across 200 developers exposes five operational and interoperability boundaries:

1. **Single-process profile lock:** `AgentRunsDB.reconcile_orphaned_runs` assumes one app process per profile data directory (ADR-244, ADR-385). Developers routinely open multiple terminal tabs/worktrees at once; a second `tldw-cli` instance risks marking a sibling's live run as orphaned/failed.
2. **TUI-only entrypoint & workspace ceremony:** `Utils/launch_options.py` supports only interactive TUI and `--serve`; there is no `--cwd` instant repo entry or non-interactive CLI mode (`-p`, `--mode json`, `--mode rpc`) like Pi (`pi-mono`) or Hermes. Launching inside a repository drops the user into the zero-root Default workspace.
3. **Convention & MCP OAuth drift from Antigravity/Pi:** Chatbook scans only `.SKILLS/` and `.skills/` (ADR-069), not the open `.agents/skills/` and `~/.agents/skills/` convention used by Antigravity and `agentskills.io`; it has no `.mcp.json` import; and `MCP/client.py` lacks OAuth 2.1 + SSE transport (`MCP/credential_bindings.py:4`).
4. **No agentic delegation seam for Antigravity:** `MCP/server.py`'s `chat_with_llm` is a single-turn, non-streaming, tool-less call, and `ACP_Interop/runtime_process.py` launches a subprocess with `DEVNULL` stdio and zero wire protocol (`Docs/Architecture/acp.md`). Antigravity cannot delegate coding/review tasks to Claude, DeepSeek, or ChatGPT through Chatbook.
5. **No enterprise fleet configuration or distribution layer:** Chatbook reads a single `config.toml` with no MDM/org-managed policy overlay and distributes via manual PyPI/DMG/NSIS artifacts without Homebrew, `uv`/internal wheel automation, or version-check notifications.

## Decision

1. **Multi-instance per-process run leases (amending ADR-244):**
   - Each running Chatbook process registers a durable owner lease `(owner_instance_id, host_pid, process_start_time_ns, heartbeat_at)` in `AgentRunsDB` (and holds a non-blocking OS advisory lock file `<data_dir>/owners/<owner_instance_id>.lock`).
   - `reconcile_orphaned_runs` only reconciles runs whose owning `owner_instance_id` has no live advisory lock and whose PID/start-time is proven dead—never touching active runs belonging to sibling terminal instances.

2. **Instant repo launch (`--cwd`) and Headless CLI modes (amending ADR-244):**
   - Add `--cwd PATH` (and optional `--workspace NAME`) to `tldw-cli` so launching inside a repo binds that directory into a scoped workspace session (with first-time repo consent) and immediately exposes `fs_*`/`git_*` tools without manual Named Workspace setup.
   - Expose headless execution over the existing viewless `ConsoleRuntime` + `AgentService` (no Textual import, honoring ADR-244's "no separate daemon" principle):
     - `tldw-cli -p "<prompt>"` (print mode: runs one agent turn to completion, streams or prints final markdown to stdout, exits non-zero on error/stuck/denied).
     - `--mode json` (line-delimited JSON event stream: turn start, text/thinking deltas, tool calls/results, usage/cost, terminal outcome).
     - `--mode rpc` (bidirectional JSON-RPC over stdio for IDE/Antigravity/editor embedding, supporting interactive approval round-trips, steering, and cancellation).
   - Non-interactive approval flags (`--approval-mode fail-closed|sandbox-auto|policy-only`) default to fail-closed (`ask` tools refuse unless allowed by policy/sandbox) so CI/scripts never hang waiting on an invisible TUI card.

3. **Antigravity / `agentskills.io` convention alignment & MCP OAuth 2.1 (amending ADR-069):**
   - Extend `Skills_Interop/project_skills_discovery.py` to discover `.agents/skills/` (project) and `~/.agents/skills/` (user) alongside `.SKILLS/`/`.skills/`, routing every discovered skill through Chatbook's existing ADR-009 SHA-256 trust-crypto review before activation.
   - Support opt-in global user instructions (`~/.agents/AGENTS.md`) layered below repo `AGENTS.md` / `AGENTS.override.md` under the existing untrusted-context rules (ADR-317).
   - Add `.mcp.json` import into `LocalMCPControlService` (still enforcing `spawn_guard` and `$VAR`-only secrets) and add **MCP Client OAuth 2.1 (PKCE + DCR) + SSE** transport with keyring-backed token storage.

4. **Agentic MCP delegation & real ACP JSON-RPC server (amending ADR-015):**
   - Add an opt-in `delegate_agent_turn` tool to `MCP/server.py` (`python -m tldw_chatbook.MCP`) that runs a bounded `AgentService` turn against a specified `provider`/`model` (including `tldw_server` gateway and OAuth routes), `cwd` (validated against admitted roots), and `mode` (`read_only` default, or `sandboxed`), returning structured answer, tool trace summary, file diff summary, usage/cost, and run-log ID.
   - Implement a real **Agent Client Protocol (ACP)** JSON-RPC stdio server entrypoint (`python -m tldw_chatbook.ACP` / `tldw-cli acp serve`) over the same headless runtime seam, enabling Antigravity and ACP-compatible IDEs to attach directly to Chatbook sessions, permissions, and model switching.

5. **Layered Org-Managed Config & Cross-Platform Fleet Distribution:**
   - Extend `config.py` precedence to: **CLI flags → env vars → Org Managed Policy (locked keys) → user `config.toml` → Org Managed Defaults → built-in defaults**.
   - Managed policy loads from OS-standard read-only locations (`/etc/tldw_cli/managed.toml` on Linux/macOS, `%ProgramData%\tldw_cli\managed.toml` on Windows) and/or a signed policy snapshot synced from `tldw_server` on login. Locked keys (e.g., required gateway URL, blocked providers, mandatory sandbox tier, max spend ceiling) cannot be widened by user config.
   - Standardize fleet distribution across macOS (Homebrew tap + signed `.app`), Linux (`uv tool` / wheel index + AppImage/tarball), and Windows (`winget`/MSI or signed NSIS), with an opt-in non-blocking update check against the configured release channel.

## Consequences

- Engineers can open multiple concurrent Chatbook terminals, script Chatbook in CI/hooks, share one set of `AGENTS.md`/skills/MCP configs with Antigravity, and let Antigravity delegate Claude/DeepSeek/ChatGPT runs directly through Chatbook.
- Platform/security teams can configure and lock defaults across 200 macOS/Linux/Windows laptops centrally via MDM or `tldw_server`.

## Alternatives Considered

- **Separate background daemon for multi-instance locking:** Rejected to preserve ADR-244's local-first single-process simplicity; per-process advisory lock files + SQLite owner leases solve multi-instance safety without daemon lifecycle complexity.
- **Auto-trusting `.agents/skills/` without review:** Rejected because repository-supplied skills are untrusted code/prompts; keeping ADR-009 trust-crypto gating preserves Chatbook's security advantage over Hermes and Pi.
