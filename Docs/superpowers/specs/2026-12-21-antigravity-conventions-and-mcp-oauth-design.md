# Design Spec: `.agents/skills`, Global `~/.agents/AGENTS.md`, `.mcp.json` Import, and MCP Client OAuth 2.1 + SSE (`TASK-48311`)

- **Date:** 2026-12-21
- **Task:** `TASK-48311`
- **ADR:** `backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md` (amends ADR-069)
- **ADR required:** yes (`backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md`)

## Architecture

1. **`.agents/skills/` & `~/.agents/skills/` Discovery (`tldw_chatbook/Skills_Interop/project_skills_discovery.py`):**
   - Extends `_PROJECT_SKILLS_DIRNAMES` to `(".SKILLS", ".skills", ".agents/skills")` while checking EVERY intermediate path segment for symlinks (`is_symlink()`) so symlink refusal remains airtight.
   - Adds `find_user_skills_dir(home=None)` and `discover_user_skills(home=None)` scanning `~/.agents/skills/` through the same bounded, symlink-refusing discovery pipeline (still untrusted candidates requiring ADR-009 SHA-256 trust review before activation).
2. **Opt-In Global User Instructions (`tldw_chatbook/Agents/project_instruction_resolver.py`):**
   - Adds `load_global_user_instructions(*, enabled=False, home_dir=None, max_bytes=32768) -> InstructionSource | None` reading `~/.agents/AGENTS.md` with symlink refusal and byte cap, plus `compose_instruction_layers(global_source, repo_sources)` layering global user instructions strictly below repo `AGENTS.md` / `AGENTS.override.md` under ADR-317 untrusted-context rules.
3. **`.mcp.json` Import & MCP Client OAuth 2.1 + SSE (`tldw_chatbook/MCP/interop_oauth_and_import.py`):**
   - `import_mcp_json_servers(...)` parses standard `.mcp.json` (`mcpServers`) definitions while enforcing `spawn_guard` argv validation on stdio commands and rejecting hardcoded secret literals in `env` / `headers` unless referenced via `$VAR` / `${VAR}`.
   - `McpOAuth21Client` implements RFC 9728/8414 metadata discovery, RFC 7591 Dynamic Client Registration (DCR), PKCE S256 token exchange, and refresh rotation backed by fail-closed OS keyring storage (`tldw_chatbook.mcp_oauth`).
   - `parse_sse_stream_lines` and `McpSseEndpointHandshake` support MCP SSE transport (`event: endpoint` + `event: message` JSON-RPC frames) alongside stdio and `streamable_http`.
