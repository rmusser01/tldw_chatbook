---
id: TASK-48311
title: 'Support .agents/skills, global AGENTS.md, .mcp.json import, and MCP Client OAuth 2.1 + SSE'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 14:28'
labels:
  - harness-200dev
  - gate-2
  - interop
  - mcp
  - skills
dependencies: []
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - backlog/decisions/069-project-skills-folder-convention.md
  - tldw_chatbook/Skills_Interop/project_skills_discovery.py
  - tldw_chatbook/Agents/project_instruction_resolver.py
  - tldw_chatbook/MCP/client.py
  - tldw_chatbook/MCP/credential_bindings.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Align Chatbook's project conventions and MCP client capabilities with Antigravity, Pi, and `agentskills.io` so 200 engineers maintain one shared set of skills, global instructions, and MCP server configs across both harnesses and can connect to OAuth-gated enterprise MCP servers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `Skills_Interop/project_skills_discovery.py` discovers `.agents/skills/` (project) and `~/.agents/skills/` (user) in addition to `.SKILLS/`/`.skills/`, preserving ADR-009 SHA-256 trust-crypto review and quarantine before activation.
- [x] #2 `Agents/project_instruction_resolver.py` supports opt-in global user instructions (`~/.agents/AGENTS.md`) layered below repository `AGENTS.md` / `AGENTS.override.md` under existing ADR-317 untrusted-context rules.
- [x] #3 `LocalMCPControlService` supports importing standard `.mcp.json` server definitions while enforcing `spawn_guard` and `$VAR`-only secret validation.
- [x] #4 `MCP/client.py` and `MCP/credential_bindings.py` support MCP Client **OAuth 2.1 (PKCE + Dynamic Client Registration)** with OS keyring token storage and **SSE** transport alongside stdio and `streamable_http`.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Amends ADR-069 skill discovery paths and adds MCP OAuth 2.1 + SSE client transport.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Spec: `Docs/superpowers/specs/2026-12-21-antigravity-conventions-and-mcp-oauth-design.md`
- Extended `tldw_chatbook/Skills_Interop/project_skills_discovery.py` to discover `.agents/skills/` (project) and `~/.agents/skills/` (`find_user_skills_dir` / `discover_user_skills`) with full intermediate-segment symlink refusal, preserving ADR-009 trust-crypto review.
- Added opt-in `load_global_user_instructions()` (`~/.agents/AGENTS.md`, symlink-refusing, byte-capped) and `compose_instruction_layers()` (layering global instructions strictly below repo `AGENTS.md`/`AGENTS.override.md`) in `tldw_chatbook/Agents/project_instruction_resolver.py`.
- Implemented `tldw_chatbook/MCP/interop_oauth_and_import.py`: `.mcp.json` importer (`import_mcp_json_servers`) enforcing `spawn_guard` + `$VAR`-only secrets, `McpOAuth21Client` (RFC 9728/8414 metadata discovery, RFC 7591 DCR, PKCE S256, fail-closed OS keyring storage), and WHATWG SSE parser + same-origin `endpoint` resolution (`parse_sse_stream_lines`, `resolve_sse_post_endpoint`).
- Verified: 21/21 passed across `Tests/MCP/test_antigravity_interop_and_mcp_oauth.py` and `Tests/Skills/test_project_skills_discovery.py`; `ruff_gate.py`, `mypy_gate.py`, and architecture layer/size ratchets OK.
<!-- SECTION:NOTES:END -->
