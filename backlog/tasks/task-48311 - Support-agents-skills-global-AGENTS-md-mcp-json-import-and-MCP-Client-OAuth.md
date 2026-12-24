---
id: TASK-48311
title: 'Support .agents/skills, global AGENTS.md, .mcp.json import, and MCP Client OAuth 2.1 + SSE'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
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
- [ ] #1 `Skills_Interop/project_skills_discovery.py` discovers `.agents/skills/` (project) and `~/.agents/skills/` (user) in addition to `.SKILLS/`/`.skills/`, preserving ADR-009 SHA-256 trust-crypto review and quarantine before activation.
- [ ] #2 `Agents/project_instruction_resolver.py` supports opt-in global user instructions (`~/.agents/AGENTS.md`) layered below repository `AGENTS.md` / `AGENTS.override.md` under existing ADR-317 untrusted-context rules.
- [ ] #3 `LocalMCPControlService` supports importing standard `.mcp.json` server definitions while enforcing `spawn_guard` and `$VAR`-only secret validation.
- [ ] #4 `MCP/client.py` and `MCP/credential_bindings.py` support MCP Client **OAuth 2.1 (PKCE + Dynamic Client Registration)** with OS keyring token storage and **SSE** transport alongside stdio and `streamable_http`.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Amends ADR-069 skill discovery paths and adds MCP OAuth 2.1 + SSE client transport.
<!-- SECTION:PLAN:END -->
