---
id: TASK-48312
title: 'Add agentic MCP delegation tool and real ACP JSON-RPC server for Antigravity interop'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-3
  - interop
  - mcp
  - acp
dependencies:
  - TASK-48300
  - TASK-48310
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - Docs/Architecture/acp.md
  - tldw_chatbook/MCP/server.py
  - tldw_chatbook/ACP_Interop/runtime_process.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Enable Antigravity (Google models) to programmatically delegate coding, review, and research sub-tasks to Claude, DeepSeek, or ChatGPT running inside Chatbook by exposing a bounded agentic delegation tool on `MCP/server.py` and implementing a real ACP JSON-RPC server in `ACP_Interop/`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `MCP/server.py` (`python -m tldw_chatbook.MCP`) exposes an opt-in `delegate_agent_turn` tool accepting `prompt`, `provider`, `model`, `cwd`, `mode` (`read_only` default or `sandboxed`), and `timeout_s`, executing through `AgentService` + `tldw_server` gateway/OAuth routes and returning structured answer, tool trace summary, file diff summary, usage/cost, and run-log ID.
- [ ] #2 `delegate_agent_turn` enforces admitted workspace root validation, fail-closed external approval policy (never blocking on an absent TUI), and bounded turn/token/wall-clock budgets.
- [ ] #3 `ACP_Interop/` implements a real Agent Client Protocol (ACP) JSON-RPC stdio server (`python -m tldw_chatbook.ACP` / `tldw-cli acp serve`) supporting session creation/resume, prompt streaming, model selection, permission elicitation, and cancellation over the headless runtime seam.
- [ ] #4 End-to-end integration tests verify an external MCP client invoking `delegate_agent_turn` and an external ACP client driving a multi-turn session with tool calls and cancellation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Adds external agentic delegation over MCP and implements the real ACP wire server boundary.
<!-- SECTION:PLAN:END -->
