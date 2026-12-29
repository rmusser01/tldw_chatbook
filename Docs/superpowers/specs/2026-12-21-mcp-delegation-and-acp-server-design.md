# Design Spec: Agentic MCP Delegation (`delegate_agent_turn`) & Real ACP JSON-RPC Server (`TASK-48312`)

- **Date:** 2026-12-21
- **Task:** `TASK-48312`
- **ADR:** `backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md` (amends ADR-015)
- **ADR required:** yes (`backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md`)

## Architecture

1. **Agentic MCP Delegation (`tldw_chatbook/MCP/agent_delegation.py` + `MCP/server.py`):**
   - Exposes opt-in `delegate_agent_turn(prompt, provider, model, cwd, mode="read_only", timeout_s=120.0)` on `MCP/server.py` (disabled by default unless explicitly opted in via config/env).
   - Validates `cwd` against admitted workspace roots (refusing path traversal or unadmitted directories), enforces fail-closed non-interactive approval posture (`read_only` refuses mutating/ask tools; `sandboxed` permits only with verified sandbox preflight), enforces wall-clock timeout budgets, and returns structured `answer`, `tool_trace_summary`, `file_diff_summary`, `usage`, and `run_id`.
2. **Real ACP JSON-RPC 2.0 Stdio Server (`tldw_chatbook/ACP_Interop/acp_server.py`, `tldw_chatbook/ACP/__main__.py`, `cli.py`):**
   - Invokable via `python -m tldw_chatbook.ACP` or `tldw-cli acp serve` with zero Textual imports.
   - Implements `initialize`, `session/new`, `session/load`, `session/set_model`, `session/prompt`, `session/permission_response`, `session/cancel`, and `shutdown`, streaming `session/update` notifications and `session/request_permission` elicitations over the viewless headless runtime seam.
