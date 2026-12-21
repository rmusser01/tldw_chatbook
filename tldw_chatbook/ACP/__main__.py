"""Run Chatbook's real ACP JSON-RPC 2.0 stdio server (TASK-48312, ADR-428)."""

from __future__ import annotations

from tldw_chatbook.ACP_Interop.acp_server import main

if __name__ == "__main__":
    raise SystemExit(main())
