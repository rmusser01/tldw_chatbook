"""Run Chatbook's real ACP JSON-RPC 2.0 stdio server (TASK-48312, ADR-428)."""

from __future__ import annotations

from tldw_chatbook.Backup_Recovery.storage_admission import admit_startup

admit_startup()

from tldw_chatbook.ACP_Interop.acp_server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
