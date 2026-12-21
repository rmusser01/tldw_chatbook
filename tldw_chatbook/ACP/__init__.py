"""Standalone ACP JSON-RPC stdio server package (``python -m tldw_chatbook.ACP``)."""

from tldw_chatbook.ACP_Interop.acp_server import (
    ACP_PROTOCOL_VERSION,
    AcpJsonRpcServer,
    AcpSession,
    main,
)

__all__ = [
    "ACP_PROTOCOL_VERSION",
    "AcpJsonRpcServer",
    "AcpSession",
    "main",
]
