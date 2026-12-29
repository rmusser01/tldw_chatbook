"""Standalone ACP JSON-RPC stdio server package (``python -m tldw_chatbook.ACP``).

Keep exports lazy so ``python -m tldw_chatbook.ACP`` runs ``__main__.py``'s
startup recovery fence before importing runtime modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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


def __getattr__(name: str) -> Any:
    if name in __all__:
        from tldw_chatbook.ACP_Interop import acp_server

        return getattr(acp_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
