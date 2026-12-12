"""Suppress transport details for HTTP work with private inputs or responses."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_private_request: ContextVar[bool] = ContextVar("private_http_request", default=False)
_TRANSPORT_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
)


def _allow_log(_record: logging.LogRecord) -> bool:
    return not _private_request.get()


@contextmanager
def private_http_logs() -> Iterator[None]:
    """Hide wire details only in the caller's context, including at DEBUG."""
    for name in _TRANSPORT_LOGGERS:
        logging.getLogger(name).addFilter(_allow_log)
    token = _private_request.set(True)
    try:
        yield
    finally:
        _private_request.reset(token)
