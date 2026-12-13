"""A viewless streaming observer for setup's test message (TASK-34100.28 AC#4).

``subscribe_message_completed`` (``ConsoleChatStore``) reports a finished
reply. Setup also wants the reply as it streams, with no Console view
mounted. :func:`subscribe_stream_chunks` adds a per-session chunk observer to
the store's chunk seam, ``ConsoleChatStore.append_stream_chunk``.

That seam runs once per streamed token (TASK-34961), so it pays nothing when
no one listens: the store keeps an empty dict and only tests it for
truthiness. A subscriber's callback runs inside ``append_stream_chunk``, so
it is wrapped here: an exception it raises is logged and dropped, and never
reaches the stream.

API (consumed by ``console_setup_probe.py`` and TASK-34100.29)::

    unsubscribe = subscribe_stream_chunks(store, session_id, on_chunk)
    ...  # on_chunk(message_id, visible_text) per streamed chunk
    unsubscribe()

The text is the chunk the transcript keeps (after character emote parsing).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from loguru import logger

#: The store attribute holding ``{session_id: callback}``.
OBSERVERS_ATTRIBUTE = "_stream_chunk_observers"


def subscribe_stream_chunks(
    store: Any, session_id: str, callback: Callable[[str, str], None]
) -> Callable[[], None]:
    """Observe the visible chunks streamed into one session's replies.

    Args:
        store: The ``ConsoleChatStore``.
        session_id: The session to observe.
        callback: Called with ``(message_id, chunk)`` for every non-empty
            chunk, on the thread that appends it.

    Returns:
        A function that removes this subscriber; calling it twice is safe.

    Raises:
        TypeError: If ``callback`` is not callable.
        ValueError: If another subscriber already observes this session.
    """
    if not callable(callback):
        raise TypeError("callback must be callable")
    observers = getattr(store, OBSERVERS_ATTRIBUTE)
    if session_id in observers:
        raise ValueError("this session already has a stream observer")

    def observe(message_id: str, chunk: str) -> None:
        try:
            callback(message_id, chunk)
        except Exception as exc:  # noqa: BLE001 -- a subscriber never breaks the stream
            logger.warning(
                "Console stream observer failed (exception_type={})",
                type(exc).__name__,
            )

    observers[session_id] = observe

    def unsubscribe() -> None:
        if observers.get(session_id) is observe:
            del observers[session_id]

    return unsubscribe
