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

import threading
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
    if session_id == ALL_SESSIONS_OBSERVER_KEY:
        raise ValueError("wildcard key '*' is reserved for subscribe_all_stream_chunks")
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


#: Wildcard key in ``ConsoleChatStore._stream_chunk_observers`` for multi-subscriber
#: host observers (ADR-385 Rule 4 & Rule 8 Q6 reply-append invalidations).
ALL_SESSIONS_OBSERVER_KEY = "*"
_WILDCARD_LOCK = threading.Lock()


def subscribe_all_stream_chunks(
    store: Any, callback: Callable[[str | None, str, str], None]
) -> Callable[[], None]:
    """Observe visible chunks across all sessions without blocking per-session probes.

    Args:
        store: The ``ConsoleChatStore``.
        callback: Called with ``(session_id, message_id, chunk)`` on the thread
            calling ``append_stream_chunk``. Exceptions are logged and swallowed.

    Returns:
        Idempotent unsubscribe callable. Removes the wildcard hook once the last
        subscriber detaches so idle stores keep ``_stream_chunk_observers`` empty.
    """
    if not callable(callback):
        raise TypeError("callback must be callable")
    observers = getattr(store, OBSERVERS_ATTRIBUTE)
    with _WILDCARD_LOCK:
        existing = observers.get(ALL_SESSIONS_OBSERVER_KEY)
        listeners: list[Callable[[str | None, str, str], None]]
        if existing is None or not hasattr(existing, "_listeners"):
            listeners = []

            def dispatch(message_id: str, chunk: str) -> None:
                session_index = getattr(store, "_message_session_index", None)
                session_id = (
                    session_index.get(message_id)
                    if isinstance(session_index, dict)
                    else None
                )
                with _WILDCARD_LOCK:
                    snapshot = tuple(listeners)
                for fn in snapshot:
                    try:
                        fn(session_id, message_id, chunk)
                    except Exception as exc:  # noqa: BLE001 -- subscriber never breaks stream
                        logger.warning(
                            "Console wildcard stream observer failed (exception_type={})",
                            type(exc).__name__,
                        )

            dispatch._listeners = listeners  # type: ignore[attr-defined]
            observers[ALL_SESSIONS_OBSERVER_KEY] = dispatch
        else:
            listeners = existing._listeners

        listeners.append(callback)

    def unsubscribe() -> None:
        with _WILDCARD_LOCK:
            try:
                listeners.remove(callback)
            except ValueError:
                return
            if not listeners:
                current = observers.get(ALL_SESSIONS_OBSERVER_KEY)
                if current is not None and getattr(current, "_listeners", None) is listeners:
                    del observers[ALL_SESSIONS_OBSERVER_KEY]

    return unsubscribe
