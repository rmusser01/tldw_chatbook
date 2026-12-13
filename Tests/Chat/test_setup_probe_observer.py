"""TASK-34100.28 AC#4: a viewless streaming observer at the store's chunk seam.

``append_stream_chunk`` runs once per streamed token (TASK-34961), so with no
subscriber it must do no more than test an empty dict.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_setup_probe_observer import subscribe_stream_chunks


def _streaming(store: ConsoleChatStore, session_id: str) -> str:
    return store.append_message(
        session_id, role=ConsoleMessageRole.ASSISTANT, content=""
    ).id


def test_a_subscriber_gets_its_sessions_chunks_with_no_view() -> None:
    store = ConsoleChatStore()
    probe = store.create_session(activate=False)
    other = store.create_session()
    seen: list[tuple[str, str]] = []
    unsubscribe = subscribe_stream_chunks(
        store, probe.id, lambda message_id, chunk: seen.append((message_id, chunk))
    )
    reply = _streaming(store, probe.id)
    elsewhere = _streaming(store, other.id)

    store.append_stream_chunk(reply, "Hi ")
    store.append_stream_chunk(elsewhere, "not this one")
    store.append_stream_chunk(reply, "")
    store.append_stream_chunk(reply, "there")
    unsubscribe()
    store.append_stream_chunk(reply, "!")
    unsubscribe()  # twice is safe

    assert seen == [(reply, "Hi "), (reply, "there")]
    assert store.get_message(reply).content == "Hi there!"
    assert store._stream_chunk_observers == {}


def test_a_failing_subscriber_never_breaks_the_stream() -> None:
    store = ConsoleChatStore()
    session = store.create_session()

    def explode(_message_id: str, _chunk: str) -> None:
        raise RuntimeError("subscriber bug")

    subscribe_stream_chunks(store, session.id, explode)
    reply = _streaming(store, session.id)

    store.append_stream_chunk(reply, "still ")
    store.append_stream_chunk(reply, "streams")

    assert store.get_message(reply).content == "still streams"


def test_one_observer_per_session() -> None:
    store = ConsoleChatStore()
    session = store.create_session()
    subscribe_stream_chunks(store, session.id, lambda *_: None)

    with pytest.raises(ValueError):
        subscribe_stream_chunks(store, session.id, lambda *_: None)
    with pytest.raises(TypeError):
        subscribe_stream_chunks(store, "another", None)  # type: ignore[arg-type]


class _CountingDict(dict):
    gets = 0

    def get(self, *args, **kwargs):
        type(self).gets += 1
        return super().get(*args, **kwargs)


def test_with_no_subscriber_the_chunk_path_only_tests_an_empty_dict() -> None:
    store = ConsoleChatStore()
    session = store.create_session()
    store._stream_chunk_observers = _CountingDict()
    reply = _streaming(store, session.id)

    for _ in range(50):
        store.append_stream_chunk(reply, "x")

    assert _CountingDict.gets == 0
