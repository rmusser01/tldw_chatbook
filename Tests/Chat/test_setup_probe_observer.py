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


#: Private members of Console's controller, gateway and runtime, and the
#: conversation module's former private helper, that the setup probe used to
#: reach (code review, Minor 4). Each now has a public wrapper.
_PRIVATE_REACH = frozenset(
    {"_signal_stop", "_provider_config", "_is_reachable", "_console_local_marks_service", "_probe_settings"}
)


def test_the_setup_probe_modules_reach_no_private_console_member() -> None:
    import ast
    from pathlib import Path

    import tldw_chatbook.Chat as chat_package

    found = []
    for path in sorted(Path(chat_package.__file__).parent.glob("console_setup_probe*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = (
                node.attr
                if isinstance(node, ast.Attribute)
                else node.id
                if isinstance(node, ast.Name)
                else node.name
                if isinstance(node, (ast.FunctionDef, ast.alias))
                else None
            )
            if name in _PRIVATE_REACH:
                found.append(f"{path.name}:{node.lineno}:{name}")
    assert found == []


def test_the_public_wrappers_delegate() -> None:
    """The wrappers the probe uses are the private members' behaviour."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_setup_probe_conversation import (
        probe_session_settings,
    )

    stops = []
    controller = object.__new__(ConsoleChatController)
    controller._signal_stop = lambda *, session_id, reason="user": stops.append((session_id, reason))
    controller._provider_config = None
    ConsoleChatController.signal_stop(controller, session_id="s-1")
    assert stops == [("s-1", "user")]
    assert ConsoleChatController.provider_config(controller) == {}
    controller._provider_config = lambda: {"api_settings": {}}
    assert ConsoleChatController.provider_config(controller) == {"api_settings": {}}

    gateway = object.__new__(ConsoleProviderGateway)

    async def reachable(base_url, *, api_key=None):
        return (base_url, api_key)

    gateway._is_reachable = reachable
    import asyncio

    assert asyncio.run(
        ConsoleProviderGateway.is_reachable(gateway, "http://h", api_key="k")
    ) == ("http://h", "k")

    runtime = object.__new__(ConsoleRuntime)
    runtime._console_local_marks_service = lambda: "marks"
    assert ConsoleRuntime.console_local_marks_service(runtime) == "marks"

    from types import SimpleNamespace

    no_config = SimpleNamespace(provider_config=lambda: {})
    assert probe_session_settings(no_config, "llama_cpp", "m").model == "m"


def test_every_lookup_of_the_scope_module_uses_its_real_name() -> None:
    """Code review (Minor 5): the gateway, the runtime, the queue coordinator
    and the local-marks service find the probe scope in ``sys.modules`` by name -- never by
    import, so it stays off boot and ``_ui_ready`` (ADR-097). Each literal
    must equal ``MODULE_NAME``, or the lookup silently finds nothing."""
    import importlib

    from tldw_chatbook.Chat.console_setup_probe_scope import MODULE_NAME

    assert MODULE_NAME == "tldw_chatbook.Chat.console_setup_probe_scope"
    for module in (
        "tldw_chatbook.Chat.console_provider_gateway",
        "tldw_chatbook.Chat.console_runtime",
        "tldw_chatbook.Chat.console_prompt_queue_coordinator",
        # Final check (Minor 1): the local-marks writer reports receipts.
        "tldw_chatbook.Chat.conversation_local_marks_service",
    ):
        assert importlib.import_module(module)._SETUP_PROBE_SCOPE == MODULE_NAME, module
