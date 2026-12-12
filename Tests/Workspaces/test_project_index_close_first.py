"""App shutdown closes the project index first and loses no cancellation (TASK-46190)."""

import asyncio

import pytest

from tldw_chatbook.Workspaces.project_index import runtime


def _close(calls, *, cancelled):
    async def close(_app):
        calls.append("index")
        if cancelled:
            raise asyncio.CancelledError

    return close


def _owners(calls, error=None):
    async def owners(_app, index_closed):
        assert index_closed is True
        calls.append("owners")
        if error is not None:
            raise error

    return owners


def test_held_cancellation_is_raised_after_every_owner(monkeypatch):
    calls = []
    monkeypatch.setattr(
        runtime, "close_project_index_service", _close(calls, cancelled=True)
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runtime.close_index_first(object(), _owners(calls)))
    assert calls == ["index", "owners"]


def test_held_cancellation_survives_a_later_owner_error(monkeypatch):
    calls = []
    failure = RuntimeError("owner failed")
    monkeypatch.setattr(
        runtime, "close_project_index_service", _close(calls, cancelled=True)
    )
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(runtime.close_index_first(object(), _owners(calls, failure)))
    assert caught.value is failure
    assert isinstance(caught.value.__cause__, asyncio.CancelledError)
    assert calls == ["index", "owners"]


def test_owner_error_without_a_held_cancellation_propagates(monkeypatch):
    calls = []
    failure = RuntimeError("owner failed")
    monkeypatch.setattr(
        runtime, "close_project_index_service", _close(calls, cancelled=False)
    )
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(runtime.close_index_first(object(), _owners(calls, failure)))
    assert caught.value is failure
    assert calls == ["index", "owners"]
