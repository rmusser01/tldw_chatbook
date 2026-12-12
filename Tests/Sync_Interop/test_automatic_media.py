"""Background Media uses only the enrolled physical library on the selected home."""

import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from Tests.Sync_Interop.test_manual_database_notes_control import (
    SCOPE,
    controls as controls,
    enroll,
)
from tldw_chatbook.Sync_Interop import manual_media
from tldw_chatbook.UI.Settings_Modules.manual_sync import product_rows

pytestmark = pytest.mark.asyncio
TARGET = (bytes(range(32)),)
SUCCESS = dict(pushed=1, pulled=2, held=0, incomplete=0)


@pytest.fixture
def selected(controls, monkeypatch):
    control, owner = controls
    db = object()
    control.media_database_getter = lambda: db
    control.notes_scope_getter = lambda: dict(SCOPE)
    enroll(control.state_repository, manual_media={"domains": ["media.item"]})
    state = dict(media_enabled=True, media_target=TARGET)

    def preview(service, library, scope):
        assert service is owner and db is library and scope == SCOPE
        return dict(state)

    run = AsyncMock(return_value=SUCCESS)
    monkeypatch.setattr(manual_media, "preview", preview)
    monkeypatch.setattr(manual_media, "exchange", run)
    return control, state, run


async def configure(control, enabled=True):
    return await control.configure_automatic_media(
        **SCOPE, enabled=enabled, expected_media_target=TARGET
    )


async def test_device_opt_in_empty_queue_stop_and_manual_run(selected):
    control, _, run = selected
    initial = control.preview(**SCOPE)
    assert dict(product_rows(initial))["Automatic Media sync"] == "Off"
    control.notes_scope_getter = lambda: pytest.fail("no credential needed")
    assert await control.poll_automatic_media() is None
    control.notes_scope_getter = lambda: dict(SCOPE)
    active = await configure(control)
    assert active.automatic_media_target == TARGET
    assert initial.profile["updated_at"] == active.profile["updated_at"]
    assert await control.poll_automatic_chat() is None
    assert await control.poll_automatic_notes() is None
    run.assert_not_called()
    await control.poll_automatic_media()
    run.assert_awaited_once_with(
        control.local_first_sync_service.server_service,
        control.media_database_getter(),
        SCOPE,
        TARGET,
        enabling=False,
    )
    rows = dict(product_rows(control.preview(**SCOPE)))
    assert rows["Automatic Media sync"] == "On"
    assert "sent 1, received 2" in rows["Last automatic Media run"]
    stopped = await configure(control, False)
    assert stopped.media_enabled and stopped.automatic_media_target is None
    assert await control.poll_automatic_media() is None
    assert (
        await control.run_media(**SCOPE, expected_media_target=TARGET)
    ).status == "success"
    assert run.await_count == 2


async def test_scope_or_database_change_blocks_transfers_and_still_allows_stop(
    selected,
):
    control, state, run = selected
    await configure(control)
    for scope in (
        None,
        dict(SCOPE, server_profile_id="other"),
        dict(SCOPE, workspace_scope="elsewhere"),
    ):
        control.notes_scope_getter = lambda scope=scope: scope
        assert await control.poll_automatic_media() is None
    control.notes_scope_getter = lambda: dict(SCOPE)
    state["media_target"] = (bytes(32),)
    assert await control.poll_automatic_media() is None
    state.clear()
    state["media_reason"] = "storage_changed"
    assert (
        dict(product_rows(control.preview(**SCOPE)))["Automatic Media sync"] == "Paused"
    )
    assert not (await configure(control, False)).automatic_media_target
    with pytest.raises(ValueError):
        await configure(control)
    run.assert_not_called()


async def test_retries_and_review_do_not_disclose_exception_details(selected):
    control, _, run = selected
    await configure(control)
    run.side_effect = [
        dict(reason="/private/path"),
        dict(SUCCESS, held=1, incomplete=2),
        SUCCESS,
    ]
    assert "/private" not in await control.poll_automatic_media()
    assert (
        "Awaiting review 1. Missing managed originals 2."
        in await control.poll_automatic_media()
    )
    assert "sent 1, received 2" in await control.poll_automatic_media()


@pytest.mark.parametrize("manual", [True, False])
async def test_busy_media_skips_the_next_tick(selected, manual):
    control, _, run = selected
    await configure(control)
    started, resume = asyncio.Event(), asyncio.Event()

    async def working(*args, **kwargs):
        started.set()
        await resume.wait()
        return SUCCESS

    run.side_effect = working
    first = asyncio.create_task(
        control.run_media(**SCOPE, expected_media_target=TARGET)
        if manual
        else control.poll_automatic_media()
    )
    try:
        await asyncio.wait_for(started.wait(), 10)
        assert await control.poll_automatic_media() is None
        await configure(control, False)
    finally:
        resume.set()
        await first
    assert await control.poll_automatic_media() is None
    run.assert_awaited_once()


async def test_stop_during_media_preview_blocks_the_exchange(selected, monkeypatch):
    control, _, run = selected
    await configure(control)
    read, resume = threading.Event(), threading.Event()
    original = manual_media.preview

    def intercept(*args):
        result = original(*args)
        if not read.is_set():
            read.set()
            assert resume.wait(15)
        return result

    monkeypatch.setattr(manual_media, "preview", intercept)
    job = asyncio.create_task(control.poll_automatic_media())
    try:
        assert await asyncio.to_thread(read.wait, 6)
        await configure(control, False)
    finally:
        resume.set()
    assert await job is None
    run.assert_not_called()
