"""Recurring workspace grants with real persisted enrollments and network admission."""

import asyncio
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_chatbook.Backup_Recovery import activation
from tldw_chatbook.Sync_Interop.reading_control import (
    ReadingSyncControl,
    ReadingUnavailable,
    reading_run_lock,
)
from tldw_chatbook.Sync_Interop.research_chat_contract import (
    DETAILS_FEATURE,
    FEATURE as CHAT,
)
from tldw_chatbook.Sync_Interop.research_studio_contract import FEATURE as STUDIO
from tldw_chatbook.Sync_Interop.research_studio_files import FEATURE as FILES
from tldw_chatbook.Sync_Interop.workspace_contract import FEATURE as WORKSPACES

pytestmark = pytest.mark.asyncio


@pytest.fixture
def library(tmp_path, monkeypatch):
    from Tests.Sync_Interop.automatic_library import enrolled_library

    library = enrolled_library(tmp_path, monkeypatch)
    control = library.control
    parent = control.capture_workspaces().enrollment
    selected = dict(
        source=parent.source,
        user="owner",
        dataset="library",
        owner_epoch=str(uuid4()),
        enrollment="original",
        device="A",
        revision=parent.revision,
    )

    def select(feature):
        assert library.app.sync_state_repository.select_library_product(
            feature=feature,
            **parent.scope,
            device_id="A",
            dataset_id="original",
            enrollment_revision=parent.revision,
            selection=selected,
            authorize=lambda: None,
        )

    library.select = select
    return library


def toggle(control):
    control.configure_automatic_research(control.capture_automatic_research())


async def test_separate_consent_survives_restart_and_stop_preserves_manual_sync(
    library,
):
    c = library.control
    with pytest.raises(ReadingUnavailable, match="owned workspaces"):
        c.capture_automatic_research()
    library.select(WORKSPACES)
    assert await c.poll_automatic_research() is None
    toggle(c)
    assert len(library.read()["automatic_research"]) == 64
    assert library.attempts == []
    c = library.app.reading_bookmark_sync = ReadingSyncControl(library.app)
    result = await c.poll_automatic_research()
    assert "retry" in result and "private" not in result
    assert library.attempts == [WORKSPACES]
    toggle(c)
    assert "automatic_research" not in library.read()
    assert await c.poll_automatic_research() is None
    assert c.capture_workspaces().selected and library.attempts == [WORKSPACES]


async def test_changed_selection_requires_reconfirmation_and_uses_rich_owners_only(
    library,
):
    c = library.control
    library.select(WORKSPACES)
    stale = c.capture_automatic_research()
    library.select(CHAT)
    with pytest.raises(ReadingUnavailable):
        c.configure_automatic_research(stale)
    toggle(c)
    await c.poll_automatic_research()
    assert library.attempts == [WORKSPACES, CHAT]
    library.select(DETAILS_FEATURE)
    assert "automatic_research" not in library.read()
    assert await c.poll_automatic_research() is None
    library.select(STUDIO)
    toggle(c)
    library.select(FILES)
    assert await c.poll_automatic_research() is None
    assert library.attempts == [WORKSPACES, CHAT]
    toggle(c)
    await c.poll_automatic_research()
    assert library.attempts[2:] == [WORKSPACES, DETAILS_FEATURE, FILES]


async def test_approval_does_not_follow_replacement_store_account_or_workspace(
    library, tmp_path, monkeypatch
):
    c = library.control
    library.select(WORKSPACES)
    library.select(CHAT)
    toggle(c)
    with monkeypatch.context() as patch:
        patch.setattr(library.runtime, "active_source", "local")
        assert await c.poll_automatic_research() is None
    with monkeypatch.context() as patch:
        patch.setattr(library.context, "auth_token", "other")
        assert await c.poll_automatic_research() is None
    with monkeypatch.context() as patch:
        patch.setattr(
            library.app.workspace_registry_service,
            "get_active_workspace",
            lambda: SimpleNamespace(workspace_id="other"),
        )
        assert await c.poll_automatic_research() is None
    with monkeypatch.context() as patch:
        patch.setattr(activation, "replacement_data_identity", lambda: "restored")
        assert await c.poll_automatic_research() is None
    other = tmp_path / "replacement"
    other.touch()
    library.app.chachanotes_db.db_path = other
    assert await c.poll_automatic_research() is None
    assert library.attempts == []
    toggle(c)
    assert "automatic_research" not in library.read()


async def test_skip_busy_manual_exchange_and_retry_without_approval_lookup_when_off(
    library, monkeypatch
):
    c = library.control
    with monkeypatch.context() as patch:
        patch.setattr(
            library.app.server_context_provider,
            "get_active_context",
            lambda: pytest.fail("credential lookup"),
        )
        assert await c.poll_automatic_research() is None
    library.select(WORKSPACES)
    toggle(c)
    with reading_run_lock(
        library.app.workspace_registry_service.db.db_path, owner_id="db.workspaces"
    ):
        await c.poll_automatic_research()
    assert not library.attempts
    await c.poll_automatic_research()
    await c.poll_automatic_research()
    assert library.attempts == [WORKSPACES, WORKSPACES]


async def test_stop_during_capture_and_overlapping_tick_do_not_dispatch(
    library, monkeypatch
):
    c = library.control
    library.select(WORKSPACES)
    library.select(STUDIO)
    toggle(c)
    started, resume = threading.Event(), threading.Event()
    capture = c.capture_research_studio

    def block():
        action = capture()
        started.set()
        assert resume.wait(15)
        return action

    monkeypatch.setattr(c, "capture_research_studio", block)
    running = asyncio.create_task(c.poll_automatic_research())
    try:
        assert await asyncio.to_thread(started.wait, 15)
        assert await asyncio.wait_for(c.poll_automatic_research(), 2) is None
        toggle(c)
    finally:
        resume.set()
    await running
    assert library.attempts == [WORKSPACES]


async def test_timer_runs_with_settings_closed_after_independent_products(library):
    from tldw_chatbook.app_manual_sync import poll_enrolled_notes_deletions

    library.select(WORKSPACES)
    toggle(library.control)
    app = library.app
    order = []

    async def notes():
        order.append("notes")
        raise OSError("offline")

    async def chat():
        order.append("chat")

    async def media():
        order.append("media")

    async def reading():
        order.append("reading")

    async def collections():
        order.append("collections")

    async def prompts():
        order.append("prompts")
        raise OSError("unavailable")

    libraries = app.reading_bookmark_sync
    poll_research = libraries.poll_automatic_research

    async def research():
        order.append("research")
        return await poll_research()

    libraries.poll_automatic_reading = reading
    libraries.poll_automatic_collections = collections
    libraries.poll_automatic_prompts = prompts
    libraries.poll_automatic_research = research
    control = app.manual_sync_control_service
    control.poll_automatic_notes = notes
    control.poll_automatic_chat = chat
    control.poll_automatic_media = media
    app.screen_stack = []
    workers = []
    app.run_worker = lambda coro, **kwargs: workers.append(asyncio.create_task(coro))
    poll_enrolled_notes_deletions(app)
    poll_enrolled_notes_deletions(app)
    await asyncio.gather(*workers)
    assert len(workers) == 1
    assert order == [
        "notes",
        "chat",
        "media",
        "reading",
        "collections",
        "prompts",
        "research",
    ]
    assert library.attempts == [WORKSPACES]


async def test_settings_describes_the_selected_data_before_confirmation(library):
    from tldw_chatbook.UI.Settings_Modules.reading_sync import (
        open_reading_dialog,
        run_reading_action,
    )

    dialogs, requests, notices = [], [], []
    screen = SimpleNamespace(
        app_instance=library.app,
        app=SimpleNamespace(
            push_screen=dialogs.append,
            notify=lambda text, **kwargs: notices.append(text),
        ),
        is_mounted=True,
        _run_reading_bookmarks=requests.append,
    )
    for key in (WORKSPACES, CHAT, DETAILS_FEATURE, STUDIO, FILES):
        library.select(key)
    await open_reading_dialog(screen, "automatic-research")
    assert dialogs, notices
    dialog = dialogs.pop()
    assert dialog.confirm_label == "Start"
    for term in (
        "shared",
        "attachments",
        "tool",
        "citations",
        "earlier versions",
        "files",
    ):
        assert term in dialog.message
    assert not requests and "automatic_research" not in library.read()
    await dialog.confirm_callback()
    await run_reading_action(screen, requests.pop())
    assert "automatic_research" in library.read(), notices
    await open_reading_dialog(screen, "automatic-research")
    assert dialogs[-1].confirm_label == "Stop"
    await dialogs[-1].confirm_callback()
    await run_reading_action(screen, requests.pop())
    assert "automatic_research" not in library.read()
    assert not library.attempts


async def test_can_revoke_without_reaching_home_or_opening_missing_dependencies(
    library,
):
    c = library.control
    library.select(WORKSPACES)
    library.select(CHAT)
    toggle(c)
    library.runtime.server_reachability = "unreachable"
    assert await c.poll_automatic_research() is None
    toggle(c)
    assert "automatic_research" not in library.read()
    with pytest.raises(ReadingUnavailable):
        toggle(c)
    library.runtime.server_reachability = "reachable"
    toggle(c)
    library.app.chachanotes_db = None
    assert await c.poll_automatic_research() is None
    assert not c.capture_automatic_research().active
    toggle(c)
    assert "automatic_research" not in library.read()
    assert not library.attempts


async def test_recovery_fences_preview_and_reopens_the_same_schedule(library):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import ProducerLifetime

    library.select(WORKSPACES)
    c = library.control
    toggle(c)
    lifetime = ProducerLifetime()
    library.app.manual_sync_control_service._producer_lifetime = lifetime
    lifetime.close()
    with pytest.raises(RecoveryRequired):
        await c.poll_automatic_research()
    assert library.attempts == []
    lifetime.resume()
    await c.poll_automatic_research()
    assert library.attempts == [WORKSPACES]
