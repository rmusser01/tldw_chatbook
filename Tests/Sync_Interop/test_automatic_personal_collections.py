"""Independent recurring consent on the shared Collections database."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Sync_Interop.test_automatic_reading import library as library
from tldw_chatbook.Backup_Recovery import activation
from tldw_chatbook.Library.personal_collections import PersonalCollections
from tldw_chatbook.Sync_Interop.personal_collection_contract import FEATURE
from tldw_chatbook.Sync_Interop.personal_collection_control import _selection_key
from tldw_chatbook.Sync_Interop.reading_contract import FEATURE as BOOKMARKS
from tldw_chatbook.Sync_Interop.reading_control import (
    ReadingSyncControl,
    ReadingUnavailable,
    reading_run_lock,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def enroll(lib, *, native=True):
    c = lib.control
    parent = c.capture_personal_collections().enrollment
    selection = dict(
        source=parent.source,
        user="owner",
        dataset="library",
        owner_epoch=str(uuid4()),
        enrollment=parent.enrollment,
        device=parent.device,
        revision=parent.revision,
    )
    owner = PersonalCollections(lib.app.collections_capture_repository).for_sync(
        c.home_binding(parent, selection), _selection_key(selection), lambda: None
    )
    if native:
        owner.select()
    assert lib.app.sync_state_repository.select_library_product(
        feature=FEATURE,
        **parent.scope,
        device_id=parent.device,
        dataset_id=parent.enrollment,
        enrollment_revision=parent.revision,
        selection=selection,
        authorize=lambda: None,
    )
    return owner


def toggle(c):
    return c.configure_automatic_collections(c.capture_automatic_collections())


async def test_requires_both_selections_and_revokes_offline_without_disabling_manual(
    library,
):
    c = library.control
    with pytest.raises(ReadingUnavailable, match="personal collections"):
        toggle(c)
    owner = enroll(library, native=False)
    with pytest.raises(ReadingUnavailable):
        toggle(c)
    owner.select()
    assert await c.poll_automatic_collections() is None
    toggle(c)
    assert len(library.read()["automatic_personal_collections"]) == 64
    assert not library.attempts
    c = library.app.reading_bookmark_sync = ReadingSyncControl(library.app)
    result = await c.poll_automatic_collections()
    assert "retry" in result and "private" not in result
    assert not c.capture().selected
    library.runtime.server_reachability = "unreachable"
    assert await c.poll_automatic_collections() is None
    toggle(c)
    assert "automatic_personal_collections" not in library.read()
    with pytest.raises(ReadingUnavailable):
        toggle(c)
    library.runtime.server_reachability = "reachable"
    assert await c.poll_automatic_collections() is None
    assert c.capture_personal_collections().selected and owner.selected()
    assert library.attempts == [FEATURE]


async def test_grants_and_status_are_separate_but_manual_lock_is_shared(library):
    c = library.control
    library.enroll()
    c.configure_automatic_reading(c.capture_automatic_reading())
    grant = library.read()["automatic_reading"]
    enroll(library)
    assert await c.poll_automatic_collections() is None
    toggle(c)
    with reading_run_lock(library.app.collections_capture_repository.db.db_path):
        await c.poll_automatic_collections()
    assert not library.attempts
    await c.poll_automatic_collections()
    status = c.last_automatic_collections
    await c.poll_automatic_reading()
    assert c.last_automatic_collections == status
    assert c.last_automatic_reading[0] == grant != status[0]
    toggle(c)
    assert library.read()["automatic_reading"] == grant
    assert library.attempts == [FEATURE, BOOKMARKS]


async def test_stale_confirmation_wrong_credential_recovery_and_native_revocation(
    library, monkeypatch
):
    c = library.control
    enroll(library)
    stale = c.capture_automatic_collections()
    toggle(c)
    with pytest.raises(ReadingUnavailable):
        c.configure_automatic_collections(stale)
    for obj, name, value in (
        (library.context, "auth_token", "different"),
        (library.runtime, "active_source", "local"),
        (activation, "replacement_data_identity", lambda: "restored"),
        (
            library.app.workspace_registry_service,
            "get_active_workspace",
            lambda: SimpleNamespace(workspace_id="other"),
        ),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, value)
            assert await c.poll_automatic_collections() is None
    with library.app.collections_capture_repository.db.transaction() as conn:
        conn.execute("DELETE FROM personal_collection_selections")
    assert await c.poll_automatic_collections() is None
    assert not library.attempts
    toggle(c)
    assert "automatic_personal_collections" not in library.read()


async def test_settings_requires_confirmation_and_shows_only_the_matching_result(
    library,
):
    from tldw_chatbook.UI.Settings_Modules.reading_sync import (
        open_reading_dialog,
        run_reading_action,
    )

    enroll(library)
    dialogs, requests, notices = [], [], []
    screen = SimpleNamespace(
        app_instance=library.app,
        is_mounted=True,
        _run_reading_bookmarks=requests.append,
        app=SimpleNamespace(
            push_screen=dialogs.append,
            notify=lambda text, **kwargs: notices.append(text),
        ),
    )
    await open_reading_dialog(screen, "automatic-personal-collections")
    assert dialogs, notices
    dialog = dialogs.pop()
    assert dialog.confirm_label == "Start"
    for label in ("member", "order", "archive", "legacy", "every minute"):
        assert label in dialog.message
    assert not requests and "automatic_personal_collections" not in library.read()
    await dialog.confirm_callback()
    await run_reading_action(screen, requests.pop())
    result = await library.control.poll_automatic_collections()
    await open_reading_dialog(screen, "automatic-personal-collections")
    stop = dialogs.pop()
    assert result in stop.message and stop.confirm_label == "Stop"
    await stop.confirm_callback()
    await run_reading_action(screen, requests.pop())
    assert library.control.last_automatic_collections is None
    assert "automatic_personal_collections" not in library.read()
