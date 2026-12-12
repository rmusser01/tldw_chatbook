"""Automatic Reading List consent, runtime fencing and retry behavior."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tldw_chatbook.Backup_Recovery import activation
from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import ProducerLifetime
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Sync_Interop.reading_control import (
    ReadingAction,
    ReadingContentAction,
    ReadingSyncControl,
    ReadingUnavailable,
    reading_run_lock,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)


@pytest.fixture
def library(tmp_path, monkeypatch):
    context = SimpleNamespace(
        active_server_id="home",
        base_url="https://example.org",
        auth_method="api_key",
        auth_token="synthetic-only",
        credential_source="test",
        target=SimpleNamespace(authority_scope_id=str(uuid4())),
    )
    runtime = SimpleNamespace(
        active_source="server",
        active_server_id="home",
        server_reachability="reachable",
        server_auth_state="authenticated",
    )
    db = LibraryCollectionsDB(tmp_path / "reading.db")
    state = SyncStateRepository(tmp_path / "state.db")
    repo = CollectionsCaptureRepository(db, authority_key="local:desktop")
    app = SimpleNamespace(
        sync_state_repository=state,
        collections_capture_repository=repo,
        workspace_registry_service=SimpleNamespace(get_active_workspace=lambda: None),
        runtime_policy=SimpleNamespace(snapshot=lambda: (runtime, 1)),
        server_context_provider=SimpleNamespace(get_active_context=lambda: context),
        manual_sync_control_service=SimpleNamespace(
            _producer_lifetime=ProducerLifetime()
        ),
        server_sync_service=SimpleNamespace(_enforce=lambda _: None),
    )
    control = app.reading_bookmark_sync = ReadingSyncControl(app)
    monkeypatch.setattr(activation, "replacement_data_identity", lambda: None)
    scope = dict(
        server_profile_id="home",
        authenticated_principal_id=event_principal_id_from_active_context(context),
        workspace_scope=None,
    )
    state.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first_sync",
        dataset_id="ds",
        device_id="device",
        dry_run_metadata={
            "enrollment_only": True,
            "encryption_policy": "server_trusted_v1",
        },
        dataset_cursors={"ds": 5},
    )
    initial = control.capture()
    selection = dict(
        source=initial.source,
        user="1",
        dataset="personal",
        owner_epoch=str(uuid4()),
        enrollment="ds",
        device="device",
        revision=initial.revision,
    )
    owner = control._bookmark_owner(initial, selection, lambda: None)
    owner.bind()
    assert state.select_reading_bookmarks(
        **scope,
        dataset_id="ds",
        device_id="device",
        enrollment_revision=initial.revision,
        selection=selection,
        authorize=lambda: None,
    )
    content = control._content_owner(control.capture(), owner)
    try:
        yield control, content, runtime, context
    finally:
        db.close()
        state.close()


@pytest.mark.asyncio
async def test_confirmation_identifies_the_scope_and_does_not_enable_on_open(library):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure
    from tldw_chatbook.UI.Settings_Modules.reading_sync import open_reading_dialog

    control, content, _, _ = library
    dialogs, runs = [], []
    screen = SimpleNamespace(
        app=SimpleNamespace(push_screen=dialogs.append),
        is_mounted=True,
        app_instance=control.app,
        _run_reading_bookmarks=runs.append,
    )
    await open_reading_dialog(screen, "automatic")
    start = dialogs.pop()
    assert start.title == "Start automatic Reading List sync"
    assert "bookmarks only" in start.message and "kept files" not in start.message
    assert not runs and capture(control).grant is None
    await start.confirm_callback()
    configure(control, runs.pop())
    content.enable()
    await open_reading_dialog(screen, "automatic")
    stop = dialogs.pop()
    assert stop.title == "Stop automatic Reading List sync"
    assert "bookmarks only" in stop.message and "start again" in stop.message
    assert not runs and capture(control).grant
    await stop.confirm_callback()
    configure(control, runs.pop())
    await open_reading_dialog(screen, "automatic")
    full = dialogs.pop()
    for text in ("annotations", "saved searches", "kept files", "Note bodies"):
        assert text in full.message
    assert not runs and capture(control).grant is None


def test_explicit_approval_restart_and_bookmark_only_upgrade(library, monkeypatch):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure, poll

    control, content, _, _ = library
    run = AsyncMock(return_value="Sent 1, received 2.")
    monkeypatch.setattr(control, "perform", run)
    assert poll(control) is None
    before = capture(control)
    assert before.grant is None and not before.content
    configure(control, before)
    run.assert_not_called()
    with pytest.raises(ReadingUnavailable):
        configure(control, before)
    profile = control.app.sync_state_repository.get_sync_v2_profile_state(
        **before.bookmarks.scope
    )
    assert profile["updated_at"] == before.bookmarks.revision
    assert profile["dataset_cursors"] == {"ds": 5}
    assert "synthetic-only" not in str(profile)
    content.enable()
    restarted = ReadingSyncControl(control.app)
    control.app.reading_bookmark_sync = restarted
    monkeypatch.setattr(restarted, "perform", run)
    assert poll(restarted) == "Sent 1, received 2."
    assert isinstance(run.await_args.args[0], ReadingAction)
    configure(restarted, capture(restarted))
    assert poll(restarted) is None
    configure(restarted, capture(restarted))
    poll(restarted)
    assert isinstance(run.await_args.args[0], ReadingContentAction)
    assert run.await_args.args[0].selected and not run.await_args.args[0].review


@pytest.mark.asyncio
async def test_bookmark_only_dispatch_cannot_substitute_a_content_run(
    library, monkeypatch
):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure
    from tldw_chatbook.runtime_policy import bootstrap

    control, content, _, _ = library
    configure(control, capture(control))
    content.enable()
    grant = capture(control).grant
    assert grant
    monkeypatch.setattr(
        bootstrap,
        "build_runtime_api_client",
        lambda **kw: pytest.fail("unauthorized content transfer"),
    )
    with pytest.raises(ReadingUnavailable):
        await control.perform(control.capture_content(), automatic_grant=grant)


def test_changed_consent_or_session_cannot_expand_a_dialog(library):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure

    control, content, _, context = library
    old = capture(control)
    content.enable()
    with pytest.raises(ReadingUnavailable):
        configure(control, old)
    full = capture(control)
    context.auth_token = "another-session"
    with pytest.raises(ReadingUnavailable):
        configure(control, full)


@pytest.mark.parametrize(
    "change", ["local", "account", "workspace", "store", "restore", "policy"]
)
def test_disallowed_owners_never_open_transport(library, change, monkeypatch):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure, poll
    from tldw_chatbook.runtime_policy import bootstrap

    control, content, runtime, context = library
    content.enable()
    configure(control, capture(control))

    def forbidden(**kw):
        pytest.fail("transport opened despite changed authority")

    monkeypatch.setattr(bootstrap, "build_runtime_api_client", forbidden)
    if change == "local":
        runtime.active_source = "local"
    elif change == "account":
        context.active_server_id = "other"
    elif change == "workspace":
        control.app.workspace_registry_service.get_active_workspace = lambda: (
            SimpleNamespace(workspace_id="elsewhere")
        )
    elif change == "restore":
        monkeypatch.setattr(activation, "replacement_data_identity", lambda: "restored")
    elif change == "policy":
        control.app.server_sync_service._enforce = lambda _: (_ for _ in ()).throw(
            PermissionError("private failure")
        )
    else:
        control.app.collections_capture_repository.authority_key = "unrelated"
    assert poll(control) is None or "private failure" not in str(
        control.automatic_reading_last
    )


def test_no_grant_avoids_credentials_and_busy_owner_never_contacts_home(
    library, monkeypatch
):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure, poll
    from tldw_chatbook.runtime_policy import bootstrap

    control, _, _, _ = library
    app = control.app
    with monkeypatch.context() as patch:
        patch.setattr(
            app.server_context_provider,
            "get_active_context",
            lambda: pytest.fail("credential lookup"),
        )
        assert poll(control) is None
    configure(control, capture(control))
    monkeypatch.setattr(
        bootstrap,
        "build_runtime_api_client",
        lambda **kw: pytest.fail("another run owns library"),
    )
    with reading_run_lock(app.collections_capture_repository.db.db_path):
        poll(control)
    run = AsyncMock(side_effect=[OSError("private detail"), "Sent 1, received 1."])
    monkeypatch.setattr(control, "perform", run)
    assert "private detail" not in poll(control)
    assert "Sent 1" in poll(control)
    configure(control, capture(control))
    assert poll(control) is None


def test_stop_during_preview_fences_dispatch_before_home_access(library, monkeypatch):
    from tldw_chatbook.Sync_Interop.automatic_reading import capture, configure, poll
    from tldw_chatbook.runtime_policy import bootstrap

    control, _, _, _ = library
    configure(control, capture(control))
    stop = capture(control)
    original = control.perform

    async def revoked(*args, **kwargs):
        configure(control, stop)
        return await original(*args, **kwargs)

    monkeypatch.setattr(control, "perform", revoked)
    monkeypatch.setattr(
        bootstrap,
        "build_runtime_api_client",
        lambda **kw: pytest.fail("revoked transfer"),
    )
    poll(control)
    assert capture(control).grant is None
