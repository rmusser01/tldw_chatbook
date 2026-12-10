"""Drive Notes-only sync through mounted Settings, Library, and the companion Notes API.

Select the companion checkout and its interpreter with TLDW_SYNC_SERVER_ROOT
and TLDW_SYNC_SERVER_PYTHON. Concurrent pytest processes can use separate
private TMPDIRs for their collection-time Chatbook profiles.
"""

from contextlib import asynccontextmanager, closing
from functools import partial
import sqlite3
from threading import Lock

import pytest
from textual.widgets import Button, Input, TextArea

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_client as companion_client,
)
from Tests.UI.app_factory import _build_test_app, set_runtime_source_state
from Tests.UI.library_quit_guard_support import _new_blank_note, _open_note, _until
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _seed_conversations,
    _wait_for_library_shell,
    _wait_for_selector,
)
from Tests.UI.test_library_notes_w4_editor import _confirm_delete_of_the_open_note
from Tests.UI.test_settings_configuration_hub import (
    StyledSettingsDestinationHarness,
    _click_scrolled_settings_button,
)
from tldw_chatbook import config
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.app import _build_notes_scope_service
from tldw_chatbook.runtime_policy import server_context
from tldw_chatbook.runtime_policy.server_credentials import (
    InMemoryServerCredentialStore,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.tldw_api import TLDWAPIClient
from tldw_chatbook.tldw_api.exceptions import APIConnectionError


pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
]
COMPANION_URL = "https://companion.test"
SIZE = (180, 56)
FROM_A = ("Café 筆記", "# From Chatbook A\n\n  [Résumé](https://example.test/)  \n")
FROM_SERVER = ("Server 筆記", "\t> An exact server edit & <x>\n\n")
SERVER_ONLY = ("Server original", "An independent server creation\n")
FROM_B = ("B edited the server Note", "\tB's independent edit\n\n")
NEW_FROM_B = ("Created after enabling Notes sync", "A saved Library draft\n")
AFTER_PURGE = (
    "A fresh Note after deletion",
    "# New work\n\nA later revision still arrives.\n",
)


@pytest.fixture
def home(companion_client, monkeypatch):
    """Route mounted Settings and Library clients to the same paired home."""
    client = companion_client
    history = []
    response_lock = Lock()
    wire = client.request_wire

    def exchange(command):
        with response_lock:
            response = wire({**command, "with_chat": True})
            if "url" in command:
                history.append((command, response["status"]))
            return response

    monkeypatch.setattr(client, "request_wire", exchange)
    monkeypatch.setattr(
        server_context, "build_runtime_api_client", lambda **kwargs: client
    )

    # Other Library cards can query the selected server when the connected
    # Trash opens. Their SDK clients use this same isolated HTTP transport.
    async def route_to_companion(_sdk, method, endpoint, **kwargs):
        return await client._request(method, endpoint, **kwargs)

    monkeypatch.setattr(TLDWAPIClient, "_request", route_to_companion)
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    return client, history


class Device:
    """An independent Chatbook runtime with a file-backed Notes owner and enrollment."""

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(exist_ok=True)
        self.app = app = _build_test_app(user_data_dir=directory)
        _seed_conversations(app, [])
        self.db = app.chachanotes_db = CharactersRAGDB(
            directory / "notes.sqlite3", client_id=directory.name
        )
        app.notes_service = NotesInteropService(
            base_db_directory=directory,
            api_client_id=directory.name,
            global_db_to_use=self.db,
        )
        app.notes_scope_service = _build_notes_scope_service(
            chachanotes_db=self.db,
            local_notes_service=app.notes_service,
            server_service=app.server_notes_workspace_service,
            policy_enforcer=app.service_policy_enforcer,
            sync_scope_service=app.sync_scope_service,
        )
        app.server_credential_store = InMemoryServerCredentialStore()
        app.unified_mcp_target_store.save_targets(
            [
                ConfiguredServerTarget(
                    server_id=COMPANION_URL,
                    label="Paired Notes",
                    base_url=COMPANION_URL,
                    auth_mode="bearer",
                    is_default=True,
                    authority_scope_id="123e4567-e89b-42d3-a456-426614174000",
                )
            ]
        )
        app.server_context_provider.store_static_server_credential(
            COMPANION_URL, "disposable-notes-account"
        )
        set_runtime_source_state(
            app,
            RuntimeSourceState(
                active_source="server",
                active_server_id=COMPANION_URL,
                server_configured=True,
            ),
        )
        self.scope = SettingsScreen(app)._active_sync_scope()
        assert (
            self.scope["authenticated_principal_id"]
            and app.sync_state_repository.is_durable
        )

    async def enroll(self):
        return await self.app.sync_scope_service.prepare_sync_v2_profile_mode(
            **self.scope,
            profile_mode="local_first_sync",
            display_name=self.directory.name,
            domains=["notes.note", "chat.conversation", "chat.message"],
            encryption_policy="server_trusted_v1",
            enrollment_only=True,
        )

    @asynccontextmanager
    async def screen(self, route, *, connected=False):
        set_runtime_source_state(
            self.app,
            RuntimeSourceState(
                active_source="server" if route == "settings" or connected else "local",
                active_server_id=COMPANION_URL,
                server_configured=True,
            ),
        )
        host = (
            StyledSettingsDestinationHarness(self.app, "settings")
            if route == "settings"
            else LibraryProductionCSSHarness(self.app, screen=LibraryScreen(self.app))
        )
        self.app.notify = host.notify
        with pytest.MonkeyPatch.context() as paths:
            paths.setattr(
                config,
                "get_chachanotes_db_path",
                lambda **kwargs: self.directory / "notes.sqlite3",
            )
            paths.setattr(
                config,
                "get_notes_sync_state_db_path",
                lambda: self.directory / "file-sync.db",
            )
            async with host.run_test(size=SIZE) as pilot:
                if route == "settings":
                    await host.workers.wait_for_complete()
                    await pilot.pause()
                else:
                    await _wait_for_library_shell(host.screen, pilot)
                yield host.screen, pilot
        set_runtime_source_state(
            self.app,
            RuntimeSourceState(
                active_source="server",
                active_server_id=COMPANION_URL,
                server_configured=True,
            ),
        )

    async def close(self):
        owner = self.app._notes_sync_runtime_owner
        if owner is not None:
            await owner.shutdown()
        self.db.close_connection()
        self.app.sync_state_repository.close()
        if self.app._instance_lock_status.handle:
            self.app._instance_lock_status.handle.close()


async def _confirm_action(screen, pilot, selector):
    button = await _click_scrolled_settings_button(screen, pilot, selector)
    assert not button.disabled, screen.manual_sync_rows
    await _until(
        pilot,
        lambda: (
            isinstance(pilot.app.screen, ConfirmationDialog)
            and pilot.app.screen.query("#confirm-button")
            and pilot.app.screen.query_one("#confirm-button").region.area > 0
        ),
        "a painted confirmation",
    )
    message = pilot.app.screen.message
    assert "notes" in message.lower() and "notes/chat" not in message.lower(), message
    assert await pilot.click("#confirm-button")
    await _until(pilot, lambda: pilot.app.screen is screen, "confirmed Settings action")
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    return dict(screen.manual_sync_rows)


async def _enable(device, history):
    async with device.screen("settings") as (screen, pilot):
        selector = "#settings-manual-sync-enable-notes"
        assert screen.query(selector), (
            "Enrolled devices need an explicit Enable Notes sync action"
        )
        before = len(history)
        await _click_scrolled_settings_button(
            screen, pilot, "#settings-manual-sync-preview"
        )
        await pilot.app.workers.wait_for_complete()
        assert len(history) == before
        preview = dict(screen.manual_sync_rows)
        local_count = device.db.count_notes()
        count_label = "Note" if local_count == 1 else "Notes"
        assert f"{local_count} local {count_label}" in preview["Manual sync preview"], (
            preview
        )
        assert "0 in Trash" in preview["Manual sync preview"]
        assert "chat" not in preview["Pending outgoing"].lower()
        assert screen.query_one("#settings-manual-sync-run", Button).disabled
        await _confirm_action(screen, pilot, selector)
        assert not screen.query_one("#settings-manual-sync-run", Button).disabled, (
            screen.manual_sync_rows
        )
        assert all(
            "push" not in request["url"] and "pull" not in request["url"]
            for request, _ in history[before:]
        )


async def _run(device, *, expect_success=True):
    async with device.screen("settings") as (screen, pilot):
        rows = await _confirm_action(screen, pilot, "#settings-manual-sync-run")
        if expect_success:
            assert rows["Manual sync status"] == "success", rows
        return rows


async def _write_in_library(device, content, existing=None):
    async with device.screen("library") as (screen, pilot):
        if existing is None:
            await _new_blank_note(screen, pilot)
        else:
            await _open_note(screen, pilot, existing[0], existing[1])
        note_id = screen._library_note_session.snapshot.note_id
        screen.query_one("#library-note-title", Input).value = content[0]
        screen.query_one("#library-note-body", TextArea).load_text(content[1])
        await pilot.pause()
        screen.query_one("#library-note-save", Button).press()
        await _until(
            pilot,
            lambda: _note_content(device.db.get_note_by_id(note_id)) == content,
            "ordinary Library save to commit the exact title and Markdown",
        )
        return note_id


def _note_content(row):
    return row["title"], row["content"]


async def _read_in_library(device, note_id, content):
    async with device.screen("library") as (screen, pilot):
        body = await _open_note(screen, pilot, content[0], note_id)
        assert (
            screen.query_one("#library-note-title", Input).value,
            body.text,
        ) == content


async def _trash_action(device, title, *, purge=False):
    async with device.screen("library", connected=purge) as (screen, pilot):
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-trash-open")
        await pilot.click("#library-notes-trash-open")
        row = await _wait_for_selector(
            screen,
            pilot,
            ".library-notes-trash-delete" if purge else ".library-notes-trash-restore",
        )
        assert row.note_title == title
        await pilot.app.workers.wait_for_complete()
        action = (
            "library_notes_trash_delete" if purge else "library_notes_trash_restore"
        )
        await _until(
            pilot,
            lambda: (
                screen.check_action(action, ())
                and any(
                    current is screen.focused
                    and current.note_title == title
                    and not current.disabled
                    for current in screen.query(f"#{row.id}")
                )
            ),
            "the visible Trash row to have focus and its keyboard action enabled",
        )
        await pilot.press("x" if purge else "r")
        if purge:
            await _until(
                pilot,
                lambda: (
                    isinstance(pilot.app.screen, ConfirmationDialog)
                    and pilot.app.screen.query("#confirm-button")
                    and pilot.app.screen.query_one("#confirm-button").region.area > 0
                ),
                "Library cross-device deletion confirmation",
            )
            assert "account 101" in pilot.app.screen.message, pilot.app.screen.message
            assert await pilot.click("#confirm-button")
        await _until(
            pilot,
            lambda: (
                not screen._notes_state.mutation_in_flight
                and not screen.query(f"#{row.id}")
                and device.db.list_deleted_notes()["total"] == 0
            ),
            "the committed row to leave Library Trash",
        )


def _queue_unrelated_chat(device, profile):
    state = device.app.sync_state_repository
    dataset = profile["dataset_id"]
    envelope = SyncEnvelopeBuilder(
        dataset_id=dataset,
        device_id=profile["device_id"],
        dataset_key=b"T" * 32,
    ).build_chat_message(
        conversation_id="private-chat",
        message_id="pending",
        role="user",
        content="Chat must stay on the device",
    )
    state.enqueue_sync_v2_outbox_envelope(
        **device.scope, dataset_id=dataset, envelope=envelope
    )
    return state.list_sync_v2_outbox_entries(**device.scope, dataset_id=dataset)


@pytest.mark.timeout(480)
async def test_settings_exchanges_database_notes_between_two_libraries_and_the_server(
    home,
    tmp_path,
    tmp_path_factory,
    monkeypatch,
):
    client, history = home

    def native(method, suffix="", status=200, **kwargs):
        return client.request_server(
            {"method": method, "url": "/api/v1/notes/" + suffix, **kwargs},
            expected_status=status,
        )

    a = Device(tmp_path / "chatbook-a")
    b = Device(tmp_path / "chatbook-b")
    try:
        local = await _write_in_library(a, FROM_A)
        first = await a.enroll()
        second = await b.enroll()
        assert first["dataset_id"] == second["dataset_id"]
        assert first["device_id"] != second["device_id"]
        assert (
            set(first["domains"])
            == set(second["domains"])
            == {
                "notes.note",
                "chat.conversation",
                "chat.message",
            }
        )
        client.request_server(
            {
                "provision_purge": {
                    "dataset_id": first["dataset_id"],
                    "external_dir": str(
                        tmp_path_factory.mktemp("qualified-notes-ledger")
                    ),
                }
            }
        )
        remote = native(
            "POST",
            status=201,
            json={"title": SERVER_ONLY[0], "content": SERVER_ONLY[1]},
        )["id"]
        pending = _queue_unrelated_chat(a, first)
        assert len(pending) == 1 and pending[0]["status"] == "pending"
        await _enable(a, history)
        await _enable(b, history)
        starts = len(history)

        # Lose a successful home reply after its product write. The next Settings
        # run has to recover the exact original request from disk.
        pushes = []
        request = client._request

        async def lose_first_ack(method, endpoint, **kwargs):
            response = await request(method, endpoint, **kwargs)
            if endpoint.endswith("/push") and kwargs["json_data"]["envelopes"]:
                pushes.append(kwargs["json_data"]["envelopes"])
                if len(pushes) == 1:
                    raise APIConnectionError("Disposable network interruption")
            return response

        monkeypatch.setattr(client, "_request", lose_first_ack)
        result = await _run(a, expect_success=False)
        assert len(pushes) == 1, result
        assert _note_content(native("GET", local)) == FROM_A
        # The initial server page was already applied before the interrupted local publish.
        assert _note_content(a.db.get_note_by_id(remote)) == SERVER_ONLY
        await a.close()
        a = Device(tmp_path / "chatbook-a")
        result = await _run(a)
        assert pushes[0] == pushes[1], result
        assert native("GET", local)["version"] == 1
        await _run(b)
        await _read_in_library(b, local, FROM_A)
        await _read_in_library(a, remote, SERVER_ONLY)
        await _read_in_library(b, remote, SERVER_ONLY)
        await _write_in_library(b, FROM_B, (SERVER_ONLY[0], remote))
        created_on_b = await _write_in_library(b, NEW_FROM_B)
        await _run(b)
        assert _note_content(native("GET", remote)) == FROM_B
        assert _note_content(native("GET", created_on_b)) == NEW_FROM_B
        await _run(a)
        await _read_in_library(a, remote, FROM_B)
        await _read_in_library(a, created_on_b, NEW_FROM_B)

        # Update the same row with the native server editor's optimistic version.
        version = native("GET", local)["version"]
        edit = native(
            "PUT",
            local,
            headers={"expected-version": str(version)},
            json={"title": FROM_SERVER[0], "content": FROM_SERVER[1]},
        )
        assert _note_content(edit) == FROM_SERVER
        for device in (a, b):
            await _run(device)
            await _read_in_library(device, local, FROM_SERVER)

        async with a.screen("library") as (screen, pilot):
            await _open_note(screen, pilot, FROM_SERVER[0], local)
            await _confirm_delete_of_the_open_note(screen, pilot)
        await _run(a)
        assert [row["id"] for row in native("GET", "trash")["items"]] == [local]
        await _run(b)
        await _trash_action(b, FROM_SERVER[0])
        await _run(b)
        assert _note_content(native("GET", local)) == FROM_SERVER
        await _run(a)
        await _read_in_library(a, local, FROM_SERVER)

        version = native("GET", local)["version"]
        native("DELETE", local, status=204, headers={"expected-version": str(version)})
        await _run(a)
        await _run(b)
        trashed = native("GET", "trash")["items"]
        assert [row["id"] for row in trashed] == [local]
        restored = native(
            "POST",
            f"{local}/restore",
            params={"expected_version": trashed[0]["version"]},
        )
        assert _note_content(restored) == FROM_SERVER
        for device in (a, b):
            await _run(device)
            await _read_in_library(device, local, FROM_SERVER)
        native(
            "DELETE",
            local,
            status=204,
            headers={"expected-version": str(restored["version"])},
        )
        await _run(a)
        await _run(b)
        await _trash_action(a, FROM_SERVER[0], purge=True)
        await _run(b)
        async with a.screen("library", connected=True) as (screen, pilot):
            screen.query_one("#library-row-browse-notes", Button).press()
            await _wait_for_selector(screen, pilot, "#library-notes-trash-open")
            await pilot.click("#library-notes-trash-open")
            await _until(
                pilot,
                lambda: any(
                    "2 of 2 devices verified" in str(receipt.content)
                    for receipt in screen.query("#library-notes-deletion-status")
                ),
                "the Library receipt to verify both devices",
            )
            outcome = await a.app.server_sync_service.latest_library_note_purge(a.db)
        assert {
            peer["device_id"]: peer["state"] for peer in outcome["status"]["peers"]
        } == {
            first["device_id"]: "owner_applied",
            second["device_id"]: "owner_applied",
        }
        assert not native("GET", "trash")["items"]
        native("GET", local, status=404)
        for device in (a, b):
            assert device.db.get_note_by_id(local) is None
            assert not device.db.list_deleted_notes()["items"]
            await _read_in_library(device, remote, FROM_B)
        fresh = await _write_in_library(a, AFTER_PURGE)
        await _run(a)
        assert _note_content(native("GET", fresh)) == AFTER_PURGE
        await _run(b)
        await _read_in_library(b, fresh, AFTER_PURGE)
        assert (
            a.app.sync_state_repository.list_sync_v2_outbox_entries(
                **a.scope, dataset_id=first["dataset_id"]
            )
            == pending
        )
        for command, _ in history[starts:]:
            if command["url"].endswith("/push"):
                assert all(
                    e["domain"] == "notes.note" for e in command["json"]["envelopes"]
                )
            if command["url"].endswith("/pull"):
                assert command["params"]["domain"] == ["notes.note"]
        diagnostics = (client.storage / "companion.log").read_text()
        for title, content in (
            FROM_A,
            FROM_SERVER,
            SERVER_ONLY,
            FROM_B,
            NEW_FROM_B,
            AFTER_PURGE,
        ):
            assert title not in diagnostics
            assert all(
                line.strip() not in diagnostics
                for line in content.splitlines()
                if line.strip()
            )
    finally:
        await a.close()
        await b.close()


async def test_settings_resumes_the_next_server_page_after_restart_and_stops_on_revocation(
    home, tmp_path, tmp_path_factory, monkeypatch
):
    client, history = home
    expected = {}
    for i in range(51):
        title, content = f"Historical Note {i}", f"Retained server body {i}\n"
        note = client.request_server(
            {"seed_pre_enrollment_note": {"title": title, "content": content}}
        )
        expected[note["note_id"]] = (title, content)

    source = tmp_path / "paged-reader"
    device = Device(source)
    try:
        profile = await device.enroll()
        client.request_server(
            {
                "provision_purge": {
                    "dataset_id": profile["dataset_id"],
                    "external_dir": str(tmp_path_factory.mktemp("paged-ledger")),
                }
            }
        )
        await _enable(device, history)
        pulls = []
        request = client._request

        async def interrupt_second_page(method, endpoint, **kwargs):
            if endpoint.endswith("/pull"):
                pulls.append(kwargs["params"]["cursor"])
                if len(pulls) == 2:
                    raise APIConnectionError("Offline before the second page")
            return await request(method, endpoint, **kwargs)

        monkeypatch.setattr(client, "_request", interrupt_second_page)
        result = await _run(device, expect_success=False)
        completed = {
            row["id"]: _note_content(row) for row in device.db.list_notes(limit=100)
        }
        assert 0 < len(completed) < len(expected), result
        assert len(pulls) == 2 and all(
            expected[key] == value for key, value in completed.items()
        )
        await device.close()
        device = Device(source)
        await _run(device)
        assert pulls[2] == pulls[1]
        assert {
            row["id"]: _note_content(row) for row in device.db.list_notes(limit=100)
        } == expected

        before = device.db.list_notes(limit=100)
        cursor = (
            device.db.get_connection()
            .execute("SELECT remote_cursor FROM note_sync_first_links")
            .fetchone()[0]
        )
        assert cursor == 51
        client.request_server(
            {
                "method": "POST",
                "url": f"/api/v1/sync/devices/{profile['device_id']}/revoke",
                "json": {},
            }
        )
        result = await _run(device, expect_success=False)
        assert "revok" in result["Manual sync result"].lower(), result
        assert device.db.list_notes(limit=100) == before
        assert (
            device.db.get_connection()
            .execute("SELECT remote_cursor FROM note_sync_first_links")
            .fetchone()[0]
            == cursor
        )
    finally:
        await device.close()


async def test_settings_retains_a_note_the_home_refuses_and_blocks_a_replaced_library(
    home, tmp_path, tmp_path_factory
):
    client, history = home
    device = Device(tmp_path / "retained-note")
    try:
        # The companion advertises and enforces a 256 KiB per-envelope limit.
        content = "Synthetic oversized paragraph.\n" * 10_000
        note_id = device.db.add_note("Oversized Note", content)
        profile = await device.enroll()
        async with device.screen("settings") as (screen, pilot):
            rows = await _confirm_action(
                screen, pilot, "#settings-manual-sync-enable-notes"
            )
            assert rows["Manual sync status"] == "blocked"
            assert "deletion ledger" in rows["Manual sync preview"].lower(), rows
        assert device.db.get_note_by_id(note_id)["content"] == content
        client.request_server(
            {
                "provision_purge": {
                    "dataset_id": profile["dataset_id"],
                    "external_dir": str(tmp_path_factory.mktemp("quota-ledger")),
                }
            }
        )
        await _enable(device, history)
        rows = await _run(device, expect_success=False)
        assert (
            rows["Manual sync status"] == "blocked"
            and "quota" in rows["Manual sync result"].lower()
        ), rows
        assert device.db.get_note_by_id(note_id)["content"] == content
        assert (
            client.request_server({"method": "GET", "url": "/api/v1/notes/"})["items"]
            == []
        )
        checkpoint = "SELECT remote_cursor FROM note_sync_first_links"
        assert device.db.get_connection().execute(checkpoint).fetchone()[0] == 0

        # Preserve the bytes but change the physical SQLite source under the enrollment.
        replacement = device.directory / "restored.sqlite3"
        with closing(sqlite3.connect(replacement)) as other:
            device.db.get_connection().backup(other)
        device.db.close_connection()
        replacement.replace(device.directory / "notes.sqlite3")
        async with device.screen("settings") as (screen, pilot):
            before = len(history)
            await _click_scrolled_settings_button(
                screen, pilot, "#settings-manual-sync-preview"
            )
            await pilot.app.workers.wait_for_complete()
            rows = dict(screen.manual_sync_rows)
            assert rows["Manual sync status"] == "blocked"
            assert "changed" in rows["Manual sync preview"].lower(), rows
            assert screen.query_one("#settings-manual-sync-run", Button).disabled
            assert len(history) == before
        assert device.db.get_connection().execute(checkpoint).fetchone()[0] == 0
        with pytest.raises(
            CharactersRAGDBError, match="deletion ledger reconciliation"
        ):
            device.db.get_note_by_id(note_id)
        with closing(sqlite3.connect(device.directory / "notes.sqlite3")) as retained:
            assert retained.execute(
                "SELECT content FROM notes WHERE id=?", (note_id,)
            ).fetchone() == (content,)
    finally:
        await device.close()
