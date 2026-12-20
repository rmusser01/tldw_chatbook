"""Exchange originals through installed server routes and mounted Settings on a private home."""

import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess  # nosec B404
import time
from uuid import uuid4
import wave

import httpx
import pytest
from textual.widgets import Button

from Tests.Sync_Interop import test_settings_database_notes_companion as devices
from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_installation,
    server_environment,
)
from Tests.Sync_Interop.test_settings_chat_companion import _open
from Tests.UI.library_quit_guard_support import _until
from Tests.UI.test_settings_configuration_hub import _click_scrolled_settings_button
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = [
    pytest.mark.integration,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
]


@pytest.fixture
def binary_home(tmp_path, monkeypatch):
    """Start the paired checkout using its own interpreter, databases and blob store."""
    c = companion_installation(tmp_path)
    env = server_environment(c)
    env.pop("TLDW_TEST_MODE", None)
    env.update(
        HOME=str(c.storage),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
        SYNC_V2_ENABLE_BLOB_TRANSFER="true",
        SYNC_V2_MAX_CHUNK_BYTES="65536",
        SYNC_V2_BLOB_STORE_PATH=str(c.storage / "blobs"),
        SYNC_V2_AT_REST_ENCRYPTION_MODE="managed_storage",
        SYNC_V2_SERVER_TRUSTED_ENABLED="true",
        SYNC_V2_PULL_TOKEN_SIGNING_SECRET=uuid4().hex,
        SYSTEM_LOG_FILE_ENABLED="false",
        HF_HUB_OFFLINE="1",
        XDG_STATE_HOME=str(c.storage / "state"),
    )
    key = env["SINGLE_USER_API_KEY"]
    with (c.storage / "binary-server.log").open("w+") as log:
        server = subprocess.Popen(  # nosec B603
            [
                str(c.python),
                "-B",
                str(Path(__file__).with_name("binary_companion_home.py").resolve()),
            ],
            cwd=c.storage,
            env=env,
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 100
            port = c.storage / "port"
            while time.monotonic() < deadline and server.poll() is None:
                if port.exists() and (number := port.read_text()):
                    url = f"http://127.0.0.1:{int(number)}"
                    try:
                        if httpx.get(
                            url + "/api/v1/sync/capabilities",
                            headers={"X-API-KEY": key},
                            timeout=2,
                        ).is_success:
                            break
                    except httpx.RequestError:
                        pass
                time.sleep(0.25)
            else:
                log.seek(0)
                pytest.fail("Binary companion did not start: " + log.read()[-3500:])
            monkeypatch.setattr(devices, "COMPANION_URL", url)
            with httpx.Client(
                base_url=url, headers={"X-API-KEY": key}, timeout=90
            ) as home:
                yield home, url, key
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)


def new_device(path, url, key):
    device = devices.Device(path)
    app = device.app
    app.unified_mcp_target_store.save_targets(
        [
            ConfiguredServerTarget(
                server_id=url,
                label="File test home",
                base_url=url,
                auth_mode="api_key",
                is_default=True,
                authority_scope_id="123e4567-e89b-42d3-a456-426614174000",
            )
        ]
    )
    app.server_context_provider.store_static_server_credential(url, key)
    device.scope = SettingsScreen(app)._active_sync_scope()
    app.media_db = MediaDatabase(str(path / "media.db"), client_id=path.name)
    return device


async def settings(device, selector, label, *, allow_hold=False):
    async with device.screen("settings") as (screen, pilot):
        button = screen.query_one(selector, Button)
        assert button.display and not button.disabled, dict(screen.manual_sync_rows)
        assert str(button.label) == label
        await _click_scrolled_settings_button(screen, pilot, selector)
        await _until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and pilot.app.screen.query("#confirm-button")
                and pilot.app.screen.query_one("#confirm-button").region.area > 0
            ),
            "file sync consent",
        )
        assert await pilot.click("#confirm-button")
        await _until(
            pilot, lambda: pilot.app.screen is screen, "accepted file sync action"
        )
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        rows = dict(screen.manual_sync_rows)
        assert rows.get("Manual sync status") != "failed", rows
        if not allow_hold:
            assert rows.get("Manual sync status") != "blocked", rows
        return rows


@pytest.mark.asyncio
@pytest.mark.timeout(360)
async def test_bookmarks_and_notes_keep_their_selections_on_one_home(
    binary_home, tmp_path, monkeypatch
):
    import asyncio
    from functools import partial

    from Tests.DB.fixtures.chachanotes_histories import NOTE, copy_history
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
    from tldw_chatbook.Library.collections_capture_models import CaptureSaveRequest
    from tldw_chatbook.Library.collections_capture_repository import (
        CollectionsCaptureRepository,
    )
    from tldw_chatbook.Sync_Interop import notes_purge_sync
    from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run

    home, url, key = binary_home
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    source = tmp_path / "combined"
    source.mkdir()
    copy_history(source / "notes.sqlite3", "dev", 92)
    device = new_device(source, url, key)
    collections = LibraryCollectionsDB(source / "bookmarks.db")
    repo = CollectionsCaptureRepository(collections, authority_key="local:combined")
    device.app.collections_capture_repository = repo
    screen = SettingsScreen(device.app)

    async def bookmarks():
        action = await asyncio.to_thread(_capture, screen)
        return await asyncio.to_thread(_run, screen, action)

    try:
        enrolled = await device.enroll()
        assert "enabled" in await bookmarks()
        target = device.app.reading_bookmark_sync.capture().selected
        assert target["dataset"] == enrolled["dataset_id"]
        original = device.db.get_note_by_id(NOTE)
        repo.save_capture(
            CaptureSaveRequest(
                repo.authority_key,
                "https://example.org/combined",
                title="Local bookmark",
            )
        )
        remote_note = (
            home.post(
                "/api/v1/notes/",
                json={"title": "Home note", "content": "Read on Chatbook"},
            )
            .raise_for_status()
            .json()["id"]
        )
        await bookmarks()
        assert any(
            item["title"] == "Local bookmark"
            for item in home.get("/api/v1/reading/items")
            .raise_for_status()
            .json()["items"]
        )
        assert home.get(f"/api/v1/notes/{NOTE}").status_code == 404
        assert device.db.get_note_by_id(remote_note) is None

        await devices._enable(device, [])
        await devices._run(device)
        received = home.get(f"/api/v1/notes/{NOTE}").raise_for_status().json()
        assert (received["title"], received["content"]) == (
            original["title"],
            original["content"],
        )
        assert device.db.get_note_by_id(remote_note)["content"] == "Read on Chatbook"
        assert device.app.reading_bookmark_sync.capture().selected == target
        await bookmarks()
    finally:
        collections.close()
        await device.close()


@pytest.mark.asyncio
@pytest.mark.timeout(360)
async def test_chat_files_round_trip_through_native_histories(binary_home, tmp_path):
    home, url, key = binary_home
    device = new_device(tmp_path / "desktop", url, key)
    fresh = new_device(tmp_path / "second-chatbook", url, key)
    # A real PNG and a distinct file containing a NUL and invalid UTF-8.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADElEQVR4nGP8zwACAAYIAQFazwZIAAAAAElFTkSuQmCC"
    )
    raw = b"portable\x00\xfforiginal\n"
    files = [
        ("pixel.png", "image/png", png),
        ("bytes.bin", "application/octet-stream", raw),
        ("empty.bin", "application/octet-stream", b""),
    ]
    chat_control = "#settings-manual-sync-chat"
    try:
        persistence = ChatPersistenceService(device.db)
        desktop = persistence.create_conversation(
            conversation_title="Desktop attachments"
        )
        message = persistence.create_message(
            conversation_id=desktop,
            sender="user",
            content="",
            attachments=[
                dict(position=i, display_name=name, mime_type=mime, data=data)
                for i, (name, mime, data) in enumerate(files)
            ],
        )
        other = str(uuid4())
        response = home.post(
            "/api/v1/chats/",
            json={
                "id": other,
                "title": "Browser attachments",
                "state": "in-progress",
                "source": "webui-chat",
            },
        )
        assert response.status_code == 201, response.text
        response = home.post(
            f"/api/v1/chats/{other}/messages",
            json={
                "id": str(uuid4()),
                "role": "user",
                "content": "",
                "attachments": [
                    dict(
                        display_name=name,
                        mime_type=mime,
                        data_base64=base64.b64encode(data).decode(),
                    )
                    for name, mime, data in reversed(files)
                ],
            },
        )
        assert response.status_code == 201, response.text
        await device.enroll()
        await settings(device, chat_control, "Enable Chat sync")
        await settings(device, chat_control, "Sync Chat now", allow_hold=True)
        listed = home.get(f"/api/v1/chats/{desktop}/messages")
        assert listed.status_code == 404 or (
            listed.status_code == 200 and not listed.json()["messages"]
        )
        rows = await settings(
            device, "#settings-manual-sync-attachments", "Include Chat attachments"
        )
        assert rows["Chat attachments"] == "Included"
        await settings(device, chat_control, "Sync Chat now")
        response = home.get(
            f"/api/v1/chats/{desktop}/messages", params={"include_images": "true"}
        )
        response.raise_for_status()
        saved = response.json()["messages"][0]
        assert saved["id"] == message
        assert [f["display_name"] for f in saved["attachments"]] == [
            f[0] for f in files
        ]
        for index, (_, mime, original) in enumerate(files):
            response = home.get(
                f"/api/v1/chats/{desktop}/messages/{message}/attachments/{index}"
            )
            response.raise_for_status()
            assert response.content == original
            assert response.headers["content-type"].split(";")[0] == mime
            assert saved["attachments"][index]["sha256"] == sha256(original).hexdigest()
        # A previously empty device receives both histories, including an empty original.
        await fresh.enroll()
        await settings(
            fresh, "#settings-manual-sync-attachments", "Include Chat attachments"
        )
        await settings(fresh, chat_control, "Sync Chat now")
        for conversation, expected in [
            (desktop, files),
            (other, list(reversed(files))),
        ]:
            _, _, nodes = _open(fresh.db, conversation)
            assert [
                (part.display_name, part.mime_type, part.data)
                for part in nodes[0].attachments
            ] == expected

        # Offline Console read, including attachment order and the first display name.
        offline = CharactersRAGDB(device.db.db_path, client_id="offline-reader")
        try:
            _, _, nodes = _open(offline, other)
            assert [
                (f.display_name, f.mime_type, f.data) for f in nodes[0].attachments
            ] == list(reversed(files))
        finally:
            offline.close_connection()
    finally:
        device.app.media_db.close_connection()
        fresh.app.media_db.close_connection()
        await device.close()
        await fresh.close()


@pytest.mark.asyncio
@pytest.mark.timeout(420)
async def test_managed_originals_open_in_server_reader_and_reopened_offline_library(
    binary_home, tmp_path
):
    home, url, key = binary_home
    device = new_device(tmp_path / "library", url, key)
    second = new_device(tmp_path / "fresh", url, key)
    control = "#settings-manual-sync-media"
    audio = BytesIO()
    with wave.open(audio, "wb") as recording:
        recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x80\x00\x7f" * 48_000)
    local_data = audio.getvalue()
    home_data = "Different original with the same display title. café\r\n".encode()
    try:
        selected = tmp_path / "sound.wav"
        selected.write_bytes(local_data)
        local = LocalMediaReadingService(device.app.media_db)
        imported = local.add_media(
            media_type="audio", file_paths=[str(selected)], title="A test recording"
        )
        assert imported["status"] == "success", imported
        local_id = imported["items"][0]["media_id"]
        assert local.download_media_file(local_id)["content"] == local_data
        selected.unlink()
        assert local.download_media_file(local_id)["content"] == local_data
        response = home.post(
            "/api/v1/media/add",
            data={
                "media_type": "document",
                "perform_analysis": "false",
                "perform_chunking": "false",
                "keep_original_file": "true",
                "title": "Original from server",
            },
            files={"files": ("server.txt", home_data, "text/plain")},
        )
        response.raise_for_status()
        item = response.json()["results"][0]
        assert item.get("db_id"), item
        server_media_id = item["db_id"]
        response = home.get(f"/api/v1/media/{server_media_id}/file")
        response.raise_for_status()
        assert response.content == home_data
        await device.enroll()
        await settings(device, control, "Enable Media file sync")
        await settings(device, control, "Sync Media files now")
        response = home.get("/api/v1/media/")
        response.raise_for_status()
        matches = [
            row
            for row in response.json()["items"]
            if row["title"] == "A test recording"
        ]
        assert len(matches) == 1, matches
        recording_id = matches[0]["id"]
        response = home.get(f"/api/v1/media/{recording_id}/file")
        response.raise_for_status()
        assert response.content == local_data

        # Each product now edits its original record. Keep the recording's native identity.
        response = home.put(
            f"/api/v1/media/{server_media_id}", json={"title": "Renamed on the server"}
        )
        response.raise_for_status()
        updated_audio = local_data[:-2] + b"\x03\x7f"
        selected.write_bytes(updated_audio)
        updated = local.add_media(
            media_type="audio",
            file_paths=[str(selected)],
            title="A test recording",
            overwrite=True,
        )
        assert updated["items"][0]["media_id"] == local_id
        selected.unlink()
        await settings(device, control, "Sync Media files now")
        response = home.get(f"/api/v1/media/{recording_id}/file")
        response.raise_for_status()
        assert response.content == updated_audio

        await second.enroll()
        await settings(second, control, "Enable Media file sync")
        await settings(second, control, "Sync Media files now")
        for restored in (device, second):
            offline = MediaDatabase(
                str(restored.app.media_db.db_path), client_id="offline-reader"
            )
            try:
                reader = LocalMediaReadingService(offline)
                rows = reader.search_media(limit=10, offset=0)["items"]
                originals = {
                    row["title"]: reader.download_media_file(row["id"]) for row in rows
                }
                for title, name, expected in [
                    ("A test recording", "sound.wav", updated_audio),
                    ("Renamed on the server", "server.txt", home_data),
                ]:
                    assert originals[title]["filename"] == name
                    assert originals[title]["content"] == expected
            finally:
                offline.close()
    finally:
        for used in (device, second):
            used.app.media_db.close()
            await used.close()
