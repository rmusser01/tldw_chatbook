"""Read automatic transfers through the Console, Library and native server APIs."""

import base64
from hashlib import sha256
from io import BytesIO
from uuid import uuid4
import wave

import pytest

from Tests.Sync_Interop import test_owned_workspaces_live as pair
from Tests.Sync_Interop.test_automatic_chat_live import startup
from Tests.Sync_Interop.test_automatic_database_notes_live import TimedChatbook
from Tests.Sync_Interop.test_settings_binary_companion import settings
from Tests.Sync_Interop.test_settings_chat_companion import _open
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService

pytestmark = pair.pytestmark
reading_home = pair.reading_home
CHAT = "#settings-automatic-chat"
MEDIA = "#settings-automatic-media"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADElEQVR4nGP8zwACAAYIAQFazwZIAAAAAElFTkSuQmCC"
)


def local_message(device, files):
    store = ChatPersistenceService(device.db)
    chat = store.create_conversation(conversation_title="From desktop")
    message = store.create_message(
        conversation_id=chat,
        sender="user",
        content="",
        attachments=[
            dict(position=i, display_name=name, mime_type=mime, data=data)
            for i, (name, mime, data) in enumerate(files)
        ],
    )
    return chat, message


def remote_message(home, files):
    chat = (
        home.post(
            "/api/v1/chats/",
            json={
                "title": "From the server",
                "state": "in-progress",
                "source": "webui-chat",
            },
        )
        .raise_for_status()
        .json()["id"]
    )
    home.post(
        f"/api/v1/chats/{chat}/messages",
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
                for name, mime, data in files
            ],
        },
    ).raise_for_status()
    return chat


def server_original(home, title, body):
    result = (
        home.post(
            "/api/v1/media/add",
            data={
                "media_type": "document",
                "perform_analysis": "false",
                "perform_chunking": "false",
                "keep_original_file": "true",
                "title": title,
            },
            files={"files": (title + ".txt", body, "text/plain")},
        )
        .raise_for_status()
        .json()["results"][0]
    )
    assert result.get("db_id"), result
    assert result.get("original_file_stored") is True, result.get("warnings")
    return result["db_id"]


def local_files(device, conversation):
    _, _, nodes = _open(device.db, conversation)
    assert len(nodes) == 1
    return [(f.display_name, f.mime_type, f.data) for f in nodes[0].attachments]


def library_files(reader):
    return {
        row["title"]: reader.download_media_file(row["id"])["content"]
        for row in reader.search_media(limit=20, offset=0)["items"]
    }


@pytest.mark.parametrize("reading_home", ["personal_files"], indirect=True)
@pytest.mark.timeout(1500)
async def test_automatic_files_in_both_directions(reading_home, tmp_path, monkeypatch):
    home, url, key = reading_home
    desktop = tmp_path / "desktop"
    local_parts = [
        ("pixel.png", "image/png", PNG),
        ("bytes.bin", "application/octet-stream", bytes(range(256)) * 540),
        ("empty.bin", "application/octet-stream", b""),
    ]
    remote_parts = [
        ("server.bin", "application/octet-stream", b"\xff\x00native\n" * 9300),
        ("server.png", "image/png", PNG),
    ]
    remote_data = "From home 筆記\r\n".encode()
    audio = BytesIO()
    with wave.open(audio, "wb") as recording:
        recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x80\x00\x7f" * 48000)
    original = audio.getvalue()
    replacement = original[:-2] + b"\x03\x7f"
    selected = tmp_path / "voice.wav"

    def recording_id():
        rows = home.get("/api/v1/media/").raise_for_status().json()["items"]
        ids = [row["id"] for row in rows if row["title"] == "Desktop recording"]
        assert len(ids) <= 1
        return ids[0] if ids else None

    async with pair.chatbook(desktop, url, key, monkeypatch) as (device, _, _):
        local, mid = local_message(device, local_parts)
        remote = remote_message(home, remote_parts)
        library = LocalMediaReadingService(device.app.media_db)

        def import_recording(data):
            selected.write_bytes(data)
            result = library.add_media(
                media_type="audio",
                file_paths=[str(selected)],
                title="Desktop recording",
                overwrite=True,
            )
            selected.unlink()
            assert result["status"] == "success", result
            return result["items"][0]["media_id"]

        local_id = import_recording(original)
        server_id = server_original(home, "Server document", remote_data)
        await device.enroll()

        async def action(selector, label):
            return await settings(device, selector, label, allow_hold=True)

        await action("#settings-manual-sync-chat", "Enable Chat sync")
        await action(CHAT, "Start automatic Chat sync")
        rows = await action(
            "#settings-manual-sync-attachments", "Include Chat attachments"
        )
        assert (
            rows["Automatic Chat sync"] == "Off"
            and rows["Chat attachments"] == "Included"
        ), rows
        rows = await action("#settings-manual-sync-media", "Enable Media file sync")
        assert rows["Automatic Media sync"] == "Off", rows
        await startup(device)
        assert home.get(f"/api/v1/chats/{local}").status_code == 404
        assert recording_id() is None and "Server document" not in library_files(
            library
        )
        await action(CHAT, "Start automatic Chat sync")
        rows = await action(MEDIA, "Start automatic Media sync")
        assert rows["Automatic Media sync"] == rows["Automatic Chat sync"] == "On", rows
        app = TimedChatbook(device)
        async with app.run_test():
            await app.tick()
            saved = (
                home.get(
                    f"/api/v1/chats/{local}/messages", params={"include_images": "true"}
                )
                .raise_for_status()
                .json()["messages"]
            )
            assert len(saved) == 1 and saved[0]["id"] == mid
            assert [part["display_name"] for part in saved[0]["attachments"]] == [
                p[0] for p in local_parts
            ]
            for i, (_, mime, content) in enumerate(local_parts):
                received = home.get(
                    f"/api/v1/chats/{local}/messages/{mid}/attachments/{i}"
                ).raise_for_status()
                assert received.content == content
                assert received.headers["content-type"].split(";")[0] == mime
                assert (
                    saved[0]["attachments"][i]["sha256"] == sha256(content).hexdigest()
                )
            assert local_files(device, remote) == remote_parts
            audio_id = recording_id()
            assert (
                audio_id
                and home.get(f"/api/v1/media/{audio_id}/file")
                .raise_for_status()
                .content
                == original
            )
            assert library_files(library)["Server document"] == remote_data
            assert import_recording(replacement) == local_id
            home.put(
                f"/api/v1/media/{server_id}", json={"title": "Retitled at home"}
            ).raise_for_status()
            await app.tick()
            assert recording_id() == audio_id
            assert (
                home.get(f"/api/v1/media/{audio_id}/file").raise_for_status().content
                == replacement
            )
            assert library_files(library)["Retitled at home"] == remote_data

    remote_next = remote_message(home, remote_parts[:1])
    server_original(home, "While away", b"remote-only change")
    async with pair.chatbook(desktop, url, key, monkeypatch) as (device, _, _):
        library = LocalMediaReadingService(device.app.media_db)
        assert local_files(device, remote) == remote_parts
        assert library_files(library)["Desktop recording"] == replacement
        await startup(device)
        assert local_files(device, remote_next) == remote_parts[:1]
        assert library_files(library)["While away"] == b"remote-only change"
        rows = await settings(
            device, MEDIA, "Stop automatic Media sync", allow_hold=True
        )
        assert (
            rows["Automatic Media sync"] == "Off"
            and rows["Automatic Chat sync"] == "On"
        )
        server_original(home, "Held", b"not yet")
        still_chat = remote_message(home, remote_parts[1:])
        await startup(device)
        assert local_files(device, still_chat) == remote_parts[1:]
        assert "Held" not in library_files(library)
        await settings(device, CHAT, "Stop automatic Chat sync", allow_hold=True)
        unsent, _ = local_message(device, local_parts[:1])
        await startup(device)
        assert home.get(f"/api/v1/chats/{unsent}").status_code == 404


@pytest.mark.parametrize("reading_home", ["personal_files"], indirect=True)
async def test_interrupted_media_enrollment_requires_explicit_retry(
    reading_home, tmp_path, monkeypatch
):
    """Exercise a request that never arrives and a committed reply lost in transit."""
    import httpx

    home, url, key = reading_home
    selector = "#settings-manual-sync-media"
    label = "Enable Media file sync"
    body = b"retained until approved\x00\xff"
    server_original(home, "Awaiting approval", body)
    send = httpx.AsyncHTTPTransport.handle_async_request
    async with pair.chatbook(tmp_path / "desktop", url, key, monkeypatch) as (
        device,
        _,
        _,
    ):
        await device.enroll()
        library = LocalMediaReadingService(device.app.media_db)
        control = device.app.manual_sync_control_service

        def consent():
            return device.app.sync_state_repository.get_sync_v2_profile_state(
                **device.scope
            )["dry_run_metadata"]

        for delivered in (False, True):
            attempts = []

            async def interrupt(
                transport, request, delivered=delivered, attempts=attempts
            ):
                if request.url.path != "/api/v1/sync/media/originals/enable":
                    return await send(transport, request)
                attempts.append(request.method)
                if delivered:
                    response = await send(transport, request)
                    await response.aread()
                    assert (
                        response.status_code == 200
                        and response.json()["selected"] is True
                    )
                    raise httpx.ReadError("lost enrollment reply", request=request)
                raise httpx.ConnectError("enrollment offline", request=request)

            with monkeypatch.context() as patch:
                patch.setattr(
                    httpx.AsyncHTTPTransport, "handle_async_request", interrupt
                )
                rows = await settings(device, selector, label, allow_hold=True)
            assert attempts and set(attempts) == {"POST"}
            assert rows["Manual sync status"] == "blocked"
            assert "Automatic Media sync" not in rows
            assert (
                "manual_media" not in consent() and "automatic_media" not in consent()
            )
            assert await control.poll_automatic_media() is None
            assert not library_files(library)

        rows = await settings(device, selector, label)
        assert rows["Automatic Media sync"] == "Off"
        assert consent().get("manual_media") and "automatic_media" not in consent()
        assert await control.poll_automatic_media() is None
        assert not library_files(library)
        rows = await settings(
            device, MEDIA, "Start automatic Media sync", allow_hold=True
        )
        assert rows["Automatic Media sync"] == "On"
        await control.poll_automatic_media()
        assert library_files(library) == {"Awaiting approval": body}
