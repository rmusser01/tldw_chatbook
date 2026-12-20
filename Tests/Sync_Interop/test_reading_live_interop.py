"""Exercise the two native Reading List owners against a disposable, authenticated home.

Set TLDW_SYNC_SERVER_ROOT to the companion checkout and TLDW_SYNC_SERVER_PYTHON
to its virtualenv interpreter to run the paired test.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess  # nosec B404
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_models import (
    CapturePageRequest,
    CaptureSaveRequest,
)
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Library.collections_legacy_recovery import LegacyCollectionsRecovery
from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
from tldw_chatbook.Sync_Interop.reading_contract import FEATURE, ROUTE
from tldw_chatbook.runtime_policy.server_credentials import (
    InMemoryServerCredentialStore,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.tldw_api import SyncV2DeviceRegisterRequest, TLDWAPIClient


def test_legacy_recovery_export_orders_by_id_and_keeps_missing_sources(tmp_path):
    fixture = Path(__file__).with_name("fixtures") / "legacy_collections_export_v1.json"
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    with closing(LibraryCollectionsDB(tmp_path / "collections.db")) as db:
        # The superseded generic owner is read-only in the app. Seed both native
        # tables in reverse order; no Media or Notes database exists for them.
        with db.transaction() as conn:
            conn.executemany(
                "INSERT INTO library_collections VALUES "
                "(:collection_id,:name,:description,:created_at,:updated_at,:deleted_at)",
                reversed(expected["collections"]),
            )
            conn.executemany(
                "INSERT INTO library_collection_items VALUES "
                "(:membership_id,:collection_id,:source_type,:source_id,:title,:created_at)",
                reversed(expected["memberships"]),
            )
        recovery = LegacyCollectionsRecovery(
            db, clock=lambda: expected["exported_at"], export_batch_size=1
        )
        dest = recovery.export_json(tmp_path / "export.json", overwrite_identity=None)
    assert json.loads(dest.read_text(encoding="utf-8")) == expected


@pytest.fixture
def reading_home(tmp_path, request):
    checkout = os.environ.get("TLDW_SYNC_SERVER_ROOT")
    interpreter = os.environ.get("TLDW_SYNC_SERVER_PYTHON")
    if not checkout and not interpreter:
        pytest.skip(
            "Set TLDW_SYNC_SERVER_ROOT and TLDW_SYNC_SERVER_PYTHON for paired verification"
        )
    assert checkout and interpreter, (
        "Set both the companion checkout and its interpreter"
    )
    root = Path(checkout).expanduser().resolve(strict=True)
    python = (
        Path(interpreter).expanduser().absolute()
    )  # Keep the venv's executable symlink.
    assert (root / "tldw_Server_API/app/main.py").is_file() and python.is_file()
    storage = tmp_path / "home"
    storage.mkdir(mode=0o700)
    config = storage / "config.txt"
    dotenv = storage / "empty.env"
    config.touch()
    dotenv.touch()
    key = uuid4().hex
    # The companion reads only this disposable user's configuration and stores.
    env = {
        name: os.environ[name]
        for name in ("PATH", "SystemRoot", "WINDIR")
        if name in os.environ
    }
    env.update(
        USERPROFILE=str(storage),
        APPDATA=str(storage),
        LOCALAPPDATA=str(storage),
        XDG_CONFIG_HOME=str(storage),
        XDG_CACHE_HOME=str(storage),
        XDG_DATA_HOME=str(storage),
        XDG_STATE_HOME=str(storage),
        TLDW_CONFIG_FILE=str(config),
        TLDW_ENV_FILE=str(dotenv),
        TLDW_ENV_FILE_EXCLUSIVE="1",
        AUTH_MODE="single_user",
        SINGLE_USER_API_KEY=key,
        USER_DB_BASE_DIR=str(storage / "users"),
        DATABASE_URL="sqlite:///" + str(storage / "auth.db"),
        SYNC_V2_SQLITE_PATH=str(storage / "sync.db"),
        MONITORING_ALERTS_DB=str(storage / "alerts.db"),
        MONITORING_WATCHLISTS_FILE=str(storage / "watchlists.json"),
        JOBS_DB_PATH=str(storage / "jobs.db"),
        SCHEDULER_DATABASE_URL="sqlite:///" + str(storage / "scheduler.db"),
        SYNC_V2_AT_REST_ENCRYPTION_MODE="managed_storage",
        SYNC_V2_SERVER_TRUSTED_ENABLED="true",
        SYNC_V2_PULL_TOKEN_SIGNING_SECRET=uuid4().hex,
        SYSTEM_LOG_FILE_ENABLED="false",
        OTEL_SDK_DISABLED="true",
        HF_HUB_OFFLINE="1",
    )
    profile = getattr(request, "param", None)
    routes = []
    if profile == "large_media":
        env["SYNC_V2_MAX_BLOB_BYTES"] = str(16 * 1024 * 1024)
        profile = "personal_files"
    cold = profile == "seven_recovery"
    if cold:
        routes.append("--cold-home")
        profile = "all_libraries"
    if profile == "all_libraries":
        routes.append("personal-collections")
        # The full Research profile already includes Notes, Chat and Media.
        profile = "research_chat_details"
    if profile == "personal_collections":
        routes.extend(("personal-collections", "notes", "--notes-ledger"))
    if profile in (
        "personal_chat",
        "personal_files",
        "research_chat",
        "research_chat_details",
    ):
        routes.extend(("character-chat-sessions", "character-messages"))
    if profile in ("research_quick_notes", "research_chat", "research_chat_details"):
        routes.extend(("workspaces", "notes", "--notes-ledger"))
    if profile in ("owned_workspaces", "shared_workspaces"):
        routes.append("workspaces")
    if profile in (
        "personal_files",
        "research_sources",
        "shared_research_sources",
        "research_chat_details",
        "research_studio_files",
    ):
        if "workspaces" not in routes:
            routes.append("workspaces")
        routes.append("media")
        env.update(
            SYNC_V2_ENABLE_BLOB_TRANSFER="true",
            SYNC_V2_MAX_CHUNK_BYTES="65536",
            SYNC_V2_BLOB_STORE_PATH=str(storage / "blobs"),
        )
    if profile in ("shared_workspaces", "shared_research_sources"):
        env.pop("SINGLE_USER_API_KEY")
        # Each authenticated user has a separate Sync database.
        env.pop("SYNC_V2_SQLITE_PATH")
        env.update(
            AUTH_MODE="multi_user",
            JWT_SECRET_KEY=uuid4().hex + uuid4().hex,
            ENABLE_REGISTRATION="true",
            REQUIRE_REGISTRATION_CODE="false",
        )
        routes.extend(("sharing", "orgs"))
    launcher = Path(__file__).with_name("reading_live_home.py").resolve()

    @contextmanager
    def running(output, port=0):
        if cold:
            env["TEST_HOME_PORT"] = str(port)
        (storage / "port").unlink(missing_ok=True)
        process = subprocess.Popen(  # nosec B603
            [str(python), "-B", str(launcher), str(root), *routes],
            cwd=storage,
            env={
                **env,
                "HOME": str(storage),
                "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
            },
            stdout=output,
            stderr=output,
        )
        try:
            deadline = time.monotonic() + 300
            port_file = storage / "port"
            while time.monotonic() < deadline and process.poll() is None:
                if port_file.exists() and (port := port_file.read_text().strip()):
                    break
                time.sleep(0.2)
            else:
                pytest.fail(
                    f"Companion startup failed (exit {process.poll()}). See {output.name}"
                )
            yield int(port)
        finally:
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    with (
        (tmp_path / "server-recovery.log" if cold else storage / "server.log").open(
            "w"
        ) as output,
        ExitStack() as stack,
    ):
        port = stack.enter_context(running(output))

        def cycle(action):
            """Stop the disposable server before copying or moving any of its stores."""
            stack.close()
            earlier = tmp_path / "earlier"
            current = tmp_path / "current"
            if action == "snapshot":
                shutil.copytree(storage, earlier, symlinks=True)
            elif action == "rollback":
                storage.rename(current)
                earlier.rename(storage)
            elif action == "recover":
                storage.rename(tmp_path / "rolled-back")
                current.rename(storage)
            else:
                raise ValueError("Unknown recovery test action")
            restarted_port = stack.enter_context(running(output, port))
            assert restarted_port == port

        url = f"http://127.0.0.1:{port}"
        with httpx.Client(
            base_url=url, headers={"X-API-KEY": key}, trust_env=False, timeout=45
        ) as home:
            if cold:
                yield home, url, key, cycle
            elif profile == "research_studio_files":
                from functools import partial

                from Tests.Sync_Interop.studio_native_writers import write_studio_files

                yield home, url, key, partial(write_studio_files, storage, python, env)
            else:
                yield home, url, key


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.loopback_network
@pytest.mark.timeout(480)
async def test_two_native_libraries_exchange_selected_bookmarks(reading_home, tmp_path):
    from Tests.UI.app_factory import _build_test_app, set_runtime_source_state
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
    from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run

    home, url, key = reading_home
    capabilities = home.get("/api/v1/sync/capabilities").raise_for_status().json()
    assert capabilities["compatibility_flags"][FEATURE] is True
    api = TLDWAPIClient(url, token=key, timeout=45)
    db = LibraryCollectionsDB(tmp_path / "chatbook-collections.db")
    repo = CollectionsCaptureRepository(db, authority_key="local:reading-test")
    directory = tmp_path / "chatbook"
    directory.mkdir(mode=0o700)
    app = _build_test_app(user_data_dir=directory)
    app.collections_capture_repository = repo
    app.server_credential_store = InMemoryServerCredentialStore()
    app.unified_mcp_target_store.save_targets(
        [
            ConfiguredServerTarget(
                server_id=url,
                label="Personal home",
                base_url=url,
                auth_mode="api_key",
                is_default=True,
                authority_scope_id=str(uuid4()),
            )
        ]
    )
    app.server_context_provider.store_static_server_credential(url, key)
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id=url,
            server_configured=True,
        ),
    )
    screen = SettingsScreen(app)
    control = app.reading_bookmark_sync

    async def sync():
        action = await asyncio.to_thread(_capture, screen)
        return await asyncio.to_thread(_run, screen, action)

    native = "/api/v1/reading"
    local_note = "  Café · e\u0301\r\n\tprivate line & <text>  \n"
    local_tags = ("A-lpha", "e\u0301clair")
    home_note = "\n\tHome note · 日本語  \n"
    try:
        item = repo.save_capture(
            CaptureSaveRequest(
                repo.authority_key,
                "https://example.org/desktop",
                title="Desktop",
                tags=local_tags,
                freeform_note=local_note,
                text_content="desktop-only readable text",
            )
        ).capture
        saved = (
            home.post(
                native + "/save",
                json={
                    "url": "https://example.org/browser",
                    "title": "Browser",
                    "notes": home_note,
                    "tags": ["browser"],
                    "content": "home-only extracted content",
                    "archive_mode": "never",
                },
            )
            .raise_for_status()
            .json()
        )
        assert saved["notes"] == home_note

        enrollment = await app.sync_scope_service.prepare_sync_v2_profile_mode(
            **screen._active_sync_scope(),
            profile_mode="local_first_sync",
            display_name="Reading acceptance",
            domains=["notes.note", "chat.conversation", "chat.message"],
            encryption_policy="server_trusted_v1",
            enrollment_only=True,
        )
        device = enrollment["device_id"]
        before = await api.get_sync_v2_profile(device_id=device)
        assert before.device.registered and before.device.client_type == "chatbook"
        assert before.active_dataset_id == enrollment["dataset_id"]
        assert before.dataset.domains == []
        registered_device = next(row for row in home.get("/api/v1/sync/devices").raise_for_status().json()
                                 if row["device_id"] == device)
        assert registered_device["capabilities"]["requested_domains"] == []
        assert (
            app.sync_state_repository.is_durable and control.capture().selected is None
        )
        assert "enabled" in await sync()
        profile = await api.get_sync_v2_profile(device_id=device)
        identity = {"dataset_id": profile.active_dataset_id, "device_id": device}
        assert profile.profile_bootstrapped and profile.dataset.default_personal
        assert profile.dataset.domains == []
        assert home.get(
            ROUTE + "/readiness", params=identity, headers={"X-API-KEY": uuid4().hex}
        ).status_code in (401, 403)
        ready = (
            home.get(ROUTE + "/readiness", params=identity).raise_for_status().json()
        )
        assert (
            ready["selected"] is True
            and control.capture().selected["owner_epoch"] == ready["owner_epoch"]
        )
        other = await api.register_sync_v2_device(
            SyncV2DeviceRegisterRequest(
                device_id=str(uuid4()), display_name="Second Chatbook"
            )
        )
        other_scope = {**identity, "device_id": other.device_id}
        other_readiness = (
            home.get(ROUTE + "/readiness", params=other_scope).raise_for_status().json()
        )
        assert other_readiness["selected"] is False
        assert other_readiness["owner_epoch"] == ready["owner_epoch"]
        assert (
            home.post(
                ROUTE + "/enable", json={**other_scope, "owner_epoch": str(uuid4())}
            ).status_code
            == 412
        )
        assert (
            home.get(ROUTE + "/readiness", params=other_scope).raise_for_status().json()
            == other_readiness
        )
        assert home.post(ROUTE + "/scan", json=other_scope).status_code == 403
        # The first confirmed action selects the product. No bookmarks move until sync.
        assert home.get(native + "/items").raise_for_status().json()["total"] == 1
        assert repo.list_page(CapturePageRequest(repo.authority_key)).total == 1

        assert "Sent 1, received 1, held for review 0." in await sync()
        rows = home.get(native + "/items").raise_for_status().json()["items"]
        [desktop] = [row for row in rows if row["title"] == "Desktop"]
        assert desktop["notes"].encode() == local_note.encode()
        assert desktop["tags"] == list(local_tags)
        desktop_path = f"{native}/items/{desktop['id']}"
        assert home.get(desktop_path).raise_for_status().json()["text"] is None
        [browser] = repo.list_page(
            CapturePageRequest(repo.authority_key, search="Browser")
        ).items
        local_browser = repo.get_detail(browser.identity)
        assert local_browser.freeform_note.encode() == home_note.encode()
        assert local_browser.tags == ("browser",) and local_browser.text_content is None

        second_note = "\n Edited in Chatbook 🪶\r\n\t"
        repo.update_capture(
            browser.identity,
            expected_revision=local_browser.revision,
            changes={"freeform_note": second_note, "tags": ("Café",), "favorite": True},
        )
        home.patch(
            desktop_path,
            json={"title": "Browser edited desktop", "notes": "", "tags": ["edited"]},
        ).raise_for_status()
        assert "Sent 1, received 1, held for review 0." in await sync()
        browser_path = f"{native}/items/{saved['id']}"
        edited_home = home.get(browser_path).raise_for_status().json()
        assert (
            edited_home["notes"].encode(),
            edited_home["tags"],
            edited_home["favorite"],
        ) == (
            second_note.encode(),
            ["Café"],
            True,
        )
        assert edited_home["text"] == "home-only extracted content"
        edited = repo.get_detail(item.identity)
        assert (
            edited.title,
            edited.freeform_note,
            edited.tags,
            edited.text_content,
        ) == (
            "Browser edited desktop",
            "",
            ("edited",),
            "desktop-only readable text",
        )

        # Native edits on both sides must preserve both versions for review.
        repo.update_capture(
            item.identity,
            expected_revision=edited.revision,
            changes={"title": "My local edit"},
        )
        home.patch(
            desktop_path, json={"title": "Independent home edit"}
        ).raise_for_status()
        assert "held for review 1." in await sync()
        assert repo.get_detail(item.identity).title == "My local edit"
        assert (
            home.get(desktop_path).raise_for_status().json()["title"]
            == "Independent home edit"
        )

        home.delete(browser_path, params={"hard": True}).raise_for_status()
        assert "held for review 2." in await sync()
        assert home.get(browser_path).status_code == 404
        assert repo.get_detail(browser.identity).freeform_note == second_note
        final = home.get(native + "/items").raise_for_status().json()["items"]
        assert [row["id"] for row in final] == [desktop["id"]]
        home.post(
            f"/api/v1/sync/devices/{identity['device_id']}/revoke", json={}
        ).raise_for_status()
        assert home.get(ROUTE + "/readiness", params=identity).status_code == 403
        assert home.post(ROUTE + "/scan", json=identity).status_code == 403
    finally:
        db.close()
        app.sync_state_repository.close()
        if app._instance_lock_status.handle:
            app._instance_lock_status.handle.close()
        await app.server_context_provider.close_cached_client()
        await api.close()
