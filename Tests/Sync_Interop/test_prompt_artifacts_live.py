"""Sync two native Prompt Libraries through Settings and the authenticated home API."""

import asyncio
from contextlib import asynccontextmanager, closing
import json
import sqlite3

import httpx
import pytest
from textual.widgets import Button, Input, TextArea

from Tests.Sync_Interop import test_reading_live_interop as live
from Tests.Sync_Interop import test_settings_binary_companion as companion
from Tests.Sync_Interop import test_settings_database_notes_companion as devices
from Tests.UI.test_library_prompts_canvas import (
    _open_prompt_editor,
    _wait_for_prompt_status,
)
from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
from tldw_chatbook.Prompt_Management.prompt_artifact_codec import block_wire_payload
from tldw_chatbook.Prompt_Management.prompt_artifact_models import (
    BlockArtifactDefinition,
    PromptBlock,
    PromptLane,
)
from tldw_chatbook.Prompt_Management.prompt_block_compiler import compile_block_artifact
from tldw_chatbook.Prompt_Management.prompt_scope_service import (
    build_prompt_scope_service,
)
from tldw_chatbook.Sync_Interop.reading_control import ReadingUnavailable
from tldw_chatbook.Sync_Interop.reading_exchange import ReadingTransport
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.timeout(480),
]
reading_home = live.reading_home
PROMPTS = "/api/v1/prompts"
SYNC = "/api/v1/sync/prompts"


@pytest.fixture
def prompt_home(reading_home, monkeypatch):
    home, url, key = reading_home
    monkeypatch.setattr(devices, "COMPANION_URL", url)
    return home, url, key


@asynccontextmanager
async def chatbook(directory, home):
    """Open the actual local library and the Settings control for this installation."""
    _, url, key = home
    device = companion.new_device(directory, url, key)
    app = device.app
    db = app.prompts_db = PromptsDatabase(
        directory / "prompts.db", client_id=directory.name
    )
    try:
        app.prompt_scope_service = build_prompt_scope_service(
            prompt_db=db,
            app_config=app.app_config,
            policy_enforcer=app.service_policy_enforcer,
            client_provider=app.server_context_provider,
        )
        yield device, app.prompt_scope_service.local_service
    finally:
        db.close_connection()
        app.media_db.close_connection()
        await app.server_context_provider.close_cached_client()
        await device.close()


async def exchange(device, *, review=False, decision=None):
    screen = SettingsScreen(device.app)
    action = await asyncio.to_thread(
        _capture, screen, "prompts-review" if review else "prompts"
    )
    return await asyncio.to_thread(_run, screen, action, decision)


def home_prompt(home, uid, *, deleted=False):
    return (
        home.get(f"{PROMPTS}/{uid}", params={"include_deleted": deleted})
        .raise_for_status()
        .json()
    )


def product_fields(row):
    """Compare ordinary readers, preserving every null, text value and definition array."""
    fields = {
        name: row[name]
        for name in (
            "uuid",
            "name",
            "author",
            "details",
            "system_prompt",
            "user_prompt",
            "prompt_format",
            "prompt_schema_version",
            "prompt_definition",
            "artifact_type",
            "deleted",
        )
    }
    if isinstance(fields["prompt_definition"], str):
        fields["prompt_definition"] = json.loads(fields["prompt_definition"])
    fields["keywords"] = sorted(row["keywords"])
    return fields


def assert_native_copies(home, local, original):
    uid = original["uuid"]
    expected = product_fields(original)
    assert product_fields(home_prompt(home, uid)) == expected
    assert product_fields(local.get_prompt(uid)) == expected


async def annotate_in_library(device, local, uid, details):
    before = local.get_prompt(uid)
    async with device.screen("library") as (screen, pilot):
        await _open_prompt_editor(screen, pilot, before["id"])
        if before["artifact_type"] == "recipe":
            assert not list(screen.query("#library-prompt-block-editor"))
            for role in ("system", "user"):
                body = screen.query_one(f"#library-prompt-{role}", TextArea)
                assert body.read_only
                assert body.text == (before[f"{role}_prompt"] or "")
        screen.query_one("#library-prompt-details", Input).value = details
        await pilot.pause()
        save = screen.query_one("#library-prompt-save", Button)
        assert save.display and not save.disabled
        save.press()
        assert await _wait_for_prompt_status(screen, pilot) == "Saved."
        assert not screen._prompts_state.dirty
    after = local.get_prompt(uid)
    assert after["version"] == before["version"] + 1
    assert after["prompt_definition"] == before["prompt_definition"]
    assert product_fields(after) == {**product_fields(before), "details": details}
    return after


def chatbook_recipe(*, reverse=False):
    blocks = (
        PromptBlock("voice", "Voice", "markdown", "Read slowly. 🪶"),
        PromptBlock("text", "Source", "xml", "  Keep\r\nspacing.  ", xml_tag="source"),
    )
    definition = BlockArtifactDefinition(
        "block_recipe",
        2,
        (
            PromptLane("system", blocks[::-1] if reverse else blocks),
            PromptLane("user", (PromptBlock("ask", "Question", "freeform", "Who?"),)),
        ),
    )
    system, user = compile_block_artifact(definition)
    return {
        "name": "Desktop directions",
        "artifact_type": "recipe",
        "prompt_format": "structured",
        "prompt_schema_version": 2,
        # A saved/imported definition can have a different JSON spelling from the server's.
        "prompt_definition": json.dumps(
            block_wire_payload(definition), ensure_ascii=False, indent=2
        )
        + "\n",
        "system_prompt": system,
        "user_prompt": user,
        "keywords": ["desktop", "recipe"],
    }


def server_recipe(*, reverse=False):
    blocks = [
        {
            "id": "source",
            "name": "Source",
            "role": "user",
            "section_key": "source",
            "content": "Source {{topic}}",
            "is_template": True,
        },
        {
            "id": "goal",
            "name": "Goal",
            "role": "user",
            "section_key": "goal",
            "content": "  Mention the date.  ",
        },
    ]
    if reverse:
        blocks.reverse()
    return {
        "name": "Home directions",
        "author": None,
        "details": "",
        "prompt_format": "structured",
        "prompt_schema_version": 2,
        "prompt_definition": {
            "schema_version": 2,
            "format": "structured",
            "definition_kind": "single_text_recipe",
            "assembly_config": {
                "assembly_mode": "single_text",
                "target_role": "user",
                "render_format": "freeform",
                "block_separator": "\n—\n",
            },
            "variables": [{"name": "topic", "required": True}],
            "blocks": [{**block, "order": order} for order, block in enumerate(blocks)],
        },
        "keywords": ["home,archive", "recipe"],
    }


async def test_settings_exchanges_native_prompts_and_both_recipe_dialects(
    prompt_home, tmp_path, monkeypatch
):
    home, url, _ = prompt_home
    flags = (
        home.get("/api/v1/sync/capabilities")
        .raise_for_status()
        .json()["compatibility_flags"]
    )
    assert flags["prompt_artifacts_v1"] is True
    async with httpx.AsyncClient(trust_env=False) as anonymous:
        denied = await anonymous.get(url + PROMPTS + "/")
    assert denied.status_code in (401, 403)
    async with chatbook(tmp_path / "desktop", prompt_home) as (device, local):
        desktop_plain = local.create_prompt(
            {
                "name": "Desktop prompt",
                "author": None,
                "details": "",
                "system_prompt": "",
                "user_prompt": "  Café e\u0301\r\n{{literal}}  ",
                "keywords": ["coast", "desktop"],
            }
        )
        desktop_recipe = local.create_prompt(chatbook_recipe())
        peer_plain = (
            home.post(
                PROMPTS,
                json={
                    "name": "Home prompt",
                    "author": "",
                    "details": None,
                    "system_prompt": None,
                    "user_prompt": "",
                    "keywords": ["coast", "home"],
                },
            )
            .raise_for_status()
            .json()
        )
        peer_recipe = home.post(PROMPTS, json=server_recipe()).raise_for_status().json()
        assert (
            peer_recipe["artifact_type"] == desktop_recipe["artifact_type"] == "recipe"
        )
        assert peer_plain["system_prompt"] is None and peer_plain["user_prompt"] == ""
        assert desktop_plain["author"] is None and desktop_plain["details"] == ""
        await device.enroll()
        await companion.settings(
            device, "#settings-prompts", "Prompts and recipes…", allow_hold=True
        )
        assert device.app.reading_bookmark_sync.capture_prompts().selected
        assert local.get_prompt(peer_recipe["uuid"]) is None
        assert home.get(f"{PROMPTS}/{desktop_plain['uuid']}").status_code == 404
        await companion.settings(
            device, "#settings-prompts", "Prompts and recipes…", allow_hold=True
        )
        for original in (desktop_plain, peer_plain, desktop_recipe, peer_recipe):
            assert_native_copies(home, local, original)

        # Native editors own the ordering and compiled text of their own dialect.
        changed_desktop_recipe = local.update_prompt(
            desktop_recipe["uuid"], chatbook_recipe(reverse=True)
        )
        authored_definition = changed_desktop_recipe["prompt_definition"]
        assert authored_definition.endswith("\n")
        changed_peer_recipe = (
            home.put(
                f"{PROMPTS}/{peer_recipe['uuid']}", json=server_recipe(reverse=True)
            )
            .raise_for_status()
            .json()
        )
        assert changed_peer_recipe["user_prompt"] != peer_recipe["user_prompt"]
        assert (
            changed_desktop_recipe["system_prompt"] != desktop_recipe["system_prompt"]
        )
        # Each product also edits a prompt received from the other product.
        changed_desktop_plain = (
            home.put(
                f"{PROMPTS}/{desktop_plain['uuid']}",
                json={
                    "name": "Desktop prompt",
                    "details": "  Home edit 🪶\r\n ",
                    "author": "",
                    "system_prompt": None,
                    "keywords": ["ocean"],
                },
            )
            .raise_for_status()
            .json()
        )
        changed_peer_plain = local.update_prompt(
            peer_plain["uuid"],
            {
                "name": "Home prompt after travel",
                "author": None,
                "user_prompt": "Read offline.\n  Keep spaces. 🪶",
                "keywords": [],
            },
        )
        await exchange(device)
        for edited in (
            changed_desktop_plain,
            changed_peer_plain,
            changed_desktop_recipe,
            changed_peer_recipe,
        ):
            assert_native_copies(home, local, edited)

        # Both native stores can edit metadata without recompiling a foreign recipe.
        saved_lanes = product_fields(changed_desktop_recipe)
        changed_desktop_recipe = (
            home.put(
                f"{PROMPTS}/{desktop_recipe['uuid']}",
                json={
                    "name": desktop_recipe["name"],
                    "details": "Annotated in the home library",
                },
            )
            .raise_for_status()
            .json()
        )
        assert (
            changed_desktop_recipe["prompt_definition"]
            == saved_lanes["prompt_definition"]
        )
        changed_peer_plain = await annotate_in_library(
            device, local, peer_plain["uuid"], "Plain prompt annotated on desktop"
        )
        changed_peer_recipe = await annotate_in_library(
            device, local, peer_recipe["uuid"], "Recipe annotated on desktop"
        )
        await exchange(device)
        assert_native_copies(home, local, changed_desktop_recipe)
        assert_native_copies(home, local, changed_peer_plain)
        assert_native_copies(home, local, changed_peer_recipe)

        # Compare the SQLite text itself: two equivalent decoded dictionaries can
        # hide a reserialization that changes an authored definition.
        [home_db] = (tmp_path / "home" / "users").rglob("user_prompts_v2*.sqlite")
        with closing(sqlite3.connect(home_db)) as db:
            for original in (changed_desktop_recipe, changed_peer_recipe):
                uid = original["uuid"]
                (raw,) = db.execute(
                    "SELECT prompt_definition_json FROM Prompts WHERE uuid=?", (uid,)
                ).fetchone()
                assert raw == local.get_prompt(uid)["prompt_definition"]
                if uid == desktop_recipe["uuid"]:
                    assert raw == authored_definition

        # A normal home deletion and Chatbook's conditional Restore operate on this same artifact.
        uid = peer_recipe["uuid"]
        home.delete(f"{PROMPTS}/{uid}").raise_for_status()
        await exchange(device)
        assert local.get_prompt(uid) is None
        assert home.get(f"{PROMPTS}/{uid}").status_code == 404
        tombstone = local.get_prompt(uid, include_deleted=True)
        assert tombstone["uuid"] == uid and tombstone["deleted"]
        assert home_prompt(home, uid, deleted=True)["deleted"]
        local.restore_deleted_prompt(uid, expected_version=tombstone["version"])
        await exchange(device)
        assert_native_copies(home, local, changed_peer_recipe)
        assert await exchange(device, review=True) == []

        # A previous home-native version can still be restored as a new edit.
        # The local versions preceding that edit stay individually readable.
        uid = desktop_plain["uuid"]
        previous = local.prompt_db.get_prompt_history_entries(uid, page_size=20)[
            "items"
        ]
        versions = home.get(f"{PROMPTS}/{uid}/versions").raise_for_status().json()
        [original] = [item for item in versions if item["details"] == ""]
        assert original["restorable"] is True
        home.post(
            f"{PROMPTS}/{uid}/versions/{original['version']}/restore"
        ).raise_for_status()
        await exchange(device)
        assert_native_copies(home, local, desktop_plain)
        history = local.prompt_db.get_prompt_history_entries(uid, page_size=20)["items"]
        assert history[1:] == previous

    # Download into an independent empty installation, close it, then read its file-backed
    # Library through ordinary mounted controls with the home unreachable.
    path = tmp_path / "fresh"
    async with chatbook(path, prompt_home) as (fresh, local):
        assert local.get_prompt(peer_recipe["uuid"]) is None
        await fresh.enroll()
        await exchange(fresh)
        await exchange(fresh)
        assert_native_copies(home, local, changed_peer_recipe)
    async with chatbook(path, prompt_home) as (reopened, local):

        def offline(_transport, request):
            raise httpx.ConnectError("test home is offline", request=request)

        async def async_offline(transport, request):
            return offline(transport, request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", offline)
        monkeypatch.setattr(
            httpx.AsyncHTTPTransport, "handle_async_request", async_offline
        )
        with pytest.raises(httpx.ConnectError, match="offline"):
            home.get(PROMPTS + "/")
        for original in (changed_peer_plain, changed_peer_recipe):
            row = local.get_prompt(original["uuid"])
            async with reopened.screen("library") as (screen, pilot):
                await _open_prompt_editor(screen, pilot, row["id"])
                assert (
                    screen.query_one("#library-prompt-name", Input).value
                    == original["name"]
                )
                body = screen.query_one("#library-prompt-user", TextArea)
                body.scroll_visible(animate=False, immediate=True)
                await pilot.pause()
                assert body.region.area and body.region.overlaps(screen.region)
                assert body.text == original["user_prompt"]
                if original["artifact_type"] == "recipe":
                    assert body.read_only


async def test_lost_home_reply_replays_one_exact_write_after_a_newer_offline_edit(
    prompt_home, tmp_path, monkeypatch
):
    home, _, _ = prompt_home
    directory = tmp_path / "returning"
    request = ReadingTransport.request
    attempts = []

    async with chatbook(directory, prompt_home) as (device, local):
        await device.enroll()
        await exchange(device)
        own = local.create_prompt(
            {
                "name": "After the storm",
                "details": "First edit",
                "user_prompt": "Keep this line.",
            }
        )
        uid = own["uuid"]
        endpoint = f"{SYNC}/items/{uid}"

        async def lose_committed_reply(transport, method, path, **kwargs):
            response = await request(transport, method, path, **kwargs)
            if method == "PUT" and path == endpoint:
                attempts.append(kwargs["json"])
                raise ConnectionError("lost reply from committed Prompt write")
            return response

        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", lose_committed_reply)
            with pytest.raises(ConnectionError, match="lost reply"):
                await exchange(device)
        [sent] = attempts
        accepted = home_prompt(home, uid)
        assert product_fields(accepted) == product_fields(own)

    async with chatbook(directory, prompt_home) as (restarted, local):
        latest = local.update_prompt(uid, {"details": "Written before the retry"})

        async def record_retries(transport, method, path, **kwargs):
            if method == "PUT" and path == endpoint:
                attempts.append(kwargs["json"])
            return await request(transport, method, path, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", record_retries)
            await exchange(restarted)
            await exchange(restarted)
        assert attempts[1] == sent
        assert attempts[-1]["mutation_id"] != sent["mutation_id"]
        assert home_prompt(home, uid)["version"] == accepted["version"] + 1
        assert_native_copies(home, local, latest)
        assert await exchange(restarted, review=True) == []


async def test_first_link_from_an_offline_copy_and_later_conflicts_recheck_both_versions(
    prompt_home, tmp_path
):
    home, _, _ = prompt_home
    primary = tmp_path / "primary"
    restored = tmp_path / "restored"
    restored.mkdir()
    async with chatbook(primary, prompt_home) as (device, local):
        own = local.create_prompt(
            {
                "name": "Field notebook",
                "system_prompt": "Original",
                "keywords": ["travel"],
            }
        )
        uid = own["uuid"]
        with (
            closing(sqlite3.connect(primary / "prompts.db")) as source,
            closing(sqlite3.connect(restored / "prompts.db")) as copy,
        ):
            source.backup(copy)
        await device.enroll()
        await exchange(device)
        await exchange(device)
        assert_native_copies(home, local, own)

    async with chatbook(restored, prompt_home) as (device, local):
        local.update_prompt(uid, {"system_prompt": "Offline before first link"})
        await device.enroll()
        await exchange(device)
        await exchange(device)
        [first] = await exchange(device, review=True)
        assert (
            first["id"] == uid
            and first["local"]["system_prompt"] == "Offline before first link"
        )
        assert (
            first["record"]["system_prompt"]
            == home_prompt(home, uid)["system_prompt"]
            == "Original"
        )
        home_edit = (
            home.put(
                f"{PROMPTS}/{uid}",
                json={
                    "name": own["name"],
                    "system_prompt": "Home changed during review",
                },
            )
            .raise_for_status()
            .json()
        )
        with pytest.raises(ReadingUnavailable):
            await exchange(device, review=True, decision=(first, "local"))
        await exchange(device)
        [fresh] = await exchange(device, review=True)
        assert fresh["record"]["system_prompt"] == home_edit["system_prompt"]
        await exchange(device, review=True, decision=(fresh, "home"))
        assert_native_copies(home, local, home_edit)

        local.update_prompt(uid, {"details": "Independent desktop edit"})
        home.put(
            f"{PROMPTS}/{uid}",
            json={
                "name": own["name"],
                "details": "Independent home edit",
            },
        ).raise_for_status()
        await exchange(device)
        [concurrent] = await exchange(device, review=True)
        assert (
            concurrent["local"]["details"]
            == local.get_prompt(uid)["details"]
            == "Independent desktop edit"
        )
        assert (
            concurrent["record"]["details"]
            == home_prompt(home, uid)["details"]
            == "Independent home edit"
        )
        latest = local.update_prompt(uid, {"details": "Newer local edit during review"})
        with pytest.raises(ReadingUnavailable):
            await exchange(device, review=True, decision=(concurrent, "home"))
        await exchange(device)
        [fresh] = await exchange(device, review=True)
        await exchange(device, review=True, decision=(fresh, "local"))
        await exchange(device)
        assert_native_copies(home, local, latest)
        assert await exchange(device, review=True) == []


async def test_first_link_never_coalesces_two_native_uuids_with_the_same_name(
    prompt_home, tmp_path
):
    home, _, _ = prompt_home
    async with chatbook(tmp_path / "separate", prompt_home) as (device, local):
        name = "Oral history"
        own = local.create_prompt({"name": name, "user_prompt": "My outline."})
        peer = (
            home.post(PROMPTS, json={"name": name, "user_prompt": "Another outline."})
            .raise_for_status()
            .json()
        )
        assert peer["uuid"] != own["uuid"]
        await device.enroll()
        await exchange(device)
        await exchange(device)
        assert product_fields(home_prompt(home, peer["uuid"])) == product_fields(peer)
        assert product_fields(local.get_prompt(own["uuid"])) == product_fields(own)
        assert local.get_prompt(peer["uuid"]) is None
        assert home.get(f"{PROMPTS}/{own['uuid']}").status_code == 404
        assert await exchange(device, review=True)
        renamed = local.update_prompt(own["uuid"], {"name": "My oral history"})
        await exchange(device)
        assert_native_copies(home, local, renamed)
        assert_native_copies(home, local, peer)
        assert await exchange(device, review=True) == []
