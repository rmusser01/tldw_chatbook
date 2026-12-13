"""Exchange native prompts and recipes via startup and real minute callbacks."""

from contextlib import closing
import sqlite3

import pytest

from Tests.Sync_Interop import test_automatic_reading_live as timer
from Tests.Sync_Interop import test_prompt_artifacts_live as pair
from Tests.Sync_Interop.test_settings_binary_companion import settings

pytestmark = pair.pytestmark
reading_home = pair.reading_home
prompt_home = pair.prompt_home
isolated_replica_keys = timer.isolated_replica_keys
PROMPTS = pair.PROMPTS


async def toggle(device):
    await settings(
        device, "#settings-automatic-prompts", "Automatic prompt sync…", allow_hold=True
    )


async def startup(device):
    app = timer.TimedReading(device)
    async with app.run_test():
        await app.tick()


@pytest.mark.timeout(1800)
async def test_automatic_prompts_recipes_edits_restart_and_stop(prompt_home, tmp_path):
    home, _, _ = prompt_home
    desktop = tmp_path / "desktop"
    async with pair.chatbook(desktop, prompt_home) as (device, local):
        plain = local.create_prompt(
            dict(
                name="Desktop",
                user_prompt="  Café 🪶\r\n{{topic}}  ",
                keywords=["coast"],
            )
        )
        recipe = local.create_prompt(pair.chatbook_recipe())
        other = (
            home.post(
                PROMPTS,
                json=dict(
                    name="Home",
                    author="",
                    system_prompt=None,
                    user_prompt="",
                    keywords=["ocean"],
                ),
            )
            .raise_for_status()
            .json()
        )
        foreign = (
            home.post(PROMPTS, json=pair.server_recipe()).raise_for_status().json()
        )
        a, b, uid = plain["uuid"], other["uuid"], foreign["uuid"]
        await device.enroll()
        await settings(
            device, "#settings-prompts", "Prompts and recipes…", allow_hold=True
        )
        await toggle(device)
        control = device.app.reading_bookmark_sync
        assert control.capture_automatic_prompts().active
        assert (
            local.get_prompt(uid) is None
            and home.get(f"{PROMPTS}/{a}").status_code == 404
        )
        app = timer.TimedReading(device)
        async with app.run_test():
            await app.tick()
            for original in (plain, recipe, other, foreign):
                pair.assert_native_copies(home, local, original)
            changed = local.update_prompt(
                recipe["uuid"], pair.chatbook_recipe(reverse=True)
            )
            revised = (
                home.put(f"{PROMPTS}/{uid}", json=pair.server_recipe(reverse=True))
                .raise_for_status()
                .json()
            )
            local_edit = local.update_prompt(
                b,
                dict(
                    name="Edited on desktop",
                    user_prompt="Read\n  exactly.",
                    keywords=[],
                ),
            )
            home_edit = (
                home.put(
                    f"{PROMPTS}/{a}",
                    json=dict(
                        name="Desktop", details="Edited on home", keywords=["new"]
                    ),
                )
                .raise_for_status()
                .json()
            )
            # Neither product is manually synced. Wait for the real interval.
            await app.tick()
            for row in (changed, revised, local_edit, home_edit):
                pair.assert_native_copies(home, local, row)
        [db] = (tmp_path / "home" / "users").rglob("user_prompts_v2*.sqlite")
        with closing(sqlite3.connect(db)) as conn:
            for row in (changed, revised):
                (raw,) = conn.execute(
                    "SELECT prompt_definition_json FROM Prompts WHERE uuid=?",
                    (row["uuid"],),
                ).fetchone()
                assert raw == local.get_prompt(row["uuid"])["prompt_definition"]
        assert changed["prompt_definition"].endswith("\n")
        device.app.local_workspace_db.close()

    home.delete(f"{PROMPTS}/{uid}").raise_for_status()
    async with pair.chatbook(desktop, prompt_home) as (device, local):
        assert pair.product_fields(local.get_prompt(uid)) == pair.product_fields(
            revised
        )
        await startup(device)
        assert local.get_prompt(uid) is None
        tombstone = local.get_prompt(uid, include_deleted=True)
        assert tombstone["deleted"]
        local.restore_deleted_prompt(uid, expected_version=tombstone["version"])
        local.update_prompt(a, {"details": "Private desktop edit"})
        home.put(
            f"{PROMPTS}/{a}", json=dict(name="Desktop", details="Independent home edit")
        ).raise_for_status()
        await startup(device)
        pair.assert_native_copies(home, local, revised)
        [conflict] = await pair.exchange(device, review=True)
        assert conflict["local"]["details"] == "Private desktop edit"
        assert conflict["record"]["details"] == "Independent home edit"
        assert local.get_prompt(a)["details"] != pair.home_prompt(home, a)["details"]
        await toggle(device)
        control = device.app.reading_bookmark_sync
        assert control.capture_automatic_prompts().grant is None
        assert control.capture_prompts().selected
        local.update_prompt(b, {"details": "Local after stop"})
        home.put(
            f"{PROMPTS}/{uid}",
            json=dict(name=revised["name"], details="Home after stop"),
        ).raise_for_status()
        await startup(device)
        pair.assert_native_copies(home, local, changed)
        assert pair.product_fields(pair.home_prompt(home, b)) == pair.product_fields(
            local_edit
        )
        assert pair.product_fields(local.get_prompt(uid)) == pair.product_fields(
            revised
        )
        assert control.last_automatic_prompts is None
        device.app.local_workspace_db.close()
