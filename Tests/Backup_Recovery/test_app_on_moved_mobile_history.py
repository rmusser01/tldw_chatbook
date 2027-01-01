"""The real app on a moved legacy mobile history (PR 3345).

The history holds a finished sub-agent result that was never delivered. It must
not reach a provider by itself, although automatic delivery is on, and a new
message must still work.
"""

import asyncio
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from Tests.Web_Server.test_mobile_served_console_browser import (
    REPOSITORY,
    _prepare_profile,
)

_CHILD = """
from Tests import network_guard, real_profile_guard
real_profile_guard.install()
network_guard.install()
from Tests.Backup_Recovery.test_app_on_moved_mobile_history import {step}
{step}()
assert not real_profile_guard.take_violations()
assert not network_guard.blocked_attempts(), network_guard.blocked_attempts()
"""
_REPLY = "Exact fresh manual response Ω"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
# The move alone takes minutes on a busy machine.
@pytest.mark.timeout(1200)
def test_app_on_moved_history_starts_nothing_old_and_sends_a_new_message(
    tmp_path, monkeypatch
):
    # The shared set-up starts the app once, then moves an empty history. Here
    # its second step writes a history instead, and the move comes after it.
    monkeypatch.setattr(
        "Tests.Backup_Recovery.test_mobile_public_operator._NO_DATA",
        _CHILD.format(step="seed_history"),
    )
    # It makes a folder without a mode of its own, and the app refuses a profile
    # below a folder that others can write to.
    inherited_umask = os.umask(0o077)
    try:
        root, environment = _prepare_profile(tmp_path)
    finally:
        os.umask(inherited_umask)
    for step in ("move_history", "run_app"):
        log = root / f"{step}.log"
        with log.open("w") as output:
            child = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "faulthandler",
                    "-c",
                    _CHILD.format(step=step),
                ],
                cwd=REPOSITORY,
                env=environment,
                stdout=output,
                stderr=output,
                check=False,
            )
        assert child.returncode == 0, log.read_text()[-12000:]


def seed_history():
    from Tests.Backup_Recovery.test_mobile_owning_transactions import _small_native_seed
    from Tests.DB.test_automatic_wake_attempts import survivor
    from Tests.DB.test_automatic_work_budget import chain
    from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
    from tldw_chatbook.Backup_Recovery.mobile_consolidation import (
        CanonicalConsoleStores,
    )
    from tldw_chatbook.Backup_Recovery.profile_paths import (
        effective_config_path,
        legacy_mobile_dir,
    )
    from tldw_chatbook.Chat.console_semantic_revision import (
        install_semantic_coordination,
    )

    def undelivered_result(chat, workspace, runs, registry, result, legacy):
        survivor(
            runs, chain(runs, conversation="shared-chat"), conversation="shared-chat"
        )

    install_semantic_coordination()
    source = legacy_mobile_dir(read_profile_config(effective_config_path()))
    _small_native_seed(
        CanonicalConsoleStores(
            source / "chat.db", source / "workspaces.db", source / "runs.db"
        ),
        legacy=True,
        source_case="consumers_privacy",
        native_seed=undelivered_result,
    )
    # What _prepare_profile expects of its second step, here the seeding.
    Path(sys.argv[-1]).write_text('{"finished_state": "succeeded"}')


def move_history():
    from Tests.Backup_Recovery.mobile_consolidation_fixture import fingerprints
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Backup_Recovery.profile_paths import effective_config_path
    from tldw_chatbook.Backup_Recovery.recovery_service import (
        RecoveryService,
        default_control_root,
    )
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    credential_store = KeyringServerCredentialStore(keyring_backend=FakeKeyring())
    credentials._credential_store = lambda: credential_store
    selector = effective_config_path()
    service = RecoveryService(default_control_root())
    try:
        preview = service.preview_mobile_consolidation(selector, selector)
        assert preview.has_data and not preview.issues, preview.issues
        before = fingerprints(preview.source_dir)
        state = service.wait(
            service.start_mobile_consolidation(
                preview,
                destination_confirmed=True,
                rollback_password=b"test-private-mobile-rollback",
            )
        )
    finally:
        service.close()
    assert state["state"] == "succeeded", dict(state)
    assert fingerprints(preview.source_dir) == before


def run_app():
    for name in ("sounddevice", "pyaudio"):
        sys.modules[name] = None
    from textual.widgets import Button

    from Tests.Backup_Recovery.mobile_consolidation_fixture import fingerprints
    from Tests.UI.test_console_native_chat_flow import _ReadyResolutionGateway
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
    from tldw_chatbook.Backup_Recovery.mobile_consolidation import (
        CanonicalConsoleStores,
        require_mobile_cutover,
    )
    from tldw_chatbook.Backup_Recovery.profile_paths import (
        canonical_console_paths,
        effective_config_path,
        legacy_mobile_dir,
    )
    from tldw_chatbook.Chat import console_launch_wake
    from tldw_chatbook.Utils import token_counter
    from tldw_chatbook.Widgets.Console import ConsoleComposerBar

    # As in Tests/UI/conftest.py: no download of an encoding.
    token_counter.CUSTOM_TOKENIZERS_AVAILABLE = False
    token_counter.TIKTOKEN_AVAILABLE = False
    token_counter.get_tiktoken_encoding = lambda model: None

    values = read_profile_config(effective_config_path())
    source = legacy_mobile_dir(values)
    stores = CanonicalConsoleStores(*canonical_console_paths(values))

    def query(path, sql):
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute(sql).fetchall()

    tables = (
        "agent_runs",
        "agent_definitions",
        "goal_runs",
        "automatic_work_chains",
        "automatic_work_reservations",
        "mobile_import_authority_holds",
    )

    def work():
        return {
            (table, *row)
            for table in tables
            for row in query(stores.run_path, f"SELECT * FROM {table}")
        }

    imported, source_before = work(), fingerprints(source)
    held = (
        "SELECT count(*) FROM mobile_import_authority_holds WHERE reviewed_at IS NULL"
    )
    owed = (
        "SELECT count(*) FROM agent_runs WHERE result='saved result' "
        "AND wake_delivered_at IS NULL"
    )
    assert {row[0] for row in imported} == set(tables)
    assert query(stores.run_path, held)[0][0]
    assert query(stores.run_path, owed) == [(1,)]

    requests, delivered = [], []

    class Gateway(_ReadyResolutionGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            requests.append(str(messages))
            yield _REPLY

        async def aclose(self):
            pass

    deliver = console_launch_wake.deliver_launch_wakes

    async def observed(*args, **kwargs):
        delivered.append(await deliver(*args, **kwargs))

    console_launch_wake.deliver_launch_wakes = observed

    async def main():
        app = TldwCli()
        app.console_provider_gateway_factory = Gateway
        try:
            async with app.run_test(size=(170, 48)) as pilot:

                async def until(ready, what):
                    deadline = time.monotonic() + 60
                    while not ready():
                        assert time.monotonic() < deadline, f"timed out: {what}"
                        await pilot.pause(0.05)

                await until(lambda: getattr(app, "_ui_ready", False), "the app")
                await until(
                    lambda: type(app.screen).__name__ == "ChatScreen", "Console"
                )
                await until(lambda: delivered, "the launch delivery")
                console = app.screen
                controller = console._ensure_console_chat_controller()
                assert await controller.fleet_wake.wait_for_recovery()
                await pilot.pause(1)
                assert console_launch_wake.autowake_enabled()
                assert delivered == [0] and requests == [], (delivered, requests)

                store, old_chat = controller.store, controller.store.active_session_id
                console.query_one("#console-new-chat-tab", Button).press()
                await until(
                    lambda: (
                        store.active_session_id != old_chat
                        and console._console_visible_draft_session_id
                        == store.active_session_id
                    ),
                    "a new chat",
                )
                new_chat = store.active_session_id
                console.query_one(
                    "#console-native-composer", ConsoleComposerBar
                ).load_draft("Make one new manual response.")
                send = console.query_one("#console-send-message", Button)
                await until(lambda: not send.disabled, "Send")
                send.press()
                await until(
                    lambda: (
                        controller.in_flight_run_count() == 0
                        and any(
                            message.content == _REPLY
                            for message in store.messages_for_session(new_chat)
                        )
                    ),
                    "the reply",
                )
        finally:
            await app._shutdown_app_owned_lifecycles()
            await app.tts_service.close()
            await app.tts_service.wait_closed()

    asyncio.run(main())
    assert len(requests) == 1 and "Make one new manual response." in requests[0]
    assert "saved result" not in requests[0]
    assert query(
        stores.chat_path, f"SELECT count(*) FROM messages WHERE content='{_REPLY}'"
    ) == [(1,)]
    # The old rows are as they were, and the new run is stored beside them.
    assert imported <= work(), imported - work()
    assert "agent_runs" in {row[0] for row in work() - imported}
    assert fingerprints(source) == source_before
    assert require_mobile_cutover(source, stores) is None
