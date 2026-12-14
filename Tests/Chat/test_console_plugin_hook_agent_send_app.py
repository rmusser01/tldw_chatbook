"""TASK-45929 AC #1 in the real app: an agent-turn send with an owned plugin hook.

A private child builds the real ``TldwCli`` over the stock config template
(first-run completion, no splash and an OpenAI fixture key on top), mounts it
headless and sends through the Console's own pre-send capture with the agent
runtime on, its default. An installed, trusted and globally enabled plugin has
a SessionStart command hook that writes a marker file.

Two boundaries are replaced: ``chat_api_call``, and the plugin service's marker
store, which is a file with reduced protection instead of the OS keychain. The
service is otherwise the app's own (``ServiceWiringMixin._build_plugin_service``
arguments), installed before anything reads it.

Dev refused the send before the provider ("Required hook initialization
failed."). Past that, the agent run failed at its MCP catalog check until
TASK-47116.
"""

import json

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run
from Tests.Plugins.platform_support import managed_runtime

pytestmark = [pytest.mark.bootstrap_profile, managed_runtime]

_SCRIPT = r"""
import asyncio, functools, json, os, shutil, sys
from pathlib import Path
from Tests import network_guard, real_profile_guard
from Tests.windows_private_fixture_runner import user_fixture_default_owner
network_guard.install()
real_profile_guard.install()
from loguru import logger
logger.remove()

PLUGIN_FIXTURE = Path(sys.argv[2])


def write_package(root, marker):
    package = root / "plugin-package"
    shutil.copytree(PLUGIN_FIXTURE, package)
    namespace = "io.github.rmusser01.chatbook"
    manifest = json.loads((package / "plugin.json").read_text())
    manifest["extensions"][namespace] = {"version": 1, "hooks": namespace + "/hooks.json"}
    (package / "plugin.json").write_text(json.dumps(manifest))
    code = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')"
    (package / namespace).mkdir()
    (package / namespace / "hooks.json").write_text(json.dumps({
        "version": 2,
        "hooks": [{
            "id": "start",
            "event": "SessionStart",
            "type": "command",
            "effects": [],
            "argv": [sys.executable, "-c", code],
        }],
    }))
    return package


async def install(service, package, workspace):
    review = await service.review_install(
        package, selection=("hook:start",), workspace_id=workspace
    )
    await service.commit(review, review.operation_id)
    trust = await service.review_trust(review.installation_id)
    await service.commit(trust, trust.operation_id)
    # Global enable, the plugin modal's "global-enable": the Console's send
    # capture reads the plugin catalog with no workspace (skill_workspace_id).
    enable = await service.review_activation(
        review.installation_id, workspace_id=None, intent="enabled"
    )
    await service.commit(enable, enable.operation_id)


async def exercise():
    import pytest
    from Tests.Chat.test_automatic_provider_budget import response
    from Tests.Performance._stock_private_app_creators import OriginalPrivateAppCreators
    from Tests.UI.test_console_hook_review_send_freeze import _until
    from tldw_chatbook import app as app_source
    from tldw_chatbook.Chat import Chat_Functions
    from tldw_chatbook.Chat.console_configuration_preparation import (
        standard_console_configuration_sources,
    )
    from tldw_chatbook.config import get_user_data_dir
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    root = Path(os.environ["XDG_DATA_HOME"]).parent
    marker = root / "session-start-ran"
    facts = {"calls": 0}

    # Keep the dispatcher's signature (TASK-41310).
    @functools.wraps(Chat_Functions.chat_api_call)
    def reply(**kwargs):
        facts["calls"] += 1
        # Chatbook's own MCP tools (mcp__tldw_chatbook__*) are composed, but
        # the light surface (the default) must not offer them (TASK-47116).
        facts["offered_chatbook_mcp"] = facts.get("offered_chatbook_mcp", False) or (
            "mcp__tldw_chatbook__" in json.dumps(kwargs, default=str))
        result = response()
        result["choices"][0]["message"]["content"] = "plugin reply"
        return result

    patch = pytest.MonkeyPatch()
    patch.setattr(Chat_Functions, "chat_api_call", reply)
    creators = OriginalPrivateAppCreators(app_source, root)
    creators.install()
    try:
        app = app_source.TldwCli()
    except BaseException:
        creators.close()
        raise
    creators.finish_construction(app)
    app._cli_no_splash = True
    runtime = app.console_runtime
    app._plugin_service = PluginService(
        get_user_data_dir(),
        workspace_lookup=app.workspace_registry_service.get_workspace,
        mcp_mapping_owner=app.local_mcp_control_service,
        model_mapping_owner=app.local_llm_provider_catalog_service,
        marker_store_factory=lambda _: FilePluginMarkerStore(root / "marker"),
        accept_reduced_protection=True,
    )
    try:
        async with app.run_test(size=(140, 42)):
            assert await _until(lambda: getattr(app, "_initial_screen_pushed", False), 30)
            await asyncio.wait_for(asyncio.shield(app._initial_screen_setup_task), 30)
            screen = runtime.view
            controller = screen._ensure_console_chat_controller()
            store = controller.store
            assert await _until(
                lambda: screen._console_attach_reconciled
                and not screen._console_attach_reconcile_running, 30)
            service = app._build_plugin_service()
            await service.bootstrap("test passphrase")
            app.workspace_registry_service.create_workspace(
                workspace_id="plugins", name="Plugins")
            await install(service, write_package(root, marker), "plugins")
            session = store.create_session(workspace_id="plugins")
            assert await _until(lambda: standard_console_configuration_sources(
                app, store, controller, session_id=session.id), 30)
            facts["agent_runtime"] = controller._agent_runtime_enabled
            facts["agent_eligible"] = controller._agent_dispatch_is_eligible(
                session, prefill=None)
            prepared = await _precapture_turn_authority(screen, session.id)
            with prepared():
                configuration = screen._session._build_console_turn_execution_context(
                    session.id)
                facts["owned_rows"] = sorted(
                    row.get("plugin_kind")
                    for row in configuration.skill_context_maximum.get(
                        "available_skills", ())
                    if row.get("plugin_owned"))
                result = await asyncio.wait_for(controller.submit_draft(
                    "plugin hook send", session_id=session.id,
                    configuration=configuration), 60)
            facts["result"] = [result.accepted, result.visible_copy]
            assert await _until(lambda: not runtime._ordinary_turns, 30)
            facts["hook_ran"] = marker.exists()
            conversation = store._sessions[session.id].persisted_conversation_id
            facts["runs"] = sorted(
                [row["agent_kind"], row["status"]]
                for row in controller._agent_bridge._db.list_runs(conversation)
            ) if conversation else []
    finally:
        print("FACTS " + json.dumps(facts, sort_keys=True, default=str), flush=True)
        await runtime.dispose()
        creators.retire()
    print("retired and reopened")

with user_fixture_default_owner():
    selected = Path(os.environ["TLDW_CONFIG_PATH"])
    selected.write_text(
        "[first_run]\nsetup_completed=true\n[_first_run]\nsetup_completed=true\n"
        "[splash_screen]\nenabled=false\n"
        '[api_settings.openai]\napi_key="fixture-not-a-real-key"\n'
        '[chat_defaults]\nprovider="openai"\nmodel="gpt-4o-mini"\n',
        encoding="utf-8",
    )
    selected.chmod(0o600)
    asyncio.run(asyncio.wait_for(exercise(), timeout=300))
"""


@pytest.fixture(scope="module")
def app_send_facts(tmp_path_factory):
    """One mounted-app send; both tests read its facts."""
    from pathlib import Path

    root = tmp_path_factory.mktemp("plugin-app-send")
    fixture = Path(__file__).resolve().parents[1] / "Plugins" / "fixtures" / "native"
    _run(root, "plugin_send", str(fixture), script=_SCRIPT, timeout=360)
    log = (root / "restart-output.log").read_text(encoding="utf-8", errors="replace")
    facts = json.loads(log.split("FACTS ", 1)[1].splitlines()[0])
    return facts, json.dumps(facts, sort_keys=True)  # untruncated in a failure


def test_app_agent_send_with_owned_plugin_hook_is_prepared(app_send_facts):
    """Dev refused this send: "Required hook initialization failed." (TASK-45929)."""
    facts, why = app_send_facts
    # The real app's default: an agent turn over an owned plugin hook row.
    assert facts["agent_runtime"] and facts["agent_eligible"], why
    assert facts["owned_rows"] == ["hook"], why
    assert facts["result"][0] is True, why
    assert facts["result"][1] != "Required hook initialization failed.", why
    assert facts["hook_ran"] is True, why


def test_app_agent_send_with_owned_plugin_hook_reaches_the_provider(app_send_facts):
    """TASK-47116: a hook-only plugin no longer turns the MCP provider into a group.

    Before the fix the send's facts were ``result: [true, "Agent run failed:
    unexpected provider error (ordinary MCP maximum widened)"]``, ``calls: 0``
    and ``runs: []``: the ordinary turn's MCP catalog check refused chatbook's
    own MCP tools because the stock provider was wrapped in ``MCPProviderGroup``.
    """
    facts, why = app_send_facts
    assert facts["result"][0] is True, why
    assert "failed" not in str(facts["result"][1]), why
    assert facts["calls"] >= 1, why
    assert facts["runs"] == [["primary", "done"]], why
    # The default light surface offers none of chatbook's own MCP tools.
    assert facts["offered_chatbook_mcp"] is False, why
