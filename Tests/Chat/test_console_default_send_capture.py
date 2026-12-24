"""TASK-40715 AC #2 in the real app: a second chat's Send while the first replies.

A private child builds the real ``TldwCli`` over the stock config template
(only first-run completion, no splash and an OpenAI fixture key are written on
top; the ``full_tools`` case also turns Full agent tools on), mounts it
headless, sends the first chat through the real composer, and holds that
provider call. A second chat then goes through the Console's own pre-send
capture. ``chat_api_call`` is the only replaced boundary.

``writable`` sends both chats, through that same pre-send capture, in one
workspace with two writable folder bindings; its config sets
``full_agent_tools_enabled = false``, so the one-time Full agent tools check
leaves that light set alone (TASK-43748).

``held_check`` gives the profile a folder binding, the check's signal, and
holds the check's config write: the first chat's Send waits for it, then goes
out once with the Full agent tools the check turned on (TASK-43755).
"""

import json

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

pytestmark = pytest.mark.bootstrap_profile

BUSY = "Workspace activity is busy; retry after it finishes."

_SCRIPT = r"""
import asyncio, functools, json, os, sys, threading
from pathlib import Path
from Tests import network_guard, real_profile_guard
from Tests.windows_private_fixture_runner import user_fixture_default_owner
network_guard.install()
real_profile_guard.install()
from loguru import logger
logger.remove()
MODE = sys.argv[2]


async def exercise():
    import pytest
    from Tests.Chat.test_automatic_provider_budget import response
    from Tests.Performance._stock_private_app_creators import OriginalPrivateAppCreators
    from Tests.UI.test_console_hook_review_send_freeze import _key, _until
    from tldw_chatbook import app as app_source
    from tldw_chatbook.Agents.full_agent_tools_upgrade import (
        FULL_AGENT_TOOLS_UPGRADE_MARKER,
    )
    from tldw_chatbook.Agents.plain_chat_tool_surface import light_surface_configured
    from tldw_chatbook.Chat import Chat_Functions
    from tldw_chatbook.Chat import console_ordinary_tree as ordinary
    from tldw_chatbook.Chat.console_configuration_preparation import (
        standard_console_configuration_sources,
    )
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )
    from tldw_chatbook.UI.Console_Modules.wiring import _precapture_turn_authority

    facts = {"captures": [], "calls": []}
    original = ordinary._capture_maximum

    def capture(tree, **kwargs):
        footprint = original(tree, **kwargs)
        configuration = tree.configuration
        facts["captures"].append({
            "opaque": footprint.opaque,
            "writes": sorted(str(scope.path) for scope in footprint.writes),
            "local_writes": sorted(
                name for name, effect in tree.local_maximum.items() if effect == "write"
            ),
            "agent_eligible": tree.agent_eligible,
            "personal_native": tree.personal_native,
            "personal_cached": tree.personal_service is not None,
            "other_providers": sorted(tree.other_maximum),
            "mcp_servers": sorted({row[1] for row in configuration.mcp_definition_sources}),
            "mcp_pending": configuration.mcp_capture_pending,
            "skill_pending": configuration.skill_capture_pending,
        })
        return footprint

    entered, release = threading.Event(), threading.Event()

    # Keep the dispatcher's signature: the trace verifier projects the final
    # provider values through inspect.signature(chat_api_call). A bare
    # ``**kwargs`` double made that fail, so every call's trace surface was an
    # omission and any tool-loop follow-up was refused (TASK-41310).
    @functools.wraps(Chat_Functions.chat_api_call)
    def reply(**kwargs):
        messages = kwargs.get("messages", kwargs.get("messages_payload", ())) or ()
        text = " ".join(
            str(m.get("content")) for m in messages
            if isinstance(m, dict) and m.get("role") == "user"
        )
        facts["calls"].append(text[-40:])
        if "first default chat" in text:
            entered.set()
            assert release.wait(60), "first chat was never released"
        result = response()
        result["choices"][0]["message"]["content"] = "default reply"
        return result

    patch = pytest.MonkeyPatch()
    patch.setattr(ordinary, "_capture_maximum", capture)
    patch.setattr(Chat_Functions, "chat_api_call", reply)
    creators = OriginalPrivateAppCreators(app_source, Path(os.environ["XDG_DATA_HOME"]).parent)
    creators.install()
    try:
        app = app_source.TldwCli()
    except BaseException:
        creators.close()
        raise
    creators.finish_construction(app)
    app._cli_no_splash = True
    runtime = app.console_runtime
    held, write_release = threading.Event(), threading.Event()
    parked = threading.Event()
    if MODE == "held_check":
        # TASK-43755: a workspace binding is the one-time Full agent tools
        # check's signal, so its boot worker writes the key; hold that write.
        from tldw_chatbook.Agents import full_agent_tools_upgrade as upgrade

        original_write = upgrade._write_full_agent_tools_on

        def held_write():
            held.set()
            assert write_release.wait(60), "the check's write was never released"
            return original_write()

        patch.setattr(upgrade, "_write_full_agent_tools_on", held_write)
        original_hold = upgrade.hold_send_until_checked

        async def parked_hold(pending, **kwargs):
            parked.set()  # the send is now waiting in the product's hold
            await original_hold(pending, **kwargs)

        patch.setattr(upgrade, "hold_send_until_checked", parked_hold)
        registry = app.workspace_registry_service
        registry.create_workspace(workspace_id="signal", name="Signal")
        project = Path(os.environ["XDG_DATA_HOME"]).parent / "project"
        project.mkdir()
        registry.add_folder_binding("signal", project)
    try:
        async with app.run_test(size=(140, 42)):
            assert await _until(lambda: getattr(app, "_initial_screen_pushed", False), 30)
            await asyncio.wait_for(asyncio.shield(app._initial_screen_setup_task), 30)
            screen = runtime.view
            controller = screen._ensure_console_chat_controller()
            store = controller.store
            def attached_with_boot_profile():
                if not screen._console_attach_reconciled or screen._console_attach_reconcile_running:
                    return False
                if MODE != "writable":
                    return True
                # Let stock startup detect legacy tool use on the fresh profile,
                # before the test adds its first writable workspace bindings.
                gate = app._boot_worker_gate
                return (
                    gate is not None
                    and not gate.is_closed
                    and FULL_AGENT_TOOLS_UPGRADE_MARKER not in gate.pending + gate.in_flight
                )

            assert await _until(attached_with_boot_profile, 30)

            async def send(session, text):
                prepared = await _precapture_turn_authority(screen, session.id)
                with prepared():
                    configuration = screen._session._build_console_turn_execution_context(
                        session.id)
                    return await asyncio.wait_for(controller.submit_draft(
                        text, session_id=session.id, configuration=configuration), 60)

            if MODE == "writable":
                assert app.local_workspace_db.is_agent_backfill_complete(
                    FULL_AGENT_TOOLS_UPGRADE_MARKER
                )
                assert light_surface_configured()
                registry = app.workspace_registry_service
                registry.create_workspace(workspace_id="shared", name="Shared")
                for name in ("project", "second-project"):
                    project = Path(os.environ["XDG_DATA_HOME"]).parent / name
                    project.mkdir()
                    registry.add_folder_binding("shared", project, allow_write=True)
                    facts.setdefault("binding_roots", []).append(str(project.resolve()))
                state = ProjectInstructionControlState.legacy_disabled()
                first, other = (
                    store.create_session(workspace_id="shared", project_instruction_state=state)
                    for _ in range(2)
                )
            else:
                first = store.ensure_session()
            # A Send made while startup's skill sources are still cold captures
            # OPAQUE by design (pending capture); measure the settled Console.
            assert await _until(lambda: standard_console_configuration_sources(
                app, store, controller, session_id=first.id), 30)
            facts["first_agent_eligible"] = controller._agent_dispatch_is_eligible(first, prefill=None)
            if MODE == "writable":
                first_send = asyncio.ensure_future(send(first, "first default chat"))
            else:
                composer = screen._console_composer_or_none()
                composer.load_draft("first default chat")
                composer.screen.set_focus(composer)
                assert await _until(lambda: app.focused is composer, 5)
                if MODE == "held_check":
                    assert await _until(held.is_set, 30), facts
                    notices = []
                    app.notify = lambda message, **_kwargs: notices.append(str(message))
                    parked.clear()  # only this Enter's hold counts
                _key(app, "enter", "\r")
                if MODE == "held_check":
                    # Positive signal, not a fixed sleep: under load the send
                    # may not have reached the hold yet (r31 review 2).
                    assert await _until(parked.is_set, 30), facts
                    facts["calls_while_held"] = list(facts["calls"])
                    facts["notices_while_held"] = list(notices)
                    write_release.set()
            assert await _until(entered.is_set, 60), facts
            if MODE != "writable":
                # Only now: a new chat would otherwise take the composer's Send.
                other = store.create_session(workspace_id=first.workspace_id)
            try:
                result = await send(other, "second default chat")
                facts["second"] = [result.accepted, result.visible_copy]
                if result.accepted:
                    # Both provider calls are open at once: real concurrency.
                    facts["concurrent"] = await _until(
                        lambda: any("second default chat" in c for c in facts["calls"]), 30)
            finally:
                release.set()
            if MODE == "writable":
                await first_send
            assert await _until(lambda: not runtime._ordinary_turns, 30)
            runs = controller._agent_bridge._db.list_runs(first.persisted_conversation_id)
            facts["first_runs"] = sorted([row["agent_kind"], row["status"]] for row in runs)
            facts["trace_omissions"] = app.chachanotes_db.get_connection().execute(
                "SELECT COUNT(*) FROM console_trace_surface_nodes "
                "WHERE reference_kind = 'omission'"
            ).fetchone()[0]
    finally:
        release.set()
        write_release.set()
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
        '[chat_defaults]\nprovider="openai"\nmodel="gpt-4o-mini"\n'
        + ("[tools]\nfull_agent_tools_enabled=true\n" if MODE == "full_tools" else "")
        # TASK-43748: workspace bindings are the one-time Full agent tools
        # check's signal (TASK-34100.5.3.2). When the check reads them, its
        # config write turns Full agent tools on (the first send waits for
        # it, TASK-43755; ``held_check`` pins that); when it ran before they
        # existed it does not. This case measures the light set with
        # writable bindings, so it keeps the light set explicitly, as a user
        # can.
        + ("[tools]\nfull_agent_tools_enabled=false\n" if MODE == "writable" else ""),
        encoding="utf-8",
    )
    selected.chmod(0o600)
    asyncio.run(asyncio.wait_for(exercise(), timeout=300))
"""


@pytest.mark.parametrize(
    "surface",
    [
        "default",
        "writable",
        "full_tools",
        "held_check",
    ],
)
def test_default_config_second_chat_reaches_provider_while_first_reply_runs(
    tmp_path, surface
):
    _run(tmp_path, "default_send", surface, script=_SCRIPT, timeout=360)
    log = (tmp_path / "restart-output.log").read_text(
        encoding="utf-8", errors="replace"
    )
    facts = json.loads(log.split("FACTS ", 1)[1].splitlines()[0])
    why = json.dumps(facts, sort_keys=True)  # untruncated in a failure
    first = facts["captures"][0]
    assert facts["first_agent_eligible"] and first["agent_eligible"], why
    assert facts["first_runs"] == [["primary", "done"]], why
    # The double keeps the dispatcher's signature, so the captured surface is
    # the real one, not an omission placeholder (TASK-41310).
    assert facts["trace_omissions"] == 0, why
    if surface in ("default", "writable"):
        # Nothing the light surface offers is undeclarable or writes the
        # project: both chats run, their provider calls open at once.
        assert not first["opaque"], why
        assert facts["second"][0] is True, why
        assert facts["concurrent"], why
    if surface == "writable":
        # No local write tool is offered, so the maximum counts none; the run
        # log's per-run directory is private storage, not a project write.
        # The real composition still binds and replies (first_runs).
        assert first["local_writes"] == [], why
        assert len(facts["binding_roots"]) == 2, why
        assert not set(first["writes"]) & set(facts["binding_roots"]), why
    if surface == "held_check":
        # TASK-43755 (owner decision 2026-12-03, "Hold until the check lands"):
        # the Send pressed while the check's config write was held waited for
        # it, without a refusal, then went out once with the set the check
        # chose, Full agent tools, which the second chat's BUSY confirms.
        assert facts["calls_while_held"] == [], why
        assert facts["notices_while_held"] == [], why
        assert facts["calls"] == ["first default chat"], why
    if surface in ("full_tools", "held_check"):
        # Full agent tools still count Canvas and chatbook's MCP tools up front.
        assert first["opaque"], why
        assert "canvas" in first["other_providers"], why
        assert "builtin:tldw_chatbook" in first["mcp_servers"], why
        assert facts["second"] == [False, BUSY], why
