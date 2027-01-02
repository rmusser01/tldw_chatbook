"""Exercise the real Studio and Runs navigation with a native Local owner."""

import asyncio
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, Static

from Tests.app_module_patches import patch_app_global
from Tests.UI.app_factory import swap_app_aliases
from Tests.UI.library_quit_guard_support import _settings_without_splash, _until
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from Tests.UI.test_research_studio_pane import prepare_studio
from tldw_chatbook.Research_Interop.local_research_engine import LocalResearchEngine
from tldw_chatbook.Research_Interop.local_research_service import LocalResearchService
from tldw_chatbook.Research_Interop.research_scope_service import ResearchScopeService
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Research_Window import ResearchWindow
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.research_screen import ResearchScreen
from tldw_chatbook.UI.Screens.research_workspace_screen import ResearchWorkspaceScreen

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def test_deep_research_launch_returns_to_exact_workspace_before_import(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    owner = LocalResearchService(tmp_path / "research.sqlite")
    scope = ResearchScopeService(local_service=owner, server_service=None)
    swap_app_aliases(app, local_research_service=owner, research_scope_service=scope)
    starts = []
    monkeypatch.setattr(
        ResearchWindow,
        "_start_local_engine",
        lambda _window, run_id: starts.append(run_id),
    )
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(84, 24)) as pilot:
            screen, _ = await open_chat(app, pilot)
            screen.query_one("#research-pane-mode-studio", Button).press()
            port, _, _ = await prepare_studio(screen, pilot, monkeypatch, "report")
            origin = screen.controller.selected_ref
            launch = screen.query_one("#research-studio-deep-research", Button)
            await _until(pilot, lambda: not launch.disabled, "Deep Research available")
            launch.press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-launch-query")),
                "launch question",
            )
            app.screen.query_one(
                "#research-launch-query", Input
            ).value = "What did the observatory record?"
            app.screen.query_one("#research-launch-confirm", Button).press()
            await _until(
                pilot,
                lambda: isinstance(app.screen, ResearchScreen) and starts,
                "native Runs detail selected",
            )
            run_id = starts[0]
            run = owner.get_run(run_id)
            assert (
                run["chat_handoff"]["research_workspace"]["origin"]["workspace_id"]
                == origin.workspace_id
            )
            assert not (await port.list_outputs(origin)).items
            owner.save_artifact(
                run_id,
                artifact_name="bundle.json",
                content_type="application/json",
                content={
                    "query": run["query"],
                    "report_markdown": "# Reviewed report\nNative findings.",
                    "source_count": 2,
                },
            )
            owner.complete_run(run_id)
            runs = app.screen
            runs.query_one("#research-refresh-runs", Button).press()
            returning = runs.query_one("#research-return-to-workspace", Button)
            await _until(pilot, lambda: returning.display, "return action")
            returning.press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-report-preview")),
                "Report preview",
            )
            assert "Native findings" in str(
                app.screen.query_one("#research-report-preview", Static).render()
            )
            assert not (await port.list_outputs(origin)).items
            app.screen.query_one("#research-report-save", Button).press()
            await _until(
                pilot,
                lambda: (
                    bool(app.screen.query("#research-studio-status"))
                    and "Saved a draft Report"
                    in str(
                        app.screen.query_one("#research-studio-status", Static).render()
                    )
                ),
                "draft saved in origin",
            )
            outputs = (await port.list_outputs(origin)).items
            assert len(outputs) == 1
            record = await port.resolve_output(outputs[0])
            assert record["metadata"]["review_status"] == "draft"
            assert record["metadata"]["research_run_ref"]["run_id"] == run_id


@pytest.mark.parametrize("started_from", ["runs", "console"])
async def test_a_local_run_survives_leaving_its_screen_and_quits_resumable(
    tmp_path, monkeypatch, started_from
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    # Console needs the app's own gateway; nothing here sends a message.
    app.console_runtime.set_provider_gateway(None)
    owner = LocalResearchService(tmp_path / "research.sqlite")
    scope = ResearchScopeService(local_service=owner, server_service=None)
    swap_app_aliases(app, local_research_service=owner, research_scope_service=scope)
    monkeypatch.setattr(
        "tldw_chatbook.Tools.web_tool_impls.deep_search_pipeline_params", dict
    )
    monkeypatch.setattr(LocalResearchEngine, "_require_pipeline_params", lambda *_: None)
    owner.create_run(query="Earlier question")
    entered, next_step = [], asyncio.Event()

    async def phases(engine, run, _ledger, _limits):
        entered.append(run["id"])
        engine.service.update_run_progress(
            run["id"], status="running", progress_message="step one"
        )
        await next_step.wait()
        engine.service.update_run_progress(run["id"], progress_message="step two")
        await asyncio.Event().wait()

    monkeypatch.setattr(LocalResearchEngine, "_execute_phases", phases)

    async def show(pilot, route, screen_type):
        app.post_message(NavigateToScreen(route))
        await _until(pilot, lambda: isinstance(app.screen, screen_type), route)

    async def show_runs(pilot):
        await show(pilot, "research", ResearchScreen)
        await _until(pilot, lambda: app.screen.query(ResearchWindow), "Runs built")
        window = app.screen.query_one(ResearchWindow)
        await _until(pilot, lambda: window.runs, "Runs loaded")
        return window

    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 45)) as pilot:
            await open_chat(app, pilot)
            if started_from == "runs":
                origin = await show_runs(pilot)
                await origin.create_run({"query": "Long question"})
            else:
                await show(pilot, "chat", ChatScreen)
                origin = app.screen
                await _until(
                    pilot,
                    lambda: origin.query("#console-native-composer"),
                    "Console ready",
                )
                monkeypatch.setattr(
                    origin, "_current_console_conversation_id", lambda: "conversation"
                )
                await origin._console_command_research(
                    SimpleNamespace(args="Long question")
                )
            await _until(pilot, lambda: entered, "engine started")
            run_id = entered[0]

            await show(pilot, "research_workspace", ResearchWorkspaceScreen)
            if started_from == "runs":
                await _until(pilot, lambda: not origin.is_attached, "Runs closed")
            next_step.set()
            await _until(
                pilot,
                lambda: owner.get_run(run_id)["progress_message"] == "step two",
                "progress while away",
            )

            # Console is a reusable screen: leaving it only suspends it.
            if started_from == "runs":
                window = await show_runs(pilot)
                detail = window.query_one("#research-run-detail", Static)
                await _until(
                    pilot, lambda: "step two" in str(detail.render()), "run reattached"
                )
                window.query_one("#research-resume-run", Button).press()
                await _until(
                    pilot,
                    lambda: "already running" in window.status_message,
                    "Resume keeps the live engine",
                )
            assert entered == [run_id]

    run = owner.get_run(run_id)
    assert run["status"] == "running"
    # Quit gave the lease back, so Resume can claim the run at once.
    assert owner.claim_run(run_id, worker_id="next-launch", lease_seconds=60)
    owner.close()
