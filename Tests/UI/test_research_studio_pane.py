"""Exercise Studio at the mounted Research destination."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from textual.content import Content
from textual.widgets import Button, Input, Select, Static

from Tests.app_module_patches import patch_app_global
from Tests.Research_Workspace.test_studio_models import SOURCE
from Tests.UI.app_factory import swap_app_aliases
from Tests.UI.library_quit_guard_support import (
    _ctrl_q,
    _prompt_title,
    _settings_without_splash,
    _until,
)
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from tldw_chatbook.app_research_workspace import (
    _STUDIO_OPERATIONS,
    has_unsaved_research_result,
)
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService
from tldw_chatbook.Research_Workspace.contracts import WorkspaceDataSource
from tldw_chatbook.Research_Workspace.studio_generation import StudioEvidence
from tldw_chatbook.Research_Workspace.studio_models import PRIMARY_RESEARCH_OUTPUT_KINDS
from tldw_chatbook.Research_Workspace.studio_mapping import StudioAvailability
from tldw_chatbook.UI.Research_Workspace_Modules.studio_output_card import (
    ResearchStudioOutputCard,
)
from tldw_chatbook.UI.Research_Workspace_Modules.studio_output_history import history_key


pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def prepare_studio(screen, pilot, monkeypatch, card):
    port = screen.controller.port_for_data_source(WorkspaceDataSource.LOCAL)
    sources = [replace(SOURCE, ref=screen.controller.selected_ref)]

    async def capture(ref):
        if ref != sources[0].ref:
            return ()
        return tuple(sources)

    async def evidence(request):
        return (
            StudioEvidence(request.retrieval_sources[0], "Observatory", "Readings"),
        )

    monkeypatch.setattr(port, "capture_chat_sources", capture)
    monkeypatch.setattr(port._studio.generator, "current_sources", capture)
    monkeypatch.setattr(port._studio.generator, "read_evidence", evidence)
    screen.query_one("#research-studio-provider", Input).value = "fixture"
    screen.query_one("#research-studio-model", Input).value = "model"
    screen.query_one("#research-studio-check-route", Button).press()
    create = screen.query_one(f"#research-studio-create-{card}", Button)
    await _until(pilot, lambda: not create.disabled, f"{card} available")
    return port, sources, create


async def start_output(app, screen, pilot, button, title):
    button.focus()
    await pilot.press("enter")
    await _until(
        pilot,
        lambda: bool(app.screen.query("#research-studio-generate")),
        "Studio options",
    )
    app.screen.query_one("#research-studio-title", Input).value = title
    app.screen.query_one("#research-studio-generate", Button).press()


async def test_studio_shows_all_primary_cards_and_canonical_owner_recovery(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _ = await open_chat(app, pilot)
            pane = screen.query_one("#research-studio-pane")
            assert len(pane.query(".research-studio-card")) == 5
            await _until(
                pilot,
                lambda: (
                    "Local Artifacts"
                    in str(
                        pane.query_one(
                            "#research-studio-availability-report", Static
                        ).render()
                    )
                ),
                "canonical owner availability",
            )
            for kind in PRIMARY_RESEARCH_OUTPUT_KINDS:
                key = kind.value.replace("_", "-")
                assert pane.query_one(f"#research-studio-create-{key}", Button).disabled
            assert "Local Artifacts" in str(
                pane.query_one("#research-studio-availability-report", Static).render()
            )
            assert "Local Study decks" in str(
                pane.query_one(
                    "#research-studio-availability-flashcards", Static
                ).render()
            )
            assert (
                pane.query_one("#research-studio-history", Select).value is Select.NULL
            )
            # Owner text can hold brackets. A tooltip parses markup when it shows.
            card = pane.query(ResearchStudioOutputCard).first()
            card.sync_availability(
                StudioAvailability(
                    False,
                    "Local [/b] owner",
                    None,
                    "gate",
                    "Needs [red]",
                    "Wait [/]",
                    "",
                )
            )
            assert (
                Content.from_markup(card.query_one(Button).tooltip).plain
                == str(card.query_one(Static).render())
                == "Local [/b] owner · Needs [red] Wait [/]"
            )


async def test_studio_shows_compare_gate_and_saves_to_canonical_history(
    tmp_path, monkeypatch
):
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.answer = "The observatory's result [S1]."
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _ = await open_chat(app, pilot)
            port, _, report = await prepare_studio(screen, pilot, monkeypatch, "report")
            compare = screen.query_one(
                "#research-studio-availability-compare-sources", Static
            )
            assert "two" in str(compare.render()).lower() or "2" in str(
                compare.render()
            )
            assert screen.query_one(
                "#research-studio-create-compare-sources", Button
            ).disabled
            await start_output(app, screen, pilot, report, "Observatory report")
            status = screen.query_one("#research-studio-status", Static)
            await _until(
                pilot,
                lambda: "Saved to Local Artifacts" in str(status.render()),
                "Saved receipt",
            )
            page = await port.list_outputs(screen.controller.selected_ref)
            assert len(page.items) == 1
            artifact = await port.resolve_output(page.items[0])
            assert artifact["name"] == "Observatory report"
            history = screen.query_one("#research-studio-history", Select)
            await _until(
                pilot,
                lambda: history.value == history_key(page.items[0]),
                "canonical output selected",
            )
            for width, height in (
                (160, 40),
                (120, 30),
                (100, 30),
                (84, 24),
                (80, 24),
                (60, 20),
            ):
                await pilot.resize_terminal(width, height)
                if not screen.query_one("#research-studio-pane").display:
                    screen.query_one("#research-pane-mode-studio", Button).press()
                    await pilot.pause()
                history.focus()
                await pilot.pause()
                assert app.focused is history
                assert history.value == history_key(page.items[0])
                assert history.region.y >= 0 and history.region.bottom <= height


async def test_studio_blocks_workspace_switch_during_generation_then_retries(
    tmp_path, monkeypatch
):
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    app.workspace_registry_service.create_workspace(
        workspace_id="z-project", name="Z project"
    )
    provider.hold = True
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(60, 20)) as pilot:
            screen, _ = await open_chat(app, pilot)
            screen.query_one("#research-pane-mode-studio", Button).press()
            port, _, create = await prepare_studio(
                screen, pilot, monkeypatch, "summary"
            )
            await start_output(app, screen, pilot, create, "Narrow summary")
            await asyncio.wait_for(provider.started.wait(), 8)
            running_ref = screen.controller.selected_ref
            picker = screen.query_one("#research-workspace-picker", Select)
            other = replace(running_ref, workspace_id="z-project")
            picker.value = other
            status = screen.query_one("#research-studio-status", Static)
            await _until(
                pilot,
                lambda: "Stop the active" in str(status.render()),
                "blocked workspace switch",
            )
            assert screen.controller.selected_ref == running_ref
            stop = screen.query_one("#research-studio-stop", Button)
            stop.focus()
            await pilot.press("enter")
            retry = screen.query_one("#research-studio-retry", Button)
            await _until(pilot, lambda: not retry.disabled, "retry available")
            assert not (await port.list_outputs(running_ref)).items
            provider.hold = False
            retry.focus()
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: "Saved to Local Artifacts" in str(status.render()),
                "retried output saved",
            )
            assert len((await port.list_outputs(running_ref)).items) == 1


@pytest.fixture
def real_sources(tmp_path):
    """Attach real Library media to the Study workspace of a Research app."""
    stores = []

    def attach(app, count):
        store = MediaDatabase(tmp_path / "library.sqlite", client_id="studio-pane")
        stores.append(store)
        swap_app_aliases(
            app,
            media_reading_scope_service=MediaReadingScopeService(
                LocalMediaReadingService(store), None
            ),
        )
        ids = []
        for number in range(1, count + 1):
            body = f"Observation {number} from the northern station."
            media_id, _, _ = store.add_media_with_keywords(
                title=f"Field log {number}",
                media_type="document",
                content=body,
                chunks=[{"text": body, "start_char": 0, "end_char": len(body)}],
            )
            app.workspace_registry_service.link_membership(
                "study", item_type="media", item_id=str(media_id)
            )
            ids.append(str(media_id))
        return store, tuple(ids)

    yield attach
    for store in stores:
        store.close()


async def check_route(screen, pilot, card):
    screen.query_one("#research-studio-provider", Input).value = "fixture"
    screen.query_one("#research-studio-model", Input).value = "model"
    screen.query_one("#research-studio-check-route", Button).press()
    create = screen.query_one(f"#research-studio-create-{card}", Button)
    await _until(pilot, lambda: not create.disabled, f"{card} available")
    return create


def shown(screen, selector) -> str:
    return str(screen.query_one(selector, Static).render())


async def open_output_actions(app, screen, pilot):
    actions = screen.query_one("#research-studio-output-actions", Button)
    await _until(pilot, lambda: not actions.disabled, "output actions")
    actions.press()
    await _until(
        pilot,
        lambda: bool(app.screen.query("#research-studio-action-replace")),
        "output dialog",
    )


async def test_studio_says_which_real_sources_it_read_and_flags_only_real_changes(
    tmp_path, monkeypatch, real_sources
):
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    store, media_ids = real_sources(app, 3)
    provider.answer = "The northern station reported [S1]."
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _ = await open_chat(app, pilot)
            ref = screen.controller.selected_ref
            port = screen.controller.port_for_data_source(WorkspaceDataSource.LOCAL)
            create = await check_route(screen, pilot, "report")
            create.press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-studio-top-k")),
                "Studio options",
            )
            dialog = app.screen
            assert "up to 3 of 3 selected sources" in shown(
                dialog, "#research-studio-coverage"
            )
            dialog.query_one("#research-studio-title", Input).value = "My Q3 report"
            dialog.query_one("#research-studio-top-k", Input).value = "2"
            await _until(
                pilot,
                lambda: (
                    "up to 2 of 3 selected sources"
                    in shown(dialog, "#research-studio-coverage")
                ),
                "updated coverage",
            )
            dialog.query_one("#research-studio-generate", Button).press()
            await _until(
                pilot,
                lambda: (
                    "Excerpts from 2 of 3 selected sources"
                    in shown(screen, "#research-studio-status")
                ),
                "coverage of the saved output",
            )
            # Real titles and excerpts were sent, and only those are recorded.
            assert "Field log 1" in repr(provider.requests)
            assert "Observation 3" not in repr(provider.requests)
            (output,) = (await port.list_outputs(ref)).items
            assert [row.catalog_item_id for row in output.source_snapshot] == list(
                media_ids[:2]
            )

            async def recheck():
                revision = screen.query_one("#research-studio-pane")._refresh_revision
                screen.query_one("#research-studio-check-route", Button).press()
                # A late Select.Changed redraws the previous row, so wait for the
                # refresh itself and not for the text to change.
                await _until(
                    pilot,
                    lambda: (
                        screen.query_one("#research-studio-pane")._refresh_revision
                        > revision
                        and not any(
                            worker.group == "research-studio-view"
                            and not worker.is_finished
                            for worker in app.workers
                        )
                    ),
                    "rechecked history",
                )
                return shown(screen, "#research-studio-history-detail")

            # Clearing the checkbox of a source does not change what was read.
            await port.set_selected_scope(ref, media_ids[1:])
            assert "Sources changed" not in await recheck()
            store.update_media_metadata(int(media_ids[0]), title="Corrected log")
            assert "Sources changed since generation" in await recheck()

            await open_output_actions(app, screen, pilot)
            assert "Based on excerpts from 2 sources" in "\n".join(
                str(row.render()) for row in app.screen.query(Static)
            )
            # Replacing keeps the title and the options it was made with.
            app.screen.query_one("#research-studio-action-replace", Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-studio-top-k")),
                "replacement options",
            )
            assert (
                app.screen.query_one("#research-studio-title", Input).value,
                app.screen.query_one("#research-studio-top-k", Input).value,
            ) == ("My Q3 report", "2")
            assert app.screen.query_one("#research-studio-threshold", Input).disabled
            # An edit made meanwhile stays, and the new text is saved beside it.
            await port.edit_output(output, "Edited by hand")
            app.screen.query_one("#research-studio-generate", Button).press()
            await _until(
                pilot,
                lambda: (
                    "as a new output, because the original was edited or deleted"
                    in shown(screen, "#research-studio-status")
                ),
                "the result beside the edited output",
            )
            assert {
                (await port.resolve_output(row))["metadata"]["content"]
                for row in (await port.list_outputs(ref)).items
            } == {"Edited by hand", provider.answer}


@pytest.mark.parametrize("ending", ["saved", "failed"])
async def test_studio_reports_the_result_after_its_workspace_is_applied_again(
    tmp_path, monkeypatch, real_sources, ending
):
    """Renaming the open workspace, or choosing it again, refreshes the same ref."""
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    real_sources(app, 1)
    release = asyncio.Event()

    async def answer(_resolution, messages, *, signals):
        provider.requests.append(messages)
        provider.started.set()
        await release.wait()
        if ending == "failed" and len(provider.requests) == 1:
            raise ValueError("The provider refused the request")
        yield "The northern station reported [S1]."

    provider.stream_chat = answer
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _ = await open_chat(app, pilot)
            create = await check_route(screen, pilot, "summary")
            await start_output(app, screen, pilot, create, "Station summary")
            await asyncio.wait_for(provider.started.wait(), 8)
            ref = screen.controller.selected_ref
            screen.controller.select_workspace(ref, capability_revision="again")
            release.set()
            studio = screen.query_one("#research-studio-pane")
            await _until(pilot, lambda: not studio.is_busy, "settled generation")
            assert "Generating" not in shown(screen, "#research-studio-status")
            if ending == "failed":
                retry = screen.query_one("#research-studio-retry", Button)
                await _until(pilot, lambda: not retry.disabled, "retry available")
                retry.press()
            await _until(
                pilot,
                lambda: (
                    "Saved to Local Artifacts"
                    in shown(screen, "#research-studio-status")
                ),
                "saved receipt",
            )
            history = screen.query_one("#research-studio-history", Select)
            await _until(
                pilot, lambda: history.value is not Select.NULL, "refreshed history"
            )
            assert len(provider.requests) == (1 if ending == "saved" else 2)


async def test_an_unsaved_output_can_be_retried_after_leaving_research(
    tmp_path, monkeypatch, real_sources
):
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    app.workspace_registry_service.rename_workspace("study", "[/b] Field notes")
    real_sources(app, 1)
    provider.answer = "The northern station reported [S1]."
    artifacts = app.local_chatbook_service
    create_artifact = artifacts.create_chatbook

    async def unavailable(**_kwargs):
        raise OSError("artifact storage is busy")

    monkeypatch.setattr(artifacts, "create_chatbook", unavailable)
    quits = []

    async def record_quit():
        quits.append(True)

    monkeypatch.setattr(app, "_run_approved_quit_cleanup", record_quit)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _ = await open_chat(app, pilot)
            create = await check_route(screen, pilot, "report")
            await start_output(app, screen, pilot, create, "Station report")
            studio = screen.query_one("#research-studio-pane")
            await _until(
                pilot,
                lambda: has_unsaved_research_result(app) and not studio.is_busy,
                "result without an owner",
            )
            await pilot.press("ctrl+1")
            await _until(pilot, lambda: app.current_tab == "home", "Home")
            # The result belongs to the app, so every tab asks.
            home = app.screen
            prompt = await _ctrl_q(pilot, app, quits)
            assert prompt is not None and not quits, "Ctrl+Q lost a paid result"
            assert "Research result" in _prompt_title(prompt)
            question = shown(prompt, ".dialog-message")
            assert 'The Report in "[/b] Field notes" (Local) is not saved' in question
            prompt.query_one("#cancel-button", Button).press()
            await _until(
                pilot,
                lambda: app.screen is home and not app._quit_in_progress,
                "Home to return",
            )
            await pilot.press("f5")
            screen, _ = await open_chat(app, pilot)
            assert "was not saved" in shown(screen, "#research-studio-status")

            answers = _STUDIO_OPERATIONS[app].chat_answers
            ref = screen.controller.selected_ref
            answers["chat"] = SimpleNamespace(request=SimpleNamespace(workspace=ref))
            prompt = await _ctrl_q(pilot, app, quits)
            assert prompt is not None and not quits, "Ctrl+Q lost a paid result"
            assert "Research result" in _prompt_title(prompt)
            assert (
                'The Chat answer in "[/b] Field notes" (Local) and 1 other result are'
                in shown(prompt, ".dialog-message")
            )
            answers.clear()
            prompt.query_one("#cancel-button", Button).press()
            await _until(
                pilot,
                lambda: app.screen is screen and not app._quit_in_progress,
                "the prompt to close",
            )

            monkeypatch.setattr(artifacts, "create_chatbook", create_artifact)
            retry = screen.query_one("#research-studio-retry", Button)
            assert not retry.disabled
            retry.press()
            await _until(
                pilot,
                lambda: (
                    "Saved to Local Artifacts"
                    in shown(screen, "#research-studio-status")
                ),
                "saved receipt",
            )
            assert len(provider.requests) == 1
            assert await _ctrl_q(pilot, app, quits) is None and quits


@pytest.mark.parametrize("later", ["saved", "failed"])
async def test_an_unsaved_output_is_offered_again_after_a_later_one(
    tmp_path, monkeypatch, real_sources, later
):
    """Starting a second output must not strand the first, which is paid for."""
    app, _, provider = build_research_app(tmp_path, monkeypatch)
    real_sources(app, 1)
    artifacts = app.local_chatbook_service
    create_artifact = artifacts.create_chatbook

    async def unavailable(**_kwargs):
        raise OSError("artifact storage is busy")

    async def answer(_resolution, messages, *, signals):
        provider.requests.append(messages)
        if later == "failed" and len(provider.requests) == 2:
            raise ValueError("The provider refused the request")
        yield "The northern station reported [S1]."

    provider.stream_chat = answer
    monkeypatch.setattr(artifacts, "create_chatbook", unavailable)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, _ = await open_chat(app, pilot)
            studio = screen.query_one("#research-studio-pane")
            retry = screen.query_one("#research-studio-retry", Button)
            ref = screen.controller.selected_ref
            port = screen.controller.port_for_data_source(WorkspaceDataSource.LOCAL)
            create = await check_route(screen, pilot, "report")
            await start_output(app, screen, pilot, create, "Station report")
            await _until(
                pilot,
                lambda: has_unsaved_research_result(app) and not studio.is_busy,
                "result without an owner",
            )
            monkeypatch.setattr(artifacts, "create_chatbook", create_artifact)
            create = screen.query_one("#research-studio-create-summary", Button)
            await _until(pilot, lambda: not create.disabled, "summary available")
            await start_output(app, screen, pilot, create, "Station summary")
            await _until(
                pilot,
                lambda: len(provider.requests) == 2 and not studio.is_busy,
                "the second output",
            )
            await _until(pilot, lambda: not retry.disabled, "the first output's Retry")
            status = shown(screen, "#research-studio-status")
            assert ("Saved to" if later == "saved" else "did not complete") in status
            assert "Report was not saved. Retry continues it." in status

            retry.press()
            await _until(
                pilot,
                lambda: not has_unsaved_research_result(app) and not studio.is_busy,
                "the first output's save",
            )
            assert len(provider.requests) == 2, "Retry paid for the report again"
            saved = (await port.list_outputs(ref)).items
            assert "report" in {row.output_kind.value for row in saved}
            assert len(saved) == (2 if later == "saved" else 1)
            # A run that kept nothing says that Retry asks the provider again.
            await _until(
                pilot,
                lambda: (
                    (
                        "Summary was not finished. Retry sends it to the provider again."
                        in shown(screen, "#research-studio-status")
                    )
                    == (later == "failed")
                ),
                "what Retry does now",
            )
            assert retry.disabled == (later == "saved")
