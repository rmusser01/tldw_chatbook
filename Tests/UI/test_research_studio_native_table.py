from dataclasses import replace
from uuid import UUID

import pytest
from textual.app import App
from textual.widgets import Button, DataTable, Input, Select, Static

from Tests.Research_Workspace.test_studio_models import SERVER, SOURCE
from tldw_chatbook.Research_Workspace.chat_models import ResearchRetrievalSettings
from tldw_chatbook.Research_Workspace.studio_models import (
    ResearchGenerationConfig,
    ResearchOutputKind,
    WorkspaceOutputRef,
)
from tldw_chatbook.UI.Research_Workspace_Modules.studio_dialogs import (
    ResearchStudioActions,
    ResearchStudioOptions,
)
from tldw_chatbook.UI.Research_Workspace_Modules.studio_output_history import StudioHistoryRow

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("local", (True, False))
async def test_a_score_threshold_is_only_offered_where_it_applies(local):
    app = App()
    submissions = []
    earlier = ResearchGenerationConfig(
        retrieval=ResearchRetrievalSettings(mode="hybrid", threshold=0.4)
    )
    async with app.run_test(size=(78, 40)) as pilot:
        options = ResearchStudioOptions(
            ResearchOutputKind.REPORT, "Owner", "Route", 1, initial=earlier, local=local
        )
        await app.push_screen(options, submissions.append)
        await pilot.pause()
        threshold = options.query_one("#research-studio-threshold", Input)
        assert threshold.disabled == local
        assert threshold.value == ("" if local else "0.4")
        if local:
            assert threshold.placeholder == "Threshold: Vector only"
        options.query_one("#research-studio-retrieval", Select).value = "semantic"
        await pilot.pause()
        assert not threshold.disabled
        threshold.value = "0.3"
        options.query_one("#research-studio-retrieval", Select).value = "fts"
        await pilot.pause()
        options.query_one("#research-studio-generate", Button).press()
        await pilot.pause()
        [submitted] = submissions
        assert submitted.retrieval.threshold == (None if local else 0.3)


async def test_data_table_options_and_native_preview_have_working_controls():
    app = App()
    submissions = []
    async with app.run_test(size=(78, 22)) as pilot:
        options = ResearchStudioOptions(
            ResearchOutputKind.DATA_TABLE,
            "Server Data Tables",
            "ollama · orchid",
            1,
        )
        await app.push_screen(options, submissions.append)
        assert not options.query("#research-studio-retrieval")
        options.query_one("#research-studio-columns", Input).value = "Plant, Plot"
        options.query_one("#research-studio-max-rows", Input).value = "4"
        options.query_one("#research-studio-generate", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        [submitted] = submissions
        assert (submitted.table_columns, submitted.table_max_rows) == (
            ("Plant", "Plot"),
            4,
        )

        output = WorkspaceOutputRef(
            SERVER,
            "data_table",
            "server_data_table",
            str(UUID(int=77)),
            5,
            (replace(SOURCE, ref=SERVER),),
            submitted.fingerprint,
            "complete",
        )
        row = StudioHistoryRow(
            output,
            {
                "title": "Garden",
                "table": {"row_count": 1},
                "columns": [{"name": "Plant", "column_id": "col-1"}],
                "rows": [{"data": {"col-1": "Orchid"}}],
            },
            False,
        )
        actions = ResearchStudioActions(
            row, {"export-csv": "Download CSV"}, "", "Server Data Tables"
        )
        await app.push_screen(actions, submissions.append)
        assert str(actions.query_one(DataTable).get_cell_at((0, 0))) == "Orchid"
        actions.query_one("#research-studio-action-export-csv", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        assert submissions[-1] == "export-csv"


async def test_audio_summary_covers_the_selection_and_says_so():
    from tldw_chatbook.Research_Workspace.studio_models import StudioSpeechChoice

    app = App()
    submissions = []
    choice = StudioSpeechChoice("audio_cpp", "narrator", "voice-a", "wav", True)
    async with app.run_test(size=(90, 30)) as pilot:
        options = ResearchStudioOptions(
            ResearchOutputKind.AUDIO_SUMMARY,
            "Local Speech history",
            "ollama · orchid",
            9,
            speech_choices=(choice,),
        )
        await app.push_screen(options, submissions.append)
        coverage = options.query_one("#research-studio-coverage", Static)
        assert "up to 9 of 9 selected sources" in str(coverage.render())
        options.query_one("#research-studio-generate", Button).press()
        await pilot.pause()
    [submitted] = submissions
    assert submitted.retrieval.top_k == 9 and submitted.retrieval.citations


async def test_output_actions_show_bracketed_owner_text_literally():
    output = WorkspaceOutputRef(
        SERVER,
        "audio_summary",
        "server_audio",
        "17:51",
        1,
        (replace(SOURCE, ref=SERVER),),
        "a" * 64,
        "complete",
    )
    row = StudioHistoryRow(output, {"title": "Field [/b]", "format": "[/i]"}, False)
    app = App()
    async with app.run_test(size=(78, 22)) as pilot:
        actions = ResearchStudioActions(
            row, {"export-audio": "Download [/I] audio"}, "", "Server Speech"
        )
        await app.push_screen(actions)
        await pilot.pause()
        button = actions.query_one("#research-studio-action-export-audio", Button)
        assert str(button.label) == "Download [/I] audio"
        text = "\n".join(str(item.render()) for item in actions.query(Static))
        assert "Field [/b]" in text and "Saved audio · [/I]" in text
