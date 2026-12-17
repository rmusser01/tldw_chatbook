"""Replay synthetic wire data captured by the server's test_ablation_contract.replay."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from textual.widgets import Button, Checkbox, Input, Select, SelectionList

from Tests.UI.pump_probe import until
from Tests.UI.test_studio_version_compare import (
    StudioApp,
    choose_loaded_option,
    wait_for_text,
)
from tldw_chatbook.Prompt_Studio_Interop import (
    PromptStudioScopeService,
    ServerPromptStudioService,
)
from tldw_chatbook.Utils import paths
from tldw_chatbook.Widgets.Library.studio_ablation import answer_text
from tldw_chatbook.tldw_api import TLDWAPIClient, PromptStudioAblationReport


@pytest.fixture
def wire():
    return json.loads(
        Path(__file__)
        .with_name("fixtures")
        .joinpath("ablation_v1.json")
        .read_text(encoding="utf-8")
    )


def test_bound_answers_refuse_wrong_case_experiment_and_incomplete_matrix(wire):
    record = wire["record"]
    held = record["final_metrics"]["held_out"]
    row = held["rows"][0]
    runs = wire["runs"]
    assert "original for" in answer_text(record, row, "original", runs[0])
    for foreign in (
        runs[1],
        runs[4],
        dict(runs[0], ablation=dict(runs[0]["ablation"], optimization_uuid="other")),
    ):
        assert answer_text(record, row, "original", foreign) == "Output unavailable"
    row["cells"].pop("rewrite")
    with pytest.raises(ValueError):
        PromptStudioAblationReport.model_validate(held)


@pytest.mark.parametrize("size", [(60, 20), (170, 48)])
@pytest.mark.asyncio
async def test_resume_and_choose_after_lost_response(wire, size, tmp_path, monkeypatch):
    """Remount with fresh adapters and the same private profile, then choose a non-winner."""
    monkeypatch.setattr(paths, "get_user_data_dir", lambda: tmp_path)
    requests = []
    outputs = []
    runs = {r["id"]: r for r in wire["runs"]}

    def respond(request):
        path = request.url.path
        if path.endswith("/ablation/preview"):
            result = wire["preview"]
        elif path.endswith("/ablation/create"):
            requests.append(
                (request.headers["idempotency-key"], json.loads(request.content))
            )
            if len(requests) == 1:
                raise httpx.ReadTimeout("lost receipt", request=request)
            result = wire["receipt"]
        elif path.endswith("/optimizations/get/1"):
            result = wire["record"]
        elif "/test-cases/runs/" in path:
            key = int(path.rsplit("/", 1)[1])
            outputs.append(key)
            result = runs[key]
        else:
            pytest.fail(f"Unexpected Studio path {path}")
        return httpx.Response(200, json={"success": True, "data": result})

    for restart in (False, True):
        client = TLDWAPIClient("http://studio.test")
        async with httpx.AsyncClient(
            base_url=client.base_url, transport=httpx.MockTransport(respond)
        ) as transport:
            client._client = transport
            svc = PromptStudioScopeService(
                server_service=ServerPromptStudioService(client=client)
            )
            versions = [
                {
                    "id": pid,
                    "name": f"Version {pid}",
                    "version_number": pid,
                    "parent_version_id": parent,
                }
                for pid, parent in enumerate([None, 1, 1, 2], 1)
            ]
            svc.ablation_account = AsyncMock(return_value=("http://studio.test", 7))
            svc.list_projects = AsyncMock(
                return_value={"data": [{"id": 1, "name": "Experiment"}]}
            )
            svc.list_prompts = AsyncMock(return_value={"data": versions})
            svc.get_prompt_lineage = AsyncMock(return_value={"data": versions})
            svc.list_test_cases = AsyncMock(
                return_value={"data": [{"id": i} for i in range(1, 7)]}
            )
            svc.list_optimizations = AsyncMock(return_value={"data": []})
            app = StudioApp(svc)
            async with app.run_test(size=size) as pilot:
                app.set_class(size[0] > 150, "-wide-viewport")
                await choose_loaded_option(app, "#project", 1)
                await choose_loaded_option(app, "#candidate", 2)
                await choose_loaded_option(app, "#baseline", 1)
                app.screen.query_one("#provider", Input).value = "ollama"
                app.screen.query_one("#model", Input).value = "test"
                await pilot.pause()
                app.screen.query_one("#compare-examples", Button).press()
                assert await until(
                    lambda app=app: (
                        bool(app.screen.query("#cases"))
                        and len(app.screen.query_one("#cases", SelectionList).selected)
                        == 6
                    ),
                    seconds=6,
                )
                dialog = app.screen
                if not restart:
                    dialog.query_one("#preview", Button).press()
                    await wait_for_text(dialog, "#split", "8 evaluations")
                    for demo in wire["preview"]["examples"]:
                        await wait_for_text(
                            dialog, "#examples", demo["outputs"]["response"]
                        )
                    assert not requests
                    dialog.query_one("#approve-examples", Checkbox).value = True
                    assert await until(
                        lambda dialog=dialog: (
                            not dialog.query_one("#launch", Button).disabled
                        ),
                        seconds=4,
                    )
                    dialog.query_one("#launch", Button).press()
                    await wait_for_text(dialog, "#feedback", "Retry same job")
                    continue
                assert await until(
                    lambda dialog=dialog: (
                        dialog.query_one("#retry-same", Button).display
                    ),
                    seconds=4,
                )
                assert len(requests) == 1
                dialog.query_one("#retry-same", Button).press()
                for text in (
                    "2 of 2 complete",
                    "Very limited evidence",
                    "Recommended #4",
                    "Interaction",
                    "tokens",
                    "ms",
                    "Unavailable",
                ):
                    await wait_for_text(dialog, "#report", text)
                assert requests[0] == requests[1] and len(requests) == 2
                assert (
                    requests[0][1]["approved_examples_digest"]
                    == wire["preview"]["examples_digest"]
                )
                for row in wire["record"]["final_metrics"]["held_out"]["rows"]:
                    dialog.query_one("#held-case", Select).value = row["case_id"]
                    for role, cell in row["cells"].items():
                        output = runs[cell["run_id"]]["outputs"]["response"]
                        await wait_for_text(dialog, f"#output-{role}", output)
                assert sorted(outputs) == sorted(runs)
                assert dialog.selection("chosen-version") is None
                dialog.query_one("#chosen-version", Select).value = 3
                dialog.query_one("#use-version", Button).press()
                assert await until(
                    lambda app=app, dialog=dialog: (
                        app.screen is not dialog
                        and app.screen.selection("candidate") == 3
                    ),
                    seconds=5,
                )
                assert app.screen.selection("baseline") == 1
