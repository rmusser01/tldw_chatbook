"""Drive the existing Workflows action menu with a real authoring owner."""

import asyncio
import json

import httpx
import pytest
from textual.widgets import OptionList

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from Tests.Workflows.test_server_exchange import STORED, server_provider, server_reply
from tldw_chatbook.UI.Screens.workflows_screen import WorkflowsScreen
from tldw_chatbook.UI.Workflows_Modules.library import ChoiceModal
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Workflows.authoring import WorkflowAuthoring
from tldw_chatbook.tldw_api.client import TLDWAPIClient


class ExchangeHarness(ConsolidatedCSSApp):
    CSS_PATH = [
        BUNDLED_STYLESHEET,
        BUNDLED_STYLESHEET.parent / "screen_feature_workflows.tcss",
    ]

    def __init__(self, owner, provider, policy):
        super().__init__()
        self._workflow_authoring = owner
        self.workflow_documents = owner.documents
        self.workflow_drafts = owner.drafts
        self.server_context_provider = provider
        self.service_policy_enforcer = policy

    async def on_mount(self):
        await self.push_screen(WorkflowsScreen(self))

    async def on_unmount(self):
        await self._workflow_authoring.close()


async def settled(pilot, condition):
    async with asyncio.timeout(10):
        while not condition():
            await pilot.pause(0.02)


async def pick(app, pilot, option_id):
    await settled(
        pilot,
        lambda: (
            isinstance(app.screen, ChoiceModal)
            and bool(app.screen.query("#workflow-dialog-choices"))
        ),
    )
    options = app.screen.query_one(OptionList)
    ids = [
        options.get_option_at_index(index).id for index in range(options.option_count)
    ]
    assert option_id in ids
    options.highlighted = ids.index(option_id)
    options.focus()
    await pilot.press("enter")


@pytest.mark.parametrize("size", [(60, 20), (160, 48)])
@private_profile_test
async def test_fetch_preview_then_publish_saved_revision(request, tmp_path, size):
    posted = []
    fetched = {
        **STORED,
        "metadata": {
            "tldw_workflow": {
                "format_version": 1,
                "workflow_id": "611677ee-2653-4d6f-ae69-f55c540590a0",
                "revision_id": "01bb7625-9f4d-4c92-8d9c-c8ec945bd64b",
                "parent_revision_ids": [],
            },
            "shared": ["opaque", 0.1],
        },
    }

    publish_started = asyncio.Event()
    finish_publish = asyncio.Event()

    async def respond(request):
        if request.method == "POST":
            assert request.headers["X-TLDW-Expected-User-ID"] == "7"
            posted.append(json.loads(request.content))
            publish_started.set()
            await finish_publish.wait()
            return httpx.Response(201, json={"id": 44, "name": "One", "version": 1})
        if request.url.path.endswith(("/43", "/44")):
            assert request.headers["X-TLDW-Expected-User-ID"] == "7"
            row_id = int(request.url.path.rsplit("/", 1)[1])
            return httpx.Response(200, json={"id": row_id, "definition": fetched})
        return server_reply(request)

    client = TLDWAPIClient("https://example.test", token="test-key")
    owner = WorkflowAuthoring(lambda: tmp_path / "workflows.sqlite3")
    await owner.open()
    async with httpx.AsyncClient(
        base_url=client.base_url,
        headers={"X-API-Key": "test-key"},
        transport=httpx.MockTransport(respond),
    ) as transport:
        client._client = transport
        provider, policy = server_provider(client)
        app = ExchangeHarness(owner, provider, policy)
        async with app.run_test(size=size) as pilot:
            screen = app.screen
            await settled(pilot, lambda: getattr(screen, "_loaded", False))
            await pilot.pause()
            assert await pilot.click("#workflow-more")
            await pick(app, pilot, "fetch-server")
            await pick(app, pilot, "43")
            await settled(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
            assert "example.test" in app.screen.message
            assert "opaque" in app.screen.message
            assert not owner.documents.list_workflows()
            await pilot.press("escape")
            await settled(pilot, lambda: app.screen is screen and not screen._busy)
            assert not owner.documents.list_workflows()

            assert await pilot.click("#workflow-more")
            await pick(app, pilot, "fetch-server")
            await pick(app, pilot, "43")
            await settled(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
            app.screen.query_one("#confirm-button").focus()
            await pilot.press("enter")
            await settled(pilot, lambda: app.screen is screen and not screen._busy)
            (revision,) = owner.documents.list_workflows()
            assert json.loads(revision.raw_json) == fetched

            pending = owner.drafts.update(
                revision.raw_json.replace('"One"', '"Unsaved"')
            )
            await owner.drafts.flush()
            await settled(pilot, lambda: screen.controller.draft == pending)
            if size == (60, 20):
                assert await pilot.click("#workflow-more")
                await pick(app, pilot, "fetch-server")
                await pick(app, pilot, "43")
                await settled(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
                app.screen.query_one("#confirm-button").focus()
                await pilot.press("enter")
                await settled(pilot, lambda: app.screen is screen and not screen._busy)
                assert "already exists locally" in screen._error
                assert owner.documents.list_workflows() == (revision,)
                assert owner.drafts.current == pending

            assert await pilot.click("#workflow-more")
            await pick(app, pilot, "publish-server")
            await settled(pilot, lambda: isinstance(app.screen, ConfirmationDialog))
            assert "example.test" in app.screen.message
            assert "private" in app.screen.message
            assert '"Unsaved"' not in app.screen.message
            assert posted == []
            app.screen.query_one("#confirm-button").focus()
            await pilot.press("enter")
            await settled(pilot, publish_started.is_set)
            try:
                assert not await screen.flush_pending_work()
                assert not screen.confirm_quit()
            finally:
                finish_publish.set()
            await settled(pilot, lambda: app.screen is screen and not screen._busy)
            assert posted == [fetched]
            assert "44" in screen._notice
            assert owner.drafts.current == pending
            assert await screen.flush_pending_work()
            assert screen.confirm_quit()
