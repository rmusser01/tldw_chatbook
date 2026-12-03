"""Plugin operation state survives navigation and transient backend failures."""

import asyncio
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widgets import Button

from Tests.Plugins.conftest import (
    native_console as native_console,
    native_package as native_package,
)
from tldw_chatbook.UI.Plugins_Modules.operations import PluginOperations, app_operations
from tldw_chatbook.Widgets.plugin_review_modal import PluginVariableDialog
from tldw_chatbook.app import TldwCli


@pytest.mark.bootstrap_profile
def test_real_app_and_embedded_shell_retain_the_active_service_owner():
    app = TldwCli()
    service = app._build_plugin_service()
    owner = app.plugin_operations
    assert owner is app_operations(app, service) is app.plugin_operations
    replacement = object()
    app._plugin_service = replacement
    assert app.plugin_operations is app_operations(app, replacement)
    assert app.plugin_operations.service is replacement
    assert app.plugin_operations is not owner
    embedded = SimpleNamespace(plugin_operations=owner)
    assert app_operations(embedded, service) is owner
    assert app_operations(embedded, replacement) is embedded.plugin_operations
    assert embedded.plugin_operations.service is replacement


@pytest.mark.asyncio
async def test_variable_revoke_can_be_confirmed_again_after_backend_recovers():
    calls = []

    async def revoke(installation, reference):
        calls.append((installation, reference))
        if len(calls) == 1:
            raise OSError("temporarily unavailable")

    ops = PluginOperations(SimpleNamespace(revoke_variable_reference=revoke))
    reference = "c" * 32
    ops.variable_results["receipt"] = {
        "installation_id": "demo",
        "name": "DEMO",
        "reference_id": reference,
        "authority_generation": 1,
    }
    details = {
        "installation": {"installation_id": "demo"},
        "inspection": SimpleNamespace(
            variables_json='{"DEMO":{"type":"string","secret":false}}'
        ),
        "mappings": [],
    }
    app = App()
    outcomes = []
    async with app.run_test(size=(110, 38)) as pilot:
        dialog = PluginVariableDialog(ops, "demo", details)
        await app.push_screen(dialog, outcomes.append)
        for attempt in range(2):
            dialog.query_one("#plugin-variable-revoke", Button).focus()
            await pilot.press("enter")
            await pilot.pause()
            confirm = dialog.query_one("#plugin-variable-confirm", Button)
            assert not confirm.disabled
            confirm.press()
            await pilot.pause()
            if attempt == 0:
                assert app.screen is dialog
                assert calls == [("demo", reference)]
        assert calls == [("demo", reference)] * 2
        assert outcomes == [("revoked", "DEMO", None)]


@pytest.mark.asyncio
async def test_overlapping_revocations_share_writes_only_for_the_same_reference():
    release = asyncio.Event()
    started = asyncio.Event()
    calls = []

    async def revoke(installation, reference):
        calls.append(reference)
        if len(calls) == 2:
            started.set()
        await release.wait()
        return reference

    operations = PluginOperations(SimpleNamespace(revoke_variable_reference=revoke))
    pending = [
        asyncio.create_task(operations.revoke_variable("demo", ref))
        for ref in ("first", "first", "second")
    ]
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert calls == ["first", "second"]
    finally:
        release.set()
    assert await asyncio.gather(*pending) == ["first", "first", "second"]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_native_owner_loads_review_and_durable_history(native_console):
    from Tests.UI.test_plugins_browse import BrowseApp, settled
    from tldw_chatbook.Widgets.plugin_review_modal import (
        PluginReviewModal,
        PluginStatusModal,
    )

    class NativeOwnerApp(BrowseApp):
        plugin_operations = TldwCli.plugin_operations

        def _build_plugin_service(self):
            return self.plugin_source_service.plugins

    installed = await native_console.install(enable=False)
    app = NativeOwnerApp(native_console)
    async with app.run_test(size=(120, 38)) as pilot:
        await settled(pilot, app.screen)
        review = PluginReviewModal(
            app.plugin_source_service,
            installation_id=installed.installation_id,
            workspace_id="workspace-a",
        )
        await app.push_screen(review)
        await review.workers.wait_for_complete()
        assert review.operations is app.plugin_operations
        assert (
            review.details["installation"]["installation_id"]
            == installed.installation_id
        )
        await app.pop_screen()
        history = PluginStatusModal(app.plugin_source_service)
        await app.push_screen(history)
        assert history.operations is app.plugin_operations
        assert any(
            job.installation_id == installed.installation_id for job in history.rows
        )
