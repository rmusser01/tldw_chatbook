import threading
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_llamacpp_setup_view import Harness
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    current_server_claim,
    reserve_server_launch,
)
from tldw_chatbook.LLM_Management.llamacpp_connection import LlamaCppProbeResult
from tldw_chatbook.UI.LLM_Management import llamacpp_setup_view as setup


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["https://127.0.0.1:8181/tenant", None])
async def test_launch_uses_claim_transport_and_unsupported_keeps_external_recovery(
    tmp_path, monkeypatch, endpoint
):
    app = Harness(tmp_path / "profiles.json")
    app._llm_server_lifecycle_lock = threading.RLock()
    app._llm_server_launch_claims = {}
    app.llamacpp_server_process = None
    requests = []

    async def probe(request, **kwargs):
        requests.append(request)
        return LlamaCppProbeResult(
            request, "ready", ("chatbook-llamacpp",), "chatbook-llamacpp"
        )

    monkeypatch.setattr(setup, "probe_llamacpp_target", probe)
    async with app.run_test() as pilot:
        await pilot.pause()
        claim = reserve_server_launch(app, "llamacpp")
        claim._connection_url = endpoint
        app.llamacpp_server_process = SimpleNamespace(poll=lambda: None)
        view = app.query_one(setup.LlamaCppSetupView)
        view.launch_started("127.0.0.1", "8181", claim)
        await pilot.pause()
        field = view.query_one("#llamacpp-existing-url", Input)
        if endpoint:
            assert requests and requests[-1].base_url == endpoint
            assert view.owner.snapshot().target.runtime_owner == "lab_process"
            assert field.disabled
        else:
            assert not requests
            assert view.owner.snapshot().target is None
            assert (
                "automatic"
                in str(
                    view.query_one("#llamacpp-connection-status", Static).render()
                ).lower()
            )
            assert not field.disabled
            field.value = "https://localhost:9191/explicit"
            await pilot.pause()
            view.query_one("#llamacpp-check", Button).focus()
            await pilot.press("enter")
            await pilot.pause()
            assert requests[-1].base_url == "https://localhost:9191/explicit"
            assert view.owner.snapshot().target.runtime_owner == "external_server"
        assert current_server_claim(app, "llamacpp") is claim
        assert claim._connection_url == endpoint
        # Rebinding must not reconstruct a default HTTP root or convert external evidence.
        rebound = setup.LlamaCppSetupView(app, repository=view.repository)
        assert rebound._local_claim is claim
        assert rebound._local_url == endpoint


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size,theme", [((80, 28), "textual-dark"), ((160, 48), "textual-light")]
)
@private_profile_test
async def test_transport_recovery_in_production_models_pane(
    monkeypatch, tmp_path, size, theme, request
):
    from Tests.UI.test_llm_gguf_source_modes import (
        _close_context,
        _deterministic_models_mount,
        _mount_models,
    )

    _deterministic_models_mount.__wrapped__(monkeypatch)
    app, pilot, context, _screen, window, _ = await _mount_models(
        monkeypatch, size=size, mount_llamafile=False
    )
    try:
        app.theme = theme
        view = window.query_one(setup.LlamaCppSetupView)
        claim = reserve_server_launch(app, "llamacpp")
        app.llamacpp_server_process = SimpleNamespace(poll=lambda: None)
        view.launch_started("127.0.0.1", "8181", claim)
        status = view.query_one("#llamacpp-connection-status", Static)
        await pilot.pause()
        status.scroll_visible(animate=False)
        await pilot.pause()
        assert "Automatic verification" in str(status.render())
        assert view.owner.snapshot().target is None
        field = view.query_one("#llamacpp-existing-url", Input)
        assert not field.disabled
        field.focus()
        await pilot.pause()
        await pilot.press(
            "h",
            "t",
            "t",
            "p",
            "s",
            ":",
            "/",
            "/",
            "l",
            "o",
            "c",
            "a",
            "l",
            "h",
            "o",
            "s",
            "t",
        )
        assert field.value == "https://localhost"
        assert current_server_claim(app, "llamacpp") is claim
        status.scroll_visible(animate=False)
        await pilot.pause()
        (tmp_path / f"transport-{size[0]}-{theme}.svg").write_text(
            app.export_screenshot()
        )
        (tmp_path / f"transport-{size[0]}-{theme}.txt").write_text(
            "\n".join(strip.text for strip in app.screen._compositor.render_strips())
        )
        print(f"Capture: {tmp_path}")
    finally:
        app.llamacpp_server_process = None
        await _close_context(context)
